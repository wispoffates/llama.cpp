#include "nc-fuse-p100.cuh"
// p100-series: NemoChonk decode-chain fusions. GGML_CUDA_NC_FUSE=<mask> (default 127; 0 = off):
//   1  conv-state fusion also when unrelated no-op nodes with outside users sit between its nodes (fusion-gdn-p100.cuh)
//   2  delta-net q / k / value prep (RMS_NORM -> SCALE -> PAD, RMS_NORM -> SCALE, PAD) in one launch instead of 4
//   4  decay gate (ADD -> SOFTPLUS -> MUL -> PAD) in one launch instead of 3
//   8  output tail (SILU -> MUL -> RMS_NORM -> MUL) in one launch instead of 3
//  16  stream read (MUL_MAT small-K -> RMS_NORM -> MUL) in one launch instead of 2 (one token: with the matvecs' fp16 prep)
//  32  the output tail of bit 8 also writes the fp16 prep of the output matvec (one token)
//  64  q / k / v matvecs write straight into their concat's buffer (one token): no concat launches
// 128  (opt-in) the one-token matvecs that read the same activations (q, k, v, alpha, beta, gate of a recurrent layer) are made
//      adjacent before allocation (ggml_cuda_fusion_reorder_gp100_mm_group) and run in ONE launch (gp100_mmvq_multi)
// 1024 (opt-in) stream write + the one or two stream reads (norm + prep) behind it in one launch (one token)
// 512  (opt-in) RMS_NORM -> MUL of one row also writes the fp16 prep of the dense matvec that reads it (no prep launch)
// 256  (opt-in) softcap -> relu -> sqr of one token also writes the fp16 prep of the matvec that reads it (no prep launch)
// 2048 (opt-in, needs 128) one token of a recurrent layer behind its matvecs in ONE launch: q / k / value prep, decay gate, sigmoid,
//      delta net + state store, cont, output tail with the fp16 prep (ggml_cuda_try_nc_gdn_step)
// GGML_CUDA_NC_FUSE_MAX_T: the largest ubatch they apply to (default 32)
static int ggml_cuda_nc_fuse_mask() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_NC_FUSE"); return e ? atoi(e) : 127; }();
    return m;
}
static int ggml_cuda_nc_fuse_max_t() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_NC_FUSE_MAX_T"); return e ? atoi(e) : 32; }();
    return m;
}

static bool ggml_cuda_nc_f32(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->data != nullptr;
}

// the bytes of a (the whole buffer of its view root) against those of b
static bool ggml_cuda_nc_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    while (a->view_src) { a = a->view_src; }
    while (b->view_src) { b = b->view_src; }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

// node j is read once, by `user`, and is no graph output
static bool ggml_cuda_nc_only_user(const ggml_cgraph * cgraph, int j, const ggml_tensor * user) {
    const ggml_tensor * t = cgraph->nodes[j];
    if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) {
        return false;
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (user->src[s] == t) {
            return true;
        }
    }
    return false;
}

static bool ggml_cuda_nc_pad_is(const ggml_tensor * pad, int which, int amount) {
    const int32_t * p = (const int32_t *) pad->op_params;
    for (int j = 0; j < 9; ++j) {
        if (p[j] != (j == which ? amount : 0)) {
            return false;
        }
    }
    return true;
}

// node i = RMS_NORM of the q view
static bool ggml_cuda_nc_gdp_prep_match(const ggml_cgraph * cgraph, int i, ggml_cuda_nc_gdp_prep & p, int & last) {
    int idx[5];
    if (ggml_cuda_next_real_nodes(cgraph, i, idx, 5, 16) != 5) {
        return false;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * rq = nd[i], * sq = nd[idx[0]], * pq = nd[idx[1]], * rk = nd[idx[2]], * sk = nd[idx[3]], * pv = nd[idx[4]];
    if (sq->op != GGML_OP_SCALE || pq->op != GGML_OP_PAD || rk->op != GGML_OP_RMS_NORM || sk->op != GGML_OP_SCALE || pv->op != GGML_OP_PAD ||
        sq->src[0] != rq || pq->src[0] != sq || sk->src[0] != rk) {
        return false;
    }
    const ggml_tensor * q = rq->src[0], * k = rk->src[0], * v = pv->src[0];
    for (const ggml_tensor * t : { q, k, v, rq, sq, pq, rk, sk, pv }) {
        if (!ggml_cuda_nc_f32(t)) {
            return false;
        }
    }
    const int64_t D = q->ne[0], H = q->ne[1], T = q->ne[3], R = k->ne[2], V = v->ne[0];
    if (D != 128 || V >= D || V < 1 || q->ne[2] != 1 || R < 2 || T < 1 || T > ggml_cuda_nc_fuse_max_t() ||
        k->ne[0] != D || k->ne[1] != H || k->ne[3] != T || v->ne[1] != H || v->ne[2] != R || v->ne[3] != T ||
        q->op != GGML_OP_VIEW || k->op != GGML_OP_VIEW || v->op != GGML_OP_VIEW) {
        return false;
    }
    for (const ggml_tensor * t : { pq, sk, pv }) {
        if (t->ne[0] != D || t->ne[1] != H || t->ne[2] != R || t->ne[3] != T || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (!ggml_are_same_shape(rq, q) || !ggml_are_same_shape(sq, q) || !ggml_are_same_shape(rk, k) ||
        !ggml_cuda_nc_pad_is(pq, 4, (int) R - 1) || !ggml_cuda_nc_pad_is(pv, 1, (int) (D - V)) ||
        ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f ||
        !ggml_cuda_nc_only_user(cgraph, i, sq) || !ggml_cuda_nc_only_user(cgraph, idx[0], pq) || !ggml_cuda_nc_only_user(cgraph, idx[2], sk)) {
        return false;
    }
    for (const ggml_tensor * out : { pq, sk, pv }) {
        for (const ggml_tensor * in : { q, k, v }) {
            if (!ggml_cuda_nc_disjoint(out, in)) {
                return false;
            }
        }
    }
    if (!ggml_cuda_nc_disjoint(pq, sk) || !ggml_cuda_nc_disjoint(pq, pv) || !ggml_cuda_nc_disjoint(sk, pv)) {
        return false;
    }
    p = {};
    p.q = (const float *) q->data; p.sq1 = q->nb[1]/4; p.sq3 = q->nb[3]/4;
    p.k = (const float *) k->data; p.sk1 = k->nb[1]/4; p.sk2 = k->nb[2]/4; p.sk3 = k->nb[3]/4;
    p.v = (const float *) v->data; p.sv1 = v->nb[1]/4; p.sv2 = v->nb[2]/4; p.sv3 = v->nb[3]/4;
    p.q_out = (float *) pq->data; p.k_out = (float *) sk->data; p.v_out = (float *) pv->data;
    p.D = (int) D; p.V = (int) V; p.H = (int) H; p.R = (int) R; p.T = (int) T;
    p.eps_q = ggml_get_op_params_f32(rq, 0); p.scale_q = ggml_get_op_params_f32(sq, 0);
    p.eps_k = ggml_get_op_params_f32(rk, 0); p.scale_k = ggml_get_op_params_f32(sk, 0);
    last = idx[4];
    return true;
}

static int ggml_cuda_try_nc_gdp_prep(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_nc_gdp_prep p;
    int last;
    if (!ggml_cuda_nc_gdp_prep_match(cgraph, i, p, last)) {
        return 0;
    }
    ggml_cuda_op_nc_gdp_prep(*cuda_ctx, p);
    return last - i;
}

// node i = ADD(alpha, dt)
static bool ggml_cuda_nc_gdp_gate_match(const ggml_cgraph * cgraph, int i, const ggml_tensor *& alpha, const ggml_tensor *& dt,
                                        const ggml_tensor *& a, const ggml_tensor *& pad, int64_t & H, int64_t & R, int64_t & T) {
    if (i + 4 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * add = nd[i], * sp = nd[i + 1], * mul = nd[i + 2], * rs = nd[i + 3];
    pad = nd[i + 4];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || mul->op != GGML_OP_MUL || rs->op != GGML_OP_RESHAPE ||
        pad->op != GGML_OP_PAD || sp->src[0] != add || mul->src[0] != sp || rs->src[0] != mul || pad->src[0] != rs) {
        return false;
    }
    alpha = add->src[0]; dt = add->src[1]; a = mul->src[1];
    for (const ggml_tensor * t : { alpha, dt, a, add, sp, mul, pad }) {
        if (!ggml_cuda_nc_f32(t)) {
            return false;
        }
    }
    H = alpha->ne[0]; T = alpha->ne[1]; R = pad->ne[1];
    if (alpha->ne[2] != 1 || alpha->ne[3] != 1 || T < 1 || T > ggml_cuda_nc_fuse_max_t() || R < 2 || dt->ne[0] != H || ggml_nelements(dt) != H ||
        a->ne[0] != H || ggml_nelements(a) != H || !ggml_are_same_shape(add, alpha) || !ggml_are_same_shape(mul, alpha) ||
        rs->ne[0] != H || rs->ne[1] != 1 || rs->ne[2] != T || rs->ne[3] != 1 ||
        pad->ne[0] != H || pad->ne[2] != T || pad->ne[3] != 1 || !ggml_is_contiguous(pad) || !ggml_cuda_nc_pad_is(pad, 3, (int) R - 1) ||
        !ggml_cuda_nc_only_user(cgraph, i, sp) || !ggml_cuda_nc_only_user(cgraph, i + 1, mul) || !ggml_cuda_nc_only_user(cgraph, i + 2, rs) ||
        !ggml_cuda_nc_only_user(cgraph, i + 3, pad)) {
        return false;
    }
    for (const ggml_tensor * in : { alpha, dt, a }) {
        if (!ggml_cuda_nc_disjoint(pad, in)) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_try_nc_gdp_gate(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * alpha, * dt, * a, * pad;
    int64_t H, R, T;
    if (!ggml_cuda_nc_gdp_gate_match(cgraph, i, alpha, dt, a, pad, H, R, T)) {
        return 0;
    }
    ggml_cuda_op_nc_gdp_gate(*cuda_ctx, (const float *) alpha->data, alpha->nb[1]/4, (const float *) dt->data, (const float *) a->data,
                             (float *) pad->data, (int) H, (int) R, (int) T);
    return 4;
}

// node i = SILU(gate)
static bool ggml_cuda_nc_gdp_tail_match(const ggml_cgraph * cgraph, int i, const ggml_tensor *& gate, const ggml_tensor *& x,
                                        const ggml_tensor *& w, const ggml_tensor *& out, int64_t & V, int64_t & H, int64_t & T, float & eps) {
    if (i + 5 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * silu = nd[i], * mul = nd[i + 1], * rs0 = nd[i + 2], * rms = nd[i + 3], * rs1 = nd[i + 4];
    out = nd[i + 5];
    if (mul->op != GGML_OP_MUL || rs0->op != GGML_OP_RESHAPE || rms->op != GGML_OP_RMS_NORM || rs1->op != GGML_OP_RESHAPE ||
        out->op != GGML_OP_MUL || (mul->src[0] != silu && mul->src[1] != silu) || rs0->src[0] != mul || rms->src[0] != rs0 ||
        rs1->src[0] != rms || out->src[0] != rs1) {
        return false;
    }
    gate = silu->src[0]; x = mul->src[0] == silu ? mul->src[1] : mul->src[0]; w = out->src[1];
    for (const ggml_tensor * t : { gate, x, w, silu, mul, rms, out }) {
        if (!ggml_cuda_nc_f32(t)) {
            return false;
        }
    }
    V = rms->ne[0]; H = rms->ne[1]; T = rms->ne[2];
    if (V % 32 != 0 || V > 1024 || rms->ne[3] != 1 || T < 1 || T > ggml_cuda_nc_fuse_max_t() ||
        gate->ne[0] != V*H || gate->ne[1] != T || gate->ne[2] != 1 || gate->ne[3] != 1 || !ggml_are_same_shape(gate, x) ||
        !ggml_are_same_shape(gate, mul) || !ggml_are_same_shape(gate, out) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(out) || w->ne[0] != V*H || ggml_nelements(w) != V*H ||
        !ggml_cuda_nc_only_user(cgraph, i, mul) || !ggml_cuda_nc_only_user(cgraph, i + 1, rs0) || !ggml_cuda_nc_only_user(cgraph, i + 2, rms) ||
        !ggml_cuda_nc_only_user(cgraph, i + 3, rs1) || !ggml_cuda_nc_only_user(cgraph, i + 4, out)) {
        return false;
    }
    // every thread reads its element before it writes it: in place on gate or x is fine
    if (!ggml_cuda_same_or_disjoint(out, gate) || !ggml_cuda_same_or_disjoint(out, x) || !ggml_cuda_nc_disjoint(out, w)) {
        return false;
    }
    eps = ggml_get_op_params_f32(rms, 0);
    return true;
}

static int ggml_cuda_try_nc_gdp_tail(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * gate, * x, * w, * out;
    int64_t V, H, T;
    float eps;
    if (!ggml_cuda_nc_gdp_tail_match(cgraph, i, gate, x, w, out, V, H, T, eps)) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    // one token (GGML_CUDA_NC_FUSE bit 32): with the fp16 activation prep for the output matvec, if that takes the GP100 path
    char * prep = nullptr;
    size_t off_ys = 0, off_s16 = 0;
    if (T == 1 && (ggml_cuda_nc_fuse_mask() & 32) && (V*H) % 256 == 0 && i + 6 < cgraph->n_nodes) {
        const ggml_tensor * mm = nd[i + 6];
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == out && !ggml_get_src_scale(mm, 0) &&
            ggml_cuda_mmvq_dense_takes_gp100(cuda_ctx->device, mm->src[0], mm->src[1], mm)) {
            prep = ggml_cuda_gp100_act_cache_claim(*cuda_ctx, out, V*H, &off_ys, &off_s16);
        }
    }
    ggml_cuda_op_nc_gdp_tail(*cuda_ctx, (const float *) x->data, (const float *) gate->data, (const float *) w->data, (float *) out->data,
                             (int) V, (int) H, (int) T, eps, prep, off_ys, off_s16);
    return 5;
}

// node i = MUL_MAT(w [K, 1], streams [K, E*T])
static int ggml_cuda_try_nc_hc_read_norm(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * mm = nd[i], * rs = nd[i + 1], * rms = nd[i + 2], * out = nd[i + 3];
    if (rs->op != GGML_OP_RESHAPE || rms->op != GGML_OP_RMS_NORM || out->op != GGML_OP_MUL || rs->src[0] != mm || rms->src[0] != rs ||
        (out->src[0] != rms && out->src[1] != rms)) {
        return 0;
    }
    const ggml_tensor * w = mm->src[0], * st = mm->src[1], * nw = out->src[0] == rms ? out->src[1] : out->src[0];
    for (const ggml_tensor * t : { w, st, nw, mm, rms, out }) {
        if (!ggml_cuda_nc_f32(t)) {
            return 0;
        }
    }
    const int64_t K = w->ne[0], E = rms->ne[0], T = rms->ne[1];
    if (K < 2 || K > 4 || w->ne[1] != 1 || ggml_nelements(w) != K || st->ne[0] != K || st->ne[1] != E*T || st->ne[2] != 1 || st->ne[3] != 1 ||
        !ggml_is_contiguous(st) || mm->ne[0] != 1 || mm->ne[1] != E*T || E > 4096 || E < 1024 || T < 1 || T > ggml_cuda_nc_fuse_max_t() ||
        rms->ne[2] != 1 || rms->ne[3] != 1 || !ggml_are_same_shape(out, rms) || !ggml_is_contiguous(out) ||
        nw->ne[0] != E || ggml_nelements(nw) != E || ggml_get_src_scale(mm, 0) ||
        !ggml_cuda_nc_only_user(cgraph, i, rs) || !ggml_cuda_nc_only_user(cgraph, i + 1, rms) || !ggml_cuda_nc_only_user(cgraph, i + 2, out)) {
        return 0;
    }
    for (const ggml_tensor * in : { w, st, nw }) {
        if (!ggml_cuda_nc_disjoint(out, in)) {
            return 0;
        }
    }
    // one token: with the fp16 activation prep of the matvecs that read the norm, as the unfused norm writes it
    if (T == 1 && ggml_cuda_gp100_hc_read_rms_norm_mul(*cuda_ctx, (const float *) w->data, (const float *) st->data, (int) K, rms,
                                                       cgraph->nodes[i + 3])) {
        return 3;
    }
    ggml_cuda_op_nc_hc_read_norm(*cuda_ctx, (const float *) w->data, (const float *) st->data, (const float *) nw->data, (float *) out->data,
                                 (int) K, (int) E, (int) T, ggml_get_op_params_f32(rms, 0));
    return 3;
}

// node i = MUL_MAT (q) of one token: q, k -> CONCAT -> v -> CONCAT. The three matvecs write their rows of the second concat's
// buffer directly, no concat launch (GGML_CUDA_NC_FUSE bit 64). Every node between i and the last concat is of the group, and none
// of their own buffers is read or written, so the concat's buffer is free from node i on.
static int ggml_cuda_try_nc_qkv_concat(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    ggml_tensor * mq = nd[i], * mk = nd[i + 1], * c1 = nd[i + 2], * mv = nd[i + 3], * c2 = nd[i + 4];
    if (mk->op != GGML_OP_MUL_MAT || c1->op != GGML_OP_CONCAT || mv->op != GGML_OP_MUL_MAT || c2->op != GGML_OP_CONCAT ||
        c1->src[0] != mq || c1->src[1] != mk || c2->src[0] != c1 || c2->src[1] != mv ||
        ggml_get_op_params_i32(c1, 0) != 0 || ggml_get_op_params_i32(c2, 0) != 0) {
        return 0;
    }
    for (const ggml_tensor * t : { mq, mk, mv, c1, c2 }) {
        if (!ggml_cuda_nc_f32(t) || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { mq, mk, mv }) {
        if (ggml_get_src_scale(t, 0) || !ggml_is_quantized(t->src[0]->type) || t->src[0]->ne[2] != 1 || t->src[0]->ne[3] != 1 ||
            t->src[1] != mq->src[1] || !ggml_cuda_nc_disjoint(c2, t->src[0]) || !ggml_cuda_nc_disjoint(c2, t->src[1])) {
            return 0;
        }
    }
    if (c1->ne[0] != mq->ne[0] + mk->ne[0] || c2->ne[0] != c1->ne[0] + mv->ne[0] || mq->ne[0] % 4 != 0 || c1->ne[0] % 4 != 0 ||
        !ggml_cuda_nc_only_user(cgraph, i, c1) || !ggml_cuda_nc_only_user(cgraph, i + 1, c1) || !ggml_cuda_nc_only_user(cgraph, i + 2, c2) ||
        !ggml_cuda_nc_only_user(cgraph, i + 3, c2)) {
        return 0;
    }
    int64_t off = 0;
    for (ggml_tensor * t : { mq, mk, mv }) {
        ggml_tensor tmp = *t;
        tmp.data = (char *) c2->data + off * sizeof(float);
        ggml_cuda_op_mul_mat(*cuda_ctx, &tmp);
        off += t->ne[0];
    }
    return 4;
}

// GGML_CUDA_NC_FUSE bit 128, by structure only (usable before allocation): a one-column MUL_MAT of a Q3_K / Q4_K matrix on src1
static bool ggml_cuda_nc_mmg_src1(const ggml_tensor * src1) {
    return src1 != nullptr && src1->type == GGML_TYPE_F32 && src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->ne[0] % 256 == 0;
}
static bool ggml_cuda_nc_mmg_candidate(const ggml_tensor * node, const ggml_tensor * src1) {
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || node->src[1] != src1 || node->src[2] != nullptr ||
        ggml_get_src_scale(node, 0)) {
        return false;
    }
    const ggml_tensor * w = node->src[0];
    return (w->type == GGML_TYPE_Q3_K || w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ||
            w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0) && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[0] == src1->ne[0] &&
           node->ne[0] == w->ne[1] && node->ne[1] == 1 && node->ne[2] == 1 && node->ne[3] == 1;
}
static constexpr int GGML_CUDA_NC_MMG_MAX = 8;

// node i = the first of n >= 2 adjacent one-token matvecs on the same src1 that take the GP100 path: one launch. When the two
// CONCATs of q / k / v follow the group (bit 64), those three write their rows of the second concat's buffer and the concats are
// skipped: the reorder keeps src1 allocated up to that concat, the other members' results are still live, so its buffer is free.
static int ggml_cuda_try_nc_mm_group(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * src1 = nd[i]->src[1];
    if (!ggml_cuda_nc_mmg_src1(src1) || !ggml_cuda_nc_f32(src1)) {
        return 0;
    }
    int n = 0;
    while (n < GGML_CUDA_NC_MMG_MAX && i + n < cgraph->n_nodes) {
        const ggml_tensor * t = nd[i + n];
        if (!ggml_cuda_nc_mmg_candidate(t, src1) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_cuda_nc_f32(t) ||
            t->src[0]->data == nullptr || !ggml_cuda_mmvq_dense_takes_gp100(cuda_ctx->device, t->src[0], src1, t)) {
            break;
        }
        n++;
    }
    if (n < 2) {
        return 0;
    }
    for (int a = 0; a < n; ++a) {
        if (!ggml_cuda_nc_disjoint(nd[i + a], src1)) {
            return 0;
        }
        for (int b = 0; b < n; ++b) {
            if ((b > a && !ggml_cuda_nc_disjoint(nd[i + a], nd[i + b])) || !ggml_cuda_nc_disjoint(nd[i + a], nd[i + b]->src[0])) {
                return 0;
            }
        }
    }
    const ggml_tensor * mm[GGML_CUDA_NC_MMG_MAX];
    float * dstp[GGML_CUDA_NC_MMG_MAX];
    for (int m = 0; m < n; ++m) {
        mm[m]   = nd[i + m];
        dstp[m] = (float *) nd[i + m]->data;
    }
    int extra = 0;
    if ((ggml_cuda_nc_fuse_mask() & 64) && i + n + 1 < cgraph->n_nodes) {
        const ggml_tensor * c1 = nd[i + n], * c2 = nd[i + n + 1];
        int ia = -1, ib = -1, ic = -1;
        for (int m = 0; m < n; ++m) {
            if (c1->src[0] == nd[i + m]) { ia = m; }
            if (c1->src[1] == nd[i + m]) { ib = m; }
            if (c2->src[1] == nd[i + m]) { ic = m; }
        }
        bool ok = c1->op == GGML_OP_CONCAT && c2->op == GGML_OP_CONCAT && c2->src[0] == c1 && ia >= 0 && ib >= 0 && ic >= 0 &&
                  ia != ib && ia != ic && ib != ic && ggml_get_op_params_i32(c1, 0) == 0 && ggml_get_op_params_i32(c2, 0) == 0 &&
                  ggml_cuda_nc_f32(c2) && c1->type == GGML_TYPE_F32;
        if (ok) {
            for (const ggml_tensor * t : { c1, c2 }) {
                ok = ok && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
            }
            for (const ggml_tensor * t : { mm[ia], mm[ib], mm[ic], c1 }) {
                ok = ok && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            }
            ok = ok && c1->ne[0] == mm[ia]->ne[0] + mm[ib]->ne[0] && c2->ne[0] == c1->ne[0] + mm[ic]->ne[0] &&
                 mm[ia]->ne[0] % 4 == 0 && c1->ne[0] % 4 == 0 &&
                 ggml_cuda_nc_only_user(cgraph, i + ia, c1) && ggml_cuda_nc_only_user(cgraph, i + ib, c1) &&
                 ggml_cuda_nc_only_user(cgraph, i + n, c2) && ggml_cuda_nc_only_user(cgraph, i + ic, c2) &&
                 ggml_cuda_nc_disjoint(c2, src1);
            for (int m = 0; ok && m < n; ++m) {
                ok = ggml_cuda_nc_disjoint(c2, mm[m]->src[0]) && (m == ia || m == ib || m == ic || ggml_cuda_nc_disjoint(c2, mm[m]));
            }
        }
        if (ok) {
            dstp[ia] = (float *) c2->data;
            dstp[ib] = (float *) c2->data + mm[ia]->ne[0];
            dstp[ic] = (float *) c2->data + c1->ne[0];
            extra    = 2;
        }
    }
    const uint32_t taken = ggml_cuda_gp100_mmvq_multi(*cuda_ctx, mm, dstp, n);
    if (taken == 0 && extra == 0) {
        return 0;
    }
    for (int m = 0; m < n; ++m) {
        if ((taken >> m) & 1) {
            continue;
        }
        ggml_tensor tmp = *nd[i + m];
        tmp.data = dstp[m];
        ggml_cuda_op_mul_mat(*cuda_ctx, &tmp);
    }
    return n - 1 + extra;
}

// node i = the first SCALE of an already matched SCALE -> TANH -> SCALE -> RELU -> SQR chain (GGML_CUDA_NC_FUSE bit 256, opt-in):
// one token whose result the next node reads as the activations of a GP100 matvec (dense, or MUL_MAT_ID with one column per expert)
// -> the chain's launch also writes that matvec's fp16 prep. false: not taken, the caller runs the plain chain.
static bool ggml_cuda_try_nc_softcap_prep(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if ((ggml_cuda_nc_fuse_mask() & 256) == 0 || i + 5 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * scale1 = nd[i], * scale2 = nd[i + 2], * out = nd[i + 4], * mm = nd[i + 5];
    const ggml_tensor * x = scale1->src[0];
    if (!ggml_cuda_nc_f32(x) || !ggml_cuda_nc_f32(out) || !ggml_is_contiguous(x) || !ggml_is_contiguous(out) || !ggml_are_same_shape(x, out) ||
        out->ne[2] != 1 || out->ne[3] != 1 || out->ne[0] % 256 != 0 || mm->src[1] != out || ggml_get_src_scale(mm, 0) ||
        ggml_get_op_params_f32(scale1, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int64_t K = out->ne[0], ncols = out->ne[1];
    char * prep = nullptr;
    size_t off_ys = 0, off_s16 = 0;
    if (mm->op == GGML_OP_MUL_MAT && ncols == 1 && ggml_cuda_mmvq_dense_takes_gp100(cuda_ctx->device, mm->src[0], out, mm)) {
        prep = ggml_cuda_gp100_act_cache_claim(*cuda_ctx, out, K, &off_ys, &off_s16);
    } else if (mm->op == GGML_OP_MUL_MAT_ID && mm->ne[2] == 1 && ncols > 1 && mm->src[2] != nullptr &&
               ggml_cuda_gp100_mmvq_id_supported(cc, mm->src[0], out, mm->src[2], mm, nullptr)) {
        prep = ggml_cuda_gp100_act_cache_claim_cols(*cuda_ctx, out, K, ncols, out->nb[1] / sizeof(float), &off_ys, &off_s16);
    }
    if (prep == nullptr) {
        return false;
    }
    ggml_cuda_op_nc_softcap_relu_sqr_prep(*cuda_ctx, (const float *) x->data, (float *) out->data, ggml_get_op_params_f32(scale1, 0),
                                          ggml_get_op_params_f32(scale2, 0), ggml_nelements(out), prep, off_ys, off_s16);
    return true;
}

// node i = RMS_NORM of an already matched RMS_NORM -> MUL(w) pair (GGML_CUDA_NC_FUSE bit 512, opt-in): one row whose result the next
// node reads as the activations of a dense GP100 matvec -> gp100_rms_norm_mul_prep writes the norm and that matvec's fp16 prep.
static bool ggml_cuda_try_nc_norm_prep(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if ((ggml_cuda_nc_fuse_mask() & 512) == 0 || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * mm = nd[i + 2];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != nd[i + 1] || nd[i + 1]->ne[1] != 1 || ggml_get_src_scale(mm, 0) ||
        !ggml_cuda_nc_f32(nd[i + 1]) || mm->src[0]->data == nullptr || !ggml_cuda_nc_f32(nd[i]->src[0]) ||
        !ggml_cuda_mmvq_dense_takes_gp100(cuda_ctx->device, mm->src[0], nd[i + 1], mm)) {
        return false;
    }
    // every block of that kernel reads the whole input row while the others write: not in place (the alloc dep of
    // ggml_cuda_gp100_mm_group_alloc_deps keeps the input's buffer apart)
    const ggml_tensor * w = nd[i + 1]->src[0] == nd[i] ? nd[i + 1]->src[1] : nd[i + 1]->src[0];
    if (!ggml_cuda_nc_disjoint(nd[i + 1], nd[i]->src[0]) || w->data == nullptr || !ggml_cuda_nc_disjoint(nd[i + 1], w)) {
        return false;
    }
    return ggml_cuda_gp100_rms_norm_mul(*cuda_ctx, nd[i], nd[i + 1]);
}

// node j = MUL_MAT(w [K, 1], st [K, E]) -> RESHAPE -> RMS_NORM -> MUL(norm weight) of one token on the streams `st` (the structure
// ggml_cuda_try_nc_hc_read_norm takes); data pointers are not looked at
static bool ggml_cuda_nc_hc_read_shape(const ggml_cgraph * cgraph, int j, const ggml_tensor * st) {
    if (j + 3 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * mm = nd[j], * rs = nd[j + 1], * rms = nd[j + 2], * out = nd[j + 3];
    if (mm->op != GGML_OP_MUL_MAT || rs->op != GGML_OP_RESHAPE || rms->op != GGML_OP_RMS_NORM || out->op != GGML_OP_MUL ||
        mm->src[1] != st || rs->src[0] != mm || rms->src[0] != rs || (out->src[0] != rms && out->src[1] != rms) || ggml_get_src_scale(mm, 0)) {
        return false;
    }
    const ggml_tensor * w = mm->src[0], * nw = out->src[0] == rms ? out->src[1] : out->src[0];
    const int64_t K = w->ne[0], E = rms->ne[0];
    return w->type == GGML_TYPE_F32 && nw->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 &&
           out->type == GGML_TYPE_F32 && K == 3 && w->ne[1] == 1 && ggml_nelements(w) == K && st->ne[0] == K && st->ne[1] == E &&
           st->ne[2] == 1 && st->ne[3] == 1 && mm->ne[0] == 1 && mm->ne[1] == E && E <= 4096 && E >= 1024 && rms->ne[1] == 1 &&
           rms->ne[2] == 1 && rms->ne[3] == 1 && ggml_are_same_shape(out, rms) && nw->ne[0] == E && ggml_nelements(nw) == E;
}

// node i = the first MUL_MAT of an already matched stream write (MUL_MAT, MUL_MAT, ADD) of one token (GGML_CUDA_NC_FUSE bit 1024,
// opt-in): with the one or two stream reads behind it in one launch. Returns the nodes to skip, 0 = not taken.
static int ggml_cuda_try_nc_hc_write_read(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if ((ggml_cuda_nc_fuse_mask() & 1024) == 0) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * mm_w = nd[i], * mm_mix = nd[i + 1], * add = nd[i + 2];
    int nr = 0;
    while (nr < 2 && ggml_cuda_nc_hc_read_shape(cgraph, i + 3 + 4*nr, add)) {
        nr++;
    }
    if (nr == 0) {
        return 0;
    }
    const float *       rw[2]  = { nullptr, nullptr };
    const ggml_tensor * rms[2] = { nullptr, nullptr };
    const ggml_tensor * mul[2] = { nullptr, nullptr };
    const ggml_tensor * ins[8];
    int n_in = 0;
    for (const ggml_tensor * t : { mm_w->src[0], mm_w->src[1], mm_mix->src[0], mm_mix->src[1] }) {
        ins[n_in++] = t;
    }
    for (int q = 0; q < nr; ++q) {
        const int j = i + 3 + 4*q;
        rms[q] = nd[j + 2];
        mul[q] = nd[j + 3];
        if (!ggml_cuda_nc_only_user(cgraph, j, nd[j + 1]) || !ggml_cuda_nc_only_user(cgraph, j + 1, rms[q]) ||
            !ggml_cuda_nc_only_user(cgraph, j + 2, mul[q]) || !ggml_cuda_nc_f32(mul[q]) || !ggml_is_contiguous(mul[q])) {
            return 0;
        }
        ins[n_in++] = nd[j]->src[0];
        ins[n_in++] = mul[q]->src[0] == rms[q] ? mul[q]->src[1] : mul[q]->src[0];
        rw[q] = (const float *) nd[j]->src[0]->data;
    }
    const ggml_tensor * outs[3] = { add, mul[0], mul[1] };
    for (int a = 0; a < 1 + nr; ++a) {
        if (!ggml_cuda_nc_f32(outs[a])) {
            return 0;
        }
        for (int b = a + 1; b < 1 + nr; ++b) {
            if (!ggml_cuda_nc_disjoint(outs[a], outs[b])) {
                return 0;
            }
        }
        for (int b = 0; b < n_in; ++b) {
            if (ins[b]->data == nullptr || !ggml_cuda_nc_disjoint(outs[a], ins[b])) {
                return 0;
            }
        }
    }
    if (!ggml_cuda_gp100_hc_write_read(*cuda_ctx, mm_w, mm_mix, add, nr, rw, rms, mul)) {
        return 0;
    }
    return 2 + 4*nr;
}

// node i = RMS_NORM of the q view, one token (GGML_CUDA_NC_FUSE bit 2048): the chains of ggml_cuda_try_nc_gdp_prep and
// ggml_cuda_try_nc_gdp_gate, SIGMOID(beta), GATED_DELTA_NET with its state store, the CONT of the last step's output and the chain of
// ggml_cuda_try_nc_gdp_tail in one launch. Needs the matvecs of the layer in front of the chain (bit 128 groups them there).
static int ggml_cuda_try_nc_gdn_step(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    static const bool dbg = getenv("GGML_CUDA_NC_GDN_STEP_DEBUG") != nullptr;
#define NC_STEP_REFUSE(why) do { if (dbg) { GGML_LOG_INFO("nc_gdn_step: refused at node %d: %s\n", i, why); } return 0; } while (0)
    ggml_tensor ** nd = cgraph->nodes;
    ggml_cuda_nc_gdn_step a = {};
    int last;
    if (!ggml_cuda_nc_gdp_prep_match(cgraph, i, a.p, last) || a.p.T != 1) {
        return 0;
    }
    if (a.p.D != 128 || a.p.V != 64) {
        NC_STEP_REFUSE("shape");
    }
    const ggml_tensor * pq = nullptr, * sk = nullptr, * pv = nd[last];
    {
        int idx[5];
        ggml_cuda_next_real_nodes(cgraph, i, idx, 5, 16);
        pq = nd[idx[1]];
        sk = nd[idx[3]];
    }
    const int64_t D = a.p.D, V = a.p.V, H = a.p.H, R = a.p.R;

    int nx[1];
    if (ggml_cuda_next_real_nodes(cgraph, last, nx, 1, 8) != 1 || nd[nx[0]]->op != GGML_OP_ADD || nx[0] + 4 >= cgraph->n_nodes) {
        NC_STEP_REFUSE("no gate chain behind the prep");
    }
    const int gi0 = nx[0];
    const ggml_tensor * alpha, * dt, * ga, * pad;
    int64_t gH, gR, gT;
    if (!ggml_cuda_nc_gdp_gate_match(cgraph, gi0, alpha, dt, ga, pad, gH, gR, gT) || gH != H || gR != R || gT != 1) {
        NC_STEP_REFUSE("gate chain");
    }
    if (ggml_cuda_next_real_nodes(cgraph, gi0 + 4, nx, 1, 8) != 1) {
        NC_STEP_REFUSE("no sigmoid");
    }
    const int si = nx[0];
    const ggml_tensor * sig = nd[si];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !ggml_cuda_nc_f32(sig) || !ggml_cuda_nc_f32(sig->src[0]) ||
        sig->ne[0] != H*R || ggml_nelements(sig) != H*R || !ggml_are_same_shape(sig, sig->src[0]) || !ggml_is_contiguous(sig->src[0])) {
        NC_STEP_REFUSE("sigmoid");
    }
    const ggml_tensor * beta = sig->src[0];

    if (ggml_cuda_next_real_nodes(cgraph, si, nx, 1, 8) != 1) {
        NC_STEP_REFUSE("no gdn");
    }
    const int gi = nx[0];
    const ggml_tensor * gdn = nd[gi];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->src[6] != nullptr || ggml_get_op_params_i32(gdn, 0) > 1) {
        NC_STEP_REFUSE("gdn kind");
    }
    // the inputs of the gdn are whole views of the chain outputs
    const auto whole = [](const ggml_tensor * t, const ggml_tensor * base, int64_t n0, int64_t n1, int64_t n2) {
        return (t == base || (t->view_src == base && t->view_offs == 0)) && t->data == base->data && t->type == GGML_TYPE_F32 &&
               t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    const ggml_tensor * state = gdn->src[5];
    if (!whole(gdn->src[0], pq, D, H, R) || !whole(gdn->src[1], sk, D, H, R) || !whole(gdn->src[2], pv, D, H, R) ||
        !whole(gdn->src[3], pad, 1, H, R) || !whole(gdn->src[4], sig, 1, H, R) ||
        state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) || ggml_nelements(state) != D*D*H || state->data == nullptr) {
        NC_STEP_REFUSE("gdn inputs");
    }
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gi, cache);
    if (skip == 0 || cache.in_dst[0] != nullptr || cache.data == nullptr) {
        NC_STEP_REFUSE("state store");
    }

    // CONT of the [V, H] head of the last step
    if (ggml_cuda_next_real_nodes(cgraph, gi + skip, nx, 1, 12) != 1) {
        NC_STEP_REFUSE("no cont");
    }
    const int ci = nx[0];
    const ggml_tensor * cont = nd[ci];
    const ggml_tensor * cv   = cont->src[0];
    if (cont->op != GGML_OP_CONT || !ggml_cuda_nc_f32(cont) || !ggml_is_contiguous(cont) || ggml_nelements(cont) != V*H ||
        cv == nullptr || cv->view_src != gdn || cv->view_offs != (size_t) ((R - 1)*H*D)*sizeof(float) || cv->type != GGML_TYPE_F32 ||
        cv->ne[0] != V || cv->ne[1] != H || ggml_nelements(cv) != V*H || cv->nb[0] != sizeof(float) || cv->nb[1] != (size_t) D*sizeof(float)) {
        NC_STEP_REFUSE("cont");
    }

    if (ggml_cuda_next_real_nodes(cgraph, ci, nx, 1, 8) != 1 || nx[0] + 5 >= cgraph->n_nodes || nd[nx[0]]->op != GGML_OP_UNARY ||
        ggml_get_unary_op(nd[nx[0]]) != GGML_UNARY_OP_SILU) {
        NC_STEP_REFUSE("no tail");
    }
    const int ti = nx[0];
    const ggml_tensor * gate, * x, * w, * out;
    int64_t tV, tH, tT;
    float   eps_tail;
    if (!ggml_cuda_nc_gdp_tail_match(cgraph, ti, gate, x, w, out, tV, tH, tT, eps_tail) || x != cont || tV != V || tH != H || tT != 1) {
        NC_STEP_REFUSE("tail");
    }
    const int oi = ti + 5;

    // nothing in between is read outside of the chain (the stores have no readers, views of weights are not ours)
    for (int j = i; j < oi; ++j) {
        const ggml_tensor * t = nd[j];
        if (ggml_cuda_is_view_or_noop(t) && t->view_src != nullptr && t->view_src->op == GGML_OP_NONE) {
            continue;
        }
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, oi)) {
            NC_STEP_REFUSE("an intermediate is read elsewhere");
        }
    }

    // the blocks of the heads run side by side: what one writes, no other may still read
    const ggml_tensor * q = nd[i]->src[0], * k = sk->src[0]->src[0], * v = pv->src[0];
    for (const ggml_tensor * in : { q, k, v, alpha, dt, ga, beta, w }) {
        if (in->data == nullptr || !ggml_cuda_nc_disjoint(out, in)) {
            NC_STEP_REFUSE("the output overlaps an input");
        }
    }
    if (!ggml_cuda_same_or_disjoint(out, gate)) {
        NC_STEP_REFUSE("the output overlaps the gate");
    }
    {
        const char * so = (const char *) cache.data, * oo = (const char *) out->data;
        const size_t sn = (size_t) (D*D*H)*sizeof(float);
        if (!(so + sn <= oo || oo + ggml_nbytes(out) <= so)) {
            NC_STEP_REFUSE("the output overlaps the state");
        }
        for (const ggml_tensor * in : { q, k, v, alpha, dt, ga, beta, w, gate }) {
            const char * io = (const char *) in->data;
            if (!(so + sn <= io || io + ggml_nbytes(in) <= so)) {
                NC_STEP_REFUSE("the state overlaps an input");
            }
        }
        // each thread reads its state elements before it writes them: the same buffer is fine, a shifted one is not
        const char * sio = (const char *) state->data;
        if (sio != so && !(so + sn <= sio || sio + sn <= so)) {
            NC_STEP_REFUSE("state in / out overlap");
        }
    }

    a.alpha      = (const float *) alpha->data;
    a.dt         = (const float *) dt->data;
    a.a          = (const float *) ga->data;
    a.beta       = (const float *) beta->data;
    a.state_in   = (const float *) state->data;
    a.state_out  = cache.data;
    a.gate       = (const float *) gate->data;
    a.w          = (const float *) w->data;
    a.dst        = (float *) out->data;
    a.eps_tail   = eps_tail;
    a.attn_scale = 1.0f / sqrtf((float) D);
    if ((ggml_cuda_nc_fuse_mask() & 32) && (V*H) % 256 == 0 && oi + 1 < cgraph->n_nodes) {
        const ggml_tensor * mm = nd[oi + 1];
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == out && !ggml_get_src_scale(mm, 0) &&
            ggml_cuda_mmvq_dense_takes_gp100(cuda_ctx->device, mm->src[0], mm->src[1], mm)) {
            a.prep = ggml_cuda_gp100_act_cache_claim(*cuda_ctx, out, V*H, &a.off_ys, &a.off_s16);
        }
    }
    if (dbg) {
        static int n_hit = 0;
        if (n_hit++ < 4) {
            GGML_LOG_INFO("nc_gdn_step: nodes %d..%d in one launch (prep %d)\n", i, oi, a.prep != nullptr);
        }
    }
    ggml_cuda_op_nc_gdn_step(*cuda_ctx, a);
    return oi - i;
#undef NC_STEP_REFUSE
}

static int ggml_cuda_try_nc_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const int mask = ggml_cuda_nc_fuse_mask();
    const ggml_tensor * node = cgraph->nodes[i];
    switch (node->op) {
        case GGML_OP_RMS_NORM:
            if (mask & 2048) {
                if (int n = ggml_cuda_try_nc_gdn_step(cuda_ctx, cgraph, i)) {
                    return n;
                }
            }
            return (mask & 2) ? ggml_cuda_try_nc_gdp_prep(cuda_ctx, cgraph, i) : 0;
        case GGML_OP_ADD:
            return (mask & 4) ? ggml_cuda_try_nc_gdp_gate(cuda_ctx, cgraph, i) : 0;
        case GGML_OP_UNARY:
            return (mask & 8) && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU ? ggml_cuda_try_nc_gdp_tail(cuda_ctx, cgraph, i) : 0;
        case GGML_OP_MUL_MAT:
            if (mask & 16) {
                if (int n = ggml_cuda_try_nc_hc_read_norm(cuda_ctx, cgraph, i)) {
                    return n;
                }
            }
            if (mask & 128) {
                if (int n = ggml_cuda_try_nc_mm_group(cuda_ctx, cgraph, i)) {
                    return n;
                }
            }
            return (mask & 64) ? ggml_cuda_try_nc_qkv_concat(cuda_ctx, cgraph, i) : 0;
        default:
            return 0;
    }
}
