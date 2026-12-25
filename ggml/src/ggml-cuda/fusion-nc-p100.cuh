#include "nc-fuse-p100.cuh"
// p100-series: NemoChonk decode-chain fusions. GGML_CUDA_NC_FUSE=<mask> (default 127; 0 = off):
//   1  conv-state fusion also when unrelated no-op nodes with outside users sit between its nodes (fusion-gdn-p100.cuh)
//   2  delta-net q / k / value prep (RMS_NORM -> SCALE -> PAD, RMS_NORM -> SCALE, PAD) in one launch instead of 4
//   4  decay gate (ADD -> SOFTPLUS -> MUL -> PAD) in one launch instead of 3
//   8  output tail (SILU -> MUL -> RMS_NORM -> MUL) in one launch instead of 3
//  16  stream read (MUL_MAT small-K -> RMS_NORM -> MUL) in one launch instead of 2 (one token: with the matvecs' fp16 prep)
//  32  the output tail of bit 8 also writes the fp16 prep of the output matvec (one token)
//  64  q / k / v matvecs write straight into their concat's buffer (one token): no concat launches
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
static int ggml_cuda_try_nc_gdp_prep(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    int idx[5];
    if (ggml_cuda_next_real_nodes(cgraph, i, idx, 5, 16) != 5) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * rq = nd[i], * sq = nd[idx[0]], * pq = nd[idx[1]], * rk = nd[idx[2]], * sk = nd[idx[3]], * pv = nd[idx[4]];
    if (sq->op != GGML_OP_SCALE || pq->op != GGML_OP_PAD || rk->op != GGML_OP_RMS_NORM || sk->op != GGML_OP_SCALE || pv->op != GGML_OP_PAD ||
        sq->src[0] != rq || pq->src[0] != sq || sk->src[0] != rk) {
        return 0;
    }
    const ggml_tensor * q = rq->src[0], * k = rk->src[0], * v = pv->src[0];
    for (const ggml_tensor * t : { q, k, v, rq, sq, pq, rk, sk, pv }) {
        if (!ggml_cuda_nc_f32(t)) {
            return 0;
        }
    }
    const int64_t D = q->ne[0], H = q->ne[1], T = q->ne[3], R = k->ne[2], V = v->ne[0];
    if (D != 128 || V >= D || V < 1 || q->ne[2] != 1 || R < 2 || T < 1 || T > ggml_cuda_nc_fuse_max_t() ||
        k->ne[0] != D || k->ne[1] != H || k->ne[3] != T || v->ne[1] != H || v->ne[2] != R || v->ne[3] != T ||
        q->op != GGML_OP_VIEW || k->op != GGML_OP_VIEW || v->op != GGML_OP_VIEW) {
        return 0;
    }
    for (const ggml_tensor * t : { pq, sk, pv }) {
        if (t->ne[0] != D || t->ne[1] != H || t->ne[2] != R || t->ne[3] != T || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (!ggml_are_same_shape(rq, q) || !ggml_are_same_shape(sq, q) || !ggml_are_same_shape(rk, k) ||
        !ggml_cuda_nc_pad_is(pq, 4, (int) R - 1) || !ggml_cuda_nc_pad_is(pv, 1, (int) (D - V)) ||
        ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f ||
        !ggml_cuda_nc_only_user(cgraph, i, sq) || !ggml_cuda_nc_only_user(cgraph, idx[0], pq) || !ggml_cuda_nc_only_user(cgraph, idx[2], sk)) {
        return 0;
    }
    for (const ggml_tensor * out : { pq, sk, pv }) {
        for (const ggml_tensor * in : { q, k, v }) {
            if (!ggml_cuda_nc_disjoint(out, in)) {
                return 0;
            }
        }
    }
    if (!ggml_cuda_nc_disjoint(pq, sk) || !ggml_cuda_nc_disjoint(pq, pv) || !ggml_cuda_nc_disjoint(sk, pv)) {
        return 0;
    }
    ggml_cuda_nc_gdp_prep p = {};
    p.q = (const float *) q->data; p.sq1 = q->nb[1]/4; p.sq3 = q->nb[3]/4;
    p.k = (const float *) k->data; p.sk1 = k->nb[1]/4; p.sk2 = k->nb[2]/4; p.sk3 = k->nb[3]/4;
    p.v = (const float *) v->data; p.sv1 = v->nb[1]/4; p.sv2 = v->nb[2]/4; p.sv3 = v->nb[3]/4;
    p.q_out = (float *) pq->data; p.k_out = (float *) sk->data; p.v_out = (float *) pv->data;
    p.D = (int) D; p.V = (int) V; p.H = (int) H; p.R = (int) R; p.T = (int) T;
    p.eps_q = ggml_get_op_params_f32(rq, 0); p.scale_q = ggml_get_op_params_f32(sq, 0);
    p.eps_k = ggml_get_op_params_f32(rk, 0); p.scale_k = ggml_get_op_params_f32(sk, 0);
    ggml_cuda_op_nc_gdp_prep(*cuda_ctx, p);
    return idx[4] - i;
}

// node i = ADD(alpha, dt)
static int ggml_cuda_try_nc_gdp_gate(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * add = nd[i], * sp = nd[i + 1], * mul = nd[i + 2], * rs = nd[i + 3], * pad = nd[i + 4];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || mul->op != GGML_OP_MUL || rs->op != GGML_OP_RESHAPE ||
        pad->op != GGML_OP_PAD || sp->src[0] != add || mul->src[0] != sp || rs->src[0] != mul || pad->src[0] != rs) {
        return 0;
    }
    const ggml_tensor * alpha = add->src[0], * dt = add->src[1], * a = mul->src[1];
    for (const ggml_tensor * t : { alpha, dt, a, add, sp, mul, pad }) {
        if (!ggml_cuda_nc_f32(t)) {
            return 0;
        }
    }
    const int64_t H = alpha->ne[0], T = alpha->ne[1], R = pad->ne[1];
    if (alpha->ne[2] != 1 || alpha->ne[3] != 1 || T < 1 || T > ggml_cuda_nc_fuse_max_t() || R < 2 || dt->ne[0] != H || ggml_nelements(dt) != H ||
        a->ne[0] != H || ggml_nelements(a) != H || !ggml_are_same_shape(add, alpha) || !ggml_are_same_shape(mul, alpha) ||
        rs->ne[0] != H || rs->ne[1] != 1 || rs->ne[2] != T || rs->ne[3] != 1 ||
        pad->ne[0] != H || pad->ne[2] != T || pad->ne[3] != 1 || !ggml_is_contiguous(pad) || !ggml_cuda_nc_pad_is(pad, 3, (int) R - 1) ||
        !ggml_cuda_nc_only_user(cgraph, i, sp) || !ggml_cuda_nc_only_user(cgraph, i + 1, mul) || !ggml_cuda_nc_only_user(cgraph, i + 2, rs) ||
        !ggml_cuda_nc_only_user(cgraph, i + 3, pad)) {
        return 0;
    }
    for (const ggml_tensor * in : { alpha, dt, a }) {
        if (!ggml_cuda_nc_disjoint(pad, in)) {
            return 0;
        }
    }
    ggml_cuda_op_nc_gdp_gate(*cuda_ctx, (const float *) alpha->data, alpha->nb[1]/4, (const float *) dt->data, (const float *) a->data,
                             (float *) pad->data, (int) H, (int) R, (int) T);
    return 4;
}

// node i = SILU(gate)
static int ggml_cuda_try_nc_gdp_tail(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    const ggml_tensor * silu = nd[i], * mul = nd[i + 1], * rs0 = nd[i + 2], * rms = nd[i + 3], * rs1 = nd[i + 4], * out = nd[i + 5];
    if (mul->op != GGML_OP_MUL || rs0->op != GGML_OP_RESHAPE || rms->op != GGML_OP_RMS_NORM || rs1->op != GGML_OP_RESHAPE ||
        out->op != GGML_OP_MUL || (mul->src[0] != silu && mul->src[1] != silu) || rs0->src[0] != mul || rms->src[0] != rs0 ||
        rs1->src[0] != rms || out->src[0] != rs1) {
        return 0;
    }
    const ggml_tensor * gate = silu->src[0], * x = mul->src[0] == silu ? mul->src[1] : mul->src[0], * w = out->src[1];
    for (const ggml_tensor * t : { gate, x, w, silu, mul, rms, out }) {
        if (!ggml_cuda_nc_f32(t)) {
            return 0;
        }
    }
    const int64_t V = rms->ne[0], H = rms->ne[1], T = rms->ne[2];
    if (V % 32 != 0 || V > 1024 || rms->ne[3] != 1 || T < 1 || T > ggml_cuda_nc_fuse_max_t() ||
        gate->ne[0] != V*H || gate->ne[1] != T || gate->ne[2] != 1 || gate->ne[3] != 1 || !ggml_are_same_shape(gate, x) ||
        !ggml_are_same_shape(gate, mul) || !ggml_are_same_shape(gate, out) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(out) || w->ne[0] != V*H || ggml_nelements(w) != V*H ||
        !ggml_cuda_nc_only_user(cgraph, i, mul) || !ggml_cuda_nc_only_user(cgraph, i + 1, rs0) || !ggml_cuda_nc_only_user(cgraph, i + 2, rms) ||
        !ggml_cuda_nc_only_user(cgraph, i + 3, rs1) || !ggml_cuda_nc_only_user(cgraph, i + 4, out)) {
        return 0;
    }
    // every thread reads its element before it writes it: in place on gate or x is fine
    if (!ggml_cuda_same_or_disjoint(out, gate) || !ggml_cuda_same_or_disjoint(out, x) || !ggml_cuda_nc_disjoint(out, w)) {
        return 0;
    }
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
                             (int) V, (int) H, (int) T, ggml_get_op_params_f32(rms, 0), prep, off_ys, off_s16);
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

static int ggml_cuda_try_nc_fuse(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const int mask = ggml_cuda_nc_fuse_mask();
    const ggml_tensor * node = cgraph->nodes[i];
    switch (node->op) {
        case GGML_OP_RMS_NORM:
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
            return (mask & 64) ? ggml_cuda_try_nc_qkv_concat(cuda_ctx, cgraph, i) : 0;
        default:
            return 0;
    }
}
