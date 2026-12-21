// Extracted from fusion.cu (p100-series)
// p100-series: qwen4exp hyper-connection fusions on/off per bit (GGML_CUDA_HC_FUSE, default all on); see ggml_cuda_try_fuse
static int ggml_cuda_hc_fuse_mask() {
    static const int mask = [] { const char * e = getenv("GGML_CUDA_HC_FUSE"); return e ? atoi(e) : 0xFF; }();
    return mask;
}

// DSV4_HC_POST -> [no-op views] -> RMS_NORM -> [no-op views] -> MUL(gamma): the norm, its gamma and the down matmul's GP100
// activations in one launch (ggml_cuda_hc_rms_mul_prep), anchored at the RMS_NORM; hc_post itself runs before (fused by bit 1 or
// not), so its output -- the residual stream, still live -- is a finished input. The MUL output stays a graph output. Returns the
// extra nodes consumed (up to the MUL), 0 = not fused.
static bool ggml_cuda_hc_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}

static int ggml_cuda_try_fuse_hc_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor ** nd  = cgraph->nodes;
    const ggml_tensor * rms = nd[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0]->op != GGML_OP_DSV4_HC_POST) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_hc_noop(nd[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL || (nd[j]->src[0] != rms && nd[j]->src[1] != rms)) {
        GGML_CUDA_HC_REFUSE("hc_norm: after the norm comes %s\n", j < cgraph->n_nodes ? ggml_op_desc(nd[j]) : "end");
        return 0;
    }
    ggml_tensor * mul = nd[j];
    const int     idx[2] = { i, j };
    const ggml_op ops[2] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int     outs[] = { j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, 2, ops, outs, 1)) {
        GGML_CUDA_HC_REFUSE("hc_norm: subgraph (uses outside / flags)\n");
        return 0;
    }
    // 2..8 tokens under bit 16 (MTP verify batches, --parallel 2 decode): the h1 multi-column matvec's activation instead
    if (!ggml_cuda_hc_rms_mul_prep(*cuda_ctx, rms, mul, cgraph, j, (ggml_cuda_hc_fuse_mask() & 16) ? 8 : 1)) {
        return 0;
    }
    return j - i;
}

// p100-series (bit 32): [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST -> [no-op views] -> RMS_NORM -> [no-op views] -> MUL(gamma),
// anchored at the gate chain's first node: hc_post folds into the hc_norm launch above (each slice block recomputes its stream's
// R' instead of reading it; R' is still stored). The chain must be contiguous up to the MUL -- the launch runs at the anchor, so a
// node in between could otherwise see the norm output early or have its inputs overwritten. Returns the extra nodes consumed.
// p100-series diagnostic: GGML_CUDA_FUSE_TRACE=1 logs (stderr, first 20000 lines) where the moe_weighted_reduction and hc_post gate
// fusions refuse, with the graph's node count, and every graph that gets the hc_post fold's alloc deps (uncapped by HC_DEBUG's 64)
static bool ggml_cuda_fuse_trace() {
    static int n = 0;
    static const bool on = [] { const char * e = getenv("GGML_CUDA_FUSE_TRACE"); return e && atoi(e) != 0; }();
    return on && n++ < 20000;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops);

static int ggml_cuda_try_fuse_hc_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor ** nd = cgraph->nodes;
    int hp_i;
    const ggml_tensor * gate_in  = nullptr;
    const ggml_tensor * gate_out = nullptr;
    if (nd[i]->op == GGML_OP_SCALE &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        gate_in  = nd[i];
        gate_out = nd[i + 2];
        hp_i     = i + 3;
    } else if (nd[i]->op == GGML_OP_UNARY &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        gate_out = nd[i + 1];
        hp_i     = i + 2;
    } else {
        return 0;
    }
    ggml_tensor * hp = nd[hp_i];
    int r = hp_i + 1;
    while (r < cgraph->n_nodes && ggml_cuda_hc_noop(nd[r])) {
        r++;
    }
    if (r >= cgraph->n_nodes || nd[r]->op != GGML_OP_RMS_NORM || nd[r]->src[0] != hp) {
        GGML_CUDA_HC_REFUSE("hc_post fold: after hc_post comes %s\n", r < cgraph->n_nodes ? ggml_op_desc(nd[r]) : "end");
        return 0;
    }
    const ggml_tensor * rms = nd[r];
    int j = r + 1;
    while (j < cgraph->n_nodes && ggml_cuda_hc_noop(nd[j])) {
        j++;
    }
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL || (nd[j]->src[0] != rms && nd[j]->src[1] != rms)) {
        GGML_CUDA_HC_REFUSE("hc_post fold: after the norm comes %s\n", j < cgraph->n_nodes ? ggml_op_desc(nd[j]) : "end");
        return 0;
    }
    ggml_tensor * mul = nd[j];
    int     idx[6];
    ggml_op ops[6];
    int     n = 0;
    for (int k = i; k <= hp_i; k++) {
        idx[n] = k;
        ops[n] = nd[k]->op;
        n++;
    }
    idx[n] = r; ops[n] = GGML_OP_RMS_NORM; n++;
    idx[n] = j; ops[n] = GGML_OP_MUL;      n++;
    const int outs[] = { hp_i, j };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, outs, 2)) {
        GGML_CUDA_HC_REFUSE("hc_post fold: subgraph (uses outside / flags)\n");
        return 0;
    }
    if (!ggml_cuda_hc_rms_mul_prep(*cuda_ctx, rms, mul, cgraph, j, (ggml_cuda_hc_fuse_mask() & 16) ? 8 : 1, hp, gate_in, gate_out)) {
        return 0;
    }
    return j - i;
}

// SCALE(down) -> [views] -> SILU(view lo) -> [reshape] -> MUL_MAT(w_up, silu) -> [reshapes] -> DSV4_HC_PRE(xn, gate): one launch
// (ggml_cuda_gp100_hc_up). The nodes between SCALE and HC_PRE must be the chain or no-op views; SCALE (its inject rows feed the
// next hc_post) and HC_PRE stay outputs, as does any view in the range. Returns the extra nodes consumed, 0 = not fused.
static int ggml_cuda_try_fuse_hc_up(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor * scale = cgraph->nodes[i];
    // one token (bit 4), or 2..8 tokens (bit 8: MTP verify batches, --parallel overlap; the lo view is strided there)
    const int64_t T = scale->ne[1];
    if (scale->op != GGML_OP_SCALE || scale->src[0]->op != GGML_OP_MUL_MAT || T < 1 || T > 8 || scale->ne[2] != 1 ||
            scale->ne[3] != 1 || (T > 1 && !(ggml_cuda_hc_fuse_mask() & 8))) {
        return 0;
    }
    // SILU's input: the lo rows of every token of the SCALE output, from offset 0 (a plain contiguous view for one token)
    auto lo_view_ok = [&](const ggml_tensor * v) {
        if (T == 1) {
            return v->view_offs == 0 && ggml_is_contiguous(v);
        }
        return v->view_offs == 0 && v->type == GGML_TYPE_F32 && v->nb[0] == sizeof(float) && v->nb[1] == scale->nb[1] &&
               v->ne[1] == T && v->ne[2] == 1 && v->ne[3] == 1 && v->ne[0] <= scale->ne[0];
    };
    const ggml_tensor * silu = nullptr;
    const ggml_tensor * mm   = nullptr;
    int j_pre = -1;
    auto is_view = [](const ggml_tensor * t) {
        return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
    };
    auto base = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 16; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (is_view(t)) {
            continue;
        }
        if (!silu && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU && base(t->src[0]) == scale &&
            lo_view_ok(t->src[0]) && ggml_is_contiguous(t)) {
            silu = t;
        } else if (silu && !mm && t->op == GGML_OP_MUL_MAT && base(t->src[1]) == silu) {
            mm = t;
        } else if (mm && t->op == GGML_OP_DSV4_HC_PRE && base(t->src[1]) == mm) {
            j_pre = j;
            break;
        } else {
            return 0;
        }
    }
    if (j_pre < 0) {
        return 0;
    }
    const int n = j_pre - i + 1;
    if (n >= 32) {
        return 0;
    }
    std::vector<ggml_op> ops;
    std::vector<int>     outs = { i, j_pre };
    for (int j = i; j <= j_pre; j++) {
        ops.push_back(cgraph->nodes[j]->op);
        if (j != i && j != j_pre && is_view(cgraph->nodes[j])) {
            outs.push_back(j);
        }
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops.data(), outs.data(), (int) outs.size())) {
        GGML_CUDA_HC_REFUSE("hc_up: subgraph (uses outside / flags)\n");
        return 0;
    }
    return ggml_cuda_gp100_hc_up(*cuda_ctx, scale, nullptr, mm, cgraph->nodes[j_pre]) ? n - 1 : 0;
}

// p100-series (GGML_CUDA_HC_MIX): the whole mixer, [[SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST ->] RMS_NORM -> MUL(gamma) ->
// MUL_MAT(down_inject) -> SCALE -> SILU(view lo) -> MUL_MAT(up) -> DSV4_HC_PRE, with no-op views in between, in two launches
// (ggml_cuda_hc_mix) instead of the three of the hc_post + norm, down matvec and hc_up fusions. The nodes must be consecutive. hc_post,
// the MUL, SCALE and HC_PRE are all stored, the down matmul's own output is not. Returns the extra nodes consumed, 0 = not fused.
static int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    if (ggml_cuda_hc_mix_max_tok() == 0) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes;
    ggml_cuda_hc_mix_nodes m;
    int r = i;
    if (nd[i]->op != GGML_OP_RMS_NORM) {
        if (nd[i]->op == GGML_OP_SCALE &&
                ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
            m.gate_in  = nd[i];
            m.gate_out = nd[i + 2];
            m.hp       = nd[i + 3];
            r          = i + 4;
        } else if (nd[i]->op == GGML_OP_UNARY &&
                ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
            m.gate_out = nd[i + 1];
            m.hp       = nd[i + 2];
            r          = i + 3;
        } else {
            return 0;
        }
    }
    auto next = [&](int j) {
        while (j < cgraph->n_nodes && ggml_cuda_hc_noop(nd[j])) {
            j++;
        }
        return j;
    };
    auto base = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    r = next(r);
    if (r >= cgraph->n_nodes || nd[r]->op != GGML_OP_RMS_NORM || (m.hp && nd[r]->src[0] != m.hp)) {
        return 0;
    }
    m.rms = nd[r];
    int j = next(r + 1);
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL || (nd[j]->src[0] != m.rms && nd[j]->src[1] != m.rms)) {
        return 0;
    }
    m.mul = nd[j];
    j = next(j + 1);
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL_MAT || base(nd[j]->src[1]) != m.mul || nd[j]->src[1]->data != m.mul->data) {
        return 0;
    }
    m.mm_down = nd[j];
    j = next(j + 1);
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_SCALE || nd[j]->src[0] != m.mm_down) {
        GGML_CUDA_HC_REFUSE("hc_mix: after the down matmul comes %s\n", j < cgraph->n_nodes ? ggml_op_desc(nd[j]) : "end");
        return 0;
    }
    m.scale = nd[j];
    const int64_t T = m.scale->ne[1];
    j = next(j + 1);
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_UNARY || ggml_get_unary_op(nd[j]) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * silu = nd[j];
    const ggml_tensor * lo   = silu->src[0];   // the first rows of every token of the SCALE output
    if (base(lo) != m.scale || lo->data != m.scale->data || lo->nb[0] != sizeof(float) || lo->ne[1] != T || (T > 1 && lo->nb[1] != m.scale->nb[1]) ||
            lo->ne[2] != 1 || lo->ne[3] != 1 || !ggml_is_contiguous(silu)) {
        return 0;
    }
    j = next(j + 1);
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_MUL_MAT || base(nd[j]->src[1]) != silu) {
        return 0;
    }
    m.mm_up = nd[j];
    j = next(j + 1);
    if (j >= cgraph->n_nodes || nd[j]->op != GGML_OP_DSV4_HC_PRE || base(nd[j]->src[1]) != m.mm_up || base(nd[j]->src[0]) != m.mul) {
        return 0;
    }
    m.hc_pre = nd[j];
    const int n = j - i + 1;
    if (n >= 32) {
        return 0;
    }
    std::vector<ggml_op> ops;
    std::vector<int>     outs;
    for (int k = i; k <= j; k++) {
        ops.push_back(nd[k]->op);
        if (nd[k] == m.hp || nd[k] == m.mul || nd[k] == m.scale || nd[k] == m.hc_pre || ggml_cuda_hc_noop(nd[k])) {
            outs.push_back(k);
        }
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops.data(), outs.data(), (int) outs.size())) {
        GGML_CUDA_HC_REFUSE("hc_mix: subgraph (uses outside / flags)\n");
        return 0;
    }
    return ggml_cuda_hc_mix(*cuda_ctx, m) ? n - 1 : 0;
}

