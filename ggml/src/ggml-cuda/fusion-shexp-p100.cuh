// Extracted from fusion.cu (p100-series)
// p100-series: the SET_ROWS (via a flattening VIEW) of nodes[i_src]'s result a few nodes later, when nothing between reads or writes
// that cache and the source / view have no other users -> a fusion at i_src may write the cache rows itself and defer-skip the
// SET_ROWS (ctx->fuse_skip). Returns the SET_ROWS index or -1. GGML_CUDA_FUSE_SETROWS_AHEAD=0 disables.
static int ggml_cuda_find_set_rows_ahead(const ggml_cgraph * cgraph, const int i_src, const int i_from, int * i_view) {
    static const bool on = [] { const char * s = getenv("GGML_CUDA_FUSE_SETROWS_AHEAD"); return !s || atoi(s) != 0; }();
    if (!on) {
        return -1;
    }
    const ggml_tensor * src = cgraph->nodes[i_src];
    if (ggml_node_get_use_count(cgraph, i_src) != 1 || (src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int j = i_from; j < cgraph->n_nodes && j < i_from + 12; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_VIEW && t->src[0] == src) {
            if (ggml_node_get_use_count(cgraph, j) != 1 || j + 1 >= cgraph->n_nodes) {
                return -1;
            }
            // the SET_ROWS reading this view: the next non-view node that has it as src[0]
            for (int k = j + 1; k < cgraph->n_nodes && k < j + 6; ++k) {
                const ggml_tensor * sr = cgraph->nodes[k];
                if (sr->op == GGML_OP_SET_ROWS && sr->src[0] == t && (sr->flags & GGML_TENSOR_FLAG_COMPUTE) && sr->view_src != nullptr) {
                    const ggml_tensor * cache = sr->view_src;
                    // nodes i_src+1 .. k-1 must not read or write the cache (or the set_rows result)
                    for (int m = i_src + 1; m < k; ++m) {
                        const ggml_tensor * u = cgraph->nodes[m];
                        if (u == cache || u->view_src == cache) {
                            return -1;
                        }
                        for (int q = 0; q < GGML_MAX_SRC; ++q) {
                            const ggml_tensor * v = u->src[q];
                            if (v && (v == cache || v->view_src == cache || v == sr)) {
                                return -1;
                            }
                        }
                    }
                    *i_view = j;
                    return k;
                }
                if (sr->op != GGML_OP_VIEW && sr->op != GGML_OP_RESHAPE && sr->op != GGML_OP_SET_ROWS) {
                    return -1;
                }
            }
            return -1;
        }
    }
    return -1;
}

// p100-series: shared-expert gate tail. Nodes i.. = SIGMOID(g) [g: 1 x T], MUL(s, sig) [N x T, broadcast], ADD(a, mul) (moe_out +),
// ADD(add1, r) (+ residual), optionally RMS_NORM(add2) + MUL(w). The sigmoid, the gated product and moe_out + shexp are elided
// (single use, not outputs); add2 (the next residual) and the norm product are written. Returns the nodes fused (6, 4) or 0.
// GGML_CUDA_SHEXP_GATE=0 off, =2 without the norm (A/B attribution).
static int ggml_cuda_shexp_gate_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_SHEXP_GATE"); return e ? atoi(e) : 1; }();
    // a concurrent-stream region could put the moe / shexp branches on different streams with add1 as the join
    if (mode == 0 || i + 3 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * sig  = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * add1 = cgraph->nodes[i + 2];
    ggml_tensor * add2 = cgraph->nodes[i + 3];
    auto other = [](const ggml_tensor * n, const ggml_tensor * x) -> const ggml_tensor * {
        return n->src[0] == x ? n->src[1] : (n->src[1] == x ? n->src[0] : nullptr);
    };
    if (mul->op != GGML_OP_MUL || add1->op != GGML_OP_ADD || add2->op != GGML_OP_ADD) {
        return 0;
    }
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * s = other(mul, sig);
    const ggml_tensor * a = other(add1, mul);
    const ggml_tensor * r = other(add2, add1);
    if (s == nullptr || a == nullptr || r == nullptr || s == sig || a == mul || r == add1) {
        return 0;
    }
    const int64_t N = add2->ne[0], T = add2->ne[1];
    auto rows_f32 = [&](const ggml_tensor * t) {   // N x T, contiguous rows
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == N && t->ne[1] == T && t->ne[2] == 1 &&
            t->ne[3] == 1 && t->nb[1] % sizeof(float) == 0;
    };
    if (!rows_f32(s) || !rows_f32(a) || !rows_f32(r) || !rows_f32(mul) || !rows_f32(add1) || !rows_f32(add2) ||
            sig->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || g->ne[0] != 1 || g->ne[1] != T || g->ne[2] != 1 ||
            g->ne[3] != 1 || !ggml_are_same_shape(sig, g) || g->nb[1] % sizeof(float) != 0 || T > 65535) {
        return 0;
    }
    for (int k = 0; k < 3; ++k) {   // elided: one consumer, not an output
        const ggml_tensor * t = cgraph->nodes[i + k];
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + k) != 1) {
            return 0;
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!(cgraph->nodes[i + k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    // outputs vs inputs: a written row may alias an input row exactly (each thread reads its columns before writing them, a block
    // only writes its own row); never a partial overlap, and never g (every block reads its row's gate)
    auto range_overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data, * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) { return x->data == y->data && x->nb[1] == y->nb[1]; };
    auto out_ok = [&](const ggml_tensor * o) {
        for (const ggml_tensor * in : { a, s, r }) {
            if (range_overlap(o, in) && !same(o, in)) {
                return false;
            }
        }
        return !range_overlap(o, g);
    };
    if (!out_ok(add2)) {
        return 0;
    }
    ggml_cuda_shexp_gate p;
    p.a = (const float *) a->data;  p.sa = a->nb[1]/sizeof(float);
    p.s = (const float *) s->data;  p.ss = s->nb[1]/sizeof(float);
    p.g = (const float *) g->data;  p.sg = g->nb[1]/sizeof(float);
    p.r = (const float *) r->data;  p.sr = r->nb[1]/sizeof(float);
    p.sum_out = (float *) add2->data; p.so = add2->nb[1]/sizeof(float);
    p.ncols = N; p.nrows = T;

    if (mode == 1 && i + 5 < cgraph->n_nodes) {
        ggml_tensor * rms  = cgraph->nodes[i + 4];
        ggml_tensor * mul2 = cgraph->nodes[i + 5];
        const ggml_tensor * w = mul2->op == GGML_OP_MUL ? other(mul2, rms) : nullptr;
        if (rms->op == GGML_OP_RMS_NORM && rms->src[0] == add2 && w != nullptr && w != rms && rows_f32(rms) && rows_f32(mul2) &&
                (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i + 4) == 1 &&
                out_ok(mul2) && !range_overlap(mul2, add2) && !range_overlap(mul2, w) && !range_overlap(add2, w) &&
                // an ADD of the norm product is left to rms_norm_mul_add (its FMA rounding; as the residual add+norm fusion does)
                !(i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_ADD &&
                  (cgraph->nodes[i + 6]->src[0] == mul2 || cgraph->nodes[i + 6]->src[1] == mul2))) {
            if (ggml_cuda_mmvq_h1_shexp_gate_rms_norm_mul_try(ctx, cgraph, i + 4, p) ||
                    ggml_cuda_op_shexp_gate_rms_norm_mul(ctx, p, rms, mul2)) {
                return 6;
            }
        }
    }
    ggml_cuda_op_shexp_gate_add(ctx, p);
    return 4;
}

// p100-series (phase CVT): see the caller. Runs both matmuls through the normal dispatch with their output conversion deferred; when
// both GEMMs left fp16 results, one kernel computes SWIGLU from them, else the deferred one is converted and SWIGLU runs as usual.
// GGML_CUDA_CUBLAS_GLU_F16=0 off.
static __global__ void swiglu_f16in_f32(const half * gate, const half * up, float * dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = ggml_cuda_op_silu_single(__half2float(gate[i])) * __half2float(up[i]);   // = the unfused unary_gated_op_kernel
    }
}

static bool ggml_cuda_cublas_glu_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CUBLAS_GLU_F16"); return !e || atoi(e) != 0; }();
    if (!on || i + 2 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_tensor * m0  = cgraph->nodes[i];
    ggml_tensor * m1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
        return false;
    }
    ggml_tensor * g = glu->src[0];   // silu(g) * u
    ggml_tensor * u = glu->src[1];
    if (!((g == m0 && u == m1) || (g == m1 && u == m0))) {
        return false;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) m0, (const ggml_tensor *) m1, (const ggml_tensor *) glu }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, glu) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
    }
    if (m0->src[1]->ne[1] < 32 || (m0->flags & GGML_TENSOR_FLAG_OUTPUT) || (m1->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;   // decode / verify batches stay with the matvec fusions; the GEMM results must have no other reader
    }
    ctx.cublas_defer[0] = g;  ctx.cublas_defer[1] = u;
    ctx.cublas_deferred[0] = ctx.cublas_deferred[1] = false;
    const bool ok0 = ggml_cuda_compute_forward(ctx, m0);
    const bool ok1 = ggml_cuda_compute_forward(ctx, m1);
    ctx.cublas_defer[0] = ctx.cublas_defer[1] = nullptr;
    GGML_ASSERT(ok0 && ok1);
    const int64_t n = ggml_nelements(glu);
    if (ctx.cublas_deferred[0] && ctx.cublas_deferred[1]) {
        swiglu_f16in_f32<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>(
            (const half *) ctx.cublas_defer_buf[0], (const half *) ctx.cublas_defer_buf[1], (float *) glu->data, n);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
        for (int k = 0; k < 2; ++k) {
            if (ctx.cublas_deferred[k]) {
                to_fp32(ctx.cublas_defer_buf[k], (float *) (k == 0 ? g : u)->data, n, ctx.stream());
            }
        }
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, glu));
    }
    ctx.cublas_deferred[0] = ctx.cublas_deferred[1] = false;
    return true;
}

