// Extracted from ggml-cuda.cu (p100-series)
// p100-series: per-device AllReduce for the meta backend's threaded dispatch (ar-rank.cu). Returns nullptr unless both backends are
// CUDA devices with peer access (GGML_CUDA_P2P). GGML_META_AR_MAX_BYTES: largest reduction taken (default 32 MiB with the 16-bit wire
// for prefill reductions (GGML_CUDA_AR_WIRE, default on), 1 MiB without it; larger ones keep the peer copy + ADD path).
static void * ggml_backend_cuda_ar_rank_create(ggml_backend_t b0, ggml_backend_t b1) {
    if (!ggml_backend_is_cuda(b0) || !ggml_backend_is_cuda(b1)) {
        return nullptr;
    }
    const int d0 = ((ggml_backend_cuda_context *) b0->context)->device;
    const int d1 = ((ggml_backend_cuda_context *) b1->context)->device;
    if (d0 == d1) {
        return nullptr;
    }
    const char * env = getenv("GGML_META_AR_MAX_BYTES");
    const size_t max_bytes = env ? (size_t) strtoull(env, nullptr, 10) : ggml_cuda_ar_rank_wire() != 0 ? (size_t) 32 << 20 : (size_t) 1 << 20;
    return max_bytes > 0 ? ggml_cuda_ar_rank_init(d0, d1, max_bytes) : nullptr;
}

static void ggml_backend_cuda_ar_rank_destroy(void * c) {
    ggml_cuda_ar_rank_free((ggml_cuda_ar_rank_ctx *) c);
}

static bool ggml_backend_cuda_ar_rank_can(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_rank_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static void ggml_backend_cuda_ar_rank_run(void * c, int rank, ggml_backend_t backend, ggml_tensor * t) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_rank_reduce((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), t);
}

static bool ggml_backend_cuda_ar_rank_can_norm(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_rank_norm_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static void ggml_backend_cuda_ar_rank_run_norm(void * c, int rank, ggml_backend_t backend, ggml_tensor * t, const float * res, float * x_out,
                                               const float * w, const float * add2, float * y, float eps) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_rank_norm_args a;
    a.res = res; a.x_out = x_out; a.w = w; a.add2 = add2; a.y = y; a.eps = eps;
    ggml_cuda_ar_rank_reduce_norm((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), t, a);
}

