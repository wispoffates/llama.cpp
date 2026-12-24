#include "mm-small-k.cuh"
#include "convert.cuh"

// one thread per column n of dst: dst[n, m] = sum_k x[m, k] * y[n, k]
template <typename T>
static __global__ void mul_mat_small_k(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int K, const int M, const int64_t N, const int64_t s01, const int64_t s11, const int64_t sd1) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    float yv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
        yv[k] = k < K ? y[n*s11 + k] : 0.0f;
    }

    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
            if (k < K) {
                acc += ggml_cuda_cast<float>(x[m*s01 + k]) * yv[k];
            }
        }
        dst[n*sd1 + m] = acc;
    }
}

template <typename T>
static void mul_mat_small_k_cuda(
        const T * x, const float * y, float * dst, const int K, const int M, const int64_t N,
        const int64_t s01, const int64_t s11, const int64_t sd1, cudaStream_t stream) {
    constexpr int block_size = 256;
    const dim3 grid((N + block_size - 1) / block_size);
    mul_mat_small_k<<<grid, block_size, 0, stream>>>(x, y, dst, K, M, N, s01, s11, sd1);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > MM_SMALL_K_MAX_K || src0->ne[1] > MM_SMALL_K_MAX_M) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    // elements along K must be contiguous, rows and columns may be strided
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % ggml_type_size(src0->type) != 0 || src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && src0->ne[0] == src1->ne[0]);

    const int     K = (int) src0->ne[0];
    const int     M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N == 0 || M == 0) {
        return;
    }

    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);

    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    switch (src0->type) {
        case GGML_TYPE_F32:
            mul_mat_small_k_cuda((const float *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_F16:
            mul_mat_small_k_cuda((const half *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_BF16:
            mul_mat_small_k_cuda((const nv_bfloat16 *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// p100-series: one thread per column n: dst[n, m] = (w[m] * u[n]) + (sum_k mix[m, k] * s[n, k])
// The two sums are written as mul_mat_small_k writes them (K = 1 and K) and the last add is kept apart from them (no FMA across),
// so the result has the bits of the three launches it replaces.
template <typename TM, typename TW>
static __global__ void hc_write_small_k(
        const TM * __restrict__ mix, const float * __restrict__ s, const TW * __restrict__ w, const float * __restrict__ u,
        float * __restrict__ dst, const int K, const int M, const int64_t N,
        const int64_t sm1, const int64_t ss1, const int64_t sw1, const int64_t su1, const int64_t sd1) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    float yv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
        yv[k] = k < K ? s[n*ss1 + k] : 0.0f;
    }
    const float un = u[n*su1];

    float out[MM_SMALL_K_MAX_M];
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
            if (k < K) {
                acc += ggml_cuda_cast<float>(mix[m*sm1 + k]) * yv[k];
            }
        }
        float b = 0.0f;
        b += ggml_cuda_cast<float>(w[m*sw1]) * un;
        out[m] = __fadd_rn(b, acc);
    }
    // all reads of this column are done: dst may be the buffer of s
    for (int m = 0; m < M; ++m) {
        dst[n*sd1 + m] = out[m];
    }
}

template <typename TM, typename TW>
static void hc_write_small_k_cuda(const ggml_tensor * mix, const ggml_tensor * s, const ggml_tensor * w, const ggml_tensor * u,
        ggml_tensor * dst, cudaStream_t stream) {
    constexpr int block_size = 256;
    const int     K = (int) mix->ne[0];
    const int     M = (int) mix->ne[1];
    const int64_t N = s->ne[1];
    const dim3 grid((N + block_size - 1) / block_size);
    hc_write_small_k<TM, TW><<<grid, block_size, 0, stream>>>(
            (const TM *) mix->data, (const float *) s->data, (const TW *) w->data, (const float *) u->data, (float *) dst->data, K, M, N,
            mix->nb[1] / sizeof(TM), s->nb[1] / sizeof(float), w->nb[1] / sizeof(TW), u->nb[1] / sizeof(float), dst->nb[1] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

template <typename TM>
static bool hc_write_small_k_w(const ggml_tensor * mix, const ggml_tensor * s, const ggml_tensor * w, const ggml_tensor * u,
        ggml_tensor * dst, cudaStream_t stream) {
    switch (w->type) {
        case GGML_TYPE_F32:  hc_write_small_k_cuda<TM, float>(mix, s, w, u, dst, stream);       return true;
        case GGML_TYPE_F16:  hc_write_small_k_cuda<TM, half>(mix, s, w, u, dst, stream);        return true;
        case GGML_TYPE_BF16: hc_write_small_k_cuda<TM, nv_bfloat16>(mix, s, w, u, dst, stream); return true;
        default:             return false;
    }
}

bool ggml_cuda_hc_write_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_w, const ggml_tensor * mm_mix, ggml_tensor * dst) {
    const ggml_tensor * w = mm_w->src[0],   * u = mm_w->src[1];
    const ggml_tensor * mix = mm_mix->src[0], * s = mm_mix->src[1];
    if (!ggml_cuda_should_use_mm_small_k(w, u, mm_w) || !ggml_cuda_should_use_mm_small_k(mix, s, mm_mix)) {
        return false;
    }
    if (w->ne[0] != 1 || w->ne[1] != mix->ne[1] || u->ne[1] != s->ne[1] || s->ne[1] == 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != mix->ne[1] || dst->ne[1] != s->ne[1] || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    switch (mix->type) {
        case GGML_TYPE_F32:  return hc_write_small_k_w<float>(mix, s, w, u, dst, ctx.stream());
        case GGML_TYPE_F16:  return hc_write_small_k_w<half>(mix, s, w, u, dst, ctx.stream());
        case GGML_TYPE_BF16: return hc_write_small_k_w<nv_bfloat16>(mix, s, w, u, dst, ctx.stream());
        default:             return false;
    }
}
