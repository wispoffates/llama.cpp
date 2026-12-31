#include <cstdint>
#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

// p100-series: products and sums are rounded explicitly (no FMA contraction), in the order of the unfused graph -- mul (experts *
// weights), then views and a left-to-right chain of adds -- so the fused kernel gives the same bits as the fallback path. Which path
// runs depends on buffer placement (graph_optimize, which adds the alloc deps, never runs under -sm tensor), so this keeps the result
// independent of it.
// p100-series: ids != nullptr -> the scale is per expert (expert_scale[ids[row]], MUL_MAT_ID's per-expert weight scale that
// mmid_slot_scale applied as a separate launch; same single multiply, so the same bits)
static __device__ __forceinline__ float moe_wr_term(const float e, const float * __restrict__ expert_scale, const int32_t * __restrict__ ids,
                                                    const float w, const uint64_t row) {
    // a skipped slot (id -1, #33618) has no scale: its MUL_MAT_ID row is 0 and the unfused graph leaves it unscaled (x 1 = same rounding)
    const float s = expert_scale == nullptr ? 1.0f : ids == nullptr ? expert_scale[row] : ids[row] < 0 ? 1.0f : expert_scale[ids[row]];
    return __fmul_rn(expert_scale != nullptr ? __fmul_rn(e, s) : e, w);
}

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const int32_t * __restrict__ ids,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;
    float          sum       = moe_wr_term(ggml_cuda_cast<float>(experts[first_row * n_embd + col]), expert_scale, ids, weights[first_row], first_row);

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row = first_row + expert;
        sum = __fadd_rn(sum, moe_wr_term(ggml_cuda_cast<float>(experts[row * n_embd + col]), expert_scale, ids, weights[row], row));
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

// p100-series: one token, one block. The router weights (and expert scales) are staged in shared memory before any thread writes,
// so they may alias dst -- the allocator reuses their buffer for dst once the unfused graph's first mul has read them, and without
// graph_optimize's alloc deps (-sm tensor) that is the common case (gemma4 decode: the fusion was rejected 93 % of the time).
// VEC4: each thread owns 4 columns and issues all experts' float4 loads before the math (one SM has to stream ~90 KB at decode).
template <bool VEC4, int MAX_E>
static __global__ void __launch_bounds__(1024) moe_weighted_reduction_f32_1tok(const float * __restrict__ experts,
                                                       const float * expert_scale,
                                                       const int32_t * ids,
                                                       const float * weights,
                                                       float * dst,
                                                       const int64_t n_embd,
                                                       const int     n_expert_used) {
    __shared__ float w_s[MAX_E];
    __shared__ float s_s[MAX_E];
    if (threadIdx.x < n_expert_used) {
        w_s[threadIdx.x] = weights[threadIdx.x];
        s_s[threadIdx.x] = expert_scale == nullptr ? 1.0f : ids == nullptr ? expert_scale[threadIdx.x] :
                           ids[threadIdx.x] < 0 ? 1.0f : expert_scale[ids[threadIdx.x]];   // id -1: unscaled (see moe_wr_term)
    }
    __syncthreads();

    const bool scaled = expert_scale != nullptr;
    if constexpr (VEC4) {
        const int64_t c4 = threadIdx.x;
        if (c4 * 4 >= n_embd) {
            return;
        }
        const float4 * e4 = (const float4 *) experts;
        const int64_t  s4 = n_embd / 4;
        float4 v[MAX_E];
#pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            if (e < n_expert_used) {
                v[e] = e4[e * s4 + c4];
            }
        }
        auto term = [&](const float x, const int e) { return __fmul_rn(scaled ? __fmul_rn(x, s_s[e]) : x, w_s[e]); };
        float4 sum = make_float4(term(v[0].x, 0), term(v[0].y, 0), term(v[0].z, 0), term(v[0].w, 0));
#pragma unroll
        for (int e = 1; e < MAX_E; ++e) {
            if (e < n_expert_used) {
                sum.x = __fadd_rn(sum.x, term(v[e].x, e));
                sum.y = __fadd_rn(sum.y, term(v[e].y, e));
                sum.z = __fadd_rn(sum.z, term(v[e].z, e));
                sum.w = __fadd_rn(sum.w, term(v[e].w, e));
            }
        }
        ((float4 *) dst)[c4] = sum;
    } else {
        for (int64_t col = threadIdx.x; col < n_embd; col += blockDim.x) {
            float sum = __fmul_rn(scaled ? __fmul_rn(experts[col], s_s[0]) : experts[col], w_s[0]);
            for (int expert = 1; expert < n_expert_used; ++expert) {
                const float e = experts[(int64_t) expert * n_embd + col];
                sum = __fadd_rn(sum, __fmul_rn(scaled ? __fmul_rn(e, s_s[expert]) : e, w_s[expert]));
            }
            dst[col] = sum;
        }
    }
}

template <typename T> struct alignas(16) moe_vec {
    static constexpr int n = 16 / sizeof(T);
    T v[n];
};

// 16-byte vector path (#36363, preserving p100-series ids + explicit rounding for bit-exactness with scalar path).
template <bool has_scale, typename T>
static __global__ void moe_weighted_reduction_vec(const T *       __restrict__ experts,
                                                  const float *   __restrict__ expert_scale,
                                                  const int32_t * __restrict__ ids,
                                                  const float *   __restrict__ weights,
                                                  T *             __restrict__ dst,
                                                  const int64_t   n_embd,
                                                  const int       n_expert_used) {
    constexpr int V       = moe_vec<T>::n;
    const int64_t token   = blockIdx.x;
    const int64_t vec_col = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (vec_col * V >= n_embd) {
        return;
    }

    const uint64_t   first_row   = (uint64_t) token * n_expert_used;
    const float      first_scale = !has_scale ? 1.0f : ids == nullptr ? expert_scale[first_row] :
                                   ids[first_row] < 0 ? 1.0f : expert_scale[ids[first_row]];
    const float      first_w     = weights[first_row];

    const moe_vec<T> e0 = ((const moe_vec<T> *) (experts + first_row * n_embd))[vec_col];
    float sum[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const float x = ggml_cuda_cast<float>(e0.v[j]);
        sum[j] = __fmul_rn(has_scale ? __fmul_rn(x, first_scale) : x, first_w);
    }

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t   row   = first_row + expert;
        const float      scale = !has_scale ? 1.0f : ids == nullptr ? expert_scale[row] :
                                 ids[row] < 0 ? 1.0f : expert_scale[ids[row]];
        const float      w     = weights[row];
        const moe_vec<T> e     = ((const moe_vec<T> *) (experts + row * n_embd))[vec_col];
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const float x = ggml_cuda_cast<float>(e.v[j]);
            sum[j] = __fadd_rn(sum[j], __fmul_rn(has_scale ? __fmul_rn(x, scale) : x, w));
        }
    }

    moe_vec<T> out;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        out.v[j] = ggml_cuda_cast<T>(sum[j]);
    }
    ((moe_vec<T> *) (dst + token * n_embd))[vec_col] = out;
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const int32_t * ids,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    if constexpr (std::is_same_v<T, float>) {
        if (n_tokens == 1) {
            GGML_ASSERT(n_expert_used <= 16);
            const bool vec4 = n_embd % 4 == 0 && n_embd / 4 <= 1024 && ((uintptr_t) experts % 16) == 0 && ((uintptr_t) dst % 16) == 0;
            if (vec4 && n_expert_used <= 8) {
                const int threads = (int) ((n_embd / 4 + 31) / 32 * 32);
                moe_weighted_reduction_f32_1tok<true, 8><<<1, threads, 0, stream>>>(experts, expert_scale, ids, weights, dst, n_embd, n_expert_used);
            } else if (vec4 && n_embd / 4 <= 512) {  // 16 float4 per thread: keep the block small enough for the register file
                const int threads = (int) ((n_embd / 4 + 31) / 32 * 32);
                moe_weighted_reduction_f32_1tok<true, 16><<<1, threads, 0, stream>>>(experts, expert_scale, ids, weights, dst, n_embd, n_expert_used);
            } else {
                moe_weighted_reduction_f32_1tok<false, 16><<<1, 1024, 0, stream>>>(experts, expert_scale, ids, weights, dst, n_embd, n_expert_used);
            }
            return;
        }
    }
    constexpr int V = moe_vec<T>::n;
    if (n_tokens >= 32 && n_embd % V == 0 && (uintptr_t) experts % 16 == 0 && (uintptr_t) dst % 16 == 0) {
        const int64_t nv      = n_embd / V;
        const int     threads = n_tokens < 256 ? 64 : 256;
        const dim3    blocks(n_tokens, (nv + threads - 1) / threads, 1);
        if (expert_scale != nullptr) {
            moe_weighted_reduction_vec<true, T>
                <<<blocks, threads, 0, stream>>>(experts, expert_scale, ids, weights, dst, n_embd, n_expert_used);
        } else {
            moe_weighted_reduction_vec<false, T>
                <<<blocks, threads, 0, stream>>>(experts, nullptr, ids, weights, dst, n_embd, n_expert_used);
        }
        return;
    }
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, ids, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         ids) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float   * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    const int32_t * ids_d          = ids ? (const int32_t *) ids->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, ids_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, ids_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
