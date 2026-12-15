#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// dst = silu(z) * (rms_norm(x) * w), x = rms_norm->src[0]; sigmoid(z) with sigmoid_gate; z may be strided
void ggml_cuda_op_rms_norm_mul_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * w,
                                     const ggml_tensor * z, ggml_tensor * dst, bool sigmoid_gate = false);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// p100-series: residual ADD -> RMS_NORM -> MUL(w) in one launch (bit-identical); false = not applicable, nothing launched
bool ggml_cuda_add_rms_norm_mul_ok(const ggml_tensor * add, const ggml_tensor * rms, const ggml_tensor * mul);
bool ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul);

// p100-series: the qwen35moe / qwen4exp shared-expert tail, x = (a + s*sigmoid(g[row])) + r = the unfused SIGMOID, MUL (one gate
// value per row, broadcast), ADD (moe_out), ADD (residual), with exactly their roundings. sum_out = x (the next residual).
// Pointers and row strides in floats.
struct ggml_cuda_shexp_gate {
    const float * a;
    const float * s;
    const float * g;
    const float * r;
    float       * sum_out;
    int64_t sa, ss, sg, sr, so;
    int64_t ncols, nrows;
};
// x only (no norm after it): one launch instead of three
void ggml_cuda_op_shexp_gate_add(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_gate & p);
// x, then the next pre-norm rms_norm(x) * w (add_rms_norm_mul_f32's register path); false = not applicable, nothing launched
bool ggml_cuda_op_shexp_gate_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_gate & p, const ggml_tensor * rms,
                                          ggml_tensor * mul);
// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// qwen4exp hyper-connection: RMS_NORM -> MUL(gamma) over the hc streams in one launch on GP100, also filling the activation cache of
// the matmul that reads `mul`: one token = the GP100 cache; 2..max_tok tokens = the h1 multi-column entry (the matmul at <= i_mul+16
// must take that path). hp != nullptr (bit 32): rms->src[0] is that DSV4_HC_POST (identity comb, gated by SIGMOID [after the SCALE
// gate_in] -> SCALE gate_out) and it is computed in the same launch, R' stored too. false = not taken.
bool ggml_cuda_hc_rms_mul_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul,
        const ggml_cgraph * cgraph, int i_mul, int max_tok,
        ggml_tensor * hp = nullptr, const ggml_tensor * gate_in = nullptr, const ggml_tensor * gate_out = nullptr);
