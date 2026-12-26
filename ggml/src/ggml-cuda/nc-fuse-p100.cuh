#pragma once

#include "common-context.cuh"
#include "ggml.h"

// p100-series: NemoChonk decode-chain fusions (small ubatches), see fusion-nc-p100.cuh for the matchers

// q / k / value of the delta net in one launch: rms_norm -> scale -> pad (q, front of dim 2), rms_norm -> scale (k), pad (value, end of dim 0)
struct ggml_cuda_nc_gdp_prep {
    const float * q;  int64_t sq1, sq3;        // [D, H, 1, T] view
    const float * k;  int64_t sk1, sk2, sk3;   // [D, H, R, T] view
    const float * v;  int64_t sv1, sv2, sv3;   // [V, H, R, T] view
    float * q_out, * k_out, * v_out;           // [D, H, R, T] contiguous
    int   D, V, H, R, T;
    float eps_q, scale_q, eps_k, scale_k;
};
void ggml_cuda_op_nc_gdp_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_nc_gdp_prep & p);

// decay gate: pad(softplus(alpha + dt) * a) -> [H, R, T], steps 1.. are 0
void ggml_cuda_op_nc_gdp_gate(ggml_backend_cuda_context & ctx, const float * alpha, int64_t sa1, const float * dt, const float * a,
                              float * dst, int H, int R, int T);

// output tail: (x * silu(gate)) -> rms_norm over V -> * w
void ggml_cuda_op_nc_gdp_tail(ggml_backend_cuda_context & ctx, const float * x, const float * gate, const float * w, float * dst,
                              int V, int H, int T, float eps, char * prep = nullptr, size_t off_ys = 0, size_t off_s16 = 0);

// stream read: mul_mat(w [K, 1], streams [K, E*T]) -> rms_norm over E -> * nw
void ggml_cuda_op_nc_hc_read_norm(ggml_backend_cuda_context & ctx, const float * w, const float * streams, const float * nw, float * dst,
                                  int K, int E, int T, float eps);

// softcap -> relu -> sqr (softcap_f32<true>'s expressions) with the GP100 fp16 activation prep of the result (gp100_prep_act's layout,
// n / 32 blocks) for the matvec that reads it: one launch instead of two. n % 32 == 0.
void ggml_cuda_op_nc_softcap_relu_sqr_prep(ggml_backend_cuda_context & ctx, const float * x, float * dst, float scale, float softcap,
                                           int64_t n, char * prep, size_t off_ys, size_t off_s16);
