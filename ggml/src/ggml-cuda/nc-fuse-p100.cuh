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

// one token of a recurrent layer in one launch (GGML_CUDA_NC_FUSE bit 2048): the q / k / value prep, the decay gate, sigmoid(beta),
// the delta net with its state store, the cont of its output and the output tail, with the GP100 activation prep of the result.
// D = 128, V = 64, T = 1; nothing but dst, the prep and state_out is written.
struct ggml_cuda_nc_gdn_step {
    ggml_cuda_nc_gdp_prep p;            // the raw q / k / v views (the *_out fields are not used)
    const float * alpha, * dt, * a;     // [H]
    const float * beta;                 // [H*R] logits, step s of head h at h + s*H
    const float * state_in;             // [D, D, H]
    float *       state_out;
    const float * gate, * w;            // [V*H]
    float *       dst;                  // [V*H]
    float         eps_tail;
    float         attn_scale;         // 1 / sqrt(D)
    char *        prep;                 // nullptr: no activation prep
    size_t        off_ys, off_s16;
};
void ggml_cuda_op_nc_gdn_step(ggml_backend_cuda_context & ctx, const ggml_cuda_nc_gdn_step & a);
