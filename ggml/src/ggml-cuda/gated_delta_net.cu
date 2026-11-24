#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/unary.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// l2 norm of one 128-wide head in the S_v = 128 layout (a lane holds the columns r * 8 + lane_in_col), bit-exact with the
// unfused rms_norm + scale of build_gdn_l2_norm. The p100-series norm block-size fit gives a 128-column row one warp with one
// float4 per thread (rms_norm_f32<32, .., do_scale, 1> below 1024 rows, rms_norm_f32_rows<1, ..> from 1024; same arithmetic):
// thread t squares columns 4t..4t+3 as fma(x, x, y*y), + z*z, + w*w (SASS), and the warp sums with xor 16, 8, 4, 2, 1.
// Here thread t = 2r + q (r = register, q = lane quad lane_in_col / 4): the quad's 4 lanes hold its 4 columns, xor 16 / 8 / 4 / 2
// pair registers r ^ 8 / 4 / 2 / 1 and xor 1 pairs the two quads (lane ^ 4). GGML_CUDA_NORM_BS=0 (upstream's table) is not matched.
template <int rows_per_lane, int lanes_per_col>
static __device__ __forceinline__ void gdn_l2_norm_128(float * x, const float eps, const float scale_out, const int ncols) {
    static_assert(rows_per_lane == 16 && lanes_per_col == 8, "S_v = 128 with 32-wide warps only");
    const int q0 = threadIdx.x & 4;   // first lane of this lane's quad (lane_in_col = lane % 8)
    float p[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const float c0 = __shfl_sync(0xffffffff, x[r], q0 + 0, lanes_per_col);
        const float c1 = __shfl_sync(0xffffffff, x[r], q0 + 1, lanes_per_col);
        const float c2 = __shfl_sync(0xffffffff, x[r], q0 + 2, lanes_per_col);
        const float c3 = __shfl_sync(0xffffffff, x[r], q0 + 3, lanes_per_col);
        p[r] = __fmaf_rn(c3, c3, __fmaf_rn(c2, c2, __fmaf_rn(c0, c0, __fmul_rn(c1, c1))));
    }
#pragma unroll
    for (int h = rows_per_lane/2; h >= 1; h /= 2) {
#pragma unroll
        for (int r = 0; r < h; r++) {
            p[r] = __fadd_rn(p[r], p[r + h]);
        }
    }
    const float sum   = __fadd_rn(p[0], __shfl_xor_sync(0xffffffff, p[0], 4, lanes_per_col));
    const float scale = rsqrtf(sum / ncols + eps);
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        x[r] = scale_out * (scale * x[r]);
    }
}

// fuse_in: q and k come before their l2 norm, g is alpha with g = softplus(alpha + dt) * A, beta is taken before its sigmoid

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};


// fuse_in and replay may combine: the pending inputs are stored after the pre-ops (k normed, g = log gate, beta sigmoid)
template <int S_v, bool KDA, bool keep_rs_t, bool fuse_in = false, bool replay = false, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     int64_t       sg1,
                                     int64_t       sg2,
                                     int64_t       sg3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const int *   state_ids,
                                     int64_t       state_row_stride,
                                     const float * dt,
                                     const float * A,
                                     float         l2_eps,
                                     float         l2_scale,
                                     int           l2_ncols,
                                     const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
    // with state_ids the input state of a sequence is row state_ids[sequence] of the cache
    const int64_t state_in_offset = (state_ids ? state_ids[sequence] * state_row_stride : sequence * H * S_v * S_v) + h_idx * S_v * S_v;
    curr_state += state_in_offset + col * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        // g has its own strides (a strided view of a merged beta|alpha matmul with fuse_in; = beta's otherwise)
        const float * g_t    = g    + (KDA ? gb_offset * S_v : sequence * sg3 + t * sg2 + h_idx * sg1);

        const float beta_val = fuse_in ? ggml_cuda_op_sigmoid_single(*beta_t) : *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (fuse_in) {
            if constexpr (rows_per_lane == 16 && lanes_per_col == 8) {
                gdn_l2_norm_128<rows_per_lane, lanes_per_col>(k_reg, l2_eps, l2_scale, l2_ncols);
                gdn_l2_norm_128<rows_per_lane, lanes_per_col>(q_reg, l2_eps, l2_scale, l2_ncols);
            } else {
                NO_DEVICE_CODE;
            }
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] =
                        fuse_in ? ggml_cuda_op_softplus_single(*g_t + dt[h_idx]) * A[h_idx] : *g_t;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(fuse_in ? ggml_cuda_op_softplus_single(*g_t + dt[h_idx]) * A[h_idx] : *g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// optional in-kernel pre-ops (fuse_in), see ggml_cuda_gated_delta_net_fused_cache
struct gdn_fused_in_args {
    const float * dt       = nullptr;
    const float * A        = nullptr;
    float         l2_eps   = 0.0f;
    float         l2_scale = 0.0f;
    int           l2_ncols = 0;
    int64_t       sg1 = 0, sg2 = 0, sg3 = 0; // g strides in floats (non-KDA)
};

template <bool KDA, bool keep_rs_t, bool fuse_in, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int * state_ids, int64_t state_row_stride,
        const gdn_fused_in_args & fin, const gdn_replay_args & rep, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (fuse_in) {
        GGML_ASSERT(S_v == 128 && warp_size == 32);
        ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, true, replay>, launch_params,
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
            n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
            sb1, sb2, sb3, fin.sg1, fin.sg2, fin.sg3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride,
            fin.dt, fin.A, fin.l2_eps, fin.l2_scale, fin.l2_ncols, rep);
        return;
    }
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, fin.sg1, fin.sg2, fin.sg3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride,
                fin.dt, fin.A, fin.l2_eps, fin.l2_scale, fin.l2_ncols, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, fin.sg1, fin.sg2, fin.sg3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride,
                fin.dt, fin.A, fin.l2_eps, fin.l2_scale, fin.l2_ncols, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, fin.sg1, fin.sg2, fin.sg3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride,
                fin.dt, fin.A, fin.l2_eps, fin.l2_scale, fin.l2_ncols, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, false, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, fin.sg1, fin.sg2, fin.sg3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, state_ids, state_row_stride,
                fin.dt, fin.A, fin.l2_eps, fin.l2_scale, fin.l2_ncols, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    // with fuse_in the kernel takes q, k, alpha and beta before their pre-ops (same layout)
    const bool fuse_in = cache != nullptr && cache->q != nullptr;

    const ggml_tensor * src_q     = fuse_in ? cache->q : dst->src[0];
    const ggml_tensor * src_k     = fuse_in ? cache->k : dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) (fuse_in ? cache->alpha : src_g)->data;
    const float * b_d = (const float *) (fuse_in ? cache->b : src_beta)->data;

    gdn_fused_in_args fin;
    if (fuse_in) {
        // alpha [H, n_tokens, n_seqs] and b [1, H, n_tokens, n_seqs] may be strided views (qwen4exp's merged beta|alpha matmul)
        GGML_ASSERT(!kda && S_v == 128 && neq0 == 128);
        GGML_ASSERT(ggml_nelements(cache->alpha) == ggml_nelements(src_g) && cache->alpha->nb[0] == sizeof(float) &&
                    cache->alpha->ne[0] == H && cache->alpha->ne[1] == n_tokens && ggml_nrows(cache->alpha) == n_tokens * n_seqs);
        GGML_ASSERT(ggml_are_same_shape(cache->b, src_beta) && cache->b->nb[0] == sizeof(float));
        fin.dt       = cache->dt;
        fin.A        = cache->A;
        fin.l2_eps   = cache->l2_eps;
        fin.l2_scale = cache->l2_scale;
        fin.l2_ncols = (int) neq0;
    }

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    // read the input state straight from the cache (see ggml_cuda_try_gdn_state_fusion)
    const int * state_ids        = nullptr;
    int64_t     state_row_stride = 0;
    if (cache != nullptr && cache->state_ids != nullptr) {
        s_d              = cache->state_src;
        state_ids        = cache->state_ids;
        state_row_stride = cache->state_row_stride;
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    // with fuse_in, beta comes from b (maybe strided) and g from alpha with its own strides
    const ggml_tensor * src_b = fuse_in ? cache->b : src_beta;
    const int64_t sb1 = src_b->nb[1] / sizeof(float);
    const int64_t sb2 = src_b->nb[2] / sizeof(float);
    const int64_t sb3 = src_b->nb[3] / sizeof(float);
    fin.sg1 = fuse_in ? 1                                  : sb1;
    fin.sg2 = fuse_in ? cache->alpha->nb[1] / sizeof(float) : sb2;
    fin.sg3 = fuse_in ? cache->alpha->nb[2] / sizeof(float) : sb3;

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr && cache->data != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, FUSE, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, FUSE, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, fin, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, FUSE, REPLAY) GDN_LAUNCH_N(KDA, KEEP, FUSE, REPLAY, n_tokens, rep)

    if (!src_pend && !fuse_in && state_ids == nullptr) { // p100-series: the MMA path (Ampere+) reads the unfused inputs
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr && !fuse_in && state_ids == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (fuse_in) {
        if (keep_rs) {
            GDN_LAUNCH(false, true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true, true);
        } else {
            GDN_LAUNCH(false, false, true, false);
        }
    } else if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, false, true);
        } else {
            GDN_LAUNCH(true, false, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, false, true);
        } else {
            GDN_LAUNCH(false, false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
