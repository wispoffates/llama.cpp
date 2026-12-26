#include "nc-fuse-p100.cuh"
#include "common.cuh"
#include "common-reduce.cuh"
#include "unary.cuh"

// block-wide sum of one value per thread (block size a multiple of 32, at most 1024)
static __device__ __forceinline__ float nc_block_sum(float v, float * s_sum) {
    v = warp_reduce_sum(v);
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (blockDim.x > WARP_SIZE) {
        if (lane == 0) {
            s_sum[warp] = v;
        }
        __syncthreads();
        v = threadIdx.x < blockDim.x / WARP_SIZE ? s_sum[threadIdx.x] : 0.0f;
        v = warp_reduce_sum(v);
        if (threadIdx.x == 0) {
            s_sum[0] = v;
        }
        __syncthreads();
        v = s_sum[0];
        __syncthreads();
    }
    return v;
}

// one block per (head, step, token) row of D values
static __global__ void nc_gdp_prep_f32(const ggml_cuda_nc_gdp_prep p) {
    __shared__ float s_sum[32];
    const int b = blockIdx.x;
    const int h = b % p.H;
    const int s = (b / p.H) % p.R;
    const int t = b / (p.H * p.R);
    const int i = threadIdx.x;
    const int64_t o = (int64_t) b * p.D + i;

    // k: rms_norm -> scale
    {
        const float x   = p.k[i + h*p.sk1 + s*p.sk2 + t*p.sk3];
        const float sum = nc_block_sum(x * x, s_sum);
        const float sc  = rsqrtf(sum / p.D + p.eps_k);
        p.k_out[o] = p.scale_k * (sc * x);
    }
    // value: zeros behind the V values
    p.v_out[o] = i < p.V ? p.v[i + h*p.sv1 + s*p.sv2 + t*p.sv3] : 0.0f;
    // q: only the last step, zeros in front
    if (s == p.R - 1) {
        const float x   = p.q[i + h*p.sq1 + t*p.sq3];
        const float sum = nc_block_sum(x * x, s_sum);
        const float sc  = rsqrtf(sum / p.D + p.eps_q);
        p.q_out[o] = p.scale_q * (sc * x);
    } else {
        p.q_out[o] = 0.0f;
    }
}

void ggml_cuda_op_nc_gdp_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_nc_gdp_prep & p) {
    nc_gdp_prep_f32<<<p.H * p.R * p.T, p.D, 0, ctx.stream()>>>(p);
}

static __global__ void nc_gdp_gate_f32(const float * alpha, const int64_t sa1, const float * dt, const float * a, float * dst,
                                       const int H, const int R, const int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int h = idx % H;
    const int s = (idx / H) % R;
    const int t = idx / (H * R);
    dst[idx] = s == 0 ? ggml_cuda_op_softplus_single(alpha[h + t*sa1] + dt[h]) * a[h] : 0.0f;
}

void ggml_cuda_op_nc_gdp_gate(ggml_backend_cuda_context & ctx, const float * alpha, int64_t sa1, const float * dt, const float * a,
                              float * dst, int H, int R, int T) {
    const int n = H * R * T;
    nc_gdp_gate_f32<<<(n + 127) / 128, 128, 0, ctx.stream()>>>(alpha, sa1, dt, a, dst, H, R, n);
}

// one block per (head, token) row of V values. y != nullptr (one token): also the GP100 fp16 activation prep of the result
// (gp100_prep_act's layout and expressions, one 32-value block per warp) for the matvec that reads it.
static __global__ void nc_gdp_tail_f32(const float * x, const float * gate, const float * w, float * dst, const int V, const int H,
                                       const float eps, half * y, float2 * ys, float * s16) {
    __shared__ float s_sum[32];
    const int     i = threadIdx.x;
    const int     h = blockIdx.x % H;
    const int64_t o = (int64_t) blockIdx.x * V + i;
    const float   g = ggml_cuda_op_silu_single(gate[o]) * x[o];
    const float sum = nc_block_sum(g * g, s_sum);
    const float sc  = rsqrtf(sum / V + eps);
    const float v   = (sc * g) * w[h*V + i];
    dst[o] = v;
    if (y != nullptr) {
        const int b = blockIdx.x * (V / WARP_SIZE) + threadIdx.x / WARP_SIZE;
        const int l = threadIdx.x % WARP_SIZE;
        float a = fabsf(v);
        float s = v;
#pragma unroll
        for (int k = 1; k < 16; k <<= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, k));
            s += __shfl_xor_sync(0xFFFFFFFF, s, k);
        }
        if (l % 16 == 0) {
            s16[2 * b + l / 16] = s;
        }
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
        s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
        int e = 0;
        if (a > 0.0f) {
            frexpf(a, &e);
        }
        const int k = 15 - e;
        y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
        if (l == 0) {
            ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
        }
    }
}

void ggml_cuda_op_nc_gdp_tail(ggml_backend_cuda_context & ctx, const float * x, const float * gate, const float * w, float * dst,
                              int V, int H, int T, float eps, char * prep, size_t off_ys, size_t off_s16) {
    nc_gdp_tail_f32<<<H * T, V, 0, ctx.stream()>>>(x, gate, w, dst, V, H, eps, (half *) prep,
        prep ? (float2 *) (prep + off_ys) : nullptr, prep ? (float *) (prep + off_s16) : nullptr);
}

// one block per token, each thread takes the columns tid, tid + 1024, ...
template <int K>
static __global__ void nc_hc_read_norm_f32(const float * w, const float * streams, const float * nw, float * dst, const int E, const float eps) {
    __shared__ float s_sum[32];
    const float * sc = streams + (int64_t) blockIdx.x * E * K;
    float *       dc = dst     + (int64_t) blockIdx.x * E;
    float wk[K];
    for (int k = 0; k < K; ++k) {
        wk[k] = w[k];
    }
    float xs[4];
    float sum = 0.0f;
    int   n   = 0;
    for (int col = threadIdx.x; col < E; col += blockDim.x, ++n) {
        float x = 0.0f;
        for (int k = 0; k < K; ++k) {
            x += wk[k] * sc[(int64_t) col * K + k];
        }
        xs[n] = x;
        sum  += x * x;
    }
    sum = nc_block_sum(sum, s_sum);
    const float scale = rsqrtf(sum / E + eps);
    n = 0;
    for (int col = threadIdx.x; col < E; col += blockDim.x, ++n) {
        dc[col] = (scale * xs[n]) * nw[col];
    }
}

void ggml_cuda_op_nc_hc_read_norm(ggml_backend_cuda_context & ctx, const float * w, const float * streams, const float * nw, float * dst,
                                  int K, int E, int T, float eps) {
    GGML_ASSERT(E <= 4096 && (K == 2 || K == 3 || K == 4));
    switch (K) {
        case 2: nc_hc_read_norm_f32<2><<<T, 1024, 0, ctx.stream()>>>(w, streams, nw, dst, E, eps); break;
        case 3: nc_hc_read_norm_f32<3><<<T, 1024, 0, ctx.stream()>>>(w, streams, nw, dst, E, eps); break;
        case 4: nc_hc_read_norm_f32<4><<<T, 1024, 0, ctx.stream()>>>(w, streams, nw, dst, E, eps); break;
    }
}

// one warp per 32 values
static __global__ void nc_softcap_relu_sqr_prep_f32(const float * __restrict__ x, float * __restrict__ dst, const float scale,
                                                    const float softcap, half * __restrict__ y, float2 * __restrict__ ys,
                                                    float * __restrict__ s16, const int nblocks) {
    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= nblocks) {
        return;
    }
    float v = tanhf(scale * x[(int64_t) b * 32 + l]) * softcap;
    v = fmaxf(v, 0.0f);
    v = __fmul_rn(v, v); // never contracted into the sums below: the value the separate prep kernel reads back
    dst[(int64_t) b * 32 + l] = v;
    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    if (l % 16 == 0) {
        s16[2 * b + l / 16] = s;
    }
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
    s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e);
    }
    const int k = 15 - e;
    y[(int64_t) b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
}

void ggml_cuda_op_nc_softcap_relu_sqr_prep(ggml_backend_cuda_context & ctx, const float * x, float * dst, float scale, float softcap,
                                           int64_t n, char * prep, size_t off_ys, size_t off_s16) {
    const int nblocks = (int) (n / 32);
    nc_softcap_relu_sqr_prep_f32<<<(nblocks + 3) / 4, 128, 0, ctx.stream()>>>(x, dst, scale, softcap, (half *) prep,
        (float2 *) (prep + off_ys), (float *) (prep + off_s16), nblocks);
}

// rms_norm -> scale of one 128-wide row held by the 8 lanes of a column segment (lane l has the elements r*8 + l), with the sum of
// squares added in the order of nc_gdp_prep_f32 (128 threads, one element each: warp w = elements 32w.., xor 16, 8, 4, 2, 1, then
// (w0 + w2) + (w1 + w3))
static __device__ __forceinline__ void nc_gdn_l2_norm(float * x, const int D, const float eps, const float scale) {
    float p[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float s0 = __fmul_rn(x[4*w + 0], x[4*w + 0]);
        const float s1 = __fmul_rn(x[4*w + 1], x[4*w + 1]);
        const float s2 = __fmul_rn(x[4*w + 2], x[4*w + 2]);
        const float s3 = __fmul_rn(x[4*w + 3], x[4*w + 3]);
        p[w] = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            p[w] = __fadd_rn(p[w], __shfl_xor_sync(0xFFFFFFFF, p[w], o, 8));
        }
    }
    const float sum = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
    const float sc  = rsqrtf(sum / D + eps);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        x[r] = scale * (sc * x[r]);
    }
}

// grid (H, 1, 2), block (32, 16): a warp has 4 state columns of 8 lanes (gated_delta_net_cuda's layout and update), the CTA z = 0 has
// the columns 0..63, which are the V values of the output, and runs the tail (nc_gdp_tail_f32's expressions) in its first two warps.
static __global__ void __launch_bounds__(512, 2) nc_gdn_step_f32(const ggml_cuda_nc_gdn_step a) {
    constexpr int D   = 128;
    constexpr int LPC = 8;    // lanes per column
    constexpr int RPL = 16;   // rows per lane
    __shared__ float s_x[64];
    __shared__ float s_sum[2];

    const int lane = threadIdx.x;
    const int ciw  = lane / LPC;
    const int l    = lane - ciw * LPC;
    const int col  = (blockIdx.z * blockDim.y + threadIdx.y) * 4 + ciw;
    const int h    = blockIdx.x;

    const float * st_in = a.state_in + (int64_t) h * D * D + col * D;
    float s[RPL];
#pragma unroll
    for (int r = 0; r < RPL; r++) {
        s[r] = st_in[r * LPC + l];
    }

    float attn = 0.0f;
    for (int t = 0; t < a.p.R; t++) {
        const float * k_t = a.p.k + h * a.p.sk1 + t * a.p.sk2;
        float k_reg[RPL];
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            k_reg[r] = k_t[r * LPC + l];
        }
        nc_gdn_l2_norm(k_reg, a.p.D, a.p.eps_k, a.p.scale_k);

        const float v_col    = col < a.p.V ? a.p.v[col + h * a.p.sv1 + t * a.p.sv2] : 0.0f;
        const float g_log    = t == 0 ? ggml_cuda_op_softplus_single(a.alpha[h] + a.dt[h]) * a.a[h] : 0.0f;
        const float g_val    = expf(g_log);
        const float beta_val = ggml_cuda_op_sigmoid_single(a.beta[h + t * a.p.H]);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < RPL; r++) {
            kv_shard += s[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<LPC>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        if (t == a.p.R - 1) {
            // q is zero before the last step, and only the last step's output is read
            const float * q_t = a.p.q + h * a.p.sq1;
            float q_reg[RPL];
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                q_reg[r] = q_t[r * LPC + l];
            }
            nc_gdn_l2_norm(q_reg, a.p.D, a.p.eps_q, a.p.scale_q);

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                s[r]          = g_val * s[r] + k_reg[r] * delta_col;
                attn_partial += s[r] * q_reg[r];
            }
            attn = warp_reduce_sum<LPC, true>(attn_partial) * a.attn_scale;
        } else {
#pragma unroll
            for (int r = 0; r < RPL; r++) {
                s[r] = g_val * s[r] + k_reg[r] * delta_col;
            }
        }
    }

    float * st_out = a.state_out + (int64_t) h * D * D + col * D;
#pragma unroll
    for (int r = 0; r < RPL; r++) {
        st_out[r * LPC + l] = s[r];
    }

    if (blockIdx.z != 0) {
        return;
    }
    if (l == 0) {
        s_x[col] = attn;
    }
    __syncthreads();
    const bool    tail = threadIdx.y < 2;
    const int     i    = threadIdx.y * WARP_SIZE + lane;
    const int64_t o    = (int64_t) h * a.p.V + i;
    float g = 0.0f;
    if (tail) {
        g = ggml_cuda_op_silu_single(a.gate[o]) * s_x[i];
        const float sq = warp_reduce_sum(g * g);
        if (lane == 0) {
            s_sum[threadIdx.y] = sq;
        }
    }
    __syncthreads();
    if (!tail) {
        return;
    }
    const float sum = s_sum[0] + s_sum[1];
    const float sc  = rsqrtf(sum / a.p.V + a.eps_tail);
    const float v   = (sc * g) * a.w[o];
    a.dst[o] = v;
    if (a.prep != nullptr) {
        half *   y   = (half *) a.prep;
        float2 * ys  = (float2 *) (a.prep + a.off_ys);
        float *  s16 = (float *) (a.prep + a.off_s16);
        const int b  = h * (a.p.V / WARP_SIZE) + threadIdx.y;
        float am = fabsf(v);
        float sm = v;
#pragma unroll
        for (int k = 1; k < 16; k <<= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFF, am, k));
            sm += __shfl_xor_sync(0xFFFFFFFF, sm, k);
        }
        if (lane % 16 == 0) {
            s16[2 * b + lane / 16] = sm;
        }
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFF, am, 16));
        sm += __shfl_xor_sync(0xFFFFFFFF, sm, 16);
        int e = 0;
        if (am > 0.0f) {
            frexpf(am, &e);
        }
        const int k = 15 - e;
        y[b * 32 + lane] = __float2half_rn(ldexpf(v, k));
        if (lane == 0) {
            ys[b] = make_float2(ldexpf(1.0f, 24 - k), sm);
        }
    }
}

void ggml_cuda_op_nc_gdn_step(ggml_backend_cuda_context & ctx, const ggml_cuda_nc_gdn_step & a) {
    GGML_ASSERT(a.p.D == 128 && a.p.V == 64 && a.p.T == 1);
    nc_gdn_step_f32<<<dim3(a.p.H, 1, 2), dim3(32, 16, 1), 0, ctx.stream()>>>(a);
}
