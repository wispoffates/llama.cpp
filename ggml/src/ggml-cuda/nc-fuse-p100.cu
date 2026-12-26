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
