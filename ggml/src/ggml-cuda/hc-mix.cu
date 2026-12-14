// p100-series: the qwen4exp hyper-connection mixer in two launches on GP100 (sm_60), 1..5 tokens.
//
// Before: hc_post + norm + gamma + activation prep | down_inject matvec | scale + silu + up matvec + collapse = three launches whose
// down matvec walks all hc streams (K = hc * n_embd = 8192) from global memory. Here the down matvec is cut by STREAM instead:
//   A  block (row group x, stream y) makes its stream's normalised row and its fp16 activations in shared memory (the same numbers
//      rms_mul_prep_f32 makes) and dots its rows over the stream's n_embd columns only -> one partial sum per (stream, token, row)
//   B  adds the hc partials in order, then the hc_up chain (gp100_hc_up_q8_0): scale, silu, up matvec, sigmoid collapse
// The stream split and the column grouping follow Megla123/Scream-P100 engine-q4e (k_hcA / k_hcB, MIT); the arithmetic is ours
// (gp100_mmvq_b32's fp16 block sums), so a block's sum is the same number as before and only the order in which the 256 block sums
// of a down row are added changes. Every token of a batch runs the one-token arithmetic: the result for a token does not depend on
// how many tokens share the batch (the 2..8-token hc_up chain it replaces goes through 8-bit activations).
// Idea-from: Megla123 (Scream-P100 engine-q4e)

#include "hc-mix.cuh"
#include "unary.cuh"

#include <cstdint>

typedef block_q8_0 hcm_block;
static_assert(sizeof(hcm_block) == 34, "block_q8_0 is 34 bytes");

static constexpr int HCM_HC     = 4;      // streams
static constexpr int HCM_N      = 2048;   // n_embd
static constexpr int HCM_LO     = 256;    // low rank = K of the up matrix
static constexpr int HCM_SEG_U4 = 68;     // 32 blocks of 34 bytes
static constexpr int HCM_NB     = HCM_N / 32;

struct hcm_args {
    const float * x;       // the norm's input [N, hc, T] (no fold)
    const float * a;       // fold: hc_post's block output [N, T]
    const float * res;     // fold: the residual streams [N, hc, T]
    const float * post;    // fold: the raw scatter weights [hc, T]
    float       * out;     // fold: hc_post's result R' [N, hc, T]
    const float * w;       // gamma [N, hc]
    float       * xn;      // the MUL output [N, hc, T]
    const hcm_block * W;   // down_inject [hc * N, M]
    float       * part;    // partials [hc][T][M]
    int64_t sx1, sx2, sa1, sr1, sr2, sp0, sp1, so1, so2, sw1;   // strides in floats
    int     stride_row;    // of W, in blocks
    int     M;
    float   eps, gin, gout;
};

// the 32 weights + 128 of a staged block as subnormal halves times the activations, in fp16 (gp100_mmvq_b32<Q8_0>'s block sum)
static __device__ __forceinline__ void hcm_unpack(const uint4 * stage, const int lane, uint32_t * pw, float & d) {
    const uint8_t  * bb  = (const uint8_t *) stage + sizeof(hcm_block) * lane;
    const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
    const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
    d = __half2float(__ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF)));
    const int      qo  = (shf + 16) / 32;
    const uint32_t qsh = (shf + 16) % 32;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const uint32_t q = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u;
        pw[2*k + 0] = __byte_perm(q, 0, 0x4140);
        pw[2*k + 1] = __byte_perm(q, 0, 0x4342);
    }
}

static __device__ __forceinline__ float hcm_dot(const uint32_t * pw, const half * y, const float2 sc) {
    const uint4 * yp = (const uint4 *) y;
    const uint4 yv[4] = { yp[0], yp[1], yp[2], yp[3] };
    const half2 * Y = (const half2 *) yv;
    half2 acc = __float2half2_rn(0.0f);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        acc = __hfma2(*(const half2 *) &pw[2*k + 0], Y[2*k + 0], acc);
        acc = __hfma2(*(const half2 *) &pw[2*k + 1], Y[2*k + 1], acc);
    }
    const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
    return fmaf(s, sc.x, -128.0f * sc.y);
}

// gp100_prep_act on one 32-value group held by a warp: fp16 activations, {rescale, sum}
static __device__ __forceinline__ void hcm_prep(const float v, half * y, float2 * ys, const int lane) {
    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e);
    }
    const int k = 15 - e;
    y[lane] = __float2half_rn(ldexpf(v, k));
    if (lane == 0) {
        *ys = make_float2(ldexpf(1.0f, 24 - k), s);
    }
}

// ---- A: WPB warps, one row of the down matrix each ----
template <int T, bool FOLD, int WPB>
static __global__ void __launch_bounds__(WPB * 32) hc_mix_down(const hcm_args A) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int N4  = HCM_N / 4;            // float4 per row; also the thread count of the norm launch this reproduces
    constexpr int BSZ = WPB * 32;
    constexpr int VPT = N4 / BSZ;
    static_assert(VPT >= 1 && N4 % BSZ == 0, "8 or 16 warps");
    __shared__ __align__(16) half y[T][HCM_N];
    __shared__ float2 ys[T][HCM_NB];
    __shared__ float  wsum[T][N4 / 32];
    __shared__ uint4  stage[WPB][HCM_SEG_U4 + 1];   // during the norm: scratch for the normalised row
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int c    = blockIdx.y;

    float4 xs[T][VPT];
#pragma unroll
    for (int t = 0; t < T; t++) {
        float gp = 0.0f;
        if constexpr (FOLD) {   // hc_post_fold_gate (norm.cu)
            gp = A.gout * (1.0f / (1.0f + expf(-(A.gin * A.post[c*A.sp0 + t*A.sp1]))));
        }
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            const int i = tid + k*BSZ;
            if constexpr (FOLD) {
                const float4 av = ((const float4 *) (A.a + t*A.sa1))[i];
                const float4 rv = ((const float4 *) (A.res + c*A.sr1 + t*A.sr2))[i];
                xs[t][k] = make_float4(__fmaf_rn(gp, av.x, rv.x), __fmaf_rn(gp, av.y, rv.y), __fmaf_rn(gp, av.z, rv.z), __fmaf_rn(gp, av.w, rv.w));
            } else {
                xs[t][k] = ((const float4 *) (A.x + c*A.sx1 + t*A.sx2))[i];
            }
        }
    }
    float4 wv[VPT];
#pragma unroll
    for (int k = 0; k < VPT; k++) {
        wv[k] = ((const float4 *) (A.w + c*A.sw1))[tid + k*BSZ];
    }
    // the sum of squares in rms_mul_prep_f32's order: there a thread holds one float4 (N4 threads), warps first, then the warps' sums
#pragma unroll
    for (int t = 0; t < T; t++) {
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            float v = 0.0f;
            v += xs[t][k].x*xs[t][k].x + xs[t][k].y*xs[t][k].y + xs[t][k].z*xs[t][k].z + xs[t][k].w*xs[t][k].w;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                wsum[t][warp + k*WPB] = v;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float scale = rsqrtf(warp_reduce_sum(lane < N4 / 32 ? wsum[t][lane] : 0.0f) / HCM_N + A.eps);
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            const int i = tid + k*BSZ;
            float4 r = make_float4(scale*xs[t][k].x, scale*xs[t][k].y, scale*xs[t][k].z, scale*xs[t][k].w);
            r.x *= wv[k].x; r.y *= wv[k].y; r.z *= wv[k].z; r.w *= wv[k].w;
            // one block of the stream stores its slice of R' and of the MUL output: 1 / gridDim.x of the row would leave uneven
            // pieces (33 blocks), so block 0 stores all
            if (blockIdx.x == 0) {
                ((float4 *) (A.xn + ((int64_t) t*HCM_HC + c)*HCM_N))[i] = r;
                if constexpr (FOLD) {
                    ((float4 *) (A.out + c*A.so1 + t*A.so2))[i] = xs[t][k];
                }
            }
            xs[t][k] = r;
        }
    }
    // activations, token by token: the f32 row goes through the stage (WPB * 1104 >= 8192 bytes), every warp then preps its groups
    static_assert(WPB * (HCM_SEG_U4 + 1) * 16 >= HCM_N * 4, "the stage holds one f32 row");
    float4 * row = (float4 *) &stage[0][0];
    for (int t = 0; t < T; t++) {
#pragma unroll
        for (int k = 0; k < VPT; k++) {
            row[tid + k*BSZ] = xs[t][k];
        }
        __syncthreads();
        for (int g = warp; g < HCM_NB; g += WPB) {
            hcm_prep(((const float *) row)[g*32 + lane], &y[t][g*32], &ys[t][g], lane);
        }
        __syncthreads();
    }

    const int r = blockIdx.x * WPB + warp;
    if (r >= A.M) {
        return;
    }
    const uint4 * src = (const uint4 *) (A.W + (int64_t) r*A.stride_row + c*HCM_NB);
    float sum[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        sum[t] = 0.0f;
    }
    // both 32-block chunks of the stream's 64 blocks are loaded up front (in flight together), staged in turn
    uint4 v[2][3];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        v[j][0] = __ldg(src + j*HCM_SEG_U4 + lane);
        v[j][1] = __ldg(src + j*HCM_SEG_U4 + lane + 32);
        v[j][2] = lane < HCM_SEG_U4 - 64 ? __ldg(src + j*HCM_SEG_U4 + lane + 64) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        __syncwarp();
        stage[warp][lane]      = v[j][0];
        stage[warp][lane + 32] = v[j][1];
        if (lane + 64 < HCM_SEG_U4 + 1) {
            stage[warp][lane + 64] = v[j][2];
        }
        __syncwarp();
        uint32_t pw[16];
        float d;
        hcm_unpack(stage[warp], lane, pw, d);
        const int b = j*32 + lane;
#pragma unroll
        for (int t = 0; t < T; t++) {
            sum[t] = fmaf(d, hcm_dot(pw, &y[t][b*32], ys[t][b]), sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[t] += __shfl_xor_sync(0xFFFFFFFF, sum[t], o);
        }
        if (lane == 0) {
            A.part[(c*T + t)*A.M + r] = sum[t];
        }
    }
#else
    GGML_UNUSED_VARS(A);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// ---- B: 4 warps of 4 columns; lane = (column in the warp, block of the row), one row per stream ----
// Rows e .. e + 3 of one stream are 32 consecutive blocks, staged as one gp100_mmvq_b32 segment. Same block sums, reduction tree and
// collapse as gp100_hc_up_q8_0<4, 8, REMAP>, but a thread serves its column's 4 streams: a quarter of the blocks rebuild the silu row.
template <int T>
static __global__ void __launch_bounds__(128) hc_mix_up(const float * __restrict__ part, const int M, const float scale_lo,
        const float bias_lo, float * __restrict__ scaled_out, const hcm_block * __restrict__ W, const int stride_row,
        const float * __restrict__ xn, float * __restrict__ dst, const float pre_scale) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int NB = HCM_LO / 32;
    __shared__ uint4 stage[4][HCM_HC][HCM_SEG_U4 + 1];
    __shared__ __align__(16) half y[T][HCM_LO];
    __shared__ float2 ys[T][NB];
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int e0   = blockIdx.x*16 + warp*4;
    const int e    = e0 + lane / NB;
    const int pb   = lane % NB;

    uint4 v[HCM_HC][3];
#pragma unroll
    for (int s = 0; s < HCM_HC; s++) {
        const uint4 * src = (const uint4 *) (W + (int64_t) (e0 + s*HCM_N)*stride_row);
        v[s][0] = __ldg(src + lane);
        v[s][1] = __ldg(src + lane + 32);
        v[s][2] = lane < HCM_SEG_U4 - 64 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
    }
    auto raw = [&](const int t, const int j) {
        const float * p = part + t*M + j;
        const int64_t ps = (int64_t) T*M;
        return ((p[0] + p[ps]) + p[2*ps]) + p[3*ps];
    };
    if (blockIdx.x == 0) {   // the inject rows of the SCALE output, read by the next hc_post
        for (int i = tid; i < T*(M - HCM_LO); i += 128) {
            const int t = i / (M - HCM_LO), j = HCM_LO + i % (M - HCM_LO);
            scaled_out[t*M + j] = scale_lo * raw(t, j) + bias_lo;
        }
    }
    for (int g = warp; g < T*NB; g += 4) {
        const int t = g / NB, b = g % NB;
        hcm_prep(ggml_cuda_op_silu_single(scale_lo * raw(t, b*32 + lane) + bias_lo), &y[t][b*32], &ys[t][b], lane);
    }
#pragma unroll
    for (int s = 0; s < HCM_HC; s++) {
        stage[warp][s][lane]      = v[s][0];
        stage[warp][s][lane + 32] = v[s][1];
        if (lane + 64 < HCM_SEG_U4 + 1) {
            stage[warp][s][lane + 64] = v[s][2];
        }
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        acc[t] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < HCM_HC; s++) {
        uint32_t pw[16];
        float d;
        hcm_unpack(stage[warp][s], lane, pw, d);
#pragma unroll
        for (int t = 0; t < T; t++) {
            float p = fmaf(d, hcm_dot(pw, &y[t][pb*32], ys[t][pb]), 0.0f);
#pragma unroll
            for (int o = NB / 2; o > 0; o >>= 1) {
                p += __shfl_xor_sync(0xFFFFFFFF, p, o);
            }
            if (pb == 0) {
                const float xv = xn[((int64_t) t*HCM_HC + s)*HCM_N + e];
                const float wv = 1.0f / (1.0f + expf(-p));
                acc[t] += xv * wv;
            }
        }
    }
    if (pb == 0) {
#pragma unroll
        for (int t = 0; t < T; t++) {
            dst[(int64_t) t*HCM_N + e] = pre_scale * acc[t];
        }
    }
#else
    GGML_UNUSED_VARS(part, M, scale_lo, bias_lo, scaled_out, W, stride_row, xn, dst, pre_scale);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

int ggml_cuda_hc_mix_max_tok() {   // GGML_CUDA_HC_MIX: 0 = off (three launches), 1..5 = largest token count; default 5
    static const int n = [] { const char * e = getenv("GGML_CUDA_HC_MIX"); const int v = e ? atoi(e) : 5; return v < 0 ? 0 : v > 5 ? 5 : v; }();
    return n;
}

static int hcm_wpb() {   // warps per block of the first launch: 8 (default) or 16
    static const int n = [] { const char * e = getenv("GGML_CUDA_HC_MIX_WPB"); return e && atoi(e) == 16 ? 16 : 8; }();
    return n;
}

template <int T>
static void hcm_launch(const hcm_args & A, const bool fold, const ggml_cuda_hc_mix_nodes & n, cudaStream_t stream) {
    const int wpb = hcm_wpb();
    auto ka = wpb == 16 ? (fold ? hc_mix_down<T, true, 16> : hc_mix_down<T, false, 16>)
                        : (fold ? hc_mix_down<T, true,  8> : hc_mix_down<T, false,  8>);
    ka<<<dim3((unsigned) ((A.M + wpb - 1) / wpb), HCM_HC), wpb * 32, 0, stream>>>(A);
    const ggml_tensor * W = n.mm_up->src[0];
    hc_mix_up<T><<<HCM_N / 16, 128, 0, stream>>>(A.part, A.M, ggml_get_op_params_f32(n.scale, 0), ggml_get_op_params_f32(n.scale, 1),
        (float *) n.scale->data, (const hcm_block *) W->data, (int) (W->nb[1] / sizeof(hcm_block)), A.xn, (float *) n.hc_pre->data,
        ggml_get_op_params_f32(n.hc_pre, 0));
}

static bool hcm_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

static bool hcm_aligned(const ggml_tensor * t) {   // float4 access to every row
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && (uintptr_t) t->data % 16 == 0;
}

bool ggml_cuda_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_nodes & n) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL) {
        return false;
    }
    const ggml_tensor * x  = n.rms->src[0];
    const ggml_tensor * g  = n.mul->src[0] == n.rms ? n.mul->src[1] : n.mul->src[0];
    const ggml_tensor * Wd = n.mm_down->src[0];
    const ggml_tensor * Wu = n.mm_up->src[0];
    const int64_t T = x->ne[2];
    const int64_t M = Wd->ne[1];
    const int why =
        T < 1 || T > ggml_cuda_hc_mix_max_tok() ? 1 :
        x->ne[0] != HCM_N || x->ne[1] != HCM_HC || x->ne[3] != 1 || !hcm_aligned(x) ? 2 :
        !hcm_aligned(g) || g->ne[0] != HCM_N || g->ne[1] != HCM_HC || g->ne[2] != 1 || g->ne[3] != 1 ? 3 :
        !hcm_aligned(n.mul) || !ggml_is_contiguous(n.mul) || !ggml_are_same_shape(n.mul, x) ? 4 :
        Wd->type != GGML_TYPE_Q8_0 || Wd->ne[0] != HCM_HC*HCM_N || M <= HCM_LO || M > 1024 || Wd->ne[2] != 1 || Wd->ne[3] != 1 ||
            Wd->nb[1] % 16 != 0 || (uintptr_t) Wd->data % 16 != 0 ? 5 :
        n.mm_down->type != GGML_TYPE_F32 || ggml_nelements(n.mm_down) != M*T || n.mm_down->ne[1] != T ? 6 :
        n.scale->type != GGML_TYPE_F32 || !ggml_are_same_shape(n.scale, n.mm_down) || !ggml_is_contiguous(n.scale) ? 7 :
        Wu->type != GGML_TYPE_Q8_0 || Wu->ne[0] != HCM_LO || Wu->ne[1] != HCM_HC*HCM_N || Wu->ne[2] != 1 || Wu->ne[3] != 1 ||
            Wu->nb[1] != sizeof(hcm_block)*(HCM_LO / 32) || (uintptr_t) Wu->data % 16 != 0 ? 8 :
        n.mm_up->ne[1] != T || n.mm_up->src[1]->ne[0] != HCM_LO || ggml_nrows(n.mm_up->src[1]) != T ? 9 :
        n.hc_pre->type != GGML_TYPE_F32 || n.hc_pre->ne[0] != HCM_N || ggml_nelements(n.hc_pre) != HCM_N*T || !ggml_is_contiguous(n.hc_pre) ||
            ggml_get_op_params_i32(n.hc_pre, 1) == 0 ? 10 :
        n.hc_pre->src[0]->data != n.mul->data || ggml_nelements(n.hc_pre->src[0]) != ggml_nelements(n.mul) || !ggml_is_contiguous(n.hc_pre->src[0]) ||
            n.hc_pre->src[0]->ne[0] != HCM_N || n.hc_pre->src[0]->ne[1] != HCM_HC ? 11 : 0;
    if (why) {
        GGML_CUDA_HC_REFUSE("hc_mix: check %d (T %lld, M %lld)\n", why, (long long) T, (long long) M);
        return false;
    }
    hcm_args A = {};
    A.w    = (const float *) g->data;
    A.sw1  = g->nb[1]/sizeof(float);
    A.xn   = (float *) n.mul->data;
    A.W    = (const hcm_block *) Wd->data;
    A.stride_row = (int) (Wd->nb[1]/sizeof(hcm_block));
    A.M    = (int) M;
    memcpy(&A.eps, n.rms->op_params, sizeof(float));
    // the first launch: whole input rows are read by every block of a stream while block 0 stores -> no output on an input
    if (n.hp) {
        const ggml_tensor * a    = n.hp->src[0];
        const ggml_tensor * res  = n.hp->src[1];
        const ggml_tensor * post = n.gate_in != nullptr ? n.gate_in->src[0] : n.gate_out->src[0]->src[0];
        const int whyf = x != n.hp || n.hp->src[3] != nullptr ? 1 :
            !hcm_aligned(a) || !hcm_aligned(res) || post->type != GGML_TYPE_F32 ? 2 :
            a->ne[0] != HCM_N || a->ne[1] != T || a->ne[2] != 1 || !ggml_are_same_shape(res, n.hp) ? 3 :
            post->ne[0] != HCM_HC || post->ne[1] != T ? 4 : 0;
        if (whyf) {
            GGML_CUDA_HC_REFUSE("hc_mix: hc_post check %d\n", whyf);
            return false;
        }
        for (const ggml_tensor * in : { a, res, post }) {
            if (hcm_overlap(n.hp, in) || hcm_overlap(n.mul, in)) {
                GGML_CUDA_HC_REFUSE("hc_mix: an output overlaps the input %s\n", in == a ? "a" : in == res ? "residual" : "post");
                return false;
            }
        }
        if (hcm_overlap(n.hp, n.mul)) {
            GGML_CUDA_HC_REFUSE("hc_mix: R' overlaps the norm output\n");
            return false;
        }
        A.a    = (const float *) a->data;
        A.res  = (const float *) res->data;
        A.post = (const float *) post->data;
        A.out  = (float *) n.hp->data;
        A.sa1  = a->nb[1]/sizeof(float);
        A.sr1  = res->nb[1]/sizeof(float);
        A.sr2  = res->nb[2]/sizeof(float);
        A.sp0  = post->nb[0]/sizeof(float);
        A.sp1  = post->nb[1]/sizeof(float);
        A.so1  = n.hp->nb[1]/sizeof(float);
        A.so2  = n.hp->nb[2]/sizeof(float);
        A.gin  = n.gate_in != nullptr ? ggml_get_op_params_f32(n.gate_in, 0) : 1.0f;
        A.gout = ggml_get_op_params_f32(n.gate_out, 0);
    } else {
        if (hcm_overlap(n.mul, x)) {
            GGML_CUDA_HC_REFUSE("hc_mix: the norm output overlaps its input\n");
            return false;
        }
        A.x   = (const float *) x->data;
        A.sx1 = x->nb[1]/sizeof(float);
        A.sx2 = x->nb[2]/sizeof(float);
    }
    // the second launch reads the partials (ours) and the norm output; R' (hp) and the SCALE output stay live behind it
    const ggml_tensor * rp = n.hp ? n.hp : x;
    if (hcm_overlap(n.hc_pre, n.mul) || hcm_overlap(n.scale, n.mul) || hcm_overlap(n.hc_pre, n.scale) ||
            hcm_overlap(n.hc_pre, rp) || hcm_overlap(n.scale, rp)) {
        GGML_CUDA_HC_REFUSE("hc_mix: an output of the second launch overlaps a live tensor\n");
        return false;
    }
    ggml_cuda_pool_alloc<float> part(ctx.pool(), HCM_HC*T*M);
    A.part = part.get();
    cudaStream_t stream = ctx.stream();
    switch (T) {
        case 1:  hcm_launch<1>(A, n.hp != nullptr, n, stream); break;
        case 2:  hcm_launch<2>(A, n.hp != nullptr, n, stream); break;
        case 3:  hcm_launch<3>(A, n.hp != nullptr, n, stream); break;
        case 4:  hcm_launch<4>(A, n.hp != nullptr, n, stream); break;
        default: hcm_launch<5>(A, n.hp != nullptr, n, stream); break;
    }
    return true;
}
