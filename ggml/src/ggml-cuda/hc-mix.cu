// p100-series: the qwen4exp hyper-connection mixer in two launches on GP100 (sm_60), 1..5 tokens.
//
// Before: hc_post + norm + gamma + activation prep | down_inject matvec | scale + silu + up matvec + collapse = three launches whose
// down matvec walks all hc streams (K = hc * n_embd = 8192) from global memory. Here the down matvec is cut by STREAM instead:
//   A  block (row group x, stream y) makes its stream's normalised row in shared memory (the same bits as the norm launch it replaces)
//      and dots its rows over the stream's n_embd columns only -> one partial sum per (stream, token, row)
//   B  adds the hc partials in order, then scale, silu, up matvec and the sigmoid collapse; a thread serves one 32-weight block of
//      its column in all 4 streams
// The stream split and the column grouping follow Megla123/Scream-P100 engine-q4e (k_hcA / k_hcB, MIT). Both matvecs accumulate in
// fp32 from fp32 activations (no per-launch fp16 / int8 activation prep), so they are closer to the exact product than the fp16
// (one token) and 8-bit (2..8 tokens) paths they replace, and a token's result does not depend on how many tokens share the batch.
// Idea-from: Megla123 (Scream-P100 engine-q4e)

#include "hc-mix.cuh"
#include "unary.cuh"

#include <cstdint>

typedef block_q8_0 hcm_block;
static_assert(sizeof(hcm_block) == 34, "block_q8_0 is 34 bytes");

static constexpr int HCM_HC     = 4;      // streams
static constexpr int HCM_N      = 2048;   // n_embd
static constexpr int HCM_LO     = 256;    // low rank = K of the up matrix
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

// Shared-memory rows carry 4 spare floats after every 32: the lanes of a warp read 32 floats apart, which without them is one and the
// same bank for all 32 lanes (the 64-byte stride of fp16 activations is two) and made the first version of these kernels serialise.
static constexpr int HCM_PAD = 36;
static __device__ __forceinline__ int hcm_at(const int i) { return i + 4*(i / 32); }

// the block at p (2-byte aligned) from three 16-byte loads
struct hcm_raw { uint4 v[3]; int off; };

static __device__ __forceinline__ hcm_raw hcm_load(const hcm_block * p) {
    const uint4 * a = (const uint4 *) ((uintptr_t) p & ~(uintptr_t) 15);
    hcm_raw r;
    r.v[0] = __ldg(a); r.v[1] = __ldg(a + 1); r.v[2] = __ldg(a + 2);
    r.off  = (int) ((uintptr_t) p & 15);   // 0, 2 .. 14: the 34 bytes end inside the third load
    return r;
}

// -> the fp16 scale and the 8 words of 4 weights, biased by +128
static __device__ __forceinline__ float hcm_words(const hcm_raw & r, uint32_t * q) {
    uint32_t w[12] = { r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w, r.v[1].x, r.v[1].y, r.v[1].z, r.v[1].w, r.v[2].x, r.v[2].y, r.v[2].z, r.v[2].w };
#pragma unroll
    for (int i = 0; i < 10; i++) {
        w[i] = (r.off & 8) ? w[i + 2] : w[i];
    }
#pragma unroll
    for (int i = 0; i < 9; i++) {
        w[i] = (r.off & 4) ? w[i + 1] : w[i];
    }
    const bool h = (r.off & 2) != 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        q[k] = (h ? w[k + 1] : __funnelshift_r(w[k], w[k + 1], 16)) ^ 0x80808080u;
    }
    return __half2float(__ushort_as_half((unsigned short) ((h ? w[0] >> 16 : w[0]) & 0xFFFF)));
}

// 4 biased weights -> float, exact: the byte in the mantissa of 2^23, then minus 2^23 + 128
static __device__ __forceinline__ float4 hcm_f4(const uint32_t q) {
    constexpr float B = 8388608.0f + 128.0f;
    return make_float4(__int_as_float(__byte_perm(q, 0x4B000000u, 0x7650)) - B, __int_as_float(__byte_perm(q, 0x4B000000u, 0x7651)) - B,
                       __int_as_float(__byte_perm(q, 0x4B000000u, 0x7652)) - B, __int_as_float(__byte_perm(q, 0x4B000000u, 0x7653)) - B);
}

// ---- A: WPB warps, one row of the down matrix each ----
template <int T, bool FOLD, int WPB>
static __global__ void __launch_bounds__(WPB * 32) hc_mix_down(const hcm_args A) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int N4  = HCM_N / 4;                       // float4 per row
    constexpr int BSZ = WPB * 32;
    constexpr int NI  = (T*N4 + BSZ - 1) / BSZ;          // float4 of the T rows per thread
    constexpr int XP  = HCM_NB * HCM_PAD;                // one padded row
    __shared__ __align__(16) float xs[T * XP];
    __shared__ float wsum[T][N4 / 32];
    __shared__ float scale[T];
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int c    = blockIdx.y;
    const int r    = blockIdx.x * WPB + warp;

    float4 x[NI], g[NI];
#pragma unroll
    for (int k = 0; k < NI; k++) {
        const int j = tid + k*BSZ, t = j / N4, i = j % N4;
        if (j < T*N4) {
            if constexpr (FOLD) {   // hc_post_fold_gate (norm.cu)
                const float  gp = A.gout * (1.0f / (1.0f + expf(-(A.gin * A.post[c*A.sp0 + t*A.sp1]))));
                const float4 av = ((const float4 *) (A.a + t*A.sa1))[i];
                const float4 rv = ((const float4 *) (A.res + c*A.sr1 + t*A.sr2))[i];
                x[k] = make_float4(__fmaf_rn(gp, av.x, rv.x), __fmaf_rn(gp, av.y, rv.y), __fmaf_rn(gp, av.z, rv.z), __fmaf_rn(gp, av.w, rv.w));
            } else {
                x[k] = ((const float4 *) (A.x + c*A.sx1 + t*A.sx2))[i];
            }
            g[k] = ((const float4 *) (A.w + c*A.sw1))[i];
        } else {
            x[k] = g[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    // the sum of squares in rms_norm's order (a thread per float4, N4 threads: warps first, then the 16 warp sums), so the norm, its
    // product with gamma and R' are the same bits as before
#pragma unroll
    for (int k = 0; k < NI; k++) {
        const int j = warp*32 + k*BSZ;
        float v = 0.0f;
        v += x[k].x*x[k].x + x[k].y*x[k].y + x[k].z*x[k].z + x[k].w*x[k].w;
        v = warp_reduce_sum(v);
        if (lane == 0 && j < T*N4) {
            wsum[j / N4][(j % N4) / 32] = v;
        }
    }
    __syncthreads();
    if (warp < T) {
        const float v = warp_reduce_sum(lane < N4 / 32 ? wsum[warp][lane] : 0.0f);
        if (lane == 0) {
            scale[warp] = rsqrtf(v / HCM_N + A.eps);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NI; k++) {
        const int j = tid + k*BSZ, t = j / N4, i = j % N4;
        if (j < T*N4) {
            const float sc = scale[t];
            float4 y = make_float4(sc*x[k].x, sc*x[k].y, sc*x[k].z, sc*x[k].w);
            y.x *= g[k].x; y.y *= g[k].y; y.z *= g[k].z; y.w *= g[k].w;
            *(float4 *) (xs + t*XP + hcm_at(4*i)) = y;
            if (blockIdx.x == 0) {   // every block of the stream holds the row: the first one stores it
                ((float4 *) (A.xn + ((int64_t) t*HCM_HC + c)*HCM_N))[i] = y;
                if constexpr (FOLD) {
                    ((float4 *) (A.out + c*A.so1 + t*A.so2))[i] = x[k];
                }
            }
        }
    }
    __syncthreads();
    if (r >= A.M) {
        return;
    }
    const hcm_block * row = A.W + (int64_t) r*A.stride_row + c*HCM_NB + lane;
    hcm_raw v[2];   // lane l: blocks l and l + 32 of the stream's 64, loaded together
    v[0] = hcm_load(row);
    v[1] = hcm_load(row + 32);
    float sum[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        sum[t] = 0.0f;
    }
#pragma unroll
    for (int b = 0; b < 2; b++) {
        uint32_t q[8];
        const float d = hcm_words(v[b], q);
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; t++) {
            acc[t] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const float4 f = hcm_f4(q[k]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4 y = *(const float4 *) (xs + t*XP + (b*32 + lane)*HCM_PAD + 4*k);
                acc[t] = fmaf(f.x, y.x, acc[t]); acc[t] = fmaf(f.y, y.y, acc[t]);
                acc[t] = fmaf(f.z, y.z, acc[t]); acc[t] = fmaf(f.w, y.w, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            sum[t] = fmaf(d, acc[t], sum[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float s = warp_reduce_sum(sum[t]);
        if (lane == 0) {
            A.part[(c*T + t)*A.M + r] = s;
        }
    }
#else
    GGML_UNUSED_VARS(A);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// ---- B: 4 warps of 4 columns; lane = (column in the warp, block of the row), one row per stream ----
template <int T>
static __global__ void __launch_bounds__(128) hc_mix_up(const float * __restrict__ part, const int M, const float scale_lo,
        const float bias_lo, float * __restrict__ scaled_out, const hcm_block * __restrict__ W, const int stride_row,
        const float * __restrict__ xn, float * __restrict__ dst, const float pre_scale) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int NB = HCM_LO / 32;
    constexpr int LP = NB * HCM_PAD;
    __shared__ __align__(16) float lo[T * LP];
    const int tid = threadIdx.x;
    const int pb  = tid % NB;
    const int e   = blockIdx.x*16 + tid / NB;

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
#pragma unroll
    for (int k = 0; k < (T*HCM_LO) / 128; k++) {
        const int i = tid + k*128, t = i / HCM_LO, j = i % HCM_LO;
        lo[t*LP + hcm_at(j)] = ggml_cuda_op_silu_single(scale_lo * raw(t, j) + bias_lo);
    }
    hcm_raw v[HCM_HC];
#pragma unroll
    for (int s = 0; s < HCM_HC; s++) {
        v[s] = hcm_load(W + (int64_t) (e + s*HCM_N)*stride_row + pb);
    }
    __syncthreads();

    float p[HCM_HC][T];
#pragma unroll
    for (int s = 0; s < HCM_HC; s++) {
        uint32_t q[8];
        const float d = hcm_words(v[s], q);
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; t++) {
            acc[t] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const float4 f = hcm_f4(q[k]);
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4 y = *(const float4 *) (lo + t*LP + pb*HCM_PAD + 4*k);
                acc[t] = fmaf(f.x, y.x, acc[t]); acc[t] = fmaf(f.y, y.y, acc[t]);
                acc[t] = fmaf(f.z, y.z, acc[t]); acc[t] = fmaf(f.w, y.w, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            p[s][t] = d * acc[t];
#pragma unroll
            for (int o = 1; o < NB; o <<= 1) {
                p[s][t] += __shfl_xor_sync(0xFFFFFFFF, p[s][t], o);
            }
        }
    }
    if (pb != 0) {
        return;
    }
#pragma unroll
    for (int t = 0; t < T; t++) {   // dsv4_hc_pre_f32<gated>
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < HCM_HC; s++) {
            const float wv = 1.0f / (1.0f + expf(-p[s][t]));
            acc += xn[((int64_t) t*HCM_HC + s)*HCM_N + e] * wv;
        }
        dst[(int64_t) t*HCM_N + e] = pre_scale * acc;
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

static int hcm_wpb() {   // warps per block of the first launch: 8, 16 or 32 (default)
    static const int n = [] { const char * e = getenv("GGML_CUDA_HC_MIX_WPB"); const int v = e ? atoi(e) : 32; return v == 8 || v == 16 ? v : 32; }();
    return n;
}

template <int T>
static void hcm_launch(const hcm_args & A, const bool fold, const ggml_cuda_hc_mix_nodes & n, cudaStream_t stream) {
    const int wpb = hcm_wpb();
    auto ka = wpb == 32 ? (fold ? hc_mix_down<T, true, 32> : hc_mix_down<T, false, 32>)
            : wpb == 16 ? (fold ? hc_mix_down<T, true, 16> : hc_mix_down<T, false, 16>)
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
