// GP100 (sm_60) fp16 matrix-vector path at batch size 1 (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, IQ4_NL).
//
// sm_60 has no __dp4a: the generic MMVQ emulates every int8 dot with four scalar multiplies and is
// instruction-issue bound at ~45% of HBM2 bandwidth. GP100 does have full-rate half2 FMA, so here:
//   - activations are converted once to fp16, pre-scaled per 32-block by a power of two so that
//     max|y| < 2^15 (no overflow possible), with the exact fp32 block sum kept for the min term;
//   - weights are unpacked with byte permutes straight into SUBNORMAL half bit patterns, i.e. the
//     value q * 2^-24, which is exact and needs no magic-number subtraction; HFMA2 on sm_60 handles
//     subnormal operands at full rate;
//   - products accumulate in fp16 over one sub-block (16 terms per lane, bounded below 1.0), then
//     are flushed to fp32 with the sub-block scale.
// The result is ~10x closer to an fp64 reference than the q8_1 path it replaces (activation
// quantization to 8 bits dominates that path's error).
//
// Device code is compiled for sm_60 only, so every other architecture's SASS is unchanged.

#include "mmvq-gp100.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdio>
#include <vector>


// Raw PRMT, default mode: selector bit 3 means sign-replicate. __byte_perm promises to ignore that bit,
// so the compiler masks every selector with 0x7777; the IQ4_XS lookup below never needs the mask.
static __device__ __forceinline__ uint32_t gp100_prmt(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ float gp100_byte_f(const uint32_t w, const int sel) {
    // byte `sel` of w -> float, exact: place it in the mantissa of 2^23 and subtract 2^23
    return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7650 | sel)) - 8388608.f;
}

// x (f32, K) -> y (f16, K) with y = x * 2^k per 32-block, max|y| < 2^15;
// ys[b] = {2^(24-k), sum of the block's x}: 2^24 undoes the subnormal weight encoding;
// s16[2b + h] = sum of the block's 16-element half h (Q6_K sub-blocks are 16 wide).
static __global__ void gp100_prep_act(const float * __restrict__ x, half * __restrict__ y, float2 * __restrict__ ys,
                                      float * __restrict__ s16, const int nblocks, const int nb32 = 1 << 30, const int64_t stride_col = 0) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= nblocks) {
        return;
    }
    // column b / nb32 of src1 (stride_col floats apart), written contiguously: y is [ncols][K]
    const float v = x[(int64_t) (b / nb32) * stride_col + (b % nb32) * 32 + l];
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
        frexpf(a, &e); // a in [2^(e-1), 2^e)
    }
    const int k = 15 - e;
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, y, ys, s16, nblocks, nb32, stride_col);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Warp-reduce the RT row sums and store. With GLU the kernel ran rows [0,R) of ffn_up and [R,2R) of ffn_gate
// for the same outputs, and stores swiglu = silu(gate) * up (same formula as the unfused GLU op).
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_store(float * sum, float * __restrict__ dst, const int row0, const int nrows, const int lane) {
    constexpr int RT = GLU ? 2*R : R;
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
        }
    }
}

// Same, but the block's four warps each summed a different slice of K, so their sums are combined through
// shared memory before the store. For short matrices one warp per row over the whole K is a latency chain:
// a 24-row ssm_alpha at K=5120 walks 160 weight blocks serially, and the generic kernel beat us there.
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_store_ksplit(float * sum, float * __restrict__ dst, const int row0,
                                                          const int nrows, const int lane, const int warp) {
    constexpr int RT = GLU ? 2*R : R;
    __shared__ float red[4][RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
        if (lane == 0) {
            red[warp][r] = sum[r];
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = red[0][r] + red[1][r] + red[2][r] + red[3][r];
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
        }
    }
}

// One warp computes R rows. Within a warp, 4 groups of 8 threads each take one super-block per
// iteration; thread t of a group owns sub-blocks 2*(t/2) and 2*(t/2)+1, positions 16*(t%2)..+15.
// Q4_K and Q5_K share the super-block header (d, dmin, 12 bytes of 6-bit scales/mins) and the low-nibble
// layout; Q5_K adds 32 bytes of high bits between the header and the nibbles.
template <ggml_type type> struct gp100_kq;
template <> struct gp100_kq<GGML_TYPE_Q4_K> { typedef block_q4_K block; static constexpr int qs_u4 = 1; static constexpr bool has_qh = false; };
template <> struct gp100_kq<GGML_TYPE_Q5_K> { typedef block_q5_K block; static constexpr int qs_u4 = 3; static constexpr bool has_qh = true;  };

// The body is a device function so the MUL_MAT_ID kernel below can run it on one expert's matrices.
// GS = groups of 8 lanes per row set (4: the whole warp walks K for R rows). For short K (MoE ffn_down: K = 512 = 2
// super-blocks) groups 2 and 3 would idle, so GS = 2 gives the warp two row sets of R rows, each walked by 16 lanes.
template <ggml_type type, int R, bool GLU, int GS = 4>
static __device__ __forceinline__ void gp100_mmvq_kq_impl(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int bx0 = 0) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    static_assert(GS == 4 || GS == 2 || GS == 1, "GS must divide 4");
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    typedef typename gp100_kq<type>::block block;
    constexpr int U4_PER_BLOCK = sizeof(block) / sizeof(uint4); // q4_K 9, q5_K 11
    static_assert(sizeof(block) % sizeof(uint4) == 0, "block must be a whole number of uint4");

    const int lane = threadIdx.x % WARP_SIZE;
    // bx0: the first block of this matrix in a multi-matrix launch (gp100_mmvq_multi), 0 otherwise
    const int row0 = (((blockIdx.x - bx0) * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * (4 / GS) + (GS == 4 ? 0 : lane / (8 * GS))) * R;
    const int g  = GS == 4 ? lane / 8 : (lane / 8) % GS;
    const int t  = lane % 8;
    const int jj = t / 2;
    const int hf = t % 2;

    const uint4 * base[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const block * W = (const block *) ((GLU && r >= R) ? vG : vW);
        const int row = min(row0 + r % R, nrows - 1); // clamp: out-of-range rows are computed but not stored
        base[r] = (const uint4 *) (W + (int64_t) row * stride_row + g);
    }

    // per-thread 6-bit scale decode: sub-blocks j<4: sc = A&63, m = B&63;
    // j>=4: sc = (C&0xF)|((A>>6)<<4), m = (C>>4)|((B>>6)<<4)   (A,B,C = scales[0..3], [4..7], [8..11])
    const bool     hi_sc = jj >= 2;
    const uint32_t mA = hi_sc ? 0u : 0x3F3F3F3Fu;
    const uint32_t mC = hi_sc ? 0x0F0F0F0Fu : 0u;
    const uint32_t mS = hi_sc ? 0x30303030u : 0u;
    const uint32_t mH = hf ? 0u : ~0u; // the two halves of a sub-block share its min: add it once
    const int      bsel = 2 * (jj & 1);

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int sb = g; sb < nsb; sb += GS) {
        uint4 hd[RT], qh[RT], qs[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint4 * p = base[r] + (sb - g) * U4_PER_BLOCK;
            hd[r] = __ldg(p);                                  // d, dmin, scales[12]
            qh[r] = gp100_kq<type>::has_qh ? __ldg(p + 1 + hf) : make_uint4(0, 0, 0, 0); // q5_K high bits, positions 16*hf..
            qs[r] = __ldg(p + gp100_kq<type>::qs_u4 + t);      // low nibbles of sub-blocks 2jj (lo) and 2jj+1 (hi)
        }
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 64 * jj + 16 * hf);
        const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 4), __ldg(yp + 5)};
        const float4 sc4 = __ldg((const float4 *) (ys + sb * 8 + 2 * jj)); // {rescale_lo, sum_lo, rescale_hi, sum_hi}
        const half2 * YL = (const half2 *) &yv[0];
        const half2 * YH = (const half2 *) &yv[2];

#pragma unroll
        for (int r = 0; r < RT; r++) {
            half2 al = __float2half2_rn(0.0f);
            half2 ah = al;
            const uint32_t qsw[4] = {qs[r].x, qs[r].y, qs[r].z, qs[r].w};
            const uint32_t qhw[4] = {qh[r].x, qh[r].y, qh[r].z, qh[r].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t w   = qsw[k];
                const uint32_t q   = qhw[k] >> (2 * jj);
                uint32_t vlo = w & 0x0F0F0F0Fu;          // one value per byte
                uint32_t vhi = (w >> 4) & 0x0F0F0F0Fu;
                if constexpr (gp100_kq<type>::has_qh) {  // q5_K: 5th bit
                    vlo |= (q & 0x01010101u) << 4;
                    vhi |= (q & 0x02020202u) << 3;
                }
                const uint32_t l0 = __byte_perm(vlo, 0, 0x4140); // bytes 0,1 -> two subnormal halves
                const uint32_t l1 = __byte_perm(vlo, 0, 0x4342); // bytes 2,3
                const uint32_t h0 = __byte_perm(vhi, 0, 0x4140);
                const uint32_t h1 = __byte_perm(vhi, 0, 0x4342);
                al = __hfma2(*(const half2 *) &l0, YL[2*k + 0], al);
                al = __hfma2(*(const half2 *) &l1, YL[2*k + 1], al);
                ah = __hfma2(*(const half2 *) &h0, YH[2*k + 0], ah);
                ah = __hfma2(*(const half2 *) &h1, YH[2*k + 1], ah);
            }
            const uint32_t A = hd[r].y;
            const uint32_t B = hd[r].z;
            const uint32_t C = hd[r].w;
            const uint32_t scw = (A & mA) | ( C       & mC) | ((A >> 2) & mS);
            const uint32_t mw  = ((B & mA) | ((C >> 4) & mC) | ((B >> 2) & mS)) & mH;
            const float2   dm  = __half22float2(*(const half2 *) &hd[r].x);
            const float    sl  = __half2float(__hadd(__low2half(al), __high2half(al)));
            const float    sh  = __half2float(__hadd(__low2half(ah), __high2half(ah)));
            sum[r] += dm.x * fmaf(gp100_byte_f(scw, bsel) * sc4.x, sl, gp100_byte_f(scw, bsel + 1) * sc4.z * sh)
                    - dm.y * fmaf(gp100_byte_f(mw,  bsel),  sc4.y,     gp100_byte_f(mw,  bsel + 1) * sc4.w);
        }
    }

    if constexpr (GS == 4) {
        gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
    } else { // reduce within each row set's 8*GS lanes
#pragma unroll
        for (int r = 0; r < RT; r++) {
#pragma unroll
            for (int o = 4 * GS; o > 0; o >>= 1) {
                sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (lane % (8 * GS) == 0 && row0 + r < nrows) {
                dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, dst, nrows, nsb, stride_row, bx0);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <ggml_type type, int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
    GGML_UNUSED(s16);
    gp100_mmvq_kq_impl<type, R, GLU>(vW, vG, y, ys, dst, nrows, nsb, stride_row);
}

// MUL_MAT_ID, one token: blockIdx.y is the expert slot. Slot e multiplies expert ids[e] (src0 plane, nb02 bytes apart)
// with activation column e % ncols_y (1 = the same input for every expert, as for ffn_up/ffn_gate) and writes dst
// column e. Same weight path as the dense kernel, so an expert matrix costs what a dense matrix of its size does.
// p100-series (MT, 2..8 tokens: speculative verify batches, --parallel decode): blockIdx.y = token * n_used + slot; token tk reads
// ids column tk (mt.ids_s1 apart), activation columns tk * ncols_y + (slot % ncols_y) of the flattened prep, and writes dst plane tk
// (mt.dst_s2 apart). Each (token, slot) pair is exactly the one-token computation, so a T-token batch costs T one-token launches'
// work in one launch and every token's result is bit-identical to running it alone through MT = false.
struct gp100_id_mt {
    int     n_used;
    int     ids_s1;
    int64_t dst_s2;
};

template <ggml_type type, int R, bool GLU, int GS, bool MT = false>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq_id(
        const char * __restrict__ vW, const char * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int32_t * __restrict__ ids, const int nrows, const int nsb, const int stride_row,
        const int64_t nb02, const int ncols_y, const int64_t stride_dst, const gp100_id_mt mt) {
    int e = blockIdx.y, tk = 0;
    if constexpr (MT) {
        tk  = blockIdx.y / mt.n_used;
        e   = blockIdx.y - tk * mt.n_used;
        ids += tk * mt.ids_s1;
        dst += tk * mt.dst_s2;
    }
    if (ids[e] < 0) { // skipped slot (id -1, #33618): its dst column is zero; block x = 0 writes it, no weight is read
        if (blockIdx.x == 0) {
            for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                dst[e * stride_dst + i] = 0.0f;
            }
        }
        return;
    }
    const int64_t off = (int64_t) ids[e] * nb02;
    const int     c   = e % ncols_y + tk * ncols_y;
    const int     K   = nsb * QK_K;
    gp100_mmvq_kq_impl<type, R, GLU, GS>(vW + off, GLU ? vG + off : nullptr, y + (int64_t) c * K, ys + (int64_t) c * (K / 32),
                                     dst + e * stride_dst, nrows, nsb, stride_row);
}

// Q4_K/Q5_K with 2..8 columns (speculative-decoding verification, small batches). Same weight path as the
// single-column kernel; each unpacked half2 of weights is FMA'd against every column, so the unpack cost -
// the expensive part on GP100 - is paid once per weight, not once per column. Kept separate from gp100_mmvq_kq
// on purpose: that one's load schedule is tuned in situ (see the note there).
template <ggml_type type, int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    // v2: R rows stay in flight like the single-column kernel; each row's 32 weights per thread are unpacked
    // ONCE into 16 half2 registers, then every column is FMA'd against them. Column activations are re-read
    // per row through the read-only cache (all rows and warps of a block read the same addresses), so the
    // register cost of a column is 16, not 16 x R.
    typedef typename gp100_kq<type>::block block;
    constexpr int U4 = sizeof(block) / sizeof(uint4);
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8, t = lane % 8, jj = t / 2, hf = t % 2;

    const uint4 * base[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        base[r] = (const uint4 *) ((const block *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row + g);
    }
    const bool     hiS = jj >= 2;
    const uint32_t mA = hiS ? 0u : 0x3F3F3F3Fu, mC = hiS ? 0x0F0F0F0Fu : 0u, mS = hiS ? 0x30303030u : 0u;
    const int      bsel = 2 * (jj & 1);
    const uint32_t mH = hf ? 0u : ~0u;

    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint4 hd[R], qh[R], qs[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 * p = base[r] + (sb - g) * U4;
            hd[r] = __ldg(p);
            qh[r] = gp100_kq<type>::has_qh ? __ldg(p + 1 + hf) : make_uint4(0, 0, 0, 0);
            qs[r] = __ldg(p + gp100_kq<type>::qs_u4 + t);
        }
        const int yoff = sb * 256 + 64 * jj + 16 * hf;
        const int soff = sb * 8 + 2 * jj;
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint32_t wl[8], wh[8]; // this row's 32 weights as subnormal half2: lo sub-block, hi sub-block
            const uint32_t qsw[4] = {qs[r].x, qs[r].y, qs[r].z, qs[r].w};
            const uint32_t qhw[4] = {qh[r].x, qh[r].y, qh[r].z, qh[r].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t w = qsw[k], q = qhw[k] >> (2 * jj);
                uint32_t vlo = w & 0x0F0F0F0Fu, vhi = (w >> 4) & 0x0F0F0F0Fu;
                if constexpr (gp100_kq<type>::has_qh) {
                    vlo |= (q & 0x01010101u) << 4;
                    vhi |= (q & 0x02020202u) << 3;
                }
                wl[2*k] = __byte_perm(vlo, 0, 0x4140); wl[2*k + 1] = __byte_perm(vlo, 0, 0x4342);
                wh[2*k] = __byte_perm(vhi, 0, 0x4140); wh[2*k + 1] = __byte_perm(vhi, 0, 0x4342);
            }
            const uint32_t A = hd[r].y, B = hd[r].z, C = hd[r].w;
            const uint32_t scw = (A & mA) | (C & mC) | ((A >> 2) & mS);
            const uint32_t mw  = ((B & mA) | ((C >> 4) & mC) | ((B >> 2) & mS)) & mH;
            const float2 dm  = __half22float2(*(const half2 *) &hd[r].x);
            const float  sc0 = dm.x * gp100_byte_f(scw, bsel), sc1 = dm.x * gp100_byte_f(scw, bsel + 1);
            const float  m0  = dm.y * gp100_byte_f(mw,  bsel), m1  = dm.y * gp100_byte_f(mw,  bsel + 1);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + yoff);
                const uint4 y0 = __ldg(yp), y1 = __ldg(yp + 1), y2 = __ldg(yp + 4), y3 = __ldg(yp + 5);
                const float4 s4 = __ldg((const float4 *) (ys + (int64_t) c * (K / 32) + soff));
                const half2 * YL0 = (const half2 *) &y0; const half2 * YL1 = (const half2 *) &y1;
                const half2 * YH0 = (const half2 *) &y2; const half2 * YH1 = (const half2 *) &y3;
                half2 al = __float2half2_rn(0.0f), ah = al;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    al = __hfma2(*(const half2 *) &wl[k],     YL0[k], al);
                    al = __hfma2(*(const half2 *) &wl[4 + k], YL1[k], al);
                    ah = __hfma2(*(const half2 *) &wh[k],     YH0[k], ah);
                    ah = __hfma2(*(const half2 *) &wh[4 + k], YH1[k], ah);
                }
                const float sl = __half2float(__hadd(__low2half(al), __high2half(al)));
                const float sh = __half2float(__hadd(__low2half(ah), __high2half(ah)));
                sum[r][c] += fmaf(sc0 * s4.x, sl, sc1 * s4.z * sh) - fmaf(m0, s4.y, m1 * s4.w);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// IQ4_XS: 8 sub-blocks of 32 with 6-bit scales, values from the 16-entry non-linear kvalues_iq4nl table.
// Thread t of a group owns sub-block t: qs[16t..16t+15], low nibbles = weights 0..15, high = 16..31.
// The table is stored +128 (all entries 1..241, so they fit an unsigned byte and a subnormal half);
// the 128 * sum(x) it adds is removed exactly in fp32 with the prep kernel's block sum.
// A 136-byte block is only 8-byte aligned, so it is loaded as uint2.
template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_iq4_xs(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    GGML_UNUSED(s16);
    constexpr int U2_PER_BLOCK = sizeof(block_iq4_xs) / sizeof(uint2); // 17
    static_assert(sizeof(block_iq4_xs) % sizeof(uint2) == 0, "iq4_xs block must be a whole number of uint2");
    // kvalues_iq4nl + 128, little-endian bytes
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8;
    const int t = lane % 8;

    const uint2 * base[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const int row = min(row0 + r % R, nrows - 1);
        base[r] = (const uint2 *) ((const block_iq4_xs *) ((GLU && r >= R) ? vG : vW) + (int64_t) row * stride_row + g);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint2 hd[RT], q0[RT], q1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint2 * p = base[r] + (sb - g) * U2_PER_BLOCK;
            hd[r] = __ldg(p);             // d | scales_h << 16, scales_l[4]
            q0[r] = __ldg(p + 1 + 2 * t); // qs[16t .. 16t+7]
            q1[r] = __ldg(p + 2 + 2 * t); // qs[16t+8 .. 16t+15]
        }
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 32 * t);
        const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
        const float2 sc = __ldg(ys + sb * 8 + t); // {rescale, sum}
        const half2 * YL = (const half2 *) &yv[0]; // weights 0..15 of the sub-block
        const half2 * YH = (const half2 *) &yv[2]; // weights 16..31

#pragma unroll
        for (int r = 0; r < RT; r++) {
            half2 acc = __float2half2_rn(0.0f);
            const uint32_t qw[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                // nibbles of qw: [w(4k) lo, w(16+4k) hi, w(4k+1), w(17+4k), w(4k+2), w(18+4k), w(4k+3), w(19+4k)]
                const uint32_t q  = qw[k];
                // low-table lookups use q as is (indices >= 8 come out sign-replicated and are discarded by
                // the select); high-table lookups use q ^ 0x88888888, so bit 3 is clear exactly where needed
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u; // pick upper table half where bit 3 is set
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                const uint32_t a = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                const uint32_t b = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                const uint32_t c = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                const uint32_t d = __byte_perm(v1, 0, 0x4341); // w(18+4k), w(19+4k)
                acc = __hfma2(*(const half2 *) &a, YL[2*k + 0], acc);
                acc = __hfma2(*(const half2 *) &b, YL[2*k + 1], acc);
                acc = __hfma2(*(const half2 *) &c, YH[2*k + 0], acc);
                acc = __hfma2(*(const half2 *) &d, YH[2*k + 1], acc);
            }
            const int   ls = ((hd[r].y >> (4 * t)) & 0xF) | (((hd[r].x >> (16 + 2 * t)) & 3) << 4);
            const float dl = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
            const float s  = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            sum[r] += dl * fmaf(s, sc.x, -128.0f * sc.y);
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// IQ4_XS with 2..8 columns: the table lookup is done once per weight word and FMA'd against every column.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_iq4_xs_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int U2 = sizeof(block_iq4_xs) / sizeof(uint2); // 17
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8;
    const int t = lane % 8;

    const uint2 * base[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        base[r] = (const uint2 *) ((const block_iq4_xs *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row + g);
    }
    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint2 hd[R], q0[R], q1[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint2 * p = base[r] + (sb - g) * U2;
            hd[r] = __ldg(p);
            q0[r] = __ldg(p + 1 + 2 * t);
            q1[r] = __ldg(p + 2 + 2 * t);
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint32_t wv[16]; // this row's 32 weights (table value + 128) as subnormal half2, in y order
            const uint32_t qw[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t q  = qw[k];
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                wv[2*k]         = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                wv[2*k + 1]     = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                wv[8 + 2*k]     = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                wv[8 + 2*k + 1] = __byte_perm(v1, 0, 0x4341);
            }
            const int   ls = ((hd[r].y >> (4 * t)) & 0xF) | (((hd[r].x >> (16 + 2 * t)) & 3) << 4);
            const float dl = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + sb * 256 + 32 * t);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
                const float2 sc = __ldg(ys + (int64_t) c * (K / 32) + sb * 8 + t);
                const half2 * Y = (const half2 *) yv;
                half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    acc = __hfma2(*(const half2 *) &wv[i], Y[i], acc);
                }
                const float sv = __half2float(__hadd(__low2half(acc), __high2half(acc)));
                sum[r][c] += dl * fmaf(sv, sc.x, -128.0f * sc.y);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// int8 byte `sel` of w -> float, exact and full rate (no I2F): 2^23 + (b ^ 0x80) - (2^23 + 128)
static __device__ __forceinline__ float gp100_s8_f(const uint32_t w, const int sel) {
    return __int_as_float(__byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7650 | sel)) - 8388736.f;
}

// Q6_K: 210-byte blocks are only 2-byte aligned, so 32-bit loads straight from global memory are both
// scattered and many (13 per thread per block: 329 GB/s). Instead, a warp's 4 consecutive blocks of a row
// (840 contiguous bytes) are staged with coalesced 16-byte loads into a per-warp shared buffer, and each
// thread reads its 8-byte chunks from there with a funnel shift (8704x5120: 380 GB/s vs 246 generic).
// Thread t of a group owns half n = t/4 and positions l = 8*(t%4)..+7 of all four 32-runs of that half,
// i.e. 8 weights of each of 4 sixteen-wide sub-blocks. q (0..63) is used as a subnormal half; the -32
// offset is removed in fp32 with the per-16 sums, once per sub-block by the even thread of each pair.
// GS as in gp100_mmvq_kq_impl: GS = 2 splits the warp into two row sets of R rows (16 lanes, 2 super-blocks per iteration
// each), so short-K experts (ffn_down, K = 512 = 2 super-blocks) keep all 32 lanes busy.
// DIRECT: no staging; every lane reads its 34 bytes of the block straight from global memory with 4-byte loads. The
// MUL_MAT_ID launcher uses GS = 2 + DIRECT for short K and the staged GS = 4 form elsewhere.
// GS = 1 (+ DIRECT): four row sets of 8 lanes, for K = ONE super-block (Qwen4's routed ffn_down under -sm tensor: 512 / 2 cards);
// GS = 2 there left every second 8-lane group loading a block it then dropped. Same per-row reduce tree (xor 4, 2, 1; GS = 2 only
// added +0.0 at xor 8 first), so the sums are bit-identical.
template <int R, bool GLU, int GS = 4, bool DIRECT = false>
static __device__ __forceinline__ void gp100_mmvq_q6_K_impl(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int bx0 = 0) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    static_assert(GS == 4 || GS == 2 || GS == 1, "GS must divide 4");
    constexpr int RT   = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    constexpr int NSET = 4 / GS;        // row sets per warp
    constexpr int NS   = NSET * RT;     // staged rows per warp
    constexpr int STAGE_U4 = GS == 4 ? 56 : GS == 2 ? 29 : 15; // >= (15 + GS*210 + 15) / 16
    __shared__ uint4 stage[DIRECT ? 1 : 4][DIRECT ? 1 : NS][DIRECT ? 1 : STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int set  = (lane / 8) / GS;
    const int rowb = ((blockIdx.x - bx0) * 4 + warp) * NSET * R; // first row of the warp
    const int row0 = rowb + set * R;                     // first row of this lane's set
    const int g = (lane / 8) % GS;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -32.0f;

    // staged row k = row k % RT of set k / RT: every lane helps stage every row of the warp
    const uint4 * gp[NS];
    int mis[NS];
#pragma unroll
    for (int k = 0; k < (DIRECT ? 0 : NS); k++) {
        const int r = k % RT;
        const uintptr_t a = (uintptr_t) ((const block_q6_K *) ((GLU && r >= R) ? vG : vW) +
                                         (int64_t) min(rowb + (k / RT) * R + r % R, nrows - 1) * stride_row);
        gp[k]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[k] = a & 15;
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    const int nit = (nsb + GS - 1) / GS;
    for (int it = 0; it < nit; it++) {
        const int  sb   = GS * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - GS * it, GS);

        int m[NS];
        uint4 v0[NS], v1[NS];
        if constexpr (!DIRECT) {
#pragma unroll
        for (int k = 0; k < NS; k++) {
            const int off = mis[k] + 210 * GS * it;
            const uint4 * src = gp[k] + (off >> 4);
            m[k] = off & 15;
            const int nu4 = (m[k] + 210 * nblk + 15) >> 4; // only the 16-byte chunks that hold these blocks
            v0[k] = lane < nu4 ? __ldg(src + lane) : make_uint4(0, 0, 0, 0);
            if constexpr (GS == 4) {
                v1[k] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < NS; k++) {
            if (lane < STAGE_U4) {
                stage[warp][k][lane] = v0[k];
            }
            if constexpr (GS == 4) {
                if (lane + 32 < STAGE_U4) {
                    stage[warp][k][lane + 32] = v1[k];
                }
            }
        }
        __syncwarp();
        }

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 128 * n + 8 * c);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
        const float4 rs01 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 rs23 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float  rs[4] = {rs01.x, rs01.z, rs23.x, rs23.z};
        const float * sp = s16 + sb * 16 + 8 * n + i0;
        const float  so[4] = {act ? __ldg(sp + 0) * offm : 0.0f, act ? __ldg(sp + 2) * offm : 0.0f,
                              act ? __ldg(sp + 4) * offm : 0.0f, act ? __ldg(sp + 6) * offm : 0.0f};

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t * bb;
            if constexpr (DIRECT) { // blocks are 2-byte aligned; an idle group reads (and drops) the last block
                bb = (const uint8_t *) ((const block_q6_K *) ((GLU && r >= R) ? vG : vW) +
                                        (int64_t) min(row0 + r % R, nrows - 1) * stride_row + min(sb, nsb - 1));
            } else {
                const int ks = set * RT + r;
                bb = (const uint8_t *) &stage[warp][ks][0] + m[ks] + 210 * g; // this group's block
            }
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld8 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                if constexpr (DIRECT) { // the third word only when the block is not 4-byte aligned (never past the block)
                    const uint32_t q0 = __ldg(q), q1 = __ldg(q + 1), q2 = shf ? __ldg(q + 2) : 0u;
                    return make_uint2(__funnelshift_r(q0, q1, shf), __funnelshift_r(q1, q2, shf));
                } else {
                    return make_uint2(__funnelshift_r(q[0], q[1], shf), __funnelshift_r(q[1], q[2], shf));
                }
            };
            const uint2    L0 = ld8(64 * n + 8 * c);
            const uint2    L1 = ld8(64 * n + 32 + 8 * c);
            const uint2    QH = ld8(128 + 32 * n + 8 * c);
            const uint2    SC = ld8(192 + 8 * n);
            uint32_t DW; // d at byte 208
            if constexpr (DIRECT) {
                DW = __ldg((const unsigned short *) (bb + 208));
            } else {
                DW = __funnelshift_r(w[52], w[53], shf);
            }

            half2 acc[4];
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                acc[mm] = __float2half2_rn(0.0f);
            }
            const uint32_t l0w[2] = {L0.x, L0.y};
            const uint32_t l1w[2] = {L1.x, L1.y};
            const uint32_t hw[2]  = {QH.x, QH.y};
#pragma unroll
            for (int k = 0; k < 2; k++) { // 4 bytes = positions 8c+4k .. +3
                const uint32_t a = l0w[k], b = l1w[k], h = hw[k];
                const uint32_t v[4] = {
                    ( a       & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4),
                    ( b       & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2),
                    ((a >> 4) & 0x0F0F0F0Fu) | ( h & 0x30303030u),
                    ((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    const half2 * Y = (const half2 *) &yv[mm];
                    const uint32_t p0 = __byte_perm(v[mm], 0, 0x4140);
                    const uint32_t p1 = __byte_perm(v[mm], 0, 0x4342);
                    acc[mm] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[mm]);
                    acc[mm] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[mm]);
                }
            }
            // scales 8n + c/2 + {0,2,4,6}: bytes c/2 and c/2+2 of each 4-byte word
            const float sc[4] = {gp100_s8_f(SC.x, i0), gp100_s8_f(SC.x, i0 + 2), gp100_s8_f(SC.y, i0), gp100_s8_f(SC.y, i0 + 2)};
            float s = 0.0f;
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                s = fmaf(sc[mm], fmaf(__half2float(__hadd(__low2half(acc[mm]), __high2half(acc[mm]))), rs[mm], so[mm]), s);
            }
            if (act) {
                sum[r] = fmaf(__half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF))), s, sum[r]);
            }
        }
    }

    if constexpr (GS == 4) {
        gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
    } else { // reduce within each row set's 8*GS lanes
#pragma unroll
        for (int r = 0; r < RT; r++) {
#pragma unroll
            for (int o = 4 * GS; o > 0; o >>= 1) {
                sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (lane % (8 * GS) == 0 && row0 + r < nrows) {
                dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
    gp100_mmvq_q6_K_impl<R, GLU>(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
}

// MUL_MAT_ID form of gp100_mmvq_q6_K (see gp100_mmvq_kq_id)
template <int R, bool GLU, int GS, bool DIRECT = false, bool MT = false>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K_id(
        const char * __restrict__ vW, const char * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys,
        const float * __restrict__ s16, float * __restrict__ dst, const int32_t * __restrict__ ids, const int nrows, const int nsb,
        const int stride_row, const int64_t nb02, const int ncols_y, const int64_t stride_dst, const gp100_id_mt mt) {
    int e = blockIdx.y, tk = 0;
    if constexpr (MT) { // see gp100_mmvq_kq_id
        tk  = blockIdx.y / mt.n_used;
        e   = blockIdx.y - tk * mt.n_used;
        ids += tk * mt.ids_s1;
        dst += tk * mt.dst_s2;
    }
    if (ids[e] < 0) { // skipped slot (id -1, #33618): its dst column is zero; block x = 0 writes it, no weight is read
        if (blockIdx.x == 0) {
            for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                dst[e * stride_dst + i] = 0.0f;
            }
        }
        return;
    }
    const int64_t off = (int64_t) ids[e] * nb02;
    const int     c   = e % ncols_y + tk * ncols_y;
    const int     K   = nsb * QK_K;
    gp100_mmvq_q6_K_impl<R, GLU, GS, DIRECT>(vW + off, GLU ? vG + off : nullptr, y + (int64_t) c * K, ys + (int64_t) c * (K / 32),
                                 s16 + (int64_t) c * (K / 16), dst + e * stride_dst, nrows, nsb, stride_row);
}

// Q6_K with 2..8 columns: same staging and unpack as gp100_mmvq_q6_K, one accumulator set per column.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = R;
    const int K = nsb * QK_K;
    constexpr int STAGE_U4 = 56; // >= (15 + 4*210 + 15) / 16
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c4 = t % 4;
    const int i0 = c4 / 2;
    const float offm = (c4 & 1) ? 0.0f : -32.0f;

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q6_K *) vW + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT][NC];
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT], v1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 840 * it;
            const uint4 * src = gp[r] + (off >> 4);
            m[r] = off & 15;
            const int nu4 = (m[r] + 210 * nblk + 15) >> 4; // only the 16-byte chunks that hold these blocks
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
        }
        __syncwarp();

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        // per-column scales and -32 offsets do not depend on the row: load them once per iteration
        float rsc[NC][4], soc[NC][4];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float2 * ysc = ys + (int64_t) c * (K / 32);
            const float4 rs01 = act ? __ldg((const float4 *) (ysc + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 rs23 = act ? __ldg((const float4 *) (ysc + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            rsc[c][0] = rs01.x; rsc[c][1] = rs01.z; rsc[c][2] = rs23.x; rsc[c][3] = rs23.z;
            const float * sp = s16 + (int64_t) c * (K / 16) + sb * 16 + 8 * n + i0;
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                soc[c][mm] = act ? __ldg(sp + 2 * mm) * offm : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + 210 * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld8 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return make_uint2(__funnelshift_r(q[0], q[1], shf), __funnelshift_r(q[1], q[2], shf));
            };
            const uint2    L0 = ld8(64 * n + 8 * c4);
            const uint2    L1 = ld8(64 * n + 32 + 8 * c4);
            const uint2    QH = ld8(128 + 32 * n + 8 * c4);
            const uint2    SC = ld8(192 + 8 * n);
            const uint32_t DW = __funnelshift_r(w[52], w[53], shf);

            uint32_t wv[4][4]; // [run mm][2k + half]: this row's 32 weights as subnormal half2
            const uint32_t l0w[2] = {L0.x, L0.y};
            const uint32_t l1w[2] = {L1.x, L1.y};
            const uint32_t hw[2]  = {QH.x, QH.y};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const uint32_t a = l0w[k], b = l1w[k], h = hw[k];
                const uint32_t v[4] = {
                    ( a       & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4),
                    ( b       & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2),
                    ((a >> 4) & 0x0F0F0F0Fu) | ( h & 0x30303030u),
                    ((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    wv[mm][2*k]     = __byte_perm(v[mm], 0, 0x4140);
                    wv[mm][2*k + 1] = __byte_perm(v[mm], 0, 0x4342);
                }
            }
            const float sc[4] = {gp100_s8_f(SC.x, i0), gp100_s8_f(SC.x, i0 + 2), gp100_s8_f(SC.y, i0), gp100_s8_f(SC.y, i0 + 2)};
            const float dd = __half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF)));
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + sb * 256 + 128 * n + 8 * c4);
                const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
                float sacc = 0.0f;
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    const half2 * Y = (const half2 *) &yv[mm];
                    half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        acc = __hfma2(*(const half2 *) &wv[mm][i], Y[i], acc);
                    }
                    sacc = fmaf(sc[mm], fmaf(__half2float(__hadd(__low2half(acc), __high2half(acc))), rsc[c][mm], soc[c][mm]), sacc);
                }
                if (act) {
                    sum[r][c] = fmaf(dd, sacc, sum[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q3_K: 110-byte blocks (hmask[32], qs[64], scales[12], d), 16 sub-blocks of 16 with signed 6-bit scales.
// Weight 128n + 32j + l = ((qs[32n+l] >> 2j) & 3) + 4 * (hmask[l] >> (4n+j) & 1) - 4. Staged like Q6_K
// (a warp's 4 consecutive blocks = 440 contiguous bytes, one 16-byte load per lane); thread t of a group owns
// half n = t/4 and positions l = 8*(t%4)..+7 of the four 32-runs of that half. q + 4 (0..7) is used as a
// subnormal half; the -4 is removed in fp32 with the per-16 sums, once per sub-block (even thread of a pair).
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_mmvq_q3_K_impl(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int bx0 = 0) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R;
    constexpr int BS = sizeof(block_q3_K); // 110
    constexpr int STAGE_U4 = (15 + 4*BS + 15) / 16 + 1; // + 1: funnel-shifted reads may touch one word past the end
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = ((blockIdx.x - bx0) * 4 + warp) * R; // bx0: see gp100_mmvq_kq_impl
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -4.0f;
    // scale words for this half: n=0 -> sub-blocks 0..3 and 4..7, n=1 -> 8..11 and 12..15
    const int sA  = 4 * n;     // low nibble source: A (n=0) or A >> 4 (n=1); same for B
    const int sC0 = 4 * n;     // high 2 bits of sub-blocks 0..3 / 8..11 from C >> (0 / 4)
    const int sC1 = 2 + 4 * n; // high 2 bits of sub-blocks 4..7 / 12..15 from C >> (2 / 6)

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q3_K *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 4 * BS * it;
            m[r] = off & 15;
            const int nu4 = (m[r] + BS * nblk + 15) >> 4;
            v0[r] = lane < nu4 ? __ldg(gp[r] + (off >> 4) + lane) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            if (lane < STAGE_U4) {
                stage[warp][r][lane] = v0[r];
            }
        }
        __syncwarp();

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 128 * n + 8 * c);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
        const float4 rs01 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 rs23 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float  rs[4] = {rs01.x, rs01.z, rs23.x, rs23.z};
        const float * sp = s16 + sb * 16 + 8 * n + i0;
        const float  so[4] = {act ? __ldg(sp + 0) * offm : 0.0f, act ? __ldg(sp + 2) * offm : 0.0f,
                              act ? __ldg(sp + 4) * offm : 0.0f, act ? __ldg(sp + 6) * offm : 0.0f};

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld4 = [&](const int byteoff) { // 4 bytes at a 2-aligned offset
                const uint32_t * q = w + byteoff / 4;
                return __funnelshift_r(q[0], q[1], shf);
            };
            const uint32_t QS[2] = {ld4(32 + 32 * n + 8 * c), ld4(32 + 32 * n + 8 * c + 4)};
            const uint32_t HM[2] = {ld4(8 * c), ld4(8 * c + 4)};
            const uint32_t A = ld4(96), B = ld4(100), C = ld4(104);
            const uint32_t DW = ld4(108);
            const uint32_t W0 = ((A >> sA) & 0x0F0F0F0Fu) | (((C >> sC0) & 0x03030303u) << 4); // sub-blocks 8n + 0..3
            const uint32_t W1 = ((B >> sA) & 0x0F0F0F0Fu) | (((C >> sC1) & 0x03030303u) << 4); // sub-blocks 8n + 4..7

            half2 acc[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int k = 0; k < 2; k++) { // 4 bytes = positions 8c+4k .. +3
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t v  = ((QS[k] >> (2 * j)) & 0x03030303u) | (((HM[k] >> (4 * n + j)) & 0x01010101u) << 2);
                    const half2 * Y   = (const half2 *) &yv[j];
                    const uint32_t p0 = __byte_perm(v, 0, 0x4140);
                    const uint32_t p1 = __byte_perm(v, 0, 0x4342);
                    acc[j] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[j]);
                    acc[j] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[j]);
                }
            }
            // sub-block 8n + 2j + c/2: j=0,1 -> bytes i0, i0+2 of W0; j=2,3 -> bytes i0, i0+2 of W1
            const float sc[4] = {gp100_byte_f(W0, i0) - 32.0f, gp100_byte_f(W0, i0 + 2) - 32.0f,
                                 gp100_byte_f(W1, i0) - 32.0f, gp100_byte_f(W1, i0 + 2) - 32.0f};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s = fmaf(sc[j], fmaf(__half2float(__hadd(__low2half(acc[j]), __high2half(acc[j]))), rs[j], so[j]), s);
            }
            if (act) {
                sum[r] = fmaf(__half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF))), s, sum[r]);
            }
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row, bx0);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_q3_K(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
    gp100_mmvq_q3_K_impl<R, GLU>(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
}

// MUL_MAT_ID form of gp100_mmvq_q3_K (see gp100_mmvq_q6_K_id)
template <int R, bool GLU, bool MT = false>
static __global__ void __launch_bounds__(128) gp100_mmvq_q3_K_id(
        const char * __restrict__ vW, const char * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys,
        const float * __restrict__ s16, float * __restrict__ dst, const int32_t * __restrict__ ids, const int nrows, const int nsb,
        const int stride_row, const int64_t nb02, const int ncols_y, const int64_t stride_dst, const gp100_id_mt mt) {
    int e = blockIdx.y, tk = 0;
    if constexpr (MT) {
        tk  = blockIdx.y / mt.n_used;
        e   = blockIdx.y - tk * mt.n_used;
        ids += tk * mt.ids_s1;
        dst += tk * mt.dst_s2;
    }
    if (ids[e] < 0) {
        if (blockIdx.x == 0) {
            for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                dst[e * stride_dst + i] = 0.0f;
            }
        }
        return;
    }
    const int64_t off = (int64_t) ids[e] * nb02;
    const int     c   = e % ncols_y + tk * ncols_y;
    const int     K   = nsb * QK_K;
    gp100_mmvq_q3_K_impl<R, GLU>(vW + off, GLU ? vG + off : nullptr, y + (int64_t) c * K, ys + (int64_t) c * (K / 32),
                                 s16 + (int64_t) c * (K / 16), dst + e * stride_dst, nrows, nsb, stride_row);
}

// p100-series (MMG): several one-column matvecs on the SAME activations in one launch. Decode is bound by the number of launches
// (~4.6 us of host time each), and a recurrent layer runs six projections of attn_norm (q, k, v, alpha, beta, gate). Block b belongs
// to matrix m with bend[m-1] <= b < bend[m] and runs that matrix's own kernel body with its own block index, so every row is computed
// exactly as in the matrix's separate launch (same R, same staging, same reduce) and the result is bit-identical to it.
// Members are Q3_K (R = 4, as gp100_dispatch picks) and Q4_K at KR rows per warp (2 or 8; 0 = no Q4_K member, the body is not built).
static constexpr int GP100_MULTI_MAX = 8;
struct gp100_multi_args {
    const void * W[GP100_MULTI_MAX];
    float *      dst[GP100_MULTI_MAX];
    int          nrows[GP100_MULTI_MAX];
    int          stride_row[GP100_MULTI_MAX];
    int          bend[GP100_MULTI_MAX];
    int          kq[GP100_MULTI_MAX];
    int          n;
};

template <int KR, bool Q56 = false>
static __global__ void __launch_bounds__(128) gp100_mmvq_multi(
        const gp100_multi_args a, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16, const int nsb) {
    int m = 0;
    while (m < a.n - 1 && (int) blockIdx.x >= a.bend[m]) {
        m++;
    }
    const int bx0 = m > 0 ? a.bend[m - 1] : 0;
    if constexpr (KR > 0) {
        if (a.kq[m]) {
            gp100_mmvq_kq_impl<Q56 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K, KR, false>(a.W[m], nullptr, y, ys, a.dst[m], a.nrows[m], nsb, a.stride_row[m], bx0);
            return;
        }
    }
    if constexpr (Q56) {
        gp100_mmvq_q6_K_impl<4, false>(a.W[m], nullptr, y, ys, s16, a.dst[m], a.nrows[m], nsb, a.stride_row[m], bx0);
    } else {
        gp100_mmvq_q3_K_impl<4, false>(a.W[m], nullptr, y, ys, s16, a.dst[m], a.nrows[m], nsb, a.stride_row[m], bx0);
    }
}

// Blocks of 32 weights with one fp16 scale: Q8_0 (34 bytes) and IQ4_NL (18 bytes). For K % 256 == 0 a row
// is 16-byte aligned and so is every run of 32 blocks (1088 / 576 bytes), so a warp stages 32 blocks of a
// row with aligned 16-byte loads and each lane takes one block from shared memory (2-byte aligned there,
// read with funnel shifts). Values are used +128 as unsigned subnormal halves (Q8_0: q ^ 0x80; IQ4_NL: the
// kvalues_iq4nl table stored +128, looked up like IQ4_XS); the 128 * sum(x) this adds is removed in fp32.
template <ggml_type type> struct gp100_b32;
template <> struct gp100_b32<GGML_TYPE_Q8_0>   { typedef block_q8_0   block; };
template <> struct gp100_b32<GGML_TYPE_IQ4_NL> { typedef block_iq4_nl block; };

// KS: how many of the block's four warps cooperate on one row group, each taking every KS-th chunk of K.
// KS = 1 is one warp per R rows over the whole K; KS = 4 shortens that chain fourfold for short matrices.
template <ggml_type type, int R, bool GLU, int KS>
static __global__ void __launch_bounds__(128) gp100_mmvq_b32(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R;
    typedef typename gp100_b32<type>::block block;
    constexpr int BS     = sizeof(block);
    constexpr int SEG_U4 = 32 * BS / sizeof(uint4); // Q8_0 68, IQ4_NL 36
    static_assert(32 * BS % sizeof(uint4) == 0, "32 blocks must be a whole number of uint4");
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u; // kvalues_iq4nl + 128
    __shared__ uint4 stage[4][RT][SEG_U4 + 1]; // +1: the funnel-shifted reads of lane 31 touch one word past its block
    GGML_UNUSED(s16);

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int nb   = nsb * (QK_K / QK8_0); // blocks per row

    const uint4 * rowp[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        rowp[r] = (const uint4 *) ((const block *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        const int nu4  = (nblk * BS + 15) / 16;
        uint4 v0[RT], v1[RT], v2[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint4 * src = rowp[r] + b0 * BS / 16;
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            v2[r] = SEG_U4 > 64 && lane + 64 < nu4 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < SEG_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
            if (lane + 64 < SEG_U4) {
                stage[warp][r][lane + 64] = v2[r];
            }
        }
        __syncwarp();

        const int  b   = b0 + lane;
        const bool act = lane < nblk;
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + 32 * b);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 1) : zero4, act ? __ldg(yp + 2) : zero4, act ? __ldg(yp + 3) : zero4};
        const float2 sc = act ? __ldg(ys + b) : make_float2(0.0f, 0.0f); // {rescale, sum}
        const half2 * Y = (const half2 *) yv;

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + BS * lane; // this lane's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;          // 0 or 16
            const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
            // qs start 2 bytes after d: word offset (shf+16)/32, shift (shf+16)%32
            const int      qo  = (shf + 16) / 32;
            const uint32_t qsh = (shf + 16) % 32;
            half2 acc = __float2half2_rn(0.0f);
            if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u; // q + 128, per byte
                    const uint32_t p0 = __byte_perm(q, 0, 0x4140);
                    const uint32_t p1 = __byte_perm(q, 0, 0x4342);
                    acc = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc);
                }
            } else { // IQ4_NL: qs[j] low nibble = weight j, high = weight j+16 (same as an IQ4_XS sub-block)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh);
                    const uint32_t qx = q ^ 0x88888888u;
                    const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                    const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                    const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                    const uint32_t pa = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                    const uint32_t pb = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                    const uint32_t pc = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                    const uint32_t pd = __byte_perm(v1, 0, 0x4341); // w(18+4k), w(19+4k)
                    acc = __hfma2(*(const half2 *) &pa, Y[2*k + 0],     acc);
                    acc = __hfma2(*(const half2 *) &pb, Y[2*k + 1],     acc);
                    acc = __hfma2(*(const half2 *) &pc, Y[8 + 2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &pd, Y[8 + 2*k + 1], acc);
                }
            }
            const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            if (act) {
                sum[r] = fmaf(__half2float(d), fmaf(s, sc.x, -128.0f * sc.y), sum[r]);
            }
        }
    }

    if constexpr (KS == 1) {
        gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
    } else {
        gp100_store_ksplit<R, GLU>(sum, dst, row0, nrows, lane, warp);
    }
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// p100-series: Q8_0 with 2..8 columns on gp100_mmvq_b32's geometry (speculative verify batches, --parallel decode, the server's
// 4-token checkpoint batch). The old route, mmvq_h1_qn (one warp per 8 rows, no K split), launched 1..9 blocks for the small
// Qwen4 matrices (ssm_beta_alpha 32 rows per card, attn_k/v and the shared expert 256, hc down_inject 260) and cost x3.6 a
// one-column step in phase MTB. Here each staged row is decoded once and FMA'd against every column; every column runs the exact
// chain of gp100_mmvq_b32<Q8_0, R, false, KS> (same half2 block sum, rescale, chunk order and K-split reduction), so with the same
// R / KS as the one-column launch each column is bit-identical to computing that token alone.
template <int R, int KS, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_b32_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys, float * __restrict__ dst,
        const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    typedef block_q8_0 block;
    constexpr int BS     = sizeof(block);
    constexpr int SEG_U4 = 32 * BS / sizeof(uint4); // 68
    __shared__ uint4 stage[4][R][SEG_U4 + 1];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int nb   = nsb * (QK_K / QK8_0);
    const int K    = nsb * QK_K;

    const uint4 * rowp[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        rowp[r] = (const uint4 *) ((const block *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row);
    }
    float sum[NC][R];
#pragma unroll
    for (int c = 0; c < NC; c++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            sum[c][r] = 0.0f;
        }
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        const int nu4  = (nblk * BS + 15) / 16;
        uint4 v0[R], v1[R], v2[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 * src = rowp[r] + b0 * BS / 16;
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            v2[r] = lane + 64 < nu4 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < SEG_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
            if (lane + 64 < SEG_U4) {
                stage[warp][r][lane + 64] = v2[r];
            }
        }
        __syncwarp();

        const int  b   = b0 + lane;
        const bool act = lane < nblk;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + BS * lane;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
            const int      qo  = (shf + 16) / 32;
            const uint32_t qsh = (shf + 16) % 32;
            uint32_t pw[16]; // this lane's 32 weights + 128 as subnormal half2, decoded once for all columns
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint32_t q = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u;
                pw[2*k + 0] = __byte_perm(q, 0, 0x4140);
                pw[2*k + 1] = __byte_perm(q, 0, 0x4342);
            }
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 zero4 = make_uint4(0, 0, 0, 0);
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + 32 * b);
                const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 1) : zero4, act ? __ldg(yp + 2) : zero4, act ? __ldg(yp + 3) : zero4};
                const float2 sc = act ? __ldg(ys + (int64_t) c * (K / 32) + b) : make_float2(0.0f, 0.0f);
                const half2 * Y = (const half2 *) yv;
                half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    acc = __hfma2(*(const half2 *) &pw[2*k + 0], Y[2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &pw[2*k + 1], Y[2*k + 1], acc);
                }
                const float sv = __half2float(__hadd(__low2half(acc), __high2half(acc)));
                if (act) {
                    sum[c][r] = fmaf(__half2float(d), fmaf(sv, sc.x, -128.0f * sc.y), sum[c][r]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NC; c++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sum[c][r] += __shfl_xor_sync(0xFFFFFFFF, sum[c][r], o);
            }
        }
    }
    if constexpr (KS == 1) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (lane == 0 && row0 + r < nrows) {
                    dst[(int64_t) c * stride_dst + row0 + r] = sum[c][r];
                }
            }
        }
    } else { // gp100_store_ksplit for NC columns: one barrier, warp 0 adds the four slices in the same order
        __shared__ float red[4][NC][R];
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    red[warp][c][r] = sum[c][r];
                }
            }
        }
        __syncthreads();
        if (warp == 0 && lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (row0 + r < nrows) {
                        dst[(int64_t) c * stride_dst + row0 + r] = red[0][c][r] + red[1][c][r] + red[2][c][r] + red[3][c][r];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// GGML_CUDA_B32_NC_MAXROWS: Q8_0 2..8-column matmuls with at most this many rows take gp100_mmvq_b32_nc (default 2047 = the
// K-split regime of the one-column kernel; 0 = none, the v5.51 route mmvq_h1_qn; a large value = every row count)
static int64_t gp100_b32_nc_maxrows() {
    static const int64_t v = [] { const char * e = getenv("GGML_CUDA_B32_NC_MAXROWS"); return e ? (int64_t) atoll(e) : (int64_t) 2047; }();
    return v;
}

bool ggml_cuda_gp100_q8_0_nc_take(const ggml_tensor * src0, const ggml_tensor * src1) {
    return src0->type == GGML_TYPE_Q8_0 && src1->ne[1] >= 2 && src1->ne[1] <= 8 && src0->ne[1] <= gp100_b32_nc_maxrows();
}

bool ggml_cuda_gp100_mmvq_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (cc != GGML_CUDA_CC_PASCAL || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc)) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_GP100_MMVQ_DISABLE") != nullptr;
    if (disabled || ids) {
        return false;
    }
    if (fusion) { // only the plain gate/up/SWIGLU fusion: no biases, no scales
        if (!fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale ||
            fusion->glu_op != GGML_GLU_OP_SWIGLU || fusion->gate->type != src0->type ||
            fusion->gate->nb[1] != src0->nb[1] || (uintptr_t) fusion->gate->data % 16 != 0) {
            return false;
        }
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
            break;
        default:
            return false;
    }
    // 1 column (all types above), or 2..8 columns (Q4_K/Q5_K/IQ4_XS, no fusion): plain 2D, contiguous rows
    const int64_t ncols = src1->ne[1];
    if (ncols < 1 || ncols > 8 || dst->ne[1] != ncols ||
        (ncols > 1 && (fusion || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K &&
                                  src0->type != GGML_TYPE_IQ4_XS && !ggml_cuda_gp100_q8_0_nc_take(src0, src1))))) {
        // Q6_K has a multi-column kernel (gp100_mmvq_q6_K_nc) but it loses to the generic int8 path at 5 columns
        // in situ (7.68 vs 6.18 ms per verify batch), so Q6_K batches stay generic
        return false;
    }
    return src1->ne[2] == 1 && src1->ne[3] == 1 && dst->nb[0] == sizeof(float) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->nb[0] == sizeof(float) &&
           src0->ne[0] % QK_K == 0 && src0->nb[1] % 2 == 0 && (uintptr_t) src0->data % 16 == 0 &&
           (src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K || src0->nb[1] % 16 == 0); // Q6_K/Q3_K are staged
           // Tiny Q8_0 matrices (ssm_alpha/beta, 24 rows/card) used to go back to the generic kernel, which won
           // 5.7 vs 10.1 us in situ because one warp per row walks all 160 weight blocks of K serially. The
           // K-split kernel splits that walk over the block's four warps, so they are admitted again.
}

typedef void (*gp100_mmvq_kernel_t)(const void *, const void *, const half *, const float2 *, const float *, float *, int, int, int);

template <gp100_mmvq_kernel_t kernel, int R, int KS = 1>
static void gp100_launch(const void * W, const void * G, const half * y, const float2 * ys, const float * s16, float * dst,
                         const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
    constexpr int RPB    = (4 / KS) * R;           // rows per block: 4 warps, KS of them sharing a row group
    const int     nblocks = (nrows + RPB - 1) / RPB;
    kernel<<<nblocks, 128, 0, stream>>>(W, G, y, ys, s16, dst, nrows, nsb, stride_row);
}

// rows per warp: 8 keeps the most loads in flight, but small matrices need more warps than that gives
// (Q5_K 512 rows: R=2 11.7 us, R=8 19.8 us); Q6_K is best at 4 (380 vs 370 at 2, 8704x5120).
// With GLU each warp row does two matrices, so R is halved to keep the same register budget.
// Rows per warp. Defaults: 8 keeps the most loads in flight on big matrices, small ones need more warps
// (Q5_K 512 rows: R=2 11.7 us, R=8 19.8 us); Q6_K is best at 4. With GLU each warp row does two matrices,
// so R is halved. GP100_RMAP="nrows:R,..." overrides R for matrices with exactly nrows rows (Q6_K: R <= 4),
// so shapes can be tuned in situ without rebuilding.
static int gp100_rows_override(const int nrows, const bool glu) {
    static std::vector<std::pair<int, int>> rmap = [] {
        std::vector<std::pair<int, int>> m;
        if (const char * e = getenv("GP100_RMAP")) {
            int n, r, used;
            while (sscanf(e, "%d:%d%n", &n, &r, &used) == 2) {
                m.emplace_back(n, r);
                e += used;
                if (*e != ',') break;
                e++;
            }
        }
        return m;
    }();
    for (const auto & [n, r] : rmap) {
        if (n == nrows) {
            return glu ? std::max(1, r / 2) : r;
        }
    }
    return 0;
}

template <bool GLU, int R>
static void gp100_dispatch_r(const ggml_type type, const void * W, const void * G, const half * y, const float2 * ys,
                             const float * s16, float * dst, const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
#define GP100_LAUNCH(K) gp100_launch<K, R>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream)
// Short matrices take the K-split kernel: four warps share a row group instead of taking a row each, which
// quarters the serial walk over K. 2048 is the same row count at which R already drops to 1.
#define GP100_LAUNCH_B32(T)                                                                                   \
    do {                                                                                                      \
        if (nrows < 2048) {                                                                                   \
            gp100_launch<(gp100_mmvq_b32<T, R, GLU, 4>), R, 4>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); \
        } else {                                                                                              \
            gp100_launch<(gp100_mmvq_b32<T, R, GLU, 1>), R>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream);    \
        }                                                                                                     \
    } while (0)
    switch (type) {
        case GGML_TYPE_Q4_K:   GP100_LAUNCH((gp100_mmvq_kq<GGML_TYPE_Q4_K, R, GLU>)); break;
        case GGML_TYPE_Q5_K:   GP100_LAUNCH((gp100_mmvq_kq<GGML_TYPE_Q5_K, R, GLU>)); break;
        case GGML_TYPE_IQ4_XS: GP100_LAUNCH((gp100_mmvq_iq4_xs<R, GLU>));             break;
        case GGML_TYPE_Q8_0:
            if constexpr (R <= 4) {
                GP100_LAUNCH_B32(GGML_TYPE_Q8_0);
                break;
            }
            GGML_ABORT("Q8_0 supports at most 4 rows per warp");
        case GGML_TYPE_Q3_K:
            if constexpr (R <= 4) {
                GP100_LAUNCH((gp100_mmvq_q3_K<R, GLU>));
                break;
            }
            GGML_ABORT("Q3_K supports at most 4 rows per warp");
        case GGML_TYPE_IQ4_NL:
            if constexpr (R <= 4) {
                GP100_LAUNCH_B32(GGML_TYPE_IQ4_NL);
                break;
            }
            GGML_ABORT("IQ4_NL supports at most 4 rows per warp");
        case GGML_TYPE_Q6_K:
            if constexpr (R <= 4) {
                GP100_LAUNCH((gp100_mmvq_q6_K<R, GLU>));
                break;
            }
            GGML_ABORT("Q6_K supports at most 4 rows per warp");
        default: GGML_ABORT("unsupported type for the GP100 MMVQ path");
    }
#undef GP100_LAUNCH
#undef GP100_LAUNCH_B32
}

template <bool GLU>
static void gp100_dispatch(const ggml_type type, const void * W, const void * G, const half * y, const float2 * ys,
                           const float * s16, float * dst, const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
    int R = gp100_rows_override(nrows, GLU);
    if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q3_K) {
        R = std::min(R, GLU ? 2 : 4); // shared staging: 4 warps x RT rows x 896 (Q6_K) or 1088 (Q8_0) bytes
    }
    if (R == 0) {
        if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K) {
            R = GLU ? 2 : 4;
        } else if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {
            R = nrows < 2048 ? 1 : (GLU ? 2 : 4);
        } else {
            R = nrows < 2048 ? (GLU ? 1 : 2) : (GLU ? 4 : 8);
        }
    }
    switch (R) {
        case 1:  gp100_dispatch_r<GLU, 1>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        case 2:  gp100_dispatch_r<GLU, 2>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        case 4:  gp100_dispatch_r<GLU, 4>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        default: gp100_dispatch_r<GLU, 8>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
    }
}

// 2..8 columns. R x NC accumulators per thread: R = 4 up to 2 columns, 2 up to 4, then 1.
template <ggml_type type, int NC>
static void gp100_launch_nc(const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows, const int nsb,
                            const int stride_row, const int stride_dst, cudaStream_t stream) {
    constexpr int R = 4;
    const int nblocks = (nrows + 4*R - 1) / (4*R);
    if constexpr (type == GGML_TYPE_Q6_K) {
        constexpr int R6 = 4;
        gp100_mmvq_q6_K_nc<R6, NC><<<(nrows + 4*R6 - 1) / (4*R6), 128, 0, stream>>>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        // the one-column launch's geometry (gp100_dispatch: R = nrows < 2048 ? 1 : 4; K-split below 2048 rows), so every column is
        // bit-identical to it; gp100_rows_override tables are not consulted (they hold no Qwen4 Q8_0 row counts)
        if (nrows < 2048) {
            gp100_mmvq_b32_nc<1, 4, NC><<<nrows, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
        } else {
            gp100_mmvq_b32_nc<4, 1, NC><<<(nrows + 15) / 16, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        gp100_mmvq_iq4_xs_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    } else {
        gp100_mmvq_kq_nc<type, R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    }
}

template <ggml_type type>
static void gp100_dispatch_nc_t(const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows, const int nsb,
                                const int stride_row, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (ncols) {
        case 2: gp100_launch_nc<type, 2>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 3: gp100_launch_nc<type, 3>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 4: gp100_launch_nc<type, 4>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 5: gp100_launch_nc<type, 5>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 6: gp100_launch_nc<type, 6>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 7: gp100_launch_nc<type, 7>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 8: gp100_launch_nc<type, 8>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        default: GGML_ABORT("GP100 multi-column MMVQ supports 2..8 columns");
    }
}

static void gp100_dispatch_nc(const ggml_type type, const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows,
                              const int nsb, const int stride_row, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K: gp100_dispatch_nc_t<GGML_TYPE_Q4_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q5_K: gp100_dispatch_nc_t<GGML_TYPE_Q5_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_IQ4_XS: gp100_dispatch_nc_t<GGML_TYPE_IQ4_XS>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q6_K: gp100_dispatch_nc_t<GGML_TYPE_Q6_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q8_0: gp100_dispatch_nc_t<GGML_TYPE_Q8_0>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        default: GGML_ABORT("no GP100 multi-column kernel for this type");
    }
}

// Several matmuls in a row often read the same activations (qkv, ssm_alpha and ssm_beta; the four attention
// projections; ffn gate and up when they are not fused). The converted activations are kept in persistent per-(device, stream)
// buffers and reused when a later matmul reads the same tensor, data pointer, K, columns and column stride within the same graph
// evaluation: between a tensor's producer and its last consumer its data cannot change.
// p100-series (QNC2): GP100_ACT_CACHE_N entries round robin (was 1). With one entry the MoE down projection's prep evicted the
// shared-expert input that gate / up had just prepped, and the dense 2..8-column matvecs that share src1 with an h1 matvec or a
// fused norm found nothing; the h1 multi-column prep and the fused hc norm now fill an entry here too (ggml_cuda_gp100_act_cache_claim_cols).
// Keys are the base tensor of a RESHAPE / VIEW at offset 0 (the MoE input reshape, the hc down matmul's reshape of the norm output);
// an in-place op's result (a view with new contents) keeps its own identity. GGML_CUDA_GP100_ACT_CACHE_N=1: the old single entry.
struct gp100_act_cache {
    char *                buf   = nullptr;
    const ggml_tensor *   src1  = nullptr;
    const void *          data  = nullptr;
    int64_t               K     = 0;
    int64_t               ncols = 0;
    int64_t               sx    = 0;   // column stride in floats (0: one column)
    uint64_t              epoch = 0;
};
static constexpr int     GP100_ACT_CACHE_MAXN = 4;
static constexpr int64_t GP100_ACT_CACHE_MAX_K = 8 * 17408; // up to 8 columns of the widest K in this model
static constexpr size_t  GP100_OFF_YS  = GGML_PAD(GP100_ACT_CACHE_MAX_K * sizeof(half), 256);
static constexpr size_t  GP100_OFF_S16 = GP100_OFF_YS + GGML_PAD(GP100_ACT_CACHE_MAX_K / 32 * sizeof(float2), 256);
static constexpr size_t  GP100_ACT_BYTES = GP100_OFF_S16 + GP100_ACT_CACHE_MAX_K / 16 * sizeof(float);

struct gp100_act_caches {
    gp100_act_cache e[GP100_ACT_CACHE_MAXN];
    int             next = 0;
};

static int gp100_cache_n() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_GP100_ACT_CACHE_N");
        const int v = e ? atoi(e) : GP100_ACT_CACHE_MAXN;
        return v < 1 ? 1 : v > GP100_ACT_CACHE_MAXN ? GP100_ACT_CACHE_MAXN : v;
    }();
    return n;
}

static const ggml_tensor * gp100_cache_key(const ggml_tensor * t) {
    while (t->view_src != nullptr && t->view_offs == 0 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
        t = t->view_src;
    }
    return t;
}

// the entry holding (key, data, K, ncols, sx) of this graph evaluation (hit), or the next one round robin, now labelled with it
static gp100_act_cache & gp100_cache_slot(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int64_t K,
                                          const int64_t ncols, const int64_t sx, bool & hit) {
    static gp100_act_caches caches[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
    gp100_act_caches & cs = caches[ctx.device][ctx.curr_stream_no];
    const int n = gp100_cache_n();
    const ggml_tensor * key = gp100_cache_key(src1);
    const int64_t sxk = ncols > 1 ? sx : 0;
    for (int i = 0; i < n; i++) {
        gp100_act_cache & c = cs.e[i];
        if (c.buf != nullptr && c.src1 == key && c.data == src1->data && c.K == K && c.ncols == ncols && c.sx == sxk &&
                c.epoch == ctx.graph_epoch) {
            hit = true;
            return c;
        }
    }
    hit = false;
    gp100_act_cache & c = cs.e[cs.next];
    cs.next = (cs.next + 1) % n;
    if (c.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&c.buf, GP100_ACT_BYTES));
    }
    c.src1 = key; c.data = src1->data; c.K = K; c.ncols = ncols; c.sx = sxk; c.epoch = ctx.graph_epoch;
    return c;
}

static bool gp100_cache_enabled() {
    static const bool no_cache = getenv("GGML_CUDA_GP100_NO_ACT_CACHE") != nullptr;
    return !no_cache;
}

// fp16 activations of src1's first ncols columns (K each), from the cache when an earlier matmul already made them
// off_ys / off_s16 return where ys and s16 start: the fixed cache layout, or one sized for K * ncols when that exceeds the cache
static char * gp100_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int64_t K, const int ncols,
                         ggml_cuda_pool_alloc<char> & tmp, size_t & off_ys, size_t & off_s16, int64_t col_stride = -1) {
    cudaStream_t stream = ctx.stream();
    const int    nb32   = K / 32;
    const int64_t sx    = col_stride >= 0 ? col_stride : (int64_t) (src1->nb[1] / sizeof(float));
    char * base;
    bool   hit = false;
    off_ys  = GP100_OFF_YS;
    off_s16 = GP100_OFF_S16;
    if (gp100_cache_enabled() && K * ncols <= GP100_ACT_CACHE_MAX_K) {
        base = gp100_cache_slot(ctx, src1, K, ncols, sx, hit).buf;
    } else {
        // sized for THIS matmul (qr0n 0017): a fixed GP100_ACT_BYTES overflows once K * ncols > GP100_ACT_CACHE_MAX_K
        // (dense 2..8-column Q4_K/Q5_K/IQ4_XS with K > 17408; no production model gets there, hardening)
        const int64_t n = std::max<int64_t>(K * ncols, GP100_ACT_CACHE_MAX_K);
        off_ys  = GGML_PAD(n * sizeof(half), 256);
        off_s16 = off_ys + GGML_PAD(n / 32 * sizeof(float2), 256);
        base    = tmp.alloc(off_s16 + n / 16 * sizeof(float));
    }
    if (!hit) {
        const int nblk = nb32 * ncols;
        gp100_prep_act<<<(nblk + 3) / 4, 128, 0, stream>>>((const float *) src1->data, (half *) base, (float2 *) (base + off_ys),
                                                           (float *) (base + off_s16), nblk, nb32, sx);
    }
    return base;
}

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int     ncols = src1->ne[1];

    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    size_t off_ys, off_s16;
    char * base = gp100_prep(ctx, src1, K, ncols, tmp, off_ys, off_s16);
    half   * y   = (half   *) base;
    float2 * ys  = (float2 *) (base + off_ys);
    float  * s16 = (float  *) (base + off_s16);

    const int nsb        = K / QK_K;
    const int stride_row = src0->nb[1] / ggml_type_size(src0->type);
    if (ncols > 1) {
        gp100_dispatch_nc(src0->type, src0->data, y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, ncols, dst->nb[1] / sizeof(float), stream);
    } else if (fusion) {
        gp100_dispatch<true >(src0->type, src0->data, fusion->gate->data, y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, stream);
    } else {
        gp100_dispatch<false>(src0->type, src0->data, nullptr,            y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, stream);
    }
}

// p100-series (MMG): one launch for the members of mm[0..n) it can take (one column, the same src1, Q3_K at R = 4 or Q4_K at one
// common R, no GP100_RMAP override); member m writes dst_data[m]. Returns the bit mask of the members taken (0: nothing launched,
// fewer than two fit). The caller has checked ggml_cuda_mmvq_dense_takes_gp100 for every member.
uint32_t ggml_cuda_gp100_mmvq_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mm, float * const * dst_data, const int n) {
    const ggml_tensor * src1 = mm[0]->src[1];
    const int64_t       K    = src1->ne[0];
    gp100_multi_args a = {};
    uint32_t taken = 0;
    int kr = 0, nblocks = 0;
    int family = 0; // 1 = {Q3_K, Q4_K}, 2 = {Q5_K, Q6_K}
    for (int m = 0; m < n && a.n < GP100_MULTI_MAX; m++) {
        const ggml_tensor * src0  = mm[m]->src[0];
        const int64_t       nrows = src0->ne[1];
        if (mm[m]->src[1] != src1 || src0->ne[0] != K || src1->ne[1] != 1 || gp100_rows_override(nrows, false) != 0) {
            continue;
        }
        const int f = (src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q4_K) ? 1
                    : (src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K) ? 2 : 0;
        if (f == 0 || (family != 0 && family != f)) {
            continue;
        }
        int rpb;
        if (src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q6_K) {
            rpb = 4 * 4;
        } else {
            const int r = nrows < 2048 ? 2 : 8; // gp100_dispatch
            if (kr != 0 && kr != r) {
                continue;
            }
            kr  = r;
            rpb = 4 * r;
        }
        family = f;
        nblocks += (nrows + rpb - 1) / rpb;
        a.W[a.n]          = src0->data;
        a.dst[a.n]        = dst_data[m];
        a.nrows[a.n]      = nrows;
        a.stride_row[a.n] = src0->nb[1] / ggml_type_size(src0->type);
        a.bend[a.n]       = nblocks;
        a.kq[a.n]         = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K);
        a.n++;
        taken |= 1u << m;
    }
    if (a.n < 2) {
        return 0;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    size_t off_ys, off_s16;
    char * base = gp100_prep(ctx, src1, K, 1, tmp, off_ys, off_s16);
    const half   * y   = (const half   *) base;
    const float2 * ys  = (const float2 *) (base + off_ys);
    const float  * s16 = (const float  *) (base + off_s16);
    const int      nsb = K / QK_K;
    if (family == 2) {
        switch (kr) {
            case 0:  gp100_mmvq_multi<0, true><<<nblocks, 128, 0, stream>>>(a, y, ys, s16, nsb); break;
            case 2:  gp100_mmvq_multi<2, true><<<nblocks, 128, 0, stream>>>(a, y, ys, s16, nsb); break;
            default: gp100_mmvq_multi<8, true><<<nblocks, 128, 0, stream>>>(a, y, ys, s16, nsb); break;
        }
    } else {
        switch (kr) {
            case 0:  gp100_mmvq_multi<0, false><<<nblocks, 128, 0, stream>>>(a, y, ys, s16, nsb); break;
            case 2:  gp100_mmvq_multi<2, false><<<nblocks, 128, 0, stream>>>(a, y, ys, s16, nsb); break;
            default: gp100_mmvq_multi<8, false><<<nblocks, 128, 0, stream>>>(a, y, ys, s16, nsb); break;
        }
    }
    return taken;
}

// p100-series: GGML_CUDA_GP100_ID_MT = largest token count the GP100 MUL_MAT_ID kernels take (default 8; 1 = one token only, the
// v5.51 behaviour: 2..8-token batches then run mul_mat_vec_q_moe). Phase MTB: Qwen4 4-token verify experts in mul_mat_vec_q_moe
// cost x9.6 a one-token step (Q6_K down 148 us per call), the expert-union ceiling is ~x3.8.
static int gp100_id_mt_max() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_GP100_ID_MT"); const int n = e ? atoi(e) : 8; return n < 1 ? 1 : n; }();
    return v;
}

bool ggml_cuda_gp100_mmvq_id_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                       const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (cc != GGML_CUDA_CC_PASCAL || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc) || !ids) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_GP100_MMVQ_DISABLE") != nullptr;
    // Q6_K only for short K: 8 of 256 experts, one token, us/run ours -> this: 512x2048 (ffn_down) 41.6 -> 35.5,
    // 2048x512 (ffn_up/gate) 22.4 -> 26.2. GGML_CUDA_HYBRID_ID_Q6K=0 keeps every Q6_K expert on ours.
    static const bool q6k = [] { const char * e = getenv("GGML_CUDA_HYBRID_ID_Q6K"); return !e || e[0] != '0'; }();
    static const bool q3k = [] { const char * e = getenv("GGML_CUDA_HYBRID_ID_Q3K"); return !e || e[0] != '0'; }();
    const bool q6k_take = q6k && src0->type == GGML_TYPE_Q6_K && src0->ne[0] <= 1024;
    const bool q3k_take = q3k && src0->type == GGML_TYPE_Q3_K;
    if (disabled || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && !q6k_take && !q3k_take)) {
        return false;
    }
    if (fusion) { // only the plain gate/up/SWIGLU fusion: no biases, no scales, no fused shared expert (#29184)
        if (!fusion->gate || fusion->shared_up || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale ||
            fusion->glu_op != GGML_GLU_OP_SWIGLU || fusion->gate->type != src0->type ||
            fusion->gate->nb[1] != src0->nb[1] || fusion->gate->nb[2] != src0->nb[2] || (uintptr_t) fusion->gate->data % 16 != 0) {
            return false;
        }
    }
    // one token (dst [rows, n_used, 1]), or 2..gp100_id_mt_max() tokens (dst [rows, n_used, T], ids [n_used, T]: every (token, slot)
    // pair runs the one-token computation, see gp100_id_mt); activation columns per token: 1 shared by all experts, or one per slot
    const int64_t n_used = ids->ne[0];
    const int64_t ntok   = dst->ne[2];
    if (ntok > 1 && (ntok > gp100_id_mt_max() || ids->ne[1] != ntok || src1->ne[2] != ntok || ids->nb[1] % sizeof(int32_t) != 0 ||
                     dst->nb[2] % sizeof(float) != 0 || (src1->ne[1] > 1 && src1->nb[2] != src1->nb[1] * src1->ne[1]) ||
                     src1->nb[2] % sizeof(float) != 0)) {
        return false;
    }
    return ntok >= 1 && dst->ne[3] == 1 && dst->ne[1] == n_used && n_used * ntok <= 65535 && ids->ne[1] >= 1 &&
           src0->ne[0] * src1->ne[1] * ntok <= GP100_ACT_CACHE_MAX_K &&
           ids->nb[0] == sizeof(int32_t) && (src1->ne[2] == 1 || ntok > 1) && src1->ne[3] == 1 &&
           (src1->ne[1] == 1 || src1->ne[1] == n_used) && src1->nb[0] == sizeof(float) &&
           dst->nb[0] == sizeof(float) && src0->ne[3] == 1 && src0->ne[0] % QK_K == 0 &&
           (src0->nb[1] % 16 == 0 || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K) && src0->nb[1] % 2 == 0 &&
           (src0->nb[2] % 16 == 0 || src0->type == GGML_TYPE_Q3_K) && src0->nb[2] % 2 == 0 &&
           (uintptr_t) src0->data % 16 == 0; // Q6_K/Q3_K rows are staged, so only 2-byte aligned rows are needed
}

// MUL_MAT_ID with K = one super-block (Qwen4 routed ffn_down per card under -sm tensor): GGML_CUDA_ID_GS1 = 0 -> GS = 2 (v5.51),
// 1 -> GS = 1 with the same rows per lane (half the blocks), 2 -> GS = 1 with half the rows per lane (same grid as GS = 2),
// 3 (default) -> Q6_K as 1, K-quants as 2 (GS1 census: Q6_K down 14.3 us at 1 vs 16.7 at 2, Q5_K 13.3 vs 10.7; PF1: qwen4
// served decode +0.5..0.7 % vs 2). All are bit-identical (per-row sums do not depend on R or on the row sets per warp).
static int gp100_id_gs1_mode() {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_ID_GS1"); return e ? atoi(e) : 3; }();
    return mode;
}

template <ggml_type type, int R, bool GLU, bool MT>
static void gp100_launch_id_mt(const ggml_tensor * src0, const void * G, const half * y, const float2 * ys, const float * s16, float * dst,
                               const int32_t * ids, const int n_used, const int ncols_y, const int64_t stride_dst, const int ntok,
                               const gp100_id_mt mt, cudaStream_t stream) {
    const int nrows = src0->ne[1];
    const int ny    = n_used * ntok;    // grid y: every (token, slot) pair (MT), or the slots of the one token
    const dim3 grid((nrows + 4*R - 1) / (4*R), ny);
    // short K: 2 row sets per warp (GGML_CUDA_HYBRID_ID_GS=4 turns it off); K = one super-block: 4 row sets of 8 lanes
    // (gp100_id_gs1_mode() != 0)
    static const bool gs_off = [] { const char * e = getenv("GGML_CUDA_HYBRID_ID_GS"); return e && e[0] == '4'; }();
    const int nsb = src0->ne[0] / QK_K;
    if constexpr (type == GGML_TYPE_Q3_K) {
        gp100_mmvq_q3_K_id<R, GLU, MT><<<grid, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, s16, dst,
            ids, nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        return;
    } else {
    if (nsb == 1 && !gs_off && gp100_id_gs1_mode() != 0) {
        const dim3 grid1((nrows + 16*R - 1) / (16*R), ny);
        if constexpr (type == GGML_TYPE_Q6_K) {
            gp100_mmvq_q6_K_id<R, GLU, 1, true, MT><<<grid1, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, s16, dst,
                ids, nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        } else {
            gp100_mmvq_kq_id<type, R, GLU, 1, MT><<<grid1, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, dst, ids,
                nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        }
        return;
    }
    if constexpr (type == GGML_TYPE_Q6_K) {
        // short K (ffn_down, 8 of 256 experts, us): staged 4 groups 36.0 -> staged 2 row sets 29.2 -> unstaged 2 row sets 25.4.
        // Unstaged loses at long K (2048: 23.6 vs 22.5 staged), so the staged kernel keeps that case.
        if (nsb <= 2 && !gs_off) {
            const dim3 grid2((nrows + 8*R - 1) / (8*R), ny);
            gp100_mmvq_q6_K_id<R, GLU, 2, true, MT><<<grid2, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, s16, dst,
                ids, nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        } else {
            gp100_mmvq_q6_K_id<R, GLU, 4, false, MT><<<grid, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, s16, dst,
                ids, nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        }
    } else {
        GGML_UNUSED(s16);
        if (nsb <= 2 && !gs_off) {
            const dim3 grid2((nrows + 8*R - 1) / (8*R), ny);
            gp100_mmvq_kq_id<type, R, GLU, 2, MT><<<grid2, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, dst, ids,
                nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        } else {
            gp100_mmvq_kq_id<type, R, GLU, 4, MT><<<grid, 128, 0, stream>>>((const char *) src0->data, (const char *) G, y, ys, dst, ids,
                nrows, nsb, src0->nb[1] / ggml_type_size(type), src0->nb[2], ncols_y, stride_dst, mt);
        }
    }
    }
}

template <ggml_type type, int R, bool GLU>
static void gp100_launch_id(const ggml_tensor * src0, const void * G, const half * y, const float2 * ys, const float * s16, float * dst,
                            const int32_t * ids, const int n_used, const int ncols_y, const int64_t stride_dst, const int ntok,
                            const gp100_id_mt mt, cudaStream_t stream) {
    if (ntok > 1) {
        gp100_launch_id_mt<type, R, GLU, true >(src0, G, y, ys, s16, dst, ids, n_used, ncols_y, stride_dst, ntok, mt, stream);
    } else {
        gp100_launch_id_mt<type, R, GLU, false>(src0, G, y, ys, s16, dst, ids, n_used, ncols_y, stride_dst, 1,    mt, stream);
    }
}

template <ggml_type type, bool GLU>
static void gp100_dispatch_id(const ggml_tensor * src0, const void * G, const half * y, const float2 * ys, const float * s16, float * dst,
                              const int32_t * ids, const int n_used, const int ncols_y, const int64_t stride_dst, const int ntok,
                              const gp100_id_mt mt, cudaStream_t stream) {
    // same rows-per-warp choice as the dense kernel (expert matrices are small: qwen35moe 512 / 2048 rows)
    const int nrows = src0->ne[1];
    int R = gp100_rows_override(nrows, GLU);
    if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K) {
        R = R == 0 ? (GLU ? 2 : 4) : std::min(R, GLU ? 2 : 4); // shared staging
    } else if (R == 0) {
        R = nrows < 2048 ? (GLU ? 1 : 2) : (GLU ? 4 : 8);
    }
    if (type != GGML_TYPE_Q3_K && src0->ne[0] == QK_K && (gp100_id_gs1_mode() == 2 || (gp100_id_gs1_mode() == 3 && type != GGML_TYPE_Q6_K))) {
        R = std::max(1, R / 2);   // GS = 1 keeps GS = 2's rows per warp and grid
    }
    switch (R) {
        case 1:  gp100_launch_id<type, 1, GLU>(src0, G, y, ys, s16, dst, ids, n_used, ncols_y, stride_dst, ntok, mt, stream); break;
        case 2:  gp100_launch_id<type, 2, GLU>(src0, G, y, ys, s16, dst, ids, n_used, ncols_y, stride_dst, ntok, mt, stream); break;
        case 4:  gp100_launch_id<type, 4, GLU>(src0, G, y, ys, s16, dst, ids, n_used, ncols_y, stride_dst, ntok, mt, stream); break;
        default:
            if constexpr (type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q3_K) {
                gp100_launch_id<type, 8, GLU>(src0, G, y, ys, s16, dst, ids, n_used, ncols_y, stride_dst, ntok, mt, stream);
            }
            break;
    }
}

void ggml_cuda_gp100_mmvq_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                             ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const int64_t K       = src0->ne[0];
    const int     ncols_y = src1->ne[1];
    const int     n_used  = ids->ne[0];
    const int     ntok    = dst->ne[2];   // 1, or 2..8 (gp100_id_mt_max)

    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    size_t off_ys, off_s16;
    // MT: the T tokens' activation columns flattened (ncols_y per token; one shared input per token is ne[1] = 1 at nb[2])
    const int64_t col_stride = ncols_y == 1 && ntok > 1 ? src1->nb[2] / sizeof(float) : src1->nb[1] / sizeof(float);
    char * base = gp100_prep(ctx, src1, K, ncols_y * ntok, tmp, off_ys, off_s16, col_stride);
    const half   * y   = (const half   *) base;
    const float2 * ys  = (const float2 *) (base + off_ys);
    const float  * s16 = (const float  *) (base + off_s16);

    const int32_t * ids_d      = (const int32_t *) ids->data;
    float         * dst_d      = (float *) dst->data;
    const int64_t   stride_dst = dst->nb[1] / sizeof(float);
    const void    * G          = fusion ? fusion->gate->data : nullptr;
    const gp100_id_mt mt = { n_used, (int) (ids->nb[1] / sizeof(int32_t)), (int64_t) (dst->nb[2] / sizeof(float)) };
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            if (fusion) { gp100_dispatch_id<GGML_TYPE_Q4_K, true >(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            else        { gp100_dispatch_id<GGML_TYPE_Q4_K, false>(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            break;
        case GGML_TYPE_Q5_K:
            if (fusion) { gp100_dispatch_id<GGML_TYPE_Q5_K, true >(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            else        { gp100_dispatch_id<GGML_TYPE_Q5_K, false>(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            break;
        case GGML_TYPE_Q6_K:
            if (fusion) { gp100_dispatch_id<GGML_TYPE_Q6_K, true >(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            else        { gp100_dispatch_id<GGML_TYPE_Q6_K, false>(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            break;
        case GGML_TYPE_Q3_K:
            if (fusion) { gp100_dispatch_id<GGML_TYPE_Q3_K, true >(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            else        { gp100_dispatch_id<GGML_TYPE_Q3_K, false>(src0, G, y, ys, s16, dst_d, ids_d, n_used, ncols_y, stride_dst, ntok, mt, stream); }
            break;
        default: GGML_ABORT("unsupported type for the GP100 MUL_MAT_ID path");
    }
}

// Fused RMS_NORM * weight for one row, which also produces the fp16 activations for the matmuls that consume
// it. The stock kernel runs the whole 5120-float row in ONE block (latency bound, ~9.4 us in situ); here every
// block recomputes sum(x^2) for the full row from L2 (20 KB) and then handles its own 32-element chunks.
// Writes the fp32 result the graph expects AND y/ys/s16 into the activation cache, keyed to the MUL node, so
// the following matmuls skip their own conversion.
static __global__ void gp100_rms_norm_mul_prep(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                                               half * __restrict__ y, float2 * __restrict__ ys, float * __restrict__ s16,
                                               const int K, const float eps) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float red[4];
    const float4 * x4 = (const float4 *) x;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
        const float4 v = __ldg(x4 + i);
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFF, ss, o);
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        red[threadIdx.x / WARP_SIZE] = ss;
    }
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    const float scale = rsqrtf(ss / K + eps);

    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE; // 32-block
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= K / 32) {
        return;
    }
    const float v = scale * x[b * 32 + l] * w[b * 32 + l];
    out[b * 32 + l] = v;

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
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, w, out, y, ys, s16, K, eps);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// ---- p100-series: qwen4exp hyper-connection SCALE -> SILU -> [prep] -> MUL_MAT(w_up, Q8_0) -> DSV4_HC_PRE(gated) in one launch ----
// Design after stew675/llama-cpp-rdna-boosts block 0010 (hc-mix.cu, hc_mix_up_collapse_q8: the up dots and the stream collapse in
// one kernel); written here on our GP100 Q8_0 matvec. One token. raw = the down matmul's output [n_raw] (lo rows, then the inject
// rows); every block rebuilds silu(scale * raw[:n_lo]) and its fp16 activations in shared memory (gp100_prep_act's 32-value
// blocks), block 0 also stores the SCALE output (the inject rows are read by the next hc_post). Warp w of block b owns output
// e = 4b + w: its R = HC rows are e + r*n_embd (the rows hc_pre combines), each dotted exactly as gp100_mmvq_b32<Q8_0> does
// (same staging, same fp16 accumulation, same warp reduction), then lane 0 applies dsv4_hc_pre_f32<gated>'s collapse.
// REMAP (default; GGML_CUDA_HC_UP_REMAP=0 = the original lane layout): HC * NB = 32 (row, block) dots, one per lane -- lane ->
// row r = lane / NB, block = lane % NB -- instead of 8 live lanes walking the 4 rows in turn (24 lanes idle, a 4x longer chain).
// Bit-identical: each (row, block) product is the same fmaf, and the old warp reduce xor 16, 8 only added +0.0 to lanes 0..7
// before the xor 4, 2, 1 tree that each 8-lane group now runs on its own row. Recipe: Megla123/Scream-P100 hc "DUAL" (8a17783).
template <int HC, int NB, bool REMAP>
static __global__ void __launch_bounds__(128) gp100_hc_up_q8_0(
        const float * __restrict__ raw, const float scale_lo, const float bias_lo, float * scaled_out, const int n_raw,
        const void * __restrict__ vW, const int stride_row, const float * __restrict__ xn,
        float * __restrict__ dst, const int n_embd, const float pre_scale) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    typedef block_q8_0 block;
    constexpr int BS     = sizeof(block);
    constexpr int SEG_U4 = 32 * BS / sizeof(uint4);   // gp100_mmvq_b32's stage width (lane offsets are the same)
    constexpr int NU4    = (NB * BS + 15) / 16;        // what one row of NB blocks actually occupies
    constexpr int n_lo   = NB * 32;
    __shared__ uint4  stage[4][HC][NU4 + 1];
    __shared__ __align__(16) half ysh[NB * 32];
    __shared__ float2 yssh[NB];

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    // the inject rows of the SCALE output (read later by the next hc_post): block 0 only, each value read before it is written
    // by the same thread, so SCALE may run in place over the matmul output. No block reads raw[n_lo:] otherwise.
    if (blockIdx.x == 0) {
        for (int j = n_lo + tid; j < n_raw; j += blockDim.x) {
            scaled_out[j] = scale_lo * raw[j] + bias_lo;
        }
    }
    // SCALE (scale_f32: scale * x + bias) -> SILU -> gp100_prep_act, one 32-value block per warp
    for (int b = warp; b < NB; b += 4) {
        const float v = ggml_cuda_op_silu_single(scale_lo * raw[b * 32 + lane] + bias_lo);
        float a = fabsf(v);
        float s = v;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
            s += __shfl_xor_sync(0xFFFFFFFF, s, o);
        }
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
        s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
        int e = 0;
        if (a > 0.0f) {
            frexpf(a, &e);
        }
        const int k = 15 - e;
        ysh[b * 32 + lane] = __float2half_rn(ldexpf(v, k));
        if (lane == 0) {
            yssh[b] = make_float2(ldexpf(1.0f, 24 - k), s);
        }
    }
    __syncthreads();

    const int e = blockIdx.x * 4 + warp;
    if (e >= n_embd) {
        return;
    }
    float sum[HC];
#pragma unroll
    for (int r = 0; r < HC; r++) {
        sum[r] = 0.0f;
    }
    // gp100_mmvq_b32's c0 = 0 iteration (one chunk of NB <= 32 blocks)
    uint4 v0[HC];
#pragma unroll
    for (int r = 0; r < HC; r++) {
        const uint4 * src = (const uint4 *) ((const block *) vW + (int64_t) (e + r * n_embd) * stride_row);
        v0[r] = lane < NU4 ? __ldg(src + lane) : make_uint4(0, 0, 0, 0);
    }
    static_assert(NU4 <= 32, "one load per lane");
    __syncwarp();
#pragma unroll
    for (int r = 0; r < HC; r++) {
        if (lane < NU4 + 1) {
            stage[warp][r][lane] = v0[r];   // lane NU4 stores the zero word the funnel shift of the last block may touch
        }
    }
    __syncwarp();

    if constexpr (REMAP) {
        static_assert(HC * NB == WARP_SIZE, "one (row, block) dot per lane");
        const int rr = lane / NB;
        const int bl = lane % NB;
        const uint4 * yp = (const uint4 *) (ysh + 32 * bl);
        const uint4 yv[4] = {yp[0], yp[1], yp[2], yp[3]};
        const float2 sc = yssh[bl];
        const half2 * Y = (const half2 *) yv;
        const uint8_t  * bb  = (const uint8_t *) &stage[warp][rr][0] + BS * bl;
        const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
        const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
        const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
        const int      qo  = (shf + 16) / 32;
        const uint32_t qsh = (shf + 16) % 32;
        half2 acc = __float2half2_rn(0.0f);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u;
            const uint32_t p0 = __byte_perm(q, 0, 0x4140);
            const uint32_t p1 = __byte_perm(q, 0, 0x4342);
            acc = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc);
            acc = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc);
        }
        const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
        float sr = fmaf(__half2float(d), fmaf(s, sc.x, -128.0f * sc.y), 0.0f);
#pragma unroll
        for (int o = NB / 2; o > 0; o >>= 1) {
            sr += __shfl_xor_sync(0xFFFFFFFF, sr, o);
        }
#pragma unroll
        for (int r = 0; r < HC; r++) {
            sum[r] = __shfl_sync(0xFFFFFFFF, sr, r * NB);
        }
    } else {
    const bool act = lane < NB;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const uint4 * yp = (const uint4 *) (ysh + 32 * (act ? lane : 0));
    const uint4 yv[4] = {act ? yp[0] : zero4, act ? yp[1] : zero4, act ? yp[2] : zero4, act ? yp[3] : zero4};
    const float2 sc = act ? yssh[lane] : make_float2(0.0f, 0.0f);
    const half2 * Y = (const half2 *) yv;
#pragma unroll
    for (int r = 0; r < HC; r++) {
        if (!act) {
            continue;
        }
        const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + BS * lane;
        const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
        const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
        const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
        const int      qo  = (shf + 16) / 32;
        const uint32_t qsh = (shf + 16) % 32;
        half2 acc = __float2half2_rn(0.0f);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u;
            const uint32_t p0 = __byte_perm(q, 0, 0x4140);
            const uint32_t p1 = __byte_perm(q, 0, 0x4342);
            acc = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc);
            acc = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc);
        }
        const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
        sum[r] = fmaf(__half2float(d), fmaf(s, sc.x, -128.0f * sc.y), sum[r]);
    }
#pragma unroll
    for (int r = 0; r < HC; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
    }
    }   // REMAP
    if (lane == 0) {   // dsv4_hc_pre_f32<true>: x = xn [n_embd, HC], weights = the up rows
        float acc = 0.0f;
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            const float xv = xn[e + ih * n_embd];
            const float wv = 1.0f / (1.0f + expf(-sum[ih]));
            acc += xv * wv;
        }
        dst[e] = pre_scale * acc;
    }
#else
    GGML_UNUSED_VARS(raw, scale_lo, bias_lo, scaled_out, n_raw, vW, stride_row, xn, dst, n_embd, pre_scale);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// ---- p100-series: the same hc_up chain on 2..8 tokens (MTP verify batches, --parallel overlap, short prompts) ----
// Unfused, a T-token chain is SCALE -> SILU (of the strided lo view) -> quantize_q8_1 -> mul_mat_vec_q<Q8_0, T> -> DSV4_HC_PRE,
// five launches: the GP100 matvecs take Q8_0 at one column only and K = 256 is too short for h1. Here it is one launch,
// bit-identical to that chain. Every block rebuilds the T tokens' q8_1 activations in shared memory exactly as quantize_q8_1 does
// (amax / 127, roundf(x / d), d read back through half as vec_dot_q8_0_q8_1 reads it); each warp then owns EPW outputs e in turn
// and dots their HC rows exactly as mul_mat_vec_q<Q8_0, T>'s Pascal geometry does at K = 256 (split rows, one K pass of 8 blocks:
// lane l reads block l / 4, ints 2 * (l % 4) + {0, 1}; d8_0 * d8_1 * sumi; one 32-lane butterfly per (row, token)), and lane t
// applies dsv4_hc_pre_f32<gated> to token t. Idea-from: buun (7b7fa9163, the fused DSv4 hc_pre chain on up to 8 tokens).
template <int HC, int NB, int T, int EPW>
static __global__ void __launch_bounds__(128) gp100_hc_up_q8_0_mt(
        const float * raw, const float scale_lo, const float bias_lo, float * scaled_out, const int n_raw,
        const void * __restrict__ vW, const int stride_row, const float * __restrict__ xn,
        float * __restrict__ dst, const int n_embd, const float pre_scale) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    typedef block_q8_0 block;
    constexpr int BS   = sizeof(block);
    constexpr int NU4  = (NB * BS + 15) / 16;   // one row of NB blocks
    constexpr int n_lo = NB * 32;
    static_assert(NB == 8, "mul_mat_vec_q<Q8_0>'s one-pass geometry: 8 blocks = one warp's K run (vdr 2, 4 lanes per block)");
    static_assert(NU4 < 32, "one load per lane, plus the zero word");
    __shared__ uint4 stage[4][HC][NU4 + 1];
    __shared__ int   yq[T][NB * 8];   // q8_1 quants, 4 per int as get_int_b4 reads them
    __shared__ float yd[T][NB];       // q8_1 d as vec_dot_q8_0_q8_1 reads it (__low2half(ds) -> float)

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    // the inject rows of the SCALE output (read by the next hc_post): block 0 only, as in the one-token kernel (SCALE may be in
    // place: each value is read before the same thread writes it, and no block reads raw[n_lo:] otherwise)
    if (blockIdx.x == 0) {
        for (int t = 0; t < T; t++) {
            for (int j = n_lo + tid; j < n_raw; j += blockDim.x) {
                scaled_out[t * n_raw + j] = scale_lo * raw[t * n_raw + j] + bias_lo;
            }
        }
    }
    // SCALE (scale_f32) -> SILU -> quantize_q8_1, one 32-value block per warp
    for (int g = warp; g < T * NB; g += 4) {
        const int   t  = g / NB;
        const int   b  = g % NB;
        const float xi = ggml_cuda_op_silu_single(scale_lo * raw[t * n_raw + b * 32 + lane] + bias_lo);
        float amax = fabsf(xi);
        amax = warp_reduce_max<QK8_1>(amax);
        const float  d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
        ((int8_t *) yq[t])[b * 32 + lane] = q;
        if (lane == 0) {
            yd[t][b] = __low2float(make_half2(d, 0.0f));
        }
    }
    __syncthreads();

    const int sb = lane / 4;         // the q8_0 block this lane reads (mul_mat_vec_q: sub)
    const int kq = 2 * (lane % 4);   // its first int (kqs)
#pragma unroll 1
    for (int k = 0; k < EPW; k++) {
        const int e = (blockIdx.x * EPW + k) * 4 + warp;
        if (e >= n_embd) {
            break;
        }
        uint4 v0[HC];
#pragma unroll
        for (int r = 0; r < HC; r++) {
            const uint4 * src = (const uint4 *) ((const block *) vW + (int64_t) (e + r * n_embd) * stride_row);
            v0[r] = lane < NU4 ? __ldg(src + lane) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();   // the previous output's readers are done with the stage
#pragma unroll
        for (int r = 0; r < HC; r++) {
            if (lane < NU4 + 1) {
                stage[warp][r][lane] = v0[r];   // lane NU4 stores the zero word the last funnel shift may touch
            }
        }
        __syncwarp();

        float res[HC][T];
#pragma unroll
        for (int r = 0; r < HC; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + BS * sb;
            const float      d0  = __half2float(*(const half *) bb);
            const uint8_t  * qa  = bb + sizeof(ggml_half) + 4 * kq;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) qa & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) qa & 3) * 8;
            const int v0i = (int) __funnelshift_r(w[0], w[1], shf);
            const int v1i = (int) __funnelshift_r(w[1], w[2], shf);
#pragma unroll
            for (int t = 0; t < T; t++) {
                // vec_dot_q8_0_q8_1_impl<float, 2>, then mul_mat_vec_q's tmp += and warp_reduce_sum
                int sumi = ggml_cuda_dp4a(v0i, yq[t][sb * 8 + kq + 0], 0);
                sumi     = ggml_cuda_dp4a(v1i, yq[t][sb * 8 + kq + 1], sumi);
                const float d1 = yd[t][sb];
                float s = 0.0f;
                s += d0*d1 * ((float) sumi);
                res[r][t] = warp_reduce_sum<WARP_SIZE>(s);
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (lane == t) {   // dsv4_hc_pre_f32<true>: x = xn [n_embd, HC, T], weights = the up rows of token t
                float sum = 0.0f;
#pragma unroll
                for (int ih = 0; ih < HC; ++ih) {
                    const float xv = xn[e + ih * n_embd + t * HC * n_embd];
                    const float wv = 1.0f / (1.0f + expf(-res[ih][t]));
                    sum += xv * wv;
                }
                dst[e + t * n_embd] = pre_scale * sum;
            }
        }
    }
#else
    GGML_UNUSED_VARS(raw, scale_lo, bias_lo, scaled_out, n_raw, vW, stride_row, xn, dst, n_embd, pre_scale);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// outputs per warp of the multi-token kernel (GGML_CUDA_HC_UP_MT_EPW 1, 2 or 4): more = fewer blocks rebuilding the activations
static int gp100_hc_up_mt_epw() {
    static const int epw = [] { const char * e = getenv("GGML_CUDA_HC_UP_MT_EPW"); const int v = e ? atoi(e) : 2; return v >= 4 ? 4 : v >= 2 ? 2 : 1; }();
    return epw;
}

template <int T>
static void gp100_hc_up_mt_launch(const int epw, const float * raw, const float scale_lo, const float bias_lo, float * scaled_out,
        const int n_raw, const void * W, const int stride_row, const float * xn, float * dst, const int n_embd, const float pre_scale,
        cudaStream_t stream) {
    const unsigned nblk = (unsigned) ((n_embd + 4 * epw - 1) / (4 * epw));
    auto kern = epw == 4 ? gp100_hc_up_q8_0_mt<4, 8, T, 4> : epw == 2 ? gp100_hc_up_q8_0_mt<4, 8, T, 2> : gp100_hc_up_q8_0_mt<4, 8, T, 1>;
    kern<<<nblk, 128, 0, stream>>>(raw, scale_lo, bias_lo, scaled_out, n_raw, W, stride_row, xn, dst, n_embd, pre_scale);
}

static bool gp100_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

bool ggml_cuda_gp100_hc_up(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, ggml_tensor * scale_dst_unused,
                           const ggml_tensor * mm_up, ggml_tensor * hc_pre) {
    GGML_UNUSED(scale_dst_unused);
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL) {
        return false;
    }
    const ggml_tensor * raw = scale->src[0];
    const ggml_tensor * W   = mm_up->src[0];
    const ggml_tensor * x   = hc_pre->src[0];
    const int64_t n_lo   = W->ne[0];
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    // the fused launch reads raw and xn in every block while it writes hc_pre's dst (and block 0 the SCALE output): no output may
    // land on an input that died inside the fused span (buun e8aa4579b1 class); SCALE alone may run in place over raw
    if (gp100_ranges_overlap(hc_pre, raw) || gp100_ranges_overlap(hc_pre, x) || gp100_ranges_overlap(hc_pre, scale) ||
            gp100_ranges_overlap(scale, x) || (scale->data != raw->data && gp100_ranges_overlap(scale, raw))) {
        GGML_CUDA_HC_REFUSE("hc_up: an output overlaps an input\n");
        return false;
    }
    if (T > 1) {
        const ggml_tensor * act = mm_up->src[1];
        const int64_t n_raw = scale->ne[0];
        if (W->type != GGML_TYPE_Q8_0 || hc != 4 || T > 8 || n_lo != 256 || n_raw < n_lo || n_raw > 1024 ||
            W->ne[1] != hc * n_embd || n_embd % 4 != 0 || raw->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
            x->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32 || act->type != GGML_TYPE_F32 ||
            scale->ne[1] != T || ggml_nrows(scale) != T || !ggml_are_same_shape(raw, scale) || act->ne[0] != n_lo ||
            ggml_nrows(act) != T || mm_up->ne[1] != T || hc_pre->ne[0] != n_embd || hc_pre->ne[1] != T ||
            ggml_nrows(hc_pre) != T || !ggml_is_contiguous(raw) || !ggml_is_contiguous(scale) || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(hc_pre) || (uintptr_t) W->data % 16 != 0 || W->nb[1] % 16 != 0 ||
            ggml_get_op_params_i32(hc_pre, 1) == 0) {
            GGML_CUDA_HC_REFUSE("hc_up mt: shape/type (W %s %lld x %lld, hc %lld, T %lld, n_raw %lld)\n", ggml_type_name(W->type),
                (long long) W->ne[0], (long long) W->ne[1], (long long) hc, (long long) T, (long long) n_raw);
            return false;
        }
        const int     epw = gp100_hc_up_mt_epw();
        const float * rp  = (const float *) raw->data;
        const float   sl  = ggml_get_op_params_f32(scale, 0);
        const float   bl  = ggml_get_op_params_f32(scale, 1);
        float       * so  = (float *) scale->data;
        const int     sr  = (int) (W->nb[1] / ggml_type_size(W->type));
        const float * xp  = (const float *) x->data;
        float       * dp  = (float *) hc_pre->data;
        const float   ps  = ggml_get_op_params_f32(hc_pre, 0);
        const int     nr  = (int) n_raw;
        const int     ne  = (int) n_embd;
        cudaStream_t  st  = ctx.stream();
        switch (T) {
            case 2:  gp100_hc_up_mt_launch<2>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
            case 3:  gp100_hc_up_mt_launch<3>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
            case 4:  gp100_hc_up_mt_launch<4>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
            case 5:  gp100_hc_up_mt_launch<5>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
            case 6:  gp100_hc_up_mt_launch<6>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
            case 7:  gp100_hc_up_mt_launch<7>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
            default: gp100_hc_up_mt_launch<8>(epw, rp, sl, bl, so, nr, W->data, sr, xp, dp, ne, ps, st); break;
        }
        return true;
    }
    const int64_t n_raw  = ggml_nelements(scale);
    if (W->type != GGML_TYPE_Q8_0 || hc != 4 || T != 1 || n_lo != 256 || n_raw < n_lo || n_raw > 1024 ||
        W->ne[1] != hc * n_embd || n_embd % 4 != 0 || raw->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(raw) || !ggml_is_contiguous(scale) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(hc_pre) || (uintptr_t) W->data % 16 != 0 || W->nb[1] % 16 != 0 ||
        ggml_get_op_params_i32(hc_pre, 1) == 0) {
        GGML_CUDA_HC_REFUSE("hc_up: shape/type (W %s %lld x %lld, hc %lld, T %lld, n_raw %lld)\n", ggml_type_name(W->type),
            (long long) W->ne[0], (long long) W->ne[1], (long long) hc, (long long) T, (long long) n_raw);
        return false;
    }
    static const bool remap = getenv("GGML_CUDA_HC_UP_REMAP") == nullptr || atoi(getenv("GGML_CUDA_HC_UP_REMAP")) != 0;
    auto kern = remap ? gp100_hc_up_q8_0<4, 8, true> : gp100_hc_up_q8_0<4, 8, false>;
    kern<<<(unsigned) ((n_embd + 3) / 4), 128, 0, ctx.stream()>>>((const float *) raw->data,
        ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1), (float *) scale->data, (int) n_raw,
        W->data, (int) (W->nb[1] / ggml_type_size(W->type)), (const float *) x->data, (float *) hc_pre->data, (int) n_embd,
        ggml_get_op_params_f32(hc_pre, 0));
    return true;
}

char * ggml_cuda_gp100_act_cache_claim_cols(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const int64_t K, const int64_t ncols,
                                            const int64_t sx, size_t * off_ys, size_t * off_s16) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL || !gp100_cache_enabled() || K % 32 != 0 || ncols < 1 ||
        K * ncols > GP100_ACT_CACHE_MAX_K) {
        return nullptr;
    }
    bool hit;
    gp100_act_cache & c = gp100_cache_slot(ctx, key, K, ncols, sx, hit);
    *off_ys  = GP100_OFF_YS;
    *off_s16 = GP100_OFF_S16;
    return c.buf;
}

// p100-series (GGML_CUDA_NC_FUSE bit 16): gp100_rms_norm_mul_prep with NemoChonk's stream read in front, x[i] = sum_k rw[k] * st[k + i*KS]
// (mul_mat of the [KS, 1] read weights with the [KS, K] streams): one launch instead of the read's and the norm's.
template <int KS>
static __global__ void gp100_hc_read_rms_norm_mul_prep(const float * __restrict__ rw, const float * __restrict__ st,
                                                       const float * __restrict__ w, float * __restrict__ out,
                                                       half * __restrict__ y, float2 * __restrict__ ys, float * __restrict__ s16,
                                                       const int K, const float eps) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float red[4];
    float r[KS];
#pragma unroll
    for (int k = 0; k < KS; k++) {
        r[k] = rw[k];
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float x = 0.0f;
#pragma unroll
        for (int k = 0; k < KS; k++) {
            x += r[k] * __ldg(st + (int64_t) i * KS + k);
        }
        ss += x * x;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFF, ss, o);
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        red[threadIdx.x / WARP_SIZE] = ss;
    }
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    const float scale = rsqrtf(ss / K + eps);

    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE; // 32-block
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= K / 32) {
        return;
    }
    float x = 0.0f;
#pragma unroll
    for (int k = 0; k < KS; k++) {
        x += r[k] * __ldg(st + (int64_t) (b * 32 + l) * KS + k);
    }
    const float v = scale * x * w[b * 32 + l];
    out[b * 32 + l] = v;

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
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(rw, st, w, out, y, ys, s16, K, eps);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// rw = the [KS] read weights, st = the [KS, K] streams (contiguous), mul = MUL(RMS_NORM(read), w): false = not applicable, nothing launched
bool ggml_cuda_gp100_hc_read_rms_norm_mul(ggml_backend_cuda_context & ctx, const float * rw, const float * st, const int KS,
                                          const ggml_tensor * rms_norm, ggml_tensor * mul) {
    static const bool disabled = getenv("GGML_CUDA_GP100_NO_NORM_FUSION") != nullptr;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (disabled || cc != GGML_CUDA_CC_PASCAL || !gp100_cache_enabled() || KS < 2 || KS > 4) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const int64_t K = rms_norm->ne[0];
    if (w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || ggml_nrows(rms_norm) != 1 || ggml_nrows(w) != 1 || w->ne[0] != K ||
        ggml_nrows(mul) != 1 || mul->ne[0] != K || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) ||
        K % QK_K != 0 || K > GP100_ACT_CACHE_MAX_K) {
        return false;
    }
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    bool hit;
    gp100_act_cache & c = gp100_cache_slot(ctx, mul, K, 1, 0, hit);
    const int nb32 = K / 32;
    half *   y   = (half *) c.buf;
    float2 * ys  = (float2 *) (c.buf + GP100_OFF_YS);
    float *  s16 = (float *) (c.buf + GP100_OFF_S16);
    const float * wd = (const float *) w->data;
    float * out = (float *) mul->data;
    switch (KS) {
        case 2: gp100_hc_read_rms_norm_mul_prep<2><<<(nb32 + 3) / 4, 128, 0, ctx.stream()>>>(rw, st, wd, out, y, ys, s16, K, eps); break;
        case 3: gp100_hc_read_rms_norm_mul_prep<3><<<(nb32 + 3) / 4, 128, 0, ctx.stream()>>>(rw, st, wd, out, y, ys, s16, K, eps); break;
        case 4: gp100_hc_read_rms_norm_mul_prep<4><<<(nb32 + 3) / 4, 128, 0, ctx.stream()>>>(rw, st, wd, out, y, ys, s16, K, eps); break;
    }
    return true;
}

// p100-series (GGML_CUDA_NC_FUSE bit 1024): NemoChonk stream write (hc_write_small_k: dst[n, m] = w[m] * u[n] + sum_k mix[m, k] * s[n, k])
// and the one or two stream reads behind it (gp100_hc_read_rms_norm_mul_prep on the written streams) in ONE launch instead of two or
// three. Every block computes the new streams of the whole row from the OLD ones for the norms' sums, then writes its own 32-value
// chunks: the new streams, each read's norm output and each read's fp16 prep. The outputs must not overlap s or u (the caller checks).
// The stream and read expressions are those of the kernels it replaces, in their order.
struct gp100_hc_wr_args {
    const float * mix; int64_t sm1;
    const float * s;   int64_t ss1;
    const float * w;   int64_t sw1;
    const float * u;   int64_t su1;
    float *       dst;                 // [KS, K] contiguous
    int           nr;
    const float * rw[2];
    const float * nw[2];
    float *       out[2];
    half *        y[2];
    float2 *      ys[2];
    float *       s16[2];
    float         eps[2];
    int           K;
};

template <int KS>
static __global__ void __launch_bounds__(128) gp100_hc_write_read_prep(const gp100_hc_wr_args a) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float red[2][4];
    float mixv[KS][KS], wv[KS], r[2][KS];
#pragma unroll
    for (int m = 0; m < KS; m++) {
        wv[m] = a.w[m * a.sw1];
#pragma unroll
        for (int k = 0; k < KS; k++) {
            mixv[m][k] = a.mix[m * a.sm1 + k];
        }
    }
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
        for (int k = 0; k < KS; k++) {
            r[q][k] = q < a.nr ? a.rw[q][k] : 0.0f;
        }
    }
    auto column = [&](const int64_t n, float * o) {
        float yv[KS];
#pragma unroll
        for (int k = 0; k < KS; k++) {
            yv[k] = __ldg(a.s + n * a.ss1 + k);
        }
        const float un = __ldg(a.u + n * a.su1);
#pragma unroll
        for (int m = 0; m < KS; m++) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < KS; k++) {
                acc += mixv[m][k] * yv[k];
            }
            float b = 0.0f;
            b += wv[m] * un;
            o[m] = __fadd_rn(b, acc);
        }
    };
    float ss[2] = { 0.0f, 0.0f };
    for (int i = threadIdx.x; i < a.K; i += blockDim.x) {
        float o[KS];
        column(i, o);
#pragma unroll
        for (int q = 0; q < 2; q++) {
            float x = 0.0f;
#pragma unroll
            for (int k = 0; k < KS; k++) {
                x += r[q][k] * o[k];
            }
            ss[q] += x * x;
        }
    }
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ss[q] += __shfl_xor_sync(0xFFFFFFFF, ss[q], o);
        }
        if (threadIdx.x % WARP_SIZE == 0) {
            red[q][threadIdx.x / WARP_SIZE] = ss[q];
        }
    }
    __syncthreads();

    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE; // 32-block
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= a.K / 32) {
        return;
    }
    const int64_t e = (int64_t) b * 32 + l;
    float o[KS];
    column(e, o);
#pragma unroll
    for (int m = 0; m < KS; m++) {
        a.dst[e * KS + m] = o[m];
    }
#pragma unroll
    for (int q = 0; q < 2; q++) {
        if (q >= a.nr) {
            break;
        }
        const float sq    = red[q][0] + red[q][1] + red[q][2] + red[q][3];
        const float scale = rsqrtf(sq / a.K + a.eps[q]);
        float x = 0.0f;
#pragma unroll
        for (int k = 0; k < KS; k++) {
            x += r[q][k] * o[k];
        }
        const float v = scale * x * a.nw[q][e];
        a.out[q][e] = v;

        float av = fabsf(v);
        float sv = v;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFF, av, d));
            sv += __shfl_xor_sync(0xFFFFFFFF, sv, d);
        }
        if (l % 16 == 0) {
            a.s16[q][2 * b + l / 16] = sv;
        }
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFF, av, 16));
        sv += __shfl_xor_sync(0xFFFFFFFF, sv, 16);
        int ex = 0;
        if (av > 0.0f) {
            frexpf(av, &ex);
        }
        const int kk = 15 - ex;
        a.y[q][e] = __float2half_rn(ldexpf(v, kk));
        if (l == 0) {
            a.ys[q][b] = make_float2(ldexpf(1.0f, 24 - kk), sv);
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// mm_w = MUL_MAT(w [1, KS], u [1, K]), mm_mix = MUL_MAT(mix [KS, KS], s [KS, K]), add = their sum (the new streams); read q:
// rw[q] = the [KS] read weights, mul[q] = MUL(RMS_NORM(read), norm weight). false = not applicable, nothing launched.
bool ggml_cuda_gp100_hc_write_read(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_w, const ggml_tensor * mm_mix, const ggml_tensor * add,
                                   const int nr, const float * const * rw, const ggml_tensor * const * rms_norm, const ggml_tensor * const * mul) {
    static const bool disabled = getenv("GGML_CUDA_GP100_NO_NORM_FUSION") != nullptr;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * w = mm_w->src[0],   * u = mm_w->src[1];
    const ggml_tensor * mix = mm_mix->src[0], * s = mm_mix->src[1];
    const int64_t K = s->ne[1];
    if (disabled || cc != GGML_CUDA_CC_PASCAL || !gp100_cache_enabled() || gp100_cache_n() < 2 || nr < 1 || nr > 2 ||
        mix->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || mix->ne[0] != 3 || mix->ne[1] != 3 || s->ne[0] != 3 || w->ne[0] != 1 || w->ne[1] != 3 ||
        u->ne[0] != 1 || u->ne[1] != K || add->ne[0] != 3 || add->ne[1] != K || add->ne[2] != 1 || add->ne[3] != 1 ||
        !ggml_is_contiguous(add) || K % QK_K != 0 || K > GP100_ACT_CACHE_MAX_K || s->ne[2] != 1 || s->ne[3] != 1) {
        return false;
    }
    gp100_hc_wr_args a = {};
    a.mix = (const float *) mix->data; a.sm1 = mix->nb[1] / sizeof(float);
    a.s   = (const float *) s->data;   a.ss1 = s->nb[1] / sizeof(float);
    a.w   = (const float *) w->data;   a.sw1 = w->nb[1] / sizeof(float);
    a.u   = (const float *) u->data;   a.su1 = u->nb[1] / sizeof(float);
    a.dst = (float *) add->data;
    a.nr  = nr;
    a.K   = (int) K;
    for (int q = 0; q < nr; q++) {
        const ggml_tensor * nw = mul[q]->src[0] == rms_norm[q] ? mul[q]->src[1] : mul[q]->src[0];
        if (nw->type != GGML_TYPE_F32 || mul[q]->type != GGML_TYPE_F32 || ggml_nrows(rms_norm[q]) != 1 || rms_norm[q]->ne[0] != K ||
            ggml_nrows(nw) != 1 || nw->ne[0] != K || ggml_nrows(mul[q]) != 1 || mul[q]->ne[0] != K || !ggml_is_contiguous(nw) ||
            !ggml_is_contiguous(mul[q])) {
            return false;
        }
    }
    for (int q = 0; q < nr; q++) {
        const ggml_tensor * nw = mul[q]->src[0] == rms_norm[q] ? mul[q]->src[1] : mul[q]->src[0];
        bool hit;
        gp100_act_cache & c = gp100_cache_slot(ctx, mul[q], K, 1, 0, hit);
        a.rw[q]  = rw[q];
        a.nw[q]  = (const float *) nw->data;
        a.out[q] = (float *) mul[q]->data;
        a.y[q]   = (half *) c.buf;
        a.ys[q]  = (float2 *) (c.buf + GP100_OFF_YS);
        a.s16[q] = (float *) (c.buf + GP100_OFF_S16);
        memcpy(&a.eps[q], rms_norm[q]->op_params, sizeof(float));
    }
    const int nb32 = K / 32;
    gp100_hc_write_read_prep<3><<<(nb32 + 3) / 4, 128, 0, ctx.stream()>>>(a);
    return true;
}

char * ggml_cuda_gp100_act_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const int64_t K,
                                       size_t * off_ys, size_t * off_s16) {
    return ggml_cuda_gp100_act_cache_claim_cols(ctx, key, K, 1, 0, off_ys, off_s16);
}

bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul) {
    static const bool disabled = getenv("GGML_CUDA_GP100_NO_NORM_FUSION") != nullptr;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (disabled || cc != GGML_CUDA_CC_PASCAL || !gp100_cache_enabled()) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const int64_t K = x->ne[0];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        ggml_nrows(x) != 1 || ggml_nrows(w) != 1 || w->ne[0] != K || ggml_nrows(mul) != 1 || mul->ne[0] != K ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) ||
        K % QK_K != 0 || K > GP100_ACT_CACHE_MAX_K ||
        (uintptr_t) x->data % 16 != 0) {
        return false;
    }
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    bool hit;
    gp100_act_cache & c = gp100_cache_slot(ctx, mul, K, 1, 0, hit);
    const int nb32 = K / 32;
    gp100_rms_norm_mul_prep<<<(nb32 + 3) / 4, 128, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data, (float *) mul->data,
        (half *) c.buf, (float2 *) (c.buf + GP100_OFF_YS), (float *) (c.buf + GP100_OFF_S16), K, eps);
    return true;
}
