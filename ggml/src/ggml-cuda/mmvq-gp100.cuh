#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mm.cuh"

// GP100 (sm_60) fp16 matrix-vector path for batch-size-1 K-quant matmuls. See mmvq-gp100.cu.
// fusion: nullptr, or a plain gate/up/SWIGLU fusion (src0 = ffn_up, fusion->gate = ffn_gate, dst = the GLU output)
bool ggml_cuda_gp100_mmvq_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);

// MUL_MAT_ID for one token (Q4_K/Q5_K experts): ids [n_used, 1], src1 with 1 column (shared input) or n_used columns
bool ggml_cuda_gp100_mmvq_id_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                       const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_gp100_mmvq_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                             ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

// Fused RMS_NORM * weight for a single row that also fills the GP100 activation cache for the matmuls that
// consume it. Returns false (nothing launched) when not applicable.
bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul);

// types with a GP100 kernel, so MMVQ gate/up/GLU fusion can be allowed on GP100 for them
static inline bool ggml_cuda_gp100_mmvq_fusable_type(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q3_K;
}

// Claim the GP100 activation cache for `key` (one column of K values, the fp16 layout of gp100_prep_act): the caller's kernel
// fills it on this stream, and the next GP100 matvec whose src1 is `key` (or a view of it at offset 0) skips its own prep.
// Returns the buffer base (and the ys / s16 offsets) or nullptr when the cache can not take it.
char * ggml_cuda_gp100_act_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * key, int64_t K,
                                       size_t * off_ys, size_t * off_s16);

// p100-series (QNC2): the same for ncols columns of K values at a column stride of sx floats (the layout gp100_prep makes for a
// 2..8-column matvec: y [ncols][K], ys [ncols][K/32], s16 [ncols][K/16], contiguous). The caller's kernel must write every column.
char * ggml_cuda_gp100_act_cache_claim_cols(ggml_backend_cuda_context & ctx, const ggml_tensor * key, int64_t K, int64_t ncols,
                                            int64_t sx, size_t * off_ys, size_t * off_s16);

// qwen4exp hyper-connection on GP100: SCALE(down matmul output) -> view lo -> SILU -> MUL_MAT(w_up, Q8_0) -> DSV4_HC_PRE (gated,
// hc = 4) in one launch, for 1 token or 2..8 tokens (the latter bit-identical to the unfused integer chain); also writes the SCALE
// output (its inject rows are read later). false = not taken.
bool ggml_cuda_gp100_hc_up(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, ggml_tensor * scale_dst_unused,
                           const ggml_tensor * mm_up, ggml_tensor * hc_pre);

// p100-series: Q8_0 2..8-column matmuls the GP100 path takes (gp100_mmvq_b32_nc; GGML_CUDA_B32_NC_MAXROWS)
bool ggml_cuda_gp100_q8_0_nc_take(const ggml_tensor * src0, const ggml_tensor * src1);

// p100-series: NemoChonk stream read -> RMS_NORM -> MUL(w) with the GP100 activation prep, one launch (GGML_CUDA_NC_FUSE bit 16)
bool ggml_cuda_gp100_hc_read_rms_norm_mul(ggml_backend_cuda_context & ctx, const float * rw, const float * st, const int KS,
                                          const ggml_tensor * rms_norm, ggml_tensor * mul);

// p100-series (MMG): several one-column GP100 matvecs on the same src1 in one launch (Q3_K and Q4_K members); member m writes
// dst_data[m]. Returns the bit mask of the members taken, 0 when fewer than two fit (nothing launched).
uint32_t ggml_cuda_gp100_mmvq_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const * mm, float * const * dst_data, int n);

// p100-series (GGML_CUDA_NC_FUSE bit 1024): NemoChonk stream write + the one or two stream reads (with norm and fp16 prep) behind it in
// one launch. The outputs (add, mul[q]) must not overlap the write's inputs. false = not applicable, nothing launched.
bool ggml_cuda_gp100_hc_write_read(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_w, const ggml_tensor * mm_mix, const ggml_tensor * add,
                                   int nr, const float * const * rw, const ggml_tensor * const * rms_norm, const ggml_tensor * const * mul);
