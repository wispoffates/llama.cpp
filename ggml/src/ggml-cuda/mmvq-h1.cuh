#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"

// fp16 one-column q4_0 / q8_0 matvec for Pascal (decode: dense and one-token MUL_MAT_ID). Returns false if it does not handle the
// shape, in which case the caller runs the integer path. See mmvq-h1.cu.
bool ggml_cuda_mmvq_h1_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                           const ggml_tensor * ids, ggml_tensor * dst);

// Forget the cached fp16 activation (called at the start of every graph compute, like the q8_1 cache).
void ggml_cuda_mmvq_h1_invalidate(ggml_backend_cuda_context & ctx);

// rms_norm(x) * w for one row (decode) that also writes the fp16 activation cache entry for the h1 matvecs reading the result.
// nodes[i] = RMS_NORM, nodes[i + 1] = MUL (already checked fusable). Returns false if it does not apply.
bool ggml_cuda_mmvq_h1_add_rms_norm_mul_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
// nodes i, i+1 = RMS_NORM, MUL whose input is the shared-expert tail sum `gate` (one row); false = nothing launched
struct ggml_cuda_shexp_gate;
bool ggml_cuda_mmvq_h1_shexp_gate_rms_norm_mul_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                                   const ggml_cuda_shexp_gate & gate);
bool ggml_cuda_mmvq_h1_rms_norm_mul_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// out = res * scale[ids] per expert slot (MUL_MAT_ID per-expert weight scale), one launch.
void ggml_cuda_mmid_slot_scale(ggml_backend_cuda_context & ctx, const ggml_tensor * res, const ggml_tensor * scale,
                               const ggml_tensor * ids, ggml_tensor * out);

// RMS_NORM -> SCALE -> MUL(w) for one row in one launch (Pascal). Returns false if it does not apply.
bool ggml_cuda_rms_norm_scale_mul_try(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * scl,
                                      ggml_tensor * mul);

// gate + up + GLU (GEGLU / SWIGLU) for one column in one launch, bit-identical to the three separate launches (Pascal, q4_0 / q8_0).
// _ok: whether the up / gate / glu nodes qualify; _try: run it (dst = the GLU node).
bool ggml_cuda_mmvq_h1_glu_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu);
bool ggml_cuda_mmvq_h1_glu_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                               const ggml_tensor * gate_w, ggml_glu_op op, ggml_tensor * dst);

// gemma4 layer end + next layer start (RMS_NORM MUL ADD RMS_NORM MUL ADD MUL RMS_NORM MUL at nodes[i..i+8]) in one launch,
// bit-identical. Returns the number of nodes to skip (8) or 0. GGML_CUDA_FUSE_TAIL=0 disables.
int ggml_cuda_layer_tail_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// one-token rms_norm (no weight) -> view -> set_rows into the KV cache in one launch (Pascal). Returns false if it does not apply.
bool ggml_cuda_rms_norm_set_rows_try(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * view,
                                     const ggml_tensor * set_rows);

// GEGLU at nodes[i] that also fills mul_mat_vec_q's q8_1 activation cache for the MUL_MAT_ID reading it. false = not applied.
bool ggml_cuda_geglu_q8_1_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// flash attention -> h1 matvec: _wants records ctx.fa_h1_dst at the FA node; launch_fattn's combine calls _reserve and writes it.
bool ggml_cuda_mmvq_h1_fa_wants(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
bool ggml_cuda_mmvq_h1_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * key, int64_t K, __half ** xh, float ** xs);

// p100-series (qwen4exp hc_norm, 2..8 tokens): the h1 cache entry of the multi-column matvec that reads `mul` (contiguous, flattened
// to [K, T]) within the next 16 nodes, claimed for the caller to fill with mmvq_h1_prep's values; false = no such matvec.
bool ggml_cuda_mmvq_h1_claim_cols(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_mul, const ggml_tensor * mul,
                                  int64_t K, int64_t T, __half ** xh, float ** xs);

// fp16 one-token MUL_MAT_ID for short K (q4_0, K 64..512, one thread per row; gemma4 ffn_down_exps under -sm tensor). _try runs it
// (returns false if the shape is not handled); _glu_defer at a GLU node whose only reader it is skips the GLU launch (ctx.h1s_glu).
bool ggml_cuda_mmvq_h1s_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                            const ggml_tensor * ids, ggml_tensor * dst);
bool ggml_cuda_mmvq_h1s_glu_defer(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
