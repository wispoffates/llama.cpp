#pragma once

#include "common-context.cuh"

// matmul with a tiny inner dimension, e.g. the hyper-connection stream mixing of NemoChonk (K = 3)
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// p100-series: the NemoChonk stream write  streams' = mul_mat(w, u) + mul_mat(mix, streams)  in one launch instead of three
// (mul_mat_small_k twice and their ADD), same roundings. mm_w = mul_mat(w [1, M], u [1, N]), mm_mix = mul_mat(mix [K, M], s [K, N]),
// dst = the ADD's output [M, N]. Returns false (nothing launched) when the shapes or types do not fit.
bool ggml_cuda_hc_write_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_w, const ggml_tensor * mm_mix, ggml_tensor * dst);
