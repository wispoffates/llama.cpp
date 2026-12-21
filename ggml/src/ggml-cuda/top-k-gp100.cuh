#pragma once
#include "common.cuh"
#include <cstdint>

bool ggml_cuda_top_k_block_try(const float * src0_d, int * dst_d, int64_t ncols, int64_t nrows, int64_t k, cudaStream_t stream);
