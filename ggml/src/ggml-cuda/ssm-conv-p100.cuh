#pragma once

#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_ssm_conv_state_p100(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * conv_w,
                                      const ggml_tensor * states, const ggml_tensor * ids, float * state_dst, int K, int64_t slot_stride,
                                      ggml_tensor * dst);
void ggml_cuda_op_ssm_conv_replay_p100(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * conv_w,
                                       const ggml_tensor * states, const ggml_tensor * ids, size_t hist_offs, size_t hist_nb1,
                                       const ggml_tensor * win_cols, float * hist_dst, size_t hist_dst_nb1, int n_dst, ggml_tensor * dst);
