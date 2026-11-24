#include "common-context.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu for one sequence that reads the conv state from the cache row ids[0] and writes the new state to the K
// rollback slots at state_dst + s * slot_stride (replaces get_rows + concat + K x [cont] cpy + ssm_conv + silu)
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * conv_w,
                                 const ggml_tensor * states, const ggml_tensor * ids, float * state_dst, int K, int64_t slot_stride,
                                 ggml_tensor * dst);

// rs_replay conv window (#31669): see ssm_conv_replay_f32
void ggml_cuda_op_ssm_conv_replay(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * conv_w,
                                  const ggml_tensor * states, const ggml_tensor * ids, size_t hist_offs, size_t hist_nb1,
                                  const ggml_tensor * win_cols, float * hist_dst, size_t hist_dst_nb1, int n_dst, ggml_tensor * dst);
