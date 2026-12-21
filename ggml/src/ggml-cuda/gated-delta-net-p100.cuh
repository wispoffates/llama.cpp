#pragma once

// Requires gated_delta_net.cuh to be included first (upstream header lacks #pragma once).
// p100-series extended fused-cache descriptor (inherits upstream data/slot_stride/in_dst/in_nb2/in_nb3)
struct ggml_cuda_gated_delta_net_fused_cache_p100 : ggml_cuda_gated_delta_net_fused_cache {
    ggml_cuda_gated_delta_net_fused_cache_p100() {
        data        = nullptr;
        slot_stride = 0;
    }

    // optional input: read the state of sequence s from row state_ids[s] of state_src (nullptr: use src[5])
    const float * state_src        = nullptr;
    const int *   state_ids        = nullptr;
    int64_t       state_row_stride = 0; // in floats

    // optional pre-ops done in the kernel (S_v = 128): q, k before l2_scale * rms_norm(x, l2_eps),
    // alpha with g = softplus(alpha + dt) * A, b with beta = sigmoid(b)
    const ggml_tensor * q        = nullptr;
    const ggml_tensor * k        = nullptr;
    const ggml_tensor * alpha    = nullptr;
    const ggml_tensor * b        = nullptr;
    const float *       dt       = nullptr;
    const float *       A        = nullptr;
    float               l2_eps   = 0.0f;
    float               l2_scale = 0.0f;
};

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache_p100(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache_p100 cache);
