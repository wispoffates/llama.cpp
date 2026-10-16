#include "common-context.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data        = nullptr; // rollback slot 0 (nullptr: state goes to the dst tail)
    int64_t slot_stride = 0;       // between rollback slots (0 when K==1)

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

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const ggml_tensor * q;        // the raw rows, of the type of the q of the gdn
    const ggml_tensor * k;
    float               eps;      // of the rms_norm
    float               qk_scale; // of the scale after it
    const float *       beta;
    int64_t             sb1, sb2, sb3;
    const float *       alpha;
    const float *       dt;       // [H]
    const float *       a;        // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);
