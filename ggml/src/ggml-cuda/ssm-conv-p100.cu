#include "ssm-conv-p100.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/unary.cuh"

// one sequence, conv window = cached state row ids[0] (d_conv - 1 columns) + the new tokens of x, then silu.
// Same math as ssm_conv_f32 (b = 0 is passed at run time like its missing bias); also writes d_conv - 1 columns of the window to
// each of the K rollback slots of the cache: slot s (at state_dst + s * slot_stride) gets the columns starting at max(0, n_t - s),
// i.e. the state s tokens before the end ([TAG_RECURRENT_ROLLBACK_SPLITS]; K = 1 without rollback). x may alias dst and state_src
// may alias the slot-0 row: each thread reads its values before it writes them.
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const float * x, const float * w_ptr, const float b,
                                          const float * state_src, const int32_t * ids, const int64_t state_stride,
                                          float * state_dst, const int K, const int64_t slot_stride,
                                          float * dst, const int x_nb1, const int w_nb1, const int dst_nb1,
                                          const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT w = w_ptr;
    const int tid = threadIdx.x;
    const int ch  = blockIdx.y * split_d_inner + tid;

    const int stride_x = x_nb1 / sizeof(float);
    const int stride_w = w_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float xr[d_conv] = { 0.0f };
    float wr[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
    const float * s_row = state_src + (ids ? ids[0] * state_stride : 0) + ch * (d_conv - 1); // ids nullptr: row 0 (in place, #30139)
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        wr[j] = w[ch * stride_w + j];
    }

    // window column c sits in xr[c % d_conv]; columns 0 .. d_conv - 2 are the cached state
    for (size_t j = 0; j < d_conv - 1; j++) {
        xr[j] = s_row[j];
    }
    // slots that roll back past every new token keep the old state (start column 0)
    for (int s = n_t; s < K; s++) {
        for (size_t j = 0; j < d_conv - 1; j++) {
            state_dst[s * slot_stride + ch * (d_conv - 1) + j] = xr[j];
        }
    }

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        xr[(i + d_conv - 1) % d_conv] = x[i * stride_x + ch];

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += xr[(i + j) % d_conv] * wr[j];
        }
        sumf += b;
        dst[i * stride_y + ch] = ggml_cuda_op_silu_single(sumf);

        // the window now holds columns i .. i + d_conv - 1: slot s = n_t - 1 - i starts at column i + 1
        const int s = (int) (n_t - 1 - i);
        if (s < K) {
            for (size_t j = 0; j < d_conv - 1; j++) {
                state_dst[s * slot_stride + ch * (d_conv - 1) + j] = xr[(i + 1 + j) % d_conv];
            }
        }
    }
}

// rs_replay (#31669, [TAG_RECURRENT_REPLAY]): one sequence. The window is the n_conv = d_conv - 1 history columns win_cols of the
// cached row ids[0] (channels first: column c of channel ch at hist + c * hist_nb1 + ch), then the new tokens of x; silu.
// Also writes the history tail: dst column d (d < n_dst) gets column n_conv + n_t - n_dst + d of [window | x].
// The history row may be the written row and x may alias dst: each thread owns one channel and reads its values before it
// writes them (the window first, x[i] before dst[i]).
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_replay_f32(const float * x, const float * w_ptr,
                                           const float * hist_src, const int32_t * ids, const int64_t row_stride,
                                           const int32_t * win_cols, const int64_t hist_nb1,
                                           float * hist_dst, const int64_t hist_dst_nb1, const int n_dst,
                                           float * dst, const int x_nb1, const int w_nb1, const int dst_nb1,
                                           const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT w = w_ptr;
    const int tid = threadIdx.x;
    const int ch  = blockIdx.y * split_d_inner + tid;

    const int stride_x = x_nb1 / sizeof(float);
    const int stride_w = w_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float xr[d_conv] = { 0.0f };
    float wr[d_conv] = { 0.0f };

#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        wr[j] = w[ch * stride_w + j];
    }

    ggml_cuda_pdl_sync();
    const float * h = hist_src + (ids ? ids[0] * row_stride : 0) + ch; // ids nullptr: row 0 (in place, #30139)
    // window column c sits in xr[c % d_conv]; columns 0 .. d_conv - 2 are the history window
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        xr[j] = h[win_cols[j] * hist_nb1];
    }

    const int64_t first = (int64_t) (d_conv - 1) + n_t - n_dst; // first stored column of [window | x]
    float * hd = hist_dst + ch;
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        if ((int64_t) j >= first) {
            hd[((int64_t) j - first) * hist_dst_nb1] = xr[j];
        }
    }

    for (int64_t i = 0; i < n_t; i++) {
        const float xi = x[i * stride_x + ch];
        const int64_t col = (int64_t) (d_conv - 1) + i;
        if (col >= first) {
            hd[(col - first) * hist_dst_nb1] = xi;
        }
        xr[(i + d_conv - 1) % d_conv] = xi;

        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += xr[(i + j) % d_conv] * wr[j];
        }
        dst[i * stride_y + ch] = ggml_cuda_op_silu_single(sumf);
    }
}


void ggml_cuda_op_ssm_conv_state_p100(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * conv_w,
                                 const ggml_tensor * states, const ggml_tensor * ids, float * state_dst, int K, int64_t slot_stride,
                                 ggml_tensor * dst) {
    const int64_t nc  = conv_w->ne[0]; // d_conv
    const int64_t nr  = x->ne[0];      // channels
    const int64_t n_t = x->ne[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && conv_w->type == GGML_TYPE_F32 && states->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && (ids == nullptr || ids->type == GGML_TYPE_I32));
    GGML_ASSERT(x->nb[0] == sizeof(float) && conv_w->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(conv_w->ne[1] == nr && dst->ne[0] == nr && dst->ne[1] == n_t);
    GGML_ASSERT(x->ne[2] == 1 && dst->ne[2] == 1 && n_t <= 32 && nc == 4 && K >= 1);

    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    const float * x_d  = (const float *) x->data;
    const float * w_d  = (const float *) conv_w->data;
    const float * s_d  = (const float *) states->data;
    const int32_t * id = ids ? (const int32_t *) ids->data : nullptr;
    float * dst_d      = (float *) dst->data;
    const int64_t s_stride = states->nb[1] / sizeof(float);

    const dim3 blocks(1, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, x_d, w_d, 0.0f,
        s_d, id, s_stride, state_dst, K, slot_stride, dst_d, (int) x->nb[1], (int) conv_w->nb[1], (int) dst->nb[1], n_t);
}

void ggml_cuda_op_ssm_conv_replay_p100(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * conv_w,
                                  const ggml_tensor * states, const ggml_tensor * ids, size_t hist_offs, size_t hist_nb1,
                                  const ggml_tensor * win_cols, float * hist_dst, size_t hist_dst_nb1, int n_dst, ggml_tensor * dst) {
    const int64_t nc  = conv_w->ne[0]; // d_conv
    const int64_t nr  = x->ne[0];      // channels
    const int64_t n_t = x->ne[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && conv_w->type == GGML_TYPE_F32 && states->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && (ids == nullptr || ids->type == GGML_TYPE_I32) && win_cols->type == GGML_TYPE_I32);
    GGML_ASSERT(x->nb[0] == sizeof(float) && conv_w->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(conv_w->ne[1] == nr && dst->ne[0] == nr && dst->ne[1] == n_t && ggml_nelements(win_cols) >= nc - 1);
    GGML_ASSERT(x->ne[2] == 1 && dst->ne[2] == 1 && n_t <= 32 && nc == 4 && n_dst >= 1 && n_dst <= nc - 1 + n_t);
    GGML_ASSERT(hist_offs % sizeof(float) == 0 && hist_nb1 % sizeof(float) == 0 && hist_dst_nb1 % sizeof(float) == 0);
    GGML_ASSERT(states->nb[1] % sizeof(float) == 0);

    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    const float * s_d = (const float *) ((const char *) states->data + hist_offs);

    const dim3 blocks(1, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_replay_f32<threads, 4>, launch_params, (const float *) x->data, (const float *) conv_w->data,
        s_d, ids ? (const int32_t *) ids->data : nullptr, (int64_t) (states->nb[1] / sizeof(float)),
        (const int32_t *) win_cols->data, (int64_t) (hist_nb1 / sizeof(float)),
        hist_dst, (int64_t) (hist_dst_nb1 / sizeof(float)), n_dst,
        (float *) dst->data, (int) x->nb[1], (int) conv_w->nb[1], (int) dst->nb[1], n_t);
}
