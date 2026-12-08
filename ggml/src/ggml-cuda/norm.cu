#include "norm.cuh"
#include "mmvq-gp100.cuh"
#include "mmvq-h1.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include <cstdint>

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float2 mean_var = make_float2(0.0f, 0.0f);

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = (x[col] - mean) * inv_std;
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false, bool do_scale = false, int vec_vpt = 0>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_multiply) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = fastmodulo(row, add_nrows_packed);
        const int add_channel = fastmodulo(channel, add_nchannels_packed);
        const int add_sample  = fastmodulo(sample, add_nsamples_packed);
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    // A row is normalised by a single block, so no other block covers this one's memory latency
    // and the row is read twice: once to accumulate the sum of squares and again to scale it.
    // When the row fits in a fixed number of registers per thread, hold it there instead: the
    // loads all issue up front, and the second pass costs nothing.
    constexpr int max_regs = 8;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // p100-series port of upstream #29720 (float4 loads, row in registers) into the single-pass kernel (no channel/sample loop: the
    // looped kernels cost gemma4 serving 1.6 % in v5.12). vec_vpt > 0: ncols % 4 == 0, x / dst / mul / add rows 16-byte aligned and
    // mul / add rows as long as x's (checked by the launcher); each thread holds vec_vpt float4 of the row.
    if constexpr (vec_vpt > 0) {
        // block_size 0: the block is sized at launch (p100-series norm block-size fit, GGML_CUDA_NORM_BS)
        const int      bsz    = block_size > 0 ? block_size : (int) blockDim.x;
        const int      ncols4 = ncols / 4;
        const float4 * x4     = (const float4 *) x;
        float4         xs[vec_vpt];
        float          tmp = 0.0f;
#pragma unroll
        for (int k = 0; k < vec_vpt; k++) {
            const int i = tid + k*bsz;
            if (i < ncols4) {
                xs[k] = x4[i];
                tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
            }
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
        for (int k = 0; k < vec_vpt; k++) {
            const int i = tid + k*bsz;
            if (i < ncols4) {
                float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                if constexpr (do_multiply) {
                    const float4 m = ((const float4 *) mul)[i];
                    r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
                }
                if constexpr (do_add) {
                    const float4 ad = ((const float4 *) add)[i];
                    r.x += ad.x; r.y += ad.y; r.z += ad.z; r.w += ad.w;
                }
                if constexpr (do_scale) {
                    r.x *= scale_out; r.y *= scale_out; r.z *= scale_out; r.w *= scale_out;
                }
                ((float4 *) dst)[i] = r;
            }
        }
        return;
    } else {

    if (ncols <= block_size*max_regs) {
        float xv[max_regs];
        float tmp = 0.0f;
#pragma unroll
        for (int u = 0; u < max_regs; ++u) {
            const int col = tid + u*block_size;
            xv[u] = col < ncols ? x[col] : 0.0f;
            tmp += xv[u] * xv[u];
        }

        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

        const float mean  = tmp / ncols;
        const float scale = rsqrtf(mean + eps);

#pragma unroll
        for (int u = 0; u < max_regs; ++u) {
            const int col = tid + u*block_size;
            if (col < ncols) {
                if constexpr (do_multiply && do_add) {
                    dst[col] = scale * xv[u] * mul[fastmodulo(col, mul_ncols_packed)] + add[fastmodulo(col, add_ncols_packed)];
                } else if constexpr (do_multiply) {
                    dst[col] = scale * xv[u] * mul[fastmodulo(col, mul_ncols_packed)];
                } else if constexpr (do_scale) {
                    dst[col] = scale_out * (scale * xv[u]);
                } else {
                    dst[col] = scale * xv[u];
                }
            }
        }
        return;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        if constexpr (do_multiply && do_add) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            const int add_col = fastmodulo(col, add_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col] + add[add_col];
        } else if constexpr (do_multiply) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col];
        } else if constexpr (do_scale) {
            dst[col] = scale_out * (scale * x[col]);
        } else {
            dst[col] = scale * x[col];
        }
    }
    } // vec_vpt == 0
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
        const int64_t stride_sample, const float eps) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    float tmp = 0.0f; // partial sum for thread in warp

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    ggml_cuda_pdl_lc();

    // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
    const float scale = rsqrtf(fmaxf(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale * x[col];
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// p100-series guard for upstream #28175: the norm kernels above are v5.11's (one block per row, grid = (rows, channels, samples)),
// fastest on Pascal; #28175's grid-stride form cost gemma4 decode 2.6 % (bench) / 1.6 % (serving) here. CUDA caps grid.y/z at 65535,
// so tensors with more channels or samples (qwen4exp hyper-connection norms at per-slot ctx >= 262144, #27901 / #27911) take
// upstream's looping kernels below instead -- verbatim from #28175, renamed *_gs, launched only when the grid would overflow.
template <int block_size>
static __global__ void norm_f32_gs(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = (xc[col] - mean) * inv_std;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false, bool do_scale = false>
static __global__ void rms_norm_f32_gs(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const float * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float mean = tmp / ncols;
            const float scale = rsqrtf(mean + eps);

            for (int col = tid; col < ncols; col += block_size) {
                if constexpr (do_multiply && do_add) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    const int add_col = fastmodulo(col, add_ncols_packed);
                    dstc[col]         = scale * xc[col] * mulc[mul_col] + addc[add_col];
                } else if constexpr (do_multiply) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    dstc[col]         = scale * xc[col] * mulc[mul_col];
                } else if constexpr (do_scale) {
                    dstc[col] = scale_out * (scale * xc[col]);
                } else {
                    dstc[col] = scale * xc[col];
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void l2_norm_f32_gs(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

static void norm_f32_cuda_gs(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32_gs<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32_gs<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool do_scale = false>
static void rms_norm_f32_cuda_gs(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32_gs<256, false, false, do_scale>, launch_params,
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32_gs<1024, false, false, do_scale>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
    }
}

static void rms_norm_mul_f32_cuda_gs(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul == nullptr) {
        rms_norm_f32_cuda_gs(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32_gs<256, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32_gs<1024, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f);
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32_gs<256, true, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32_gs<1024, true, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f);
        }
    }
}

static void l2_norm_f32_cuda_gs(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32_gs<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32_gs<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

// NORM + MUL (+ ADD) fused (upstream #32454), as a SEPARATE kernel: the plain LayerNorm above keeps v5.43's code (and its #28175
// guard) bit for bit; only fused chains (vision encoders' LayerNorm * weight + bias) take this path. grid.y / grid.z are clamped
// and the kernel loops over the excess channels / samples itself.
template <int block_size, bool do_add>
static __global__ void norm_mul_f32(const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
                                    const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
                                    const float eps, const float * mul, const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);
            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean    = mean_var.x / ncols;
            const float var     = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                v *= mul[col];
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();   // s_sum2 is reused by the next row's block_reduce (#26385)
            }
        }
    }
}

template <bool do_add>
static void norm_mul_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
                              const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
                              cudaStream_t stream, const float * mul, const float * add) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols <= 2048) {
        norm_mul_f32<256, do_add><<<blocks_num, dim3(256, 1, 1), 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        norm_mul_f32<1024, do_add><<<blocks_num, dim3(1024, 1, 1), 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    if (nchannels > UINT16_MAX || nsamples > UINT16_MAX) {   // #28175 guard: grid.y/z would overflow
        norm_f32_cuda_gs(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

// p100-series: vectorised launch (#29720 port). Returns false when the shapes / alignment do not allow it (or GGML_CUDA_RMS_NORM_VEC=0);
// the caller then launches the scalar kernels. Block size and float4-per-thread follow upstream's choice by n4 = ncols / 4.
// p100-series norm block sizes (11-19, phase NBS, sm_60 sweep results/nbs-20261119). The vec norm's launch shape by n4 = ncols / 4
// float4 per row and the launch's row count:
//   n4 <= 64 (<= 256 floats: head norms): upstream's table (32 / 128 threads, one row per block) while rows < NORM_ROWS_MIN (1024);
//            from there one warp per row, 4 rows per block (one-warp blocks cap sm_60 at 32 resident warps per SM): 128-wide -9 %
//            (bit-identical: the one-warp sum), 256-wide -39..-43 %; at 16..96 rows the multi-row blocks LOSE 14..31 %
//   n4 > 64: block fitted to the row (rounded up to a warp; upstream's table leaves 320 of gemma4's 1024 threads idle and runs
//            Swift's 1280 float4 as 1024 x 4): 1 float4 per thread below 256 rows (decode -5..-18 % at 2560..6656 wide), 2 from
//            256 rows (prompt -15..-38 %); wider rows take 2 / 4 as needed
// add_rms_norm_mul_vec takes the same plan, so fused add+norm stays bit-identical to the unfused norm.
// GGML_CUDA_NORM_BS = 0 upstream's table everywhere, K = 1/2/4 force >= K float4 per thread (sweep); GGML_CUDA_NORM_ROWS = R rows per
// block for short rows at any row count (1 = never); GGML_CUDA_NORM_ROWS_MIN overrides 1024.
static int norm_env_int(const char * name, const int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}
static int rms_norm_bs_mode()    { static const int v = norm_env_int("GGML_CUDA_NORM_BS", -1);       return v; }
static int rms_norm_rows_mode()  { static const int v = norm_env_int("GGML_CUDA_NORM_ROWS", -1);     return v; }
static int rms_norm_rows_min()   { static const int v = norm_env_int("GGML_CUDA_NORM_ROWS_MIN", 1024); return v; }

// fitted vec config for n4 float4 per row: false if it does not fit 1024 threads x 4
static bool rms_norm_fit_cfg(const int n4, const int min_vpt, int & bs, int & vpt) {
    vpt = n4 <= 1024 ? 1 : (n4 <= 2048 ? 2 : 4);
    vpt = std::max(vpt, min_vpt);
    if (vpt > 4 || n4 > 4096) {
        return false;
    }
    bs = std::max(32, ((n4 + vpt - 1)/vpt + 31)/32*32);
    return bs <= 1024;
}

enum class norm_plan_kind { TABLE, FIT, ROWS };
struct norm_plan { norm_plan_kind kind; int bs, vpt, rows; };

// rows_ok: the warp-per-row kernel can take this launch (rms_norm only: no add, mul one row)
static norm_plan rms_norm_plan(const int n4, const int64_t nrows, const bool rows_ok) {
    norm_plan p = { norm_plan_kind::TABLE, 0, 0, 1 };
    const int mode  = rms_norm_bs_mode();
    const int rmode = rms_norm_rows_mode();
    if (n4 <= 64) {
        const int R = rmode >= 0 ? rmode : (nrows >= rms_norm_rows_min() ? 4 : 1);
        if (rows_ok && R > 1 && mode != 0) {
            p.kind = norm_plan_kind::ROWS; p.vpt = n4 <= 32 ? 1 : 2; p.rows = std::min(R, 32);
            return p;
        }
        if (mode <= 0) {
            return p;   // TABLE
        }
    } else if (mode == 0) {
        return p;
    }
    const int min_vpt = mode > 0 ? mode : (nrows >= 256 ? 2 : 1);
    if (!rms_norm_fit_cfg(n4, min_vpt, p.bs, p.vpt)) {
        p.kind = norm_plan_kind::TABLE;
        return p;
    }
    p.kind = norm_plan_kind::FIT;
    return p;
}

// one warp per row (blockDim = 32 x R), rows flattened over (row, channel, sample); mul (if any) is one row broadcast
template <int vpt, bool do_multiply, bool do_scale>
static __global__ void __launch_bounds__(1024) rms_norm_f32_rows(const float * x, float * dst, const int ncols, const int nrows,
        const int nchannels, const int64_t nrows_tot, const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const float eps, const float * mul, const float scale_out) {
    const int64_t r = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (r >= nrows_tot) {
        return;
    }
    const int     row     = r % nrows;
    const int64_t rc      = r / nrows;
    const int     channel = rc % nchannels;
    const int64_t sample  = rc / nchannels;
    const int     tid     = threadIdx.x;
    const float4 * x4 = (const float4 *) (x + sample*stride_sample + channel*stride_channel + row*stride_row);
    float4       * d4 = (float4 *) (dst + r*ncols);
    const int ncols4 = ncols / 4;
    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*WARP_SIZE;
        if (i < ncols4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*WARP_SIZE;
        if (i < ncols4) {
            float4 o = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            if constexpr (do_multiply) {
                const float4 m = ((const float4 *) mul)[i];
                o.x *= m.x; o.y *= m.y; o.z *= m.z; o.w *= m.w;
            }
            if constexpr (do_scale) {
                o.x *= scale_out; o.y *= scale_out; o.z *= scale_out; o.w *= scale_out;
            }
            d4[i] = o;
        }
    }
}

static bool rms_norm_vec_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_RMS_NORM_VEC"); return !(e && atoi(e) == 0); }();
    return on;
}
static bool rms_norm_vec_rows_ok(const void * p, const int64_t s1, const int64_t s2, const int64_t s3) {
    return p != nullptr && ((uintptr_t) p % 16) == 0 && s1 % 4 == 0 && s2 % 4 == 0 && s3 % 4 == 0;
}
template <bool do_multiply, bool do_add, bool do_scale>
static bool rms_norm_f32_try_vec(const dim3 blocks_num, const float * x, float * dst, const int ncols,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const float * mul, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint32_t mul_ncols, const uint3 mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed,
        const uint3 mul_nsamples_packed,
        const float * add, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint32_t add_ncols, const uint3 add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed,
        const uint3 add_nsamples_packed,
        const float scale_out, cudaStream_t stream) {
    if (!rms_norm_vec_enabled() || ncols <= 0 || ncols % 4 != 0 || ((uintptr_t) dst % 16) != 0 ||
            !rms_norm_vec_rows_ok(x, stride_row, stride_channel, stride_sample)) {
        return false;
    }
    if (do_multiply && (mul_ncols != (uint32_t) ncols || !rms_norm_vec_rows_ok(mul, mul_stride_row, mul_stride_channel, mul_stride_sample))) {
        return false;
    }
    if (do_add && (add_ncols != (uint32_t) ncols || !rms_norm_vec_rows_ok(add, add_stride_row, add_stride_channel, add_stride_sample))) {
        return false;
    }
    const int n4 = ncols / 4;
    const bool mul_one_row = !do_multiply || (mul_nrows_packed.z == 1 && mul_nchannels_packed.z == 1 && mul_nsamples_packed.z == 1);
    const int64_t nrows_tot = (int64_t) blocks_num.x*blocks_num.y*blocks_num.z;
    const norm_plan plan = rms_norm_plan(n4, nrows_tot, !do_add && mul_one_row);
    if (plan.kind == norm_plan_kind::ROWS) {
        const int  R = plan.rows;
        const dim3 grid((unsigned) ((nrows_tot + R - 1)/R)), block(WARP_SIZE, R);
        if (plan.vpt == 1) {
            rms_norm_f32_rows<1, do_multiply, do_scale><<<grid, block, 0, stream>>>(x, dst, ncols, blocks_num.x, blocks_num.y, nrows_tot,
                stride_row, stride_channel, stride_sample, eps, mul, scale_out);
        } else {
            rms_norm_f32_rows<2, do_multiply, do_scale><<<grid, block, 0, stream>>>(x, dst, ncols, blocks_num.x, blocks_num.y, nrows_tot,
                stride_row, stride_channel, stride_sample, eps, mul, scale_out);
        }
        return true;
    }
    auto launch_bs = [&](auto bs_tag, auto vpt_tag, const int bs_rt) {
        constexpr int bs  = decltype(bs_tag)::value;
        constexpr int vpt = decltype(vpt_tag)::value;
        const int nthr = bs > 0 ? bs : bs_rt;
        const dim3 block_dims(nthr, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, nthr > WARP_SIZE ? 32 * sizeof(float) : 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<bs, do_multiply, do_add, do_scale, vpt>, launch_params,
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            add, add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed,
            scale_out);
    };
    auto launch = [&](auto bs_tag, auto vpt_tag) { launch_bs(bs_tag, vpt_tag, 0); };
    if (plan.kind == norm_plan_kind::FIT) {
        if (plan.vpt == 1) {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, plan.bs);
        } else if (plan.vpt == 2) {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, plan.bs);
        } else {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{}, plan.bs);
        }
        return true;
    }
    if (n4 <= 32) {
        launch(std::integral_constant<int, 32>{},   std::integral_constant<int, 1>{});
    } else if (n4 <= 128) {
        launch(std::integral_constant<int, 128>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 256) {
        launch(std::integral_constant<int, 256>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 512) {
        launch(std::integral_constant<int, 512>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 1024) {
        launch(std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{});
    } else if (n4 <= 4096) {
        launch(std::integral_constant<int, 1024>{}, std::integral_constant<int, 4>{});
    } else {
        return false;
    }
    return true;
}

template <bool do_scale = false>
static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    if (nchannels > UINT16_MAX || nsamples > UINT16_MAX) {   // #28175 guard: grid.y/z would overflow
        rms_norm_f32_cuda_gs<do_scale>(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream, scale_out);
        return;
    }
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (rms_norm_f32_try_vec<false, false, do_scale>(blocks_num, x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
            nullptr, 0, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), nullptr, 0, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out, stream)) {
        return;
    }
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, false, false, do_scale>, launch_params,
            x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, false, false, do_scale>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out);
    }
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    if (nchannels > UINT16_MAX || nsamples > UINT16_MAX) {   // #28175 guard: grid.y/z would overflow
        rms_norm_mul_f32_cuda_gs(x, mul, add, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample,
            mul_stride_row, mul_stride_channel, mul_stride_sample, mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
            add_stride_row, add_stride_channel, add_stride_sample, add_ncols, add_nrows, add_nchannels, add_nsamples, eps, stream);
        return;
    }
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (rms_norm_f32_try_vec<true, false, false>(blocks_num, x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_ncols, mul_ncols_packed, mul_nrows_packed,
                mul_nchannels_packed, mul_nsamples_packed, nullptr, 0, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f, stream)) {
            return;
        }
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f);
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (rms_norm_f32_try_vec<true, true, false>(blocks_num, x, dst, ncols, stride_row, stride_channel, stride_sample, eps,
                mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_ncols, mul_ncols_packed, mul_nrows_packed,
                mul_nchannels_packed, mul_nsamples_packed, add, add_stride_row, add_stride_channel, add_stride_sample, add_ncols,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, 1.0f, stream)) {
            return;
        }
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true, true>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f);
        }
    }
}

// silu(z) * (rms_norm(x) * w) for contiguous rows of ncols < 1024 (gated norm of the delta net output);
// same order of operations as rms_norm_f32<256, true> followed by the fused silu + mul.
// p100-series: sigmoid_gate = sigmoid(z) (qwen4exp's build_norm_gated); z may be strided (rows of x = [ne1, ne2, ne3] of z)
template <int block_size, bool sigmoid_gate>
static __global__ void rms_norm_mul_gated_f32(
        const float * x, const float * w, const float * z, float * dst, const int ncols, const float eps,
        const int z_ne1, const int z_ne2, const int64_t z_s1, const int64_t z_s2, const int64_t z_s3) {
    ggml_cuda_pdl_lc();
    const int64_t row = blockIdx.x;
    const int     tid = threadIdx.x;

    __shared__ float s_sum[32];

    const int64_t i1 = row % z_ne1;
    const int64_t i2 = (row / z_ne1) % z_ne2;
    const int64_t i3 = row / ((int64_t) z_ne1 * z_ne2);

    const float * xr = x   + row*ncols;
    const float * zr = z   + i1*z_s1 + i2*z_s2 + i3*z_s3;
    float       * dr = dst + row*ncols;

    ggml_cuda_pdl_sync();
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = xr[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const float g = sigmoid_gate ? ggml_cuda_op_sigmoid_single(zr[col]) : ggml_cuda_op_silu_single(zr[col]);
        dr[col] = g * (scale * xr[col] * w[col]);
    }
}

// p100-series (phase NBS): one warp per row, R rows per block (GGML_CUDA_GDN_NORM_ROWS = R; 0 = the 256-thread kernel above), the
// row in registers as float4 (read once). Same per-element arithmetic; the sum's order is the vec norm's, not the 256 block's.
template <int vpt, bool sigmoid_gate>
static __global__ void __launch_bounds__(1024) rms_norm_mul_gated_rows(
        const float * x, const float * w, const float * z, float * dst, const int ncols, const float eps,
        const int z_ne1, const int z_ne2, const int64_t z_s1, const int64_t z_s2, const int64_t z_s3, const int64_t nrows) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const int     tid = threadIdx.x;
    const int64_t i1  = row % z_ne1;
    const int64_t i2  = (row / z_ne1) % z_ne2;
    const int64_t i3  = row / ((int64_t) z_ne1 * z_ne2);
    const float4 * x4 = (const float4 *) (x + row*ncols);
    const float4 * z4 = (const float4 *) (z + i1*z_s1 + i2*z_s2 + i3*z_s3);
    const float4 * w4 = (const float4 *) w;
    float4       * d4 = (float4 *) (dst + row*ncols);
    const int ncols4 = ncols / 4;
    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*WARP_SIZE;
        if (i < ncols4) {
            xs[k] = x4[i];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = warp_reduce_sum(tmp);
    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);
    auto gate = [](const float v) { return sigmoid_gate ? ggml_cuda_op_sigmoid_single(v) : ggml_cuda_op_silu_single(v); };
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*WARP_SIZE;
        if (i < ncols4) {
            const float4 zv = z4[i];
            const float4 wv = w4[i];
            d4[i] = make_float4(gate(zv.x) * (scale * xs[k].x * wv.x), gate(zv.y) * (scale * xs[k].y * wv.y),
                                gate(zv.z) * (scale * xs[k].z * wv.z), gate(zv.w) * (scale * xs[k].w * wv.w));
        }
    }
}

void ggml_cuda_op_rms_norm_mul_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, const ggml_tensor * w,
                                     const ggml_tensor * z, ggml_tensor * dst, bool sigmoid_gate) {
    const ggml_tensor * x = rms_norm->src[0];
    const int ncols = x->ne[0];
    GGML_ASSERT(ncols < 1024 && ggml_is_contiguous(x) && z->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(x, z) && ggml_are_same_shape(x, dst) && ggml_nelements(w) == ncols);

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int64_t zs1 = z->nb[1] / sizeof(float), zs2 = z->nb[2] / sizeof(float), zs3 = z->nb[3] / sizeof(float);
    // GDN gated norm, one warp per row (phase NBS: prompt -83 %, decode -6..-11 % vs the 256-thread kernel); 0 = the old kernel
    static const int rows_r = norm_env_int("GGML_CUDA_GDN_NORM_ROWS", 4);
    auto al = [](const void * p) { return ((uintptr_t) p % 16) == 0; };
    if (rows_r > 0 && ncols % 4 == 0 && ncols <= 256 && al(x->data) && al(z->data) && al(w->data) && al(dst->data) &&
            zs1 % 4 == 0 && zs2 % 4 == 0 && zs3 % 4 == 0) {
        const int     R     = std::min(rows_r, 32);
        const int64_t nrows = ggml_nrows(x);
        const dim3 grid((unsigned) ((nrows + R - 1)/R)), block(WARP_SIZE, R);
        auto go = [&](auto vpt_tag, auto sg_tag) {
            rms_norm_mul_gated_rows<decltype(vpt_tag)::value, decltype(sg_tag)::value><<<grid, block, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, ncols, eps,
                (int) z->ne[1], (int) z->ne[2], zs1, zs2, zs3, nrows);
        };
        if (ncols <= 128) {
            sigmoid_gate ? go(std::integral_constant<int, 1>{}, std::true_type{}) : go(std::integral_constant<int, 1>{}, std::false_type{});
        } else {
            sigmoid_gate ? go(std::integral_constant<int, 2>{}, std::true_type{}) : go(std::integral_constant<int, 2>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const ggml_cuda_kernel_launch_params launch_params = { dim3(ggml_nrows(x)), dim3(256), 0, ctx.stream() };
    if (sigmoid_gate) {
        ggml_cuda_kernel_launch(rms_norm_mul_gated_f32<256, true>, launch_params,
            (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, ncols, eps,
            (int) z->ne[1], (int) z->ne[2], zs1, zs2, zs3);
    } else {
        ggml_cuda_kernel_launch(rms_norm_mul_gated_f32<256, false>, launch_params,
            (const float *) x->data, (const float *) w->data, (const float *) z->data, (float *) dst->data, ncols, eps,
            (int) z->ne[1], (int) z->ne[2], zs1, zs2, zs3);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    if (nchannels > UINT16_MAX || nsamples > UINT16_MAX) {   // #28175 guard: grid.y/z would overflow
        l2_norm_f32_cuda_gs(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_mul_f32_cuda<true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d, (const float *) bias->data);
        } else {
            norm_mul_f32_cuda<false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d, nullptr);
        }
        return;
    }

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// p100-series (after Kmic-68's add_rms_norm_mul_f32): residual ADD -> RMS_NORM -> MUL(w), one block per row. The sum is written out
// (it is the next residual) and kept in registers for the norm. Every value is computed by exactly the operations of the unfused ADD
// kernel (a + b) and rms_norm_f32<1024, true>'s register path (same accumulation order, reduction, scale and multiply), so the
// results are bit-identical; saves the ADD launch and one read of the row. GGML_CUDA_FUSE_ADD_NORM=0 disables.
// GATED (the shared-expert tail, ggml_cuda_shexp_gate): x = (a + b*sigmoid(g[row])) + c. __fmul_rn keeps the product its own
// rounding (the unfused MUL stores it) -- nvcc would otherwise contract it into the add as an FMA.
static __device__ __forceinline__ float shexp_gate_x(const float a, const float s, const float sig, const float r) {
    return (a + __fmul_rn(s, sig)) + r;
}

template <int block_size, bool GATED = false>
static __global__ void __launch_bounds__(block_size) add_rms_norm_mul_f32(const float * a, const float * b, float * sum_out,
        const float * mul, float * dst, const int ncols, const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sd,
        const float eps, const float * c = nullptr, const float * g = nullptr, const int64_t sc = 0, const int64_t sg = 0) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    a += row*sa; b += row*sb; sum_out += row*ss; dst += row*sd;
    float sig = 0.0f;
    if constexpr (GATED) {
        c  += row*sc;
        sig = ggml_cuda_op_sigmoid_single(g[row*sg]);
    }

    constexpr int max_regs = 8;
    __shared__ float s_sum[32];

    float xv[max_regs];
    float tmp = 0.0f;
#pragma unroll
    for (int u = 0; u < max_regs; ++u) {
        const int col = tid + u*block_size;
        if constexpr (GATED) {
            xv[u] = col < ncols ? shexp_gate_x(a[col], b[col], sig, c[col]) : 0.0f;
        } else {
            xv[u] = col < ncols ? a[col] + b[col] : 0.0f;
        }
        tmp += xv[u] * xv[u];
    }
#pragma unroll
    for (int u = 0; u < max_regs; ++u) {
        const int col = tid + u*block_size;
        if (col < ncols) {
            sum_out[col] = xv[u];
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int u = 0; u < max_regs; ++u) {
        const int col = tid + u*block_size;
        if (col < ncols) {
            dst[col] = scale * xv[u] * mul[col];
        }
    }
}

// float4 form of add_rms_norm_mul_f32 (residual ADD or GATED shared-expert tail -> RMS_NORM -> MUL(w)), for when the unfused norm
// would take rms_norm_f32's vec path (#29720 port): same block size and float4-per-thread choice by n4, the same per-thread sum
// expression and block reduction, so fused == unfused bit for bit again (the scalar kernel above matches the scalar norm path).
template <int block_size, int vpt, bool GATED>
static __global__ void __launch_bounds__(block_size > 0 ? block_size : 1024) add_rms_norm_mul_vec(const float * a, const float * b, float * sum_out,
        const float * mul, float * dst, const int ncols, const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sd,
        const float eps, const float * c, const float * g, const int64_t sc, const int64_t sg) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float4 * a4 = (const float4 *) (a + row*sa);
    const float4 * b4 = (const float4 *) (b + row*sb);
    float4       * o4 = (float4 *) (sum_out + row*ss);
    float4       * d4 = (float4 *) (dst + row*sd);
    const float4 * m4 = (const float4 *) mul;
    const float4 * c4 = nullptr;
    float sig = 0.0f;
    if constexpr (GATED) {
        c4  = (const float4 *) (c + row*sc);
        sig = ggml_cuda_op_sigmoid_single(g[row*sg]);
    }
    __shared__ float s_sum[32];
    const int ncols4 = ncols / 4;
    const int bsz = block_size > 0 ? block_size : (int) blockDim.x;
    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < ncols4) {
            const float4 av = a4[i];
            const float4 bv = b4[i];
            if constexpr (GATED) {
                const float4 cv = c4[i];
                xs[k] = make_float4(shexp_gate_x(av.x, bv.x, sig, cv.x), shexp_gate_x(av.y, bv.y, sig, cv.y),
                                    shexp_gate_x(av.z, bv.z, sig, cv.z), shexp_gate_x(av.w, bv.w, sig, cv.w));
            } else {
                xs[k] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
            }
            o4[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < ncols4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = m4[i];
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
            d4[i] = r;
        }
    }
}

// false: vec off (GGML_CUDA_RMS_NORM_VEC=0) or shapes / alignment do not allow it -> the scalar kernel
template <bool GATED>
static bool add_rms_norm_mul_try_vec(cudaStream_t stream, const int nrows, const float * a, const float * b, float * sum_out,
        const float * mul, float * dst, const int ncols, const int64_t sa, const int64_t sb, const int64_t ss, const int64_t sd,
        const float eps, const float * c = nullptr, const float * g = nullptr, const int64_t sc = 0, const int64_t sg = 0) {
    auto al = [](const void * p, const int64_t st) { return p != nullptr && ((uintptr_t) p % 16) == 0 && st % 4 == 0; };
    if (!rms_norm_vec_enabled() || ncols % 4 != 0 || !al(a, sa) || !al(b, sb) || !al(sum_out, ss) || !al(mul, 0) || !al(dst, sd) ||
            (GATED && !al(c, sc))) {
        return false;
    }
    auto launch_bs = [&](auto bs_tag, auto vpt_tag, const int bs_rt) {
        constexpr int bs  = decltype(bs_tag)::value;
        constexpr int vpt = decltype(vpt_tag)::value;
        add_rms_norm_mul_vec<bs, vpt, GATED><<<nrows, bs > 0 ? bs : bs_rt, 0, stream>>>(a, b, sum_out, mul, dst, ncols, sa, sb, ss, sd,
            eps, c, g, sc, sg);
    };
    auto launch = [&](auto bs_tag, auto vpt_tag) { launch_bs(bs_tag, vpt_tag, 0); };
    const int n4 = ncols / 4;
    const norm_plan plan = rms_norm_plan(n4, nrows, false);   // the unfused norm's plan (no warp-rows: ncols >= 1024 here)
    if (plan.kind == norm_plan_kind::FIT) {
        if (plan.vpt == 1) {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, plan.bs);
        } else if (plan.vpt == 2) {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, plan.bs);
        } else {
            launch_bs(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{}, plan.bs);
        }
        return true;
    }
    if (n4 <= 32) {
        launch(std::integral_constant<int, 32>{},   std::integral_constant<int, 1>{});
    } else if (n4 <= 128) {
        launch(std::integral_constant<int, 128>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 256) {
        launch(std::integral_constant<int, 256>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 512) {
        launch(std::integral_constant<int, 512>{},  std::integral_constant<int, 1>{});
    } else if (n4 <= 1024) {
        launch(std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{});
    } else if (n4 <= 4096) {
        launch(std::integral_constant<int, 1024>{}, std::integral_constant<int, 4>{});
    } else {
        return false;
    }
    return true;
}

// shape / aliasing checks shared by the plain and the h1 variant
bool ggml_cuda_add_rms_norm_mul_ok(const ggml_tensor * add, const ggml_tensor * rms, const ggml_tensor * mul) {
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = add->ne[0], nrows = add->ne[1];
    auto f32_rows = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == ncols && t->ne[1] == nrows &&
            t->ne[2] == 1 && t->ne[3] == 1 && t->nb[1] % sizeof(float) == 0;
    };
    if (a == nullptr || b == nullptr || w == nullptr || !f32_rows(a) || !f32_rows(b) || !f32_rows(add) || !f32_rows(rms) ||
            !f32_rows(mul) || w->type != GGML_TYPE_F32 || w->ne[0] != ncols || ggml_nelements(w) != ncols || w->nb[0] != sizeof(float) ||
            ncols < 1024 || ncols > 1024*8 || nrows > 65535 || rms->src[0] != add) {
        return false;
    }
    // the kernel reads a row of a and b, writes it to add and later the norm to mul: outputs must not overlap other operands,
    // except exact row-for-row aliases (a thread reads its own columns before the block reduction orders any write of the row)
    auto range = [](const ggml_tensor * t) { return std::make_pair((const char *) t->data, (const char *) t->data + ggml_nbytes(t)); };
    auto overlap = [&](const ggml_tensor * x, const ggml_tensor * y) {
        const auto rx = range(x), ry = range(y);
        return rx.first < ry.second && ry.first < rx.second;
    };
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) { return x->data == y->data && x->nb[1] == y->nb[1]; };
    return !((overlap(mul, a) && !same(mul, a)) || (overlap(mul, b) && !same(mul, b)) || overlap(mul, add) ||
             overlap(mul, w) || overlap(add, w) || (overlap(add, a) && !same(add, a)) || (overlap(add, b) && !same(add, b)));
}

bool ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul) {
    if (!ggml_cuda_add_rms_norm_mul_ok(add, rms, mul)) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int64_t fs = sizeof(float);
    if (!add_rms_norm_mul_try_vec<false>(ctx.stream(), (int) add->ne[1], (const float *) a->data, (const float *) b->data,
            (float *) add->data, (const float *) w->data, (float *) mul->data, (int) add->ne[0], a->nb[1]/fs, b->nb[1]/fs,
            add->nb[1]/fs, mul->nb[1]/fs, eps)) {
        add_rms_norm_mul_f32<1024><<<(int) add->ne[1], 1024, 0, ctx.stream()>>>(
            (const float *) a->data, (const float *) b->data, (float *) add->data, (const float *) w->data, (float *) mul->data,
            (int) add->ne[0], a->nb[1]/fs, b->nb[1]/fs, add->nb[1]/fs, mul->nb[1]/fs, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void shexp_gate_add_f32(const float * a, const float * s, const float * g, const float * r, float * dst,
        const int ncols, const int64_t sa, const int64_t ss, const int64_t sg, const int64_t sr, const int64_t sd) {
    const int row = blockIdx.y;
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (col >= ncols) {
        return;
    }
    const float sig = ggml_cuda_op_sigmoid_single(g[row*sg]);
    dst[row*sd + col] = shexp_gate_x(a[row*sa + col], s[row*ss + col], sig, r[row*sr + col]);
}

void ggml_cuda_op_shexp_gate_add(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_gate & p) {
    const dim3 grid((unsigned) ((p.ncols + 255)/256), (unsigned) p.nrows);
    shexp_gate_add_f32<<<grid, 256, 0, ctx.stream()>>>(p.a, p.s, p.g, p.r, p.sum_out, (int) p.ncols, p.sa, p.ss, p.sg, p.sr, p.so);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_op_shexp_gate_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_cuda_shexp_gate & p, const ggml_tensor * rms,
                                          ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = p.ncols, nrows = p.nrows;
    if (w->type != GGML_TYPE_F32 || ggml_nelements(w) != ncols || w->nb[0] != sizeof(float) || mul->type != GGML_TYPE_F32 ||
            mul->nb[0] != sizeof(float) || mul->ne[0] != ncols || mul->ne[1] != nrows || ggml_nrows(mul) != nrows ||
            mul->nb[1] % sizeof(float) != 0 || ncols < 1024 || ncols > 1024*8 || nrows > 65535) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const int64_t sd = mul->nb[1]/sizeof(float);
    if (!add_rms_norm_mul_try_vec<true>(ctx.stream(), (int) nrows, p.a, p.s, p.sum_out, (const float *) w->data, (float *) mul->data,
            (int) ncols, p.sa, p.ss, p.so, sd, eps, p.r, p.g, p.sr, p.sg)) {
        add_rms_norm_mul_f32<1024, true><<<(int) nrows, 1024, 0, ctx.stream()>>>(
            p.a, p.s, p.sum_out, (const float *) w->data, (float *) mul->data, (int) ncols, p.sa, p.ss, p.so, sd, eps,
            p.r, p.g, p.sr, p.sg);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// upstream #33060 (Inkling 2 L2 clip), kept at the end: the series reorganised this file
// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}


// ---- p100-series: qwen4exp hyper-connection RMS_NORM -> MUL(gamma) -> [GP100 prep of the down matmul] in one launch ----
// Design after stew675/llama-cpp-rdna-boosts block 0010 (hc-mix.cu: the grouped RMS norm with its gamma and the matvec activations in
// one kernel); written here for our kernels. One token (decode). Grid = (S slices, hc streams): every block reads its stream's WHOLE
// row and reduces it exactly as rms_norm_f32's vec path does with the SAME launch plan (block size, float4 per thread, block_reduce),
// so every slice uses the bit-identical scale; it then writes and preps only its 1/S of the row. The redundant row reads are cheap
// (8 KB from L2); what they buy is width: with S = 1 the prep ran on 4 SMs and cost as much as the launch it saved (HF5). The prep
// is gp100_prep_act's (32 values per warp, same shuffles), so the down matmul finds it in the GP100 cache and launches no prep.
// The input is hc_post's output (the residual stream, still live), read whole before the block's first store.
// p100-series (GGML_CUDA_HC_FUSE bit 32): the hc_post that produces the norm's input, folded in. Every block computes its stream's
// whole row R' = gout*sigmoid(gin*post)*a + residual (no comb: qwen4exp's identity comb) in registers instead of reading it, and
// stores R' -- the residual stream, a graph output -- for its slice only. Same expression as dsv4_hc_post_f32<false, true> (the
// gate per (stream, token), then one fmaf), so R' and everything after it are bit-identical to hc_post + the norm in two launches.
struct hc_post_fold_args {
    const float * a;       // hc_post src[0], the block output [n_embd, T]
    const float * res;     // hc_post src[1], the residual streams [n_embd, hc, T]
    const float * post;    // the raw scatter weights before the SIGMOID [-> SCALE] chain [hc, T]
    float       * out;     // hc_post dst R' [n_embd, hc, T]
    int64_t sa1, sr1, sr2, sp0, sp1, so1, so2;   // strides in floats
    float   gin, gout;
};

static __device__ __forceinline__ float hc_post_fold_gate(const hc_post_fold_args & F, const int c, const int t) {
    const float p = F.post[c*F.sp0 + t*F.sp1];
    return F.gout * (1.0f / (1.0f + expf(-(F.gin * p))));
}

template <int vpt, bool fold>
static __global__ void rms_mul_prep_f32(const float * x, const int64_t x_stride, const float * __restrict__ w, const int64_t w_stride,
        float * dst, const int n_embd, const float eps, half * __restrict__ y, float2 * __restrict__ ys, float * __restrict__ s16,
        const hc_post_fold_args F) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    extern __shared__ float rmp_smem[];
    float * s_sum = rmp_smem;          // block_reduce scratch (32)
    float * row   = rmp_smem + 32;     // this block's slice of the normalised row (n_embd / S)
    const int c   = blockIdx.y;
    const int tid = threadIdx.x;
    const int bsz = blockDim.x;
    const int n4  = n_embd / 4;
    const int sl4 = n4 / gridDim.x;            // float4 per slice (the launcher checks n4 % (8*S) == 0: whole 32-value groups)
    const int lo4 = blockIdx.x * sl4;
    const float4 * x4 = (const float4 *) (x + c*x_stride);
    const float4 * w4 = (const float4 *) (w + c*w_stride);
    float4       * d4 = (float4 *) (dst + (int64_t) c*n_embd);

    float4 xs[vpt];
    float  tmp = 0.0f;
    float  gp  = 0.0f;
    if constexpr (fold) {
        gp = hc_post_fold_gate(F, c, 0);
    }
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < n4) {
            if constexpr (fold) {
                const float4 av = ((const float4 *) F.a)[i];
                const float4 rv = ((const float4 *) (F.res + c*F.sr1))[i];
                xs[k] = make_float4(__fmaf_rn(gp, av.x, rv.x), __fmaf_rn(gp, av.y, rv.y), __fmaf_rn(gp, av.z, rv.z), __fmaf_rn(gp, av.w, rv.w));
            } else {
                xs[k] = x4[i];
            }
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, 0>(tmp, s_sum);   // also orders every read of the row before the stores
    const float scale = rsqrtf(tmp / n_embd + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i >= lo4 && i < lo4 + sl4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
            d4[i] = r;
            ((float4 *) row)[i - lo4] = r;
            if constexpr (fold) {
                ((float4 *) (F.out + c*F.so1))[i] = xs[k];
            }
        }
    }
    __syncthreads();

    // gp100_prep_act over this slice: 32-value group g (global group b0 + g), lane l = value g*32 + l
    const int l  = tid % WARP_SIZE;
    const int ng = sl4 / 8;
    const int b0 = c*(n_embd/32) + lo4/8;
    for (int g = tid / WARP_SIZE; g < ng; g += bsz / WARP_SIZE) {
        const float v = row[g*32 + l];
        float a = fabsf(v);
        float s = v;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
            s += __shfl_xor_sync(0xFFFFFFFF, s, o);
        }
        if (l % 16 == 0) {
            s16[2 * (b0 + g) + l / 16] = s;
        }
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
        s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
        int e = 0;
        if (a > 0.0f) {
            frexpf(a, &e);
        }
        const int kk = 15 - e;
        y[(b0 + g) * 32 + l] = __float2half_rn(ldexpf(v, kk));
        if (l == 0) {
            ys[b0 + g] = make_float2(ldexpf(1.0f, 24 - kk), s);
        }
    }
#else
    GGML_UNUSED_VARS(x, x_stride, w, w_stride, dst, n_embd, eps, y, ys, s16, F);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// p100-series: the same for 2..8 tokens (MTP verify batches, --parallel 2 decode). Grid (S, hc, T). The norm part is
// rms_mul_prep_f32's: the unfused norm's plan for hc*T <= 32 rows is the same fitted launch (1 float4 per thread), so dst is
// bit-identical. The down matmul then takes the h1 multi-column path (mmvq_h1_qn: K = hc*n_embd >= 1024), whose activation is
// mmvq_h1_prep's -- per 32 values s = max|x| (1 if 0), x/s in fp16 -- over the flat [K, T] input, i.e. over this output: written
// here into the h1 cache entry the matmul looks up, so it launches no prep. Values are prepped in the same expression as there.
// G (p100-series QNC2): the prep writes gp100_prep_act's layout instead (y, ys, s16 over the flat [K, T] output, K = hc*n_embd), for a
// down matmul on gp100_mmvq_b32_nc; same expressions and shuffle order as gp100_prep_act -> bit-identical to the matmul's own prep.
template <int vpt, bool fold, bool G>
static __global__ void rms_mul_prep_h1_f32(const float * x, const int64_t x_stride, const int64_t x_stride_tok,
        const float * __restrict__ w, const int64_t w_stride, float * dst, const int n_embd, const float eps,
        __half * __restrict__ XH, float * __restrict__ XS, const hc_post_fold_args F,
        half * __restrict__ gy = nullptr, float2 * __restrict__ gys = nullptr, float * __restrict__ gs16 = nullptr) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    extern __shared__ float rmp_smem[];
    float * s_sum = rmp_smem;          // block_reduce scratch (32)
    float * row   = rmp_smem + 32;     // this block's slice of the normalised row (n_embd / S)
    const int c   = blockIdx.y;
    const int t   = blockIdx.z;
    const int tid = threadIdx.x;
    const int bsz = blockDim.x;
    const int n4  = n_embd / 4;
    const int sl4 = n4 / gridDim.x;            // float4 per slice (the launcher checks n4 % (8*S) == 0: whole 32-value groups)
    const int lo4 = blockIdx.x * sl4;
    const int64_t r0 = ((int64_t) t*gridDim.y + c)*n_embd;   // this (token, stream) row in dst = h1 row t, columns c*n_embd..
    const float4 * x4 = (const float4 *) (x + t*x_stride_tok + c*x_stride);
    const float4 * w4 = (const float4 *) (w + c*w_stride);
    float4       * d4 = (float4 *) (dst + r0);

    float4 xs[vpt];
    float  tmp = 0.0f;
    float  gp  = 0.0f;
    if constexpr (fold) {
        gp = hc_post_fold_gate(F, c, t);
    }
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i < n4) {
            if constexpr (fold) {
                const float4 av = ((const float4 *) (F.a + t*F.sa1))[i];
                const float4 rv = ((const float4 *) (F.res + c*F.sr1 + t*F.sr2))[i];
                xs[k] = make_float4(__fmaf_rn(gp, av.x, rv.x), __fmaf_rn(gp, av.y, rv.y), __fmaf_rn(gp, av.z, rv.z), __fmaf_rn(gp, av.w, rv.w));
            } else {
                xs[k] = x4[i];
            }
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, 0>(tmp, s_sum);   // also orders every read of the row before the stores
    const float scale = rsqrtf(tmp / n_embd + eps);
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*bsz;
        if (i >= lo4 && i < lo4 + sl4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
            d4[i] = r;
            ((float4 *) row)[i - lo4] = r;
            if constexpr (fold) {
                ((float4 *) (F.out + c*F.so1 + t*F.so2))[i] = xs[k];
            }
        }
    }
    __syncthreads();

    // mmvq_h1_prep (or, G, gp100_prep_act) over this slice: 32-value group g, lane l = value g*32 + l
    const int l  = tid % WARP_SIZE;
    const int ng = sl4 / 8;
    if constexpr (G) {
        for (int g = tid / WARP_SIZE; g < ng; g += bsz / WARP_SIZE) {
            const float v = row[g*32 + l];
            const int64_t b = (r0 + 4*lo4 + g*32) / 32;
            float a = fabsf(v);
            float sm = v;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
                sm += __shfl_xor_sync(0xFFFFFFFF, sm, o);
            }
            if (l % 16 == 0) {
                gs16[2 * b + l / 16] = sm;
            }
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
            sm += __shfl_xor_sync(0xFFFFFFFF, sm, 16);
            int e = 0;
            if (a > 0.0f) {
                frexpf(a, &e);
            }
            const int kk = 15 - e;
            gy[b * 32 + l] = __float2half_rn(ldexpf(v, kk));
            if (l == 0) {
                gys[b] = make_float2(ldexpf(1.0f, 24 - kk), sm);
            }
        }
        return;
    }
    for (int g = tid / WARP_SIZE; g < ng; g += bsz / WARP_SIZE) {
        const float v = row[g*32 + l];
        float m = fabsf(v);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        const float s = m > 0.0f ? m : 1.0f;
        const int64_t f = r0 + 4*lo4 + g*32 + l;
        XH[f] = __float2half(v/s);
        if (l == 0) {
            XS[f/32] = s;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_stride, x_stride_tok, w, w_stride, dst, n_embd, eps, XH, XS, F, gy, gys, gs16);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// slices per stream (GGML_CUDA_HC_NORM_SPLIT, default 8; 1 = one block per stream as in HF5)
static int hc_norm_split() {
    static const int S = [] { const char * e = getenv("GGML_CUDA_HC_NORM_SPLIT"); const int v = e ? atoi(e) : 8; return v < 1 ? 1 : v; }();
    return S;
}

static bool hc_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * pa = (const char *) a->data;
    const char * pb = (const char *) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

// p100-series (QNC2): the 2..8-token dense matmul that reads the hc norm output `mul` ([K, T], K = hc*n_embd) within the next 16 nodes
// (itself or a RESHAPE / VIEW of it at offset 0), or nullptr
static const ggml_tensor * hc_norm_reader(const ggml_cgraph * cgraph, const int i_mul, const ggml_tensor * mul, const int64_t K, const int64_t T) {
    for (int j = i_mul + 1; j < cgraph->n_nodes && j < i_mul + 16; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * s1 = t->src[1];
        const ggml_tensor * k  = s1;
        while (k->view_src != nullptr && k->view_offs == 0 && (k->op == GGML_OP_RESHAPE || k->op == GGML_OP_VIEW)) {
            k = k->view_src;
        }
        if (k == mul && s1->data == mul->data && s1->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F32 && s1->ne[0] == K &&
                s1->ne[1] == T && s1->ne[2] == 1 && s1->ne[3] == 1 && s1->nb[1] == (size_t) K*sizeof(float)) {
            return t;
        }
    }
    return nullptr;
}

static bool hc_norm_gp100_on() {   // GGML_CUDA_HC_NORM_GP100=0: 2..8 tokens keep the h1 layout (the state before QNC2)
    static const bool on = [] { const char * e = getenv("GGML_CUDA_HC_NORM_GP100"); return !e || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_hc_rms_mul_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul,
        const ggml_cgraph * cgraph, const int i_mul, const int max_tok,
        ggml_tensor * hp, const ggml_tensor * gate_in, const ggml_tensor * gate_out) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL || !rms_norm_vec_enabled()) {
        GGML_CUDA_HC_REFUSE("hc_norm: not GP100 or the vec norm is off\n");
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];   // tokens: 1, or 2..8 when max_tok allows (bit 16)
    const int why = (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) ? 1 :
        T < 1 || T > max_tok || x->ne[3] != 1 ? 2 : x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 ? 3 :
        w->ne[0] != n_embd || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_are_same_shape(mul, x) ? 4 :
        !ggml_is_contiguous_rows(w) || w->nb[1] % 16 != 0 ? 5 : !ggml_is_contiguous(mul) ? 6 : n_embd % 32 != 0 || hc < 1 || hc > 8 ? 7 : 0;
    if (why) {
        GGML_CUDA_HC_REFUSE("hc_norm: shape/type check %d (x %lld x %lld x %lld, w %lld x %lld)\n", why,
            (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) w->ne[0], (long long) w->ne[1]);
        return false;
    }
    for (const void * ptr : { x->data, w->data, mul->data }) {
        if ((uintptr_t) ptr % 16 != 0) {
            GGML_CUDA_HC_REFUSE("hc_norm: an operand is not 16-byte aligned\n");
            return false;
        }
    }
    // the plan rms_norm_f32_try_vec makes for this RMS_NORM * gamma (rows_ok false: gamma has hc rows)
    const norm_plan plan = rms_norm_plan((int) (n_embd / 4), hc*T, false);
    if (plan.kind != norm_plan_kind::FIT || (plan.vpt != 1 && plan.vpt != 2)) {
        GGML_CUDA_HC_REFUSE("hc_norm: norm plan kind %d vpt %d\n", (int) plan.kind, plan.vpt);
        return false;
    }
    const int S = hc_norm_split();
    if ((n_embd / 4) % (8 * S) != 0) {
        GGML_CUDA_HC_REFUSE("hc_norm: n_embd %lld does not split into %d slices of whole groups\n", (long long) n_embd, S);
        return false;
    }
    // S blocks read every row whole while the others store their slices: the output must not overlap the input at all (with
    // S == 1 a block reads its whole row before its first store, so the exact same rows in place would still be safe)
    const char * xb = (const char *) x->data;
    const char * db = (const char *) mul->data;
    const size_t xn = (size_t) x->nb[2]*(T - 1) + (size_t) x->nb[1]*hc, dn = ggml_nbytes(mul);
    if (db < xb + xn && xb < db + dn && (S > 1 || db != xb)) {
        GGML_CUDA_HC_REFUSE("hc_norm: output overlaps the input\n");
        return false;
    }
    const size_t smem = (32 + n_embd / S) * sizeof(float);
    if (smem > 48*1024) {
        GGML_CUDA_HC_REFUSE("hc_norm: n_embd %lld does not fit shared memory\n", (long long) n_embd);
        return false;
    }
    // bit 32: hc_post (the norm's input, x == hp) computed in the kernel. Every block reads its stream's whole a / residual row while
    // the others store R' and the MUL output slices, so neither output may overlap any input (under -sm tensor no allocation
    // dependency can be added: the meta backend has no graph_optimize -- refused when the allocator placed them so)
    hc_post_fold_args F = {};
    const bool fold = hp != nullptr;
    if (fold) {
        const ggml_tensor * a    = hp->src[0];
        const ggml_tensor * res  = hp->src[1];
        const ggml_tensor * post = gate_in != nullptr ? gate_in->src[0] : gate_out->src[0]->src[0];
        const int whyf = x != hp || hp->src[3] != nullptr ? 1 :
            a->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ? 2 :
            a->ne[0] != n_embd || a->ne[1] != T || a->ne[2] != 1 || !ggml_are_same_shape(res, hp) ? 3 :
            a->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || a->nb[1] % 16 != 0 || res->nb[1] % 16 != 0 ||
                res->nb[2] % 16 != 0 || (uintptr_t) a->data % 16 != 0 || (uintptr_t) res->data % 16 != 0 ? 4 :
            post->ne[0] != hc || post->ne[1] != T ? 5 : 0;
        if (whyf) {
            GGML_CUDA_HC_REFUSE("hc_post fold: check %d\n", whyf);
            return false;
        }
        for (const ggml_tensor * in : { a, res, post }) {
            if (hc_tensors_overlap(hp, in) || hc_tensors_overlap(mul, in)) {
                GGML_CUDA_HC_REFUSE("hc_post fold: an output overlaps the input %s\n", in == a ? "a" : in == res ? "residual" : "post");
                return false;
            }
        }
        if (hc_tensors_overlap(hp, mul)) {
            GGML_CUDA_HC_REFUSE("hc_post fold: R' overlaps the norm output\n");
            return false;
        }
        F.a    = (const float *) a->data;
        F.res  = (const float *) res->data;
        F.post = (const float *) post->data;
        F.out  = (float *) hp->data;
        F.sa1  = a->nb[1]/sizeof(float);
        F.sr1  = res->nb[1]/sizeof(float);
        F.sr2  = res->nb[2]/sizeof(float);
        F.sp0  = post->nb[0]/sizeof(float);
        F.sp1  = post->nb[1]/sizeof(float);
        F.so1  = hp->nb[1]/sizeof(float);
        F.so2  = hp->nb[2]/sizeof(float);
        F.gin  = gate_in != nullptr ? ggml_get_op_params_f32(gate_in, 0) : 1.0f;
        F.gout = ggml_get_op_params_f32(gate_out, 0);
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (T > 1) {
        // p100-series (QNC2): the down matmul takes the GP100 2..8-column path (gp100_mmvq_b32_nc, Q8_0 <= 2047 rows) -> fill the
        // GP100 cache layout for it (bit-identical to its own prep); otherwise the h1 entry as before
        const ggml_tensor * mm = hc_norm_reader(cgraph, i_mul, mul, n_embd*hc, T);
        if (mm != nullptr && hc_norm_gp100_on() && ggml_cuda_mmvq_dense_takes_gp100(ctx.device, mm->src[0], mm->src[1], mm)) {
            size_t off_ys, off_s16;
            char * g = ggml_cuda_gp100_act_cache_claim_cols(ctx, mul, n_embd*hc, T, n_embd*hc, &off_ys, &off_s16);
            if (g != nullptr) {
                auto kg = fold ? (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, true, true>  : rms_mul_prep_h1_f32<2, true, true>)
                               : (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, false, true> : rms_mul_prep_h1_f32<2, false, true>);
                kg<<<dim3((unsigned) S, (unsigned) hc, (unsigned) T), plan.bs, smem, ctx.stream()>>>((const float *) x->data,
                    x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), (const float *) w->data, w->nb[1]/sizeof(float), (float *) mul->data,
                    (int) n_embd, eps, nullptr, nullptr, F, (half *) g, (float2 *) (g + off_ys), (float *) (g + off_s16));
                return true;
            }
        }
        __half * xh;
        float  * xs;
        if (!ggml_cuda_mmvq_h1_claim_cols(ctx, cgraph, i_mul, mul, n_embd*hc, T, &xh, &xs)) {
            GGML_CUDA_HC_REFUSE("hc_norm: no h1 %lld-column matvec reads the output\n", (long long) T);
            return false;
        }
        auto kern = fold ? (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, true, false>  : rms_mul_prep_h1_f32<2, true, false>)
                         : (plan.vpt == 1 ? rms_mul_prep_h1_f32<1, false, false> : rms_mul_prep_h1_f32<2, false, false>);
        kern<<<dim3((unsigned) S, (unsigned) hc, (unsigned) T), plan.bs, smem, ctx.stream()>>>((const float *) x->data,
            x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), (const float *) w->data, w->nb[1]/sizeof(float), (float *) mul->data,
            (int) n_embd, eps, xh, xs, F, nullptr, nullptr, nullptr);
        return true;
    }
    size_t off_ys, off_s16;
    char * base = ggml_cuda_gp100_act_cache_claim(ctx, mul, n_embd*hc, &off_ys, &off_s16);
    if (base == nullptr) {
        GGML_CUDA_HC_REFUSE("hc_norm: GP100 activation cache not available\n");
        return false;
    }
    auto kern = fold ? (plan.vpt == 1 ? rms_mul_prep_f32<1, true>  : rms_mul_prep_f32<2, true>)
                     : (plan.vpt == 1 ? rms_mul_prep_f32<1, false> : rms_mul_prep_f32<2, false>);
    kern<<<dim3((unsigned) S, (unsigned) hc), plan.bs, smem, ctx.stream()>>>((const float *) x->data, x->nb[1]/sizeof(float), (const float *) w->data,
        w->ne[1] == 1 ? 0 : w->nb[1]/sizeof(float), (float *) mul->data, (int) n_embd, eps, (half *) base,
        (float2 *) (base + off_ys), (float *) (base + off_s16), F);
    return true;
}
