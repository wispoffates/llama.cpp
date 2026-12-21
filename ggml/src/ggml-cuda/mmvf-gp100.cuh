#pragma once
#include "common.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-reduce.cuh"
#include <cstdlib>
#include <type_traits>

// p100-series: one column, short rows (K <= 1024). The block-per-row kernel above gives each row its own block of K/2 threads,
// so a K = 320 row is one pass of 160 threads and the launch is dominated by per-block overhead (qwen4exp hyper-connection
// up-projections, BF16 320 -> 10240: 75 us = ~87 GB/s on P100). Here one warp owns a row and a block holds 8 rows.
// 2..8 columns (MTP / speculative verify batches): each weight pair is loaded once and used for every column.
template <typename T, int rows_per_block, int ncols_dst = 1>
static __global__ void mul_mat_vec_f_shortk(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const int ncols2, const int nrows,
        const int stride_row, const int stride_col_y2, const int stride_col_dst, const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    const int lane        = threadIdx.x;
    const int row         = blockIdx.x*rows_per_block + threadIdx.y;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst,  sample_ratio);

    ggml_cuda_pdl_sync();
    if (row >= nrows) {
        return;
    }
    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)*stride_channel_x + int64_t(row)*stride_row;
    y   += int64_t(sample_dst)*stride_sample_y   + int64_t(channel_dst)*stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    const float2 * y2 = (const float2 *) y;
    float sumf[ncols_dst] = {0.0f};
    for (int col2 = lane; col2 < ncols2; col2 += WARP_SIZE) {
        float2 tmpx;
        if constexpr (std::is_same_v<T, float>) {
            tmpx = ((const float2 *) x)[col2];
        } else if constexpr (std::is_same_v<T, half>) {
            tmpx = __half22float2(((const half2 *) x)[col2]);
        } else {
            const nv_bfloat162 t = ((const nv_bfloat162 *) x)[col2];
            tmpx = make_float2(ggml_cuda_cast<float>(t.x), ggml_cuda_cast<float>(t.y));
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 tmpy = __ldg(y2 + j*stride_col_y2 + col2);
            sumf[j] += tmpx.x*tmpy.x;
            sumf[j] += tmpx.y*tmpy.y;
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<WARP_SIZE>(sumf[j]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[j*stride_col_dst + row] = sumf[j];
        }
    }
}

// p100-series: short rows (K <= 64*max_steps) with the activations held in registers. mul_mat_vec_f_shortk re-reads the activation
// pair of every column for each weight pair, so with 4 columns 4 of 5 loads are activations (qwen4exp hc up-projection BF16
// 320 -> 10240 at 4 columns: 38 us = 171 GB/s). Here each lane loads its activation pairs once (max_steps x ncols_dst float2,
// K = 320: 5 per column) and a warp then streams rows_per_warp rows with weight loads only; the warp reduction per row is unchanged.
template <typename T, int rows_per_warp, int ncols_dst, int max_steps>
static __global__ void __launch_bounds__(256) mul_mat_vec_f_shortk2(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const int ncols2, const int nrows,
        const int stride_row, const int stride_col_y2, const int stride_col_dst, const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    static_assert(sizeof(T) == 2, "16-bit weights");
    const int lane        = threadIdx.x;
    const int row0        = (blockIdx.x*blockDim.y + threadIdx.y)*rows_per_warp;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst,  sample_ratio);

    ggml_cuda_pdl_sync();
    if (row0 >= nrows) {
        return;
    }
    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row;
    y   += int64_t(sample_dst)*stride_sample_y   + int64_t(channel_dst)*stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    // all weight loads of this warp first (rows_per_warp x max_steps 4-byte loads in flight), then the activations, then the math;
    // the bounds are uniform per warp, so a warp with all rows and the full K takes the unguarded loads
    const int  nr   = min(rows_per_warp, nrows - row0);
    const bool full = nr == rows_per_warp && ncols2 == max_steps*WARP_SIZE;
    uint32_t w[rows_per_warp][max_steps];
    if (full) {
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
#pragma unroll
            for (int s = 0; s < max_steps; ++s) {
                w[r][s] = __ldg((const uint32_t *) (x + int64_t(r)*stride_row) + lane + s*WARP_SIZE);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
#pragma unroll
            for (int s = 0; s < max_steps; ++s) {
                const int col2 = lane + s*WARP_SIZE;
                w[r][s] = r < nr && col2 < ncols2 ? __ldg((const uint32_t *) (x + int64_t(r)*stride_row) + col2) : 0u;
            }
        }
    }
    const float2 * y2 = (const float2 *) y;
    float2 yr[max_steps][ncols_dst];
#pragma unroll
    for (int s = 0; s < max_steps; ++s) {
        const int col2 = lane + s*WARP_SIZE;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            yr[s][j] = full || col2 < ncols2 ? __ldg(y2 + j*stride_col_y2 + col2) : make_float2(0.0f, 0.0f);
        }
    }
    float sumf[rows_per_warp][ncols_dst] = {{0.0f}};
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
#pragma unroll
        for (int s = 0; s < max_steps; ++s) {
            float2 tmpx;
            if constexpr (std::is_same_v<T, half>) {
                tmpx = __half22float2(*(const half2 *) &w[r][s]);
            } else {
                tmpx = make_float2(__uint_as_float(w[r][s] << 16), __uint_as_float(w[r][s] & 0xffff0000u));   // bf16 pair -> f32 exact
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[r][j] += tmpx.x*yr[s][j].x;
                sumf[r][j] += tmpx.y*yr[s][j].y;
            }
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[r][j] = warp_reduce_sum<WARP_SIZE>(sumf[r][j]);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            if (r < nr) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    dst[j*stride_col_dst + row0 + r] = sumf[r][j];
                }
            }
        }
    }
}

// p100-series: one column, long rows of 16-bit weights (K >= 4096) and few rows (qwen4exp hyper-connection down-projections,
// BF16 10240 -> 320: 320 blocks of 256 threads with 4-byte loads keep too little in flight, ~330 GB/s). Same block-per-row shape,
// 16-byte loads (8 weights per thread per step).
// 2..8 columns: the 16-byte weight load is reused for every column. With several columns the activations (K floats per column,
// 160 KB for 4 x 10240) outgrow L1 and every block re-reads them from L2 -- more traffic than the weights when there are few rows
// (MNC: 4 columns cost 2.4x one column) -> rows_per_block rows share each activation load. Per-element summation order is the same
// for every rows_per_block.
template <typename T, int ncols_dst = 1, int rows_per_block = 1>
static __global__ void __launch_bounds__(256) mul_mat_vec_f_longk(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const int ncols8, const int nrows, const int stride_row,
        const int stride_col_y4, const int stride_col_dst, const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    static_assert(sizeof(T) == 2, "16-bit weights");
    constexpr int R = rows_per_block;
    const int row0        = blockIdx.x*R;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst,  sample_ratio);
    const int tid         = threadIdx.x;

    ggml_cuda_pdl_sync();
    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)*stride_channel_x + int64_t(row0)*stride_row;
    y   += int64_t(sample_dst)*stride_sample_y   + int64_t(channel_dst)*stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;

    const int nr = min(R, nrows - row0);   // rows this block owns (the last block may be short)
    const float4 * y4 = (const float4 *) y;
    float sumf[R][ncols_dst] = {{0.0f}};
    for (int i = tid; i < ncols8; i += 256) {
        float2 f[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 w = r < nr ? __ldg((const uint4 *) (x + int64_t(r)*stride_row) + i) : make_uint4(0, 0, 0, 0);
            const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if constexpr (std::is_same_v<T, half>) {
                    f[r][q] = __half22float2(*(const half2 *) &ww[q]);
                } else {
                    f[r][q] = make_float2(__uint_as_float(ww[q] << 16), __uint_as_float(ww[q] & 0xffff0000u));   // bf16 -> f32 exact
                }
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 ya = __ldg(y4 + j*stride_col_y4 + 2*i), yb = __ldg(y4 + j*stride_col_y4 + 2*i + 1);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float & sf = sumf[r][j];
                sf += f[r][0].x*ya.x; sf += f[r][0].y*ya.y; sf += f[r][1].x*ya.z; sf += f[r][1].y*ya.w;
                sf += f[r][2].x*yb.x; sf += f[r][2].y*yb.y; sf += f[r][3].x*yb.z; sf += f[r][3].y*yb.w;
            }
        }
    }
    ggml_cuda_pdl_lc();
    __shared__ float red[R*ncols_dst][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float v = warp_reduce_sum<WARP_SIZE>(sumf[r][j]);
            if ((tid & 31) == 0) {
                red[r*ncols_dst + j][tid >> 5] = v;
            }
        }
    }
    __syncthreads();
    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float v = tid < 8 ? red[r*ncols_dst + j][tid] : 0.0f;
                v = warp_reduce_sum<WARP_SIZE>(v);
                if (tid == 0 && r < nr) {
                    dst[j*stride_col_dst + row0 + r] = v;
                }
            }
        }
    }
}

// p100-series: split-K matvec for long rows of 16-bit weights and few rows (qwen4exp hyper-connection down 10240 -> 320 and inject
// 10240 -> 4). mul_mat_vec_f_longk gives a row (or 4) one block: inject runs on 4 blocks of a 56-SM GPU (11 us at 4 columns), and
// with several columns every block re-reads the whole activation vector (160 KB at 4 x 10240) from L2 (down: 22 us, 293 GB/s).
// Here a block owns a tile of 8*rows_per_warp rows and one K-slice: it stages the slice of every column in shared memory once, each
// warp streams its rows with 16-byte weight loads, and the per-row partial sums go to a scratch buffer. The last block of a row tile
// (atomic counter) adds the slices in index order and resets the counter -> deterministic, no memset, no float atomics.
template <typename T, int ncols_dst, int rows_per_warp>
static __global__ void __launch_bounds__(256) mul_mat_vec_f_splitk(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, float * __restrict__ scratch,
        unsigned int * __restrict__ counters, const int ncols, const int nrows, const int stride_row, const int stride_col_y,
        const int stride_col_dst, const int kslice) {
    static_assert(sizeof(T) == 2, "16-bit weights");
    constexpr int TR = 8*rows_per_warp;
    extern __shared__ float ys[];   // [ncols_dst][kslice]
    __shared__ bool is_last;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile = blockIdx.x;
    const int ks   = blockIdx.y;
    const int nks  = gridDim.y;
    const int k0   = ks*kslice;
    const int klen = min(kslice, ncols - k0);   // multiple of 8

    ggml_cuda_pdl_sync();
    for (int i = tid; i < ncols_dst*(klen/4); i += 256) {
        const int j = i / (klen/4), c = i % (klen/4);
        ((float4 *) (ys + j*kslice))[c] = __ldg((const float4 *) (y + int64_t(j)*stride_col_y + k0) + c);
    }
    __syncthreads();

    const int row0 = tile*TR + warp*rows_per_warp;
    float sumf[rows_per_warp][ncols_dst] = {{0.0f}};
    for (int c = lane; c < klen/8; c += WARP_SIZE) {
        uint4 w[rows_per_warp];
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            w[r] = row0 + r < nrows ? __ldg((const uint4 *) (x + int64_t(row0 + r)*stride_row + k0) + c) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 ya = ((const float4 *) (ys + j*kslice))[2*c], yb = ((const float4 *) (ys + j*kslice))[2*c + 1];
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                const uint32_t ww[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
                float2 f[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if constexpr (std::is_same_v<T, half>) {
                        f[q] = __half22float2(*(const half2 *) &ww[q]);
                    } else {
                        f[q] = make_float2(__uint_as_float(ww[q] << 16), __uint_as_float(ww[q] & 0xffff0000u));   // bf16 -> f32 exact
                    }
                }
                float & sf = sumf[r][j];
                sf += f[0].x*ya.x; sf += f[0].y*ya.y; sf += f[1].x*ya.z; sf += f[1].y*ya.w;
                sf += f[2].x*yb.x; sf += f[2].y*yb.y; sf += f[3].x*yb.z; sf += f[3].y*yb.w;
            }
        }
    }
    ggml_cuda_pdl_lc();
    // partials: scratch[ks][row][j], rows of this tile only
#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float v = warp_reduce_sum<WARP_SIZE>(sumf[r][j]);
            if (lane == 0 && row0 + r < nrows) {
                scratch[(int64_t(ks)*nrows + row0 + r)*ncols_dst + j] = v;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last = atomicAdd(counters + tile, 1u) == (unsigned int) (nks - 1);
    }
    __syncthreads();
    if (!is_last) {
        return;
    }
    for (int i = tid; i < TR*ncols_dst; i += 256) {
        const int row = tile*TR + i / ncols_dst, j = i % ncols_dst;
        if (row < nrows) {
            float v = 0.0f;
            for (int k = 0; k < nks; ++k) {
                v += __ldcg(scratch + (int64_t(k)*nrows + row)*ncols_dst + j);
            }
            dst[j*stride_col_dst + row] = v;
        }
    }
    if (tid == 0) {
        counters[tile] = 0;   // ready for the next launch on this stream (stream order)
    }
}

// per-stream scratch + zeroed tile counters for mul_mat_vec_f_splitk (allocated once per stream, counters self-reset)
struct ggml_cuda_splitk_state { float * scratch = nullptr; unsigned int * counters = nullptr; };
static constexpr size_t GGML_CUDA_SPLITK_SCRATCH_FLOATS = 1 << 18;   // 1 MiB
static constexpr int    GGML_CUDA_SPLITK_MAX_TILES      = 4096;
static ggml_cuda_splitk_state ggml_cuda_splitk_get(cudaStream_t stream) {
    static std::mutex mtx;
    static std::unordered_map<cudaStream_t, ggml_cuda_splitk_state> states;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = states.find(stream);
    if (it != states.end()) {
        return it->second;
    }
    ggml_cuda_splitk_state st;
    if (cudaMalloc((void **) &st.scratch, GGML_CUDA_SPLITK_SCRATCH_FLOATS*sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **) &st.counters, GGML_CUDA_SPLITK_MAX_TILES*sizeof(unsigned int)) != cudaSuccess ||
            cudaMemsetAsync(st.counters, 0, GGML_CUDA_SPLITK_MAX_TILES*sizeof(unsigned int), stream) != cudaSuccess) {
        (void) cudaGetLastError();
        st = {};
    }
    states[stream] = st;
    return st;
}

static bool ggml_cuda_mmvf_shortk_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVF_SHORTK"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// GGML_CUDA_MMVF_SHORTK_NC=0: 2..8-column batches use the generic kernel again (the 1-column paths stay on)
static bool ggml_cuda_mmvf_shortk_nc_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVF_SHORTK_NC"); return e == nullptr || atoi(e) != 0; }();
    return on;
}


template <typename T, typename T_y, typename T_dst, typename type_acc, int ncols_dst, bool is_multi_token_id>
static bool ggml_cuda_mmvf_gp100_try(
        const T * x, const T_y * y, const int32_t * ids, const bool has_fusion, T_dst * dst,
        const int64_t ncols, const int64_t nrows, const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio_fd, const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const uint3 sample_ratio_fd, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nchannels_dst, const int64_t nsamples_or_ntokens, const int warp_size, const int device, cudaStream_t stream) {
    // p100-series short-K / long-K / split-K kernels read F32 activations (#32533 BF16 src1 takes the generic kernel)
    // ... and write F32 (upstream #33024 BF16 results take the generic kernel)
    if constexpr (ncols_dst <= 8 && !is_multi_token_id && std::is_same_v<type_acc, float> && std::is_same_v<T_y, float> &&
                  std::is_same_v<T_dst, float>) {
        const bool nc_ok = ncols_dst == 1 || (ggml_cuda_mmvf_shortk_nc_enabled() && stride_col_y % 2 == 0);
        if (ids == nullptr && !has_fusion && warp_size == 32 && ncols <= 1024 && nrows >= 1024 && nc_ok && ggml_cuda_mmvf_shortk_enabled()) {
            // GGML_CUDA_MMVF_SHORTK2=0: the warp-per-row kernel below for every short-K shape
            static const bool sk2 = [] { const char * e = getenv("GGML_CUDA_MMVF_SHORTK2"); return e == nullptr || atoi(e) != 0; }();
            // GGML_CUDA_MMVF_SHORTK2_RPW: rows per warp (HC3: 8 is fastest up to 5 columns; 6+ columns need 128+ registers at 8 -> 4)
            static const int sk2_rpw_env = [] { const char * e = getenv("GGML_CUDA_MMVF_SHORTK2_RPW"); return e ? atoi(e) : 0; }();
            const int sk2_rpw = sk2_rpw_env > 0 ? sk2_rpw_env : ncols_dst <= 5 ? 8 : 4;
            static const bool sk2_ab = ggml_cuda_ab_listed("shortk2");
            if constexpr (sizeof(T) == 2) if (sk2 && !(sk2_ab && ggml_cuda_ab_arm() == 1) && ncols <= 320) {
                constexpr int wpb = 8;
                const auto launch_sk2 = [&](auto rpw_c) {
                    constexpr int rpw = decltype(rpw_c)::value;
                    const dim3 block_nums_sk2((nrows + wpb*rpw - 1)/(wpb*rpw), nchannels_dst, nsamples_or_ntokens);
                    const ggml_cuda_kernel_launch_params launch_params = {block_nums_sk2, dim3(WARP_SIZE, wpb, 1), 0, stream};
                    ggml_cuda_kernel_launch(mul_mat_vec_f_shortk2<T, rpw, ncols_dst, 5>, launch_params,
                        x, y, dst, (int) (ncols/2), (int) nrows, (int) stride_row, (int) (stride_col_y/2), (int) stride_col_dst, channel_ratio_fd, (int) stride_channel_x,
                        (int) stride_channel_y, (int) stride_channel_dst, sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                };
                switch (sk2_rpw) {
                    case 1:  launch_sk2(std::integral_constant<int, 1>{}); break;
                    case 2:  launch_sk2(std::integral_constant<int, 2>{}); break;
                    case 8:  launch_sk2(std::integral_constant<int, 8>{}); break;
                    default: launch_sk2(std::integral_constant<int, 4>{}); break;
                }
                return true;
            }
            constexpr int rpb = 8;
            const dim3 block_nums_sk((nrows + rpb - 1)/rpb, nchannels_dst, nsamples_or_ntokens);
            const dim3 block_dims_sk(WARP_SIZE, rpb, 1);
            const ggml_cuda_kernel_launch_params launch_params = {block_nums_sk, block_dims_sk, 0, stream};
            ggml_cuda_kernel_launch(mul_mat_vec_f_shortk<T, rpb, ncols_dst>, launch_params,
                x, y, dst, (int) (ncols/2), (int) nrows, (int) stride_row, (int) (stride_col_y/2), (int) stride_col_dst, channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y,
                (int) stride_channel_dst, sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
            return true;
        }
        if constexpr (sizeof(T) == 2) {
            const bool al16 = (uintptr_t) x % 16 == 0 && (uintptr_t) y % 16 == 0 && (stride_row*sizeof(T)) % 16 == 0 &&
                              (stride_channel_x*sizeof(T)) % 16 == 0 && (stride_sample_x*sizeof(T)) % 16 == 0 &&
                              (stride_channel_y*sizeof(float)) % 16 == 0 && (stride_sample_y*sizeof(float)) % 16 == 0 &&
                              (ncols_dst == 1 || (stride_col_y*sizeof(float)) % 16 == 0);
            if (ids == nullptr && !has_fusion && warp_size == 32 && ncols >= 4096 && ncols % 8 == 0 && nrows <= 2048 && al16 && nc_ok &&
                    ggml_cuda_mmvf_shortk_enabled()) {
                // Pascal only (allocates per-stream scratch on first use, not capture-safe). HC5: wins only with few rows (hc inject
                // 10240 -> 4: 11.2 -> 6.1 us at 4 columns) and 2+ columns; at 320 rows (hc down) or 1 column the block-per-row kernel
                // is as fast or faster. Opt-in (GGML_CUDA_MMVF_SPLITK=1): the per-pass A/B measured ~0 end to end (+0.016 ms of a ~55 ms
                // Flash-Next verify pass) and it changes rounding; _BLOCKS: target block count (2 per SM)
                static const bool splitk_on = [] { const char * e = getenv("GGML_CUDA_MMVF_SPLITK"); return e != nullptr && atoi(e) != 0; }();
                static const int  splitk_blocks = [] { const char * e = getenv("GGML_CUDA_MMVF_SPLITK_BLOCKS"); return e ? atoi(e) : 0; }();
                static const bool splitk_ab = ggml_cuda_ab_listed("splitk");
                if (splitk_on && !(splitk_ab && ggml_cuda_ab_arm() == 1) && ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_PASCAL && nrows <= 32 && ncols_dst >= 2 && nchannels_dst == 1 && nsamples_or_ntokens == 1 && (stride_col_y*sizeof(float)) % 16 == 0) {
                    const int rpw   = nrows >= 64 ? 4 : 1;
                    const int TR    = 8*rpw;
                    const int ntile = (int) ((nrows + TR - 1)/TR);
                    const int target = splitk_blocks > 0 ? splitk_blocks : 2*ggml_cuda_info().devices[device].nsm;
                    const int max_kslice = ((48*1024 - 256)/(int) sizeof(float)/ncols_dst) & ~7;   // ncols_dst x kslice floats + the static is_last flag <= 48 KB
                    int nks = std::max(1, std::min((int) (ncols/512), (target + ntile - 1)/ntile));
                    int kslice = (int) (((ncols + nks - 1)/nks + 7) & ~7);
                    if (kslice > max_kslice) {
                        kslice = max_kslice;
                    }
                    nks = (int) ((ncols + kslice - 1)/kslice);
                    const ggml_cuda_splitk_state sst = ggml_cuda_splitk_get(stream);
                    if (sst.scratch && ntile <= GGML_CUDA_SPLITK_MAX_TILES && (size_t) nks*nrows*ncols_dst <= GGML_CUDA_SPLITK_SCRATCH_FLOATS) {
                        const dim3 grid(ntile, nks, 1);
                        const size_t smem = (size_t) ncols_dst*kslice*sizeof(float);
                        if (rpw == 4) {
                            mul_mat_vec_f_splitk<T, ncols_dst, 4><<<grid, 256, smem, stream>>>(x, y, dst, sst.scratch, sst.counters,
                                (int) ncols, (int) nrows, (int) stride_row, (int) stride_col_y, (int) stride_col_dst, kslice);
                        } else {
                            mul_mat_vec_f_splitk<T, ncols_dst, 1><<<grid, 256, smem, stream>>>(x, y, dst, sst.scratch, sst.counters,
                                (int) ncols, (int) nrows, (int) stride_row, (int) stride_col_y, (int) stride_col_dst, kslice);
                        }
                        return true;
                    }
                }
                // GGML_CUDA_MMVF_LONGK_RPB=0: one row per block for 2..8 columns too (the MNC geometry)
                static const bool rpb_on = [] { const char * e = getenv("GGML_CUDA_MMVF_LONGK_RPB"); return e == nullptr || atoi(e) != 0; }();
                if (ncols_dst > 1 && nrows >= 256 && rpb_on) {
                    constexpr int rpb = 4;
                    const dim3 block_nums_lk((nrows + rpb - 1)/rpb, nchannels_dst, nsamples_or_ntokens);
                    const ggml_cuda_kernel_launch_params launch_params = {block_nums_lk, dim3(256, 1, 1), 0, stream};
                    ggml_cuda_kernel_launch(mul_mat_vec_f_longk<T, ncols_dst, ncols_dst == 1 ? 1 : rpb>, launch_params,
                        x, y, dst, (int) (ncols/8), (int) nrows, (int) stride_row, (int) (stride_col_y/4), (int) stride_col_dst, channel_ratio_fd,
                        (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst, sample_ratio_fd, (int) stride_sample_x,
                        (int) stride_sample_y, (int) stride_sample_dst);
                    return true;
                }
                const dim3 block_nums_lk(nrows, nchannels_dst, nsamples_or_ntokens);
                const ggml_cuda_kernel_launch_params launch_params = {block_nums_lk, dim3(256, 1, 1), 0, stream};
                ggml_cuda_kernel_launch(mul_mat_vec_f_longk<T, ncols_dst>, launch_params,
                    x, y, dst, (int) (ncols/8), (int) nrows, (int) stride_row, (int) (stride_col_y/4), (int) stride_col_dst, channel_ratio_fd, (int) stride_channel_x, (int) stride_channel_y,
                    (int) stride_channel_dst, sample_ratio_fd, (int) stride_sample_x, (int) stride_sample_y, (int) stride_sample_dst);
                return true;
            }
        }
    }

    return false;
}
