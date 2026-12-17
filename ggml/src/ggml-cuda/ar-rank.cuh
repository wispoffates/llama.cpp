#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"

// p100-series: per-device two-GPU AllReduce for the meta backend's threaded dispatch (see ar-rank.cu)
struct ggml_cuda_ar_rank_ctx;

ggml_cuda_ar_rank_ctx * ggml_cuda_ar_rank_init(int dev0, int dev1, size_t max_bytes);
// GGML_CUDA_AR_WIRE: 16-bit wire for reductions above 1 MiB (2 = scaled fp16, default; 1 = bf16; 0 = off)
int ggml_cuda_ar_rank_wire();
void                    ggml_cuda_ar_rank_free(ggml_cuda_ar_rank_ctx * c);
bool                    ggml_cuda_ar_rank_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
void                    ggml_cuda_ar_rank_reduce(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, ggml_tensor * t);

// AllReduce + the RMS norm (and residual ADDs) that open the next subgraph; bit-identical to the separate kernels
struct ggml_cuda_ar_rank_norm_args {
    const float * res   = nullptr; // ADD before the norm: x = AR + res, stored to x_out
    float *       x_out = nullptr;
    const float * w     = nullptr; // MUL weight [ncols]
    const float * add2  = nullptr; // ADD after the MUL
    float *       y     = nullptr; // output of the last fused node
    float         eps   = 0.0f;
};
bool ggml_cuda_ar_rank_norm_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
void ggml_cuda_ar_rank_reduce_norm(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, ggml_tensor * t, const ggml_cuda_ar_rank_norm_args & a);

// p100-series token split: in-place AllGather of a token-row-split f32 tensor (base = the full per-device region; each rank holds
// [own_off, own_off + own_bytes) and receives the peer's [peer_off, peer_off + peer_bytes)); same token sequence as the AllReduce
bool ggml_cuda_ar_rank_gather_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
void ggml_cuda_ar_rank_gather(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, char * base,
                              size_t own_off, size_t own_bytes, size_t peer_off, size_t peer_bytes);
// p100-series token split stage 2: ReduceScatter (element ranges of t; each rank keeps own and sends the peer's), bit-identical to the
// AllReduce on the kept rows
bool ggml_cuda_ar_rank_rs_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
void ggml_cuda_ar_rank_reduce_scatter(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, ggml_tensor * t,
                                      int64_t own_off, int64_t own_n, int64_t peer_off, int64_t peer_n);

// p100-series overlapped exchange: scaled-fp16 rows over the copy engine on a side stream, event-ordered; kind 0 =
// partial sums (recv adds), 1 = gathered rows (recv stores). send -> host barrier -> the peer's recv.
bool ggml_cuda_ar_ce_eligible(const ggml_cuda_ar_rank_ctx * c, const ggml_tensor * t);
bool ggml_cuda_ar_ce_prepare(ggml_cuda_ar_rank_ctx * c, int64_t max_elems);
void ggml_cuda_ar_ce_send(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, int kind, float * x, int64_t n);
void ggml_cuda_ar_ce_recv(ggml_cuda_ar_rank_ctx * c, int rank, cudaStream_t stream, int kind, float * x, int64_t n);
