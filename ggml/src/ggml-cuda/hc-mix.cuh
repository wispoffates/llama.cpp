#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"

// p100-series: one qwen4exp hyper-connection mixer in two launches on GP100 (GGML_CUDA_HC_MIX, see hc-mix.cu)
//   [hc_post ->] RMS_NORM -> MUL(gamma) -> MUL_MAT(down_inject, Q8_0) -> SCALE -> SILU(lo) -> MUL_MAT(up, Q8_0) -> HC_PRE(gated)
struct ggml_cuda_hc_mix_nodes {
    ggml_tensor * hp       = nullptr;   // DSV4_HC_POST folded in (nullptr: rms reads a finished tensor)
    const ggml_tensor * gate_in  = nullptr;
    const ggml_tensor * gate_out = nullptr;
    ggml_tensor * rms      = nullptr;
    ggml_tensor * mul      = nullptr;
    ggml_tensor * mm_down  = nullptr;
    ggml_tensor * scale    = nullptr;
    ggml_tensor * mm_up    = nullptr;
    ggml_tensor * hc_pre   = nullptr;
};

// largest token count the two-launch mixer takes (0 = off)
int ggml_cuda_hc_mix_max_tok();

// false = not taken, nothing launched
bool ggml_cuda_hc_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_nodes & n);
