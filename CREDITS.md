# Credits

The `p100-series` branch is upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) plus a linear stack of patches
for NVIDIA Tesla P100 (Pascal, sm_60) GPUs. Much of it builds on other people's work. Code we carry keeps its original author
in git; ported or adapted pieces name their source in `Cherry-picked-from:`, `Ported-from:` and `Co-authored-by:` trailers.
Commits written by the maintainer with AI help carry an `Assisted-by:` trailer.

## Code carried in this branch

| Source | What we carry | License |
|---|---|---|
| [Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp) `p100-optimizations` (Kaden) | the sm_60 matvec rebuild (staged activations, vdr/geometry, cached q8_1 activation), fp16 Q6_K verify matvecs, cuBLAS ALGO6 prefill, the sampler top-k prefilter, MTP catch-up, q4_0 draft head and the per-KV-tile fp32 fold of the tile flash-attention accumulator -- split into individual commits authored by Kaden, each linking its original; since v5.52 also the host fence after the in-kernel AllReduce enqueue (2-GPU lazy-load deadlock, `6127d4059`, ported) | MIT |
| [Keoian](https://github.com/Keoian), contributions to Kmic-68/llama.cpp (PRs #7, #8, #14, #16) | repetition penalties visiting only the window's tokens, LoRA adapters under `-sm tensor`, keeping the just-restored checkpoint, no prompt split at the last user message (cherry-picked with their authorship), and the MTP hidden-row-by-position fix (ported to upstream's drafter, co-authored) | MIT |
| [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) | GP100 fp16 matvec (patches 0007, 0008), recurrent-state clear with fill (0014), activation buffer sizing (0017) | MIT |
| [KaneQuah/p100-optimization-q8](https://github.com/KaneQuah/p100-optimization-q8) (Kane) | the fused gated-delta-net decode chain (extended here to Flash-Next and MTP rollback slots), the sm_60 IQ matvec tuning and the per-expert MoE MMQ tile sizing (carried v5.37-v5.40; upstream #31047 does the same on every GPU since v5.41), cherry-picked with their authorship | MIT |
| [lich-77/llama.cpp](https://github.com/lich-77/llama.cpp) | GPU-resident MoE expert LRU cache and its tensor-split support (the base of our expert cache) | MIT |
| [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) | meta-backend offload of host-weight ops and split-aware expert copies | MIT |
| [Tom1tk/llama.cpp-Pascal](https://github.com/Tom1tk/llama.cpp-Pascal), [AlexSkellington/llama.cpp-pascal](https://github.com/AlexSkellington/llama.cpp-pascal) | the `-sm tensor` split-state cache that refreshes one changed entry instead of wiping (hashed maps, pooled source states); from AlexSkellington also the MTP verify rows read after one synchronize and PR #188 (inspiration for `GGML_CUDA_AR_WIRE=3` adaptive linear/`sqrt` INT8 AllReduce) | MIT |
| [sbendhiba/llama-cpp-pascal-patches](https://github.com/sbendhiba/llama-cpp-pascal-patches) | the lazy scheduler reset (patch 21); their activation-cache key note led to the MUL_MAT_ID fallback hardening, and their det-logits test to our same-binary determinism gate row | MIT |
| [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) | the graph-allocator re-plan when a node's output flag changes after planning (patch 01, adapted) | MIT |
| drrros, [ggml-org/llama.cpp#29963](https://github.com/ggml-org/llama.cpp/pull/29963) | pipeline parallelism with MoE experts in host memory | MIT |
| wrj97, [ggml-org/llama.cpp#29509](https://github.com/ggml-org/llama.cpp/pull/29509) | draft KV kept out of context checkpoints | MIT |
| shootingsyh, [ggml-org/llama.cpp#34770](https://github.com/ggml-org/llama.cpp/pull/34770) | the reserve-time KV pool estimate counting streams instead of sequences under a unified KV cache (carried v5.57-v5.59 with their authorship; since v5.60 upstream's #34964 k-pool bound covers it) | MIT |
| 3219378872, [ggml-org/llama.cpp#33707](https://github.com/ggml-org/llama.cpp/pull/33707) | the SIGMOID -> SCALE -> DSV4_HC_POST fusion for Qwen4 files with merged `hc_*_down_inject` (ported in v5.51; merged upstream since v5.52's base, the series keeps its `GGML_CUDA_HC_FUSE` bit-1 switch) | MIT |
| Glittering [#35817](https://github.com/ggml-org/llama.cpp/pull/35817), h0rban [#35838](https://github.com/ggml-org/llama.cpp/pull/35838), router0mail [#35873](https://github.com/ggml-org/llama.cpp/pull/35873), ServeurpersoCom [#35898](https://github.com/ggml-org/llama.cpp/pull/35898) / [#35989](https://github.com/ggml-org/llama.cpp/pull/35989) | flash attention through K/V row lists on Pascal, image batching by shape, two server prompt-cache fixes, strided batched GEMM for MUL_MAT dim-3 broadcast (carried since v5.68–v5.69 with their authorship; `#35898` and `#35989` are upstream since v5.73) | MIT |
| [shinbunbun](https://github.com/shinbunbun/llama-cpp-p100-patches/pull/18) | shared-key `LIGHTNING_INDEXER` for 1–7 token batches (patch 67) and strided `[ne0, ne1]` `UNARY -> MUL` fusion (patch 68), ported in v5.69 | MIT |
| am17an [#36036](https://github.com/ggml-org/llama.cpp/pull/36036), huadeng408 [#36024](https://github.com/ggml-org/llama.cpp/pull/36024) | 16-byte vectorized `DSV4_HC_PRE`/`POST` prompt kernels and speculative draft batch bounding + `--parallel` slot rotation (carried in v5.71, with their authorship) | MIT |
| thelittlefireman [#35995](https://github.com/ggml-org/llama.cpp/pull/35995) | skip unused `J` columns in MoE MMQ (carried in v5.74, with their authorship) | MIT |
| LfWhat [#36265](https://github.com/ggml-org/llama.cpp/pull/36265), LLLeix [#36394](https://github.com/ggml-org/llama.cpp/pull/36394) / [#36378](https://github.com/ggml-org/llama.cpp/pull/36378), ruanslv [#35154](https://github.com/ggml-org/llama.cpp/pull/35154), kungfudaibi [#36363](https://github.com/ggml-org/llama.cpp/pull/36363), pmeenan [#34607](https://github.com/ggml-org/llama.cpp/pull/34607), diabluz [#36299](https://github.com/ggml-org/llama.cpp/pull/36299), jjlien06 [#36389](https://github.com/ggml-org/llama.cpp/pull/36389) | sliding-window fused SSM conv (v5.76), fused single-block radix `TOP_K`, `-ctki`, `--cache-type-k-swa`/`-v-swa`, 16-byte vectorized `moe_weighted_reduction` (adapted for P100 `ids` + bit-exact rounding), masked-tile skip in `fattn-vec`, mtmd reservation restore, `SOFT_MAX` >65K grid fix (carried in v5.77) | MIT |
| other open upstream PRs | carried until merged, each with its original author and PR number in the message | MIT |

## Ideas and measurements we learned from (no code copied)

- [Niko1221/Strata](https://github.com/Niko1221/Strata) -- Flash-Next on consumer hardware: route-tail expert skip, QSA memory tricks (MIT)
- [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) -- Flash-Next on 2x P100: lending expert-cache VRAM to big prompt chunks (`FNX_PF_LEND`), the idea behind v5.45's `LLAMA_MOE_LRU_LEND_MIB`; for v5.52 the hc read that applies the pending block output (our hc_post fold), one (row, block) dot per lane in hc_up, one 8-lane group per row for one-super-block MUL_MAT_ID and the next K chunk in flight during the dot; for v5.57 the MTP "fold" of their q4e engine (the catch-up rides on the next draft: one draft pass a round) and its reduced draft vocabulary; for v5.72 the `engine-m5n` `M5N_LM` layer-by-layer multi-chunk prefill schedule (amortizing host MoE expert assembly across `K` prompt chunks), the idea behind `LLAMA_NC_LAYER_PREFILL=1` (MIT)
- [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) -- block 0010 (qwen4exp hyper-connections): folding the hc norm, its gamma and the mix tail into fewer launches, the idea behind v5.51's `GGML_CUDA_HC_FUSE` bits 2 and 4
- [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) -- `7b7fa9163`: hc_up / hc_norm fusions over several tokens, the idea behind v5.52's 2..8-token hyper-connection kernels (`GGML_CUDA_HC_FUSE` bits 8 and 16)
- [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) -- fused up/gate and P2P reduce ideas, register-resident row sums (#2721)
- [shinbunbun/llama-cpp-p100-patches](https://github.com/shinbunbun/llama-cpp-p100-patches) -- a measured, rebased patch series for P100; our maintenance model
- [apollo-mg/Project-Apollo](https://github.com/apollo-mg/Project-Apollo), [vmelnic/pascal-llm](https://github.com/vmelnic/pascal-llm) -- P100 profiling findings and prior art (these repos have no license; we used findings only)
- [JVrachnis/pascal-llm-serving](https://github.com/JVrachnis/pascal-llm-serving) -- per-type sm_60 matvec costs
- [thefallentree/llama.cpp-gp100](https://github.com/thefallentree/llama.cpp-gp100) -- sm_60 patch ideas

## Projects we watch

Checked at every upstream sync for patches worth testing on Pascal:
[Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp), [KaneQuah/p100-optimization-q8](https://github.com/KaneQuah/p100-optimization-q8), [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp),
[shinbunbun/llama-cpp-p100-patches](https://github.com/shinbunbun/llama-cpp-p100-patches), [poisonxa16/pxa](https://github.com/poisonxa16/pxa),
[ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp),
[ifm-ai/llama.cpp](https://github.com/ifm-ai/llama.cpp) (K2 Horizon), [thefallentree/llama.cpp-gp100](https://github.com/thefallentree/llama.cpp-gp100),
[JVrachnis/pascal-llm-serving](https://github.com/JVrachnis/pascal-llm-serving), [vmelnic/pascal-llm](https://github.com/vmelnic/pascal-llm),
[apollo-mg/Project-Apollo](https://github.com/apollo-mg/Project-Apollo), [Niko1221/Strata](https://github.com/Niko1221/Strata);
and for an RDNA3 desktop card: [gencer-altan/tulpar.cpp](https://github.com/gencer-altan/tulpar.cpp),
[stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts), [apollosenvy/kernel-anvil](https://github.com/apollosenvy/kernel-anvil),
[nasone32/llama.cpp-RDNA3-7900xtx-opt](https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt),
[victoralcazardev/rx7900xtx-local-llm](https://github.com/victoralcazardev/rx7900xtx-local-llm).

Thank you to all of them, and to the ggml / llama.cpp authors.
