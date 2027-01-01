> [!NOTE]
> **This is `p100-series`: llama.cpp tuned for NVIDIA Tesla P100 (Pascal, sm_60) GPUs.**
> It is upstream llama.cpp plus a stack of Pascal patches: faster decode matvecs, two-GPU tensor split with an in-kernel
> P2P AllReduce, an MoE expert cache for models larger than VRAM, and Qwen 3.8 Flash-Next support. The stack is replayed onto or merged with new
> upstream commits and gated on real P100s (correctness, KL divergence, speed, serving) before each `p100-series-vX.Y` tag.
> Other GPUs keep upstream's code paths.
>
> **Current release: [`p100-series-v5.77`](https://github.com/wispoffates/llama.cpp/releases/tag/p100-series-v5.77)** (on upstream [`456ae7db98`](https://github.com/ggml-org/llama.cpp/commit/456ae7db98) / `b13857`, 2027-01-01; **full 6-model gate G77 PASS** — all production entries can move here. Syncs upstream `b13857` (+46 commits: `#36189` MoE counting sort, `#36190` vectorized `DSV4_HC_PRE`/`POST`, `#36325` FA F16 overflow guard — 3.6× lower KLD on `gemma4-8k ub16`, `#36267` misaligned `MUL_MAT` view guard, `#36248` lazy yield worker, `#36126` fusion debug API), carries open upstream PRs [#36394](https://github.com/ggml-org/llama.cpp/pull/36394) (fused single-block radix `TOP_K`, `-5,808` launches on Nano), [#36363](https://github.com/ggml-org/llama.cpp/pull/36363) (16-byte vectorized `moe_weighted_reduction` adapted for P100 `ids` + bit-exact rounding), [#34607](https://github.com/ggml-org/llama.cpp/pull/34607) (skip fully masked tiles in `fattn-vec`), [#36299](https://github.com/ggml-org/llama.cpp/pull/36299) (mtmd reservation restore under `-sm tensor`), [#36389](https://github.com/ggml-org/llama.cpp/pull/36389) (`SOFT_MAX` >65K grid fix), [#35154](https://github.com/ggml-org/llama.cpp/pull/35154) (**`--cache-type-k-swa` / `--cache-type-v-swa`: Glimmer 1M KLD `0.0120 → 0.0028` (`-76.4 %`) for `+32 MiB/GPU`**), and [#36378](https://github.com/ggml-org/llama.cpp/pull/36378) (`-ctki` sparse indexer K type), and adds opt-in **dynamic MoE expert pruning (`GGML_CUDA_MOE_PRUNE_THRESH`, default `0.0` = lossless)** in `topk-moe.cu` + `-1` `slot_ids` fix in `ggml-cuda-lru.cuh` (**NemoChonk-Nano 95B decode `+12–20 %` (`49.5 → 59.5 t/s` short ctx, `47.6 → 53.2 t/s` @ 17K), prefill `+2.6 %` at `0.05`, `Mean KLD 0.0065` / `97.6 %` top-p**). Gate `G77`: `test-backend-ops` 8/8 PASS, `longctx` 5/5 PASS, `audit` 9/9 `KLD 0.000000`, `det` 6/6 byte-identical, `par2` 6/6 + `par2srv` 3/3 OK, `census` 7/7 explained, `NANO_SMOKE` PASS (`IMG1280 8.8 s`, `tg=57.1 t/s`), `GLIMMER_1M_SWAF16_SMOKE` PASS (`15,215/15,215 MiB`), `0/0` ECC. Previous: [`p100-series-v5.76`](https://github.com/wispoffates/llama.cpp/releases/tag/p100-series-v5.76).)
>
> - What's in it and how to build: [P100-SERIES.md](P100-SERIES.md)
> - Measured gains, step by step vs stock llama.cpp (decode up to 1.7x, plus better accuracy): [docs/p100/PERFORMANCE.md](docs/p100/PERFORMANCE.md)
> - Much of this builds on other people's work: [CREDITS.md](CREDITS.md)
> - Contributing (AI-written PRs welcome here): [CONTRIBUTING.md](CONTRIBUTING.md)
>
> Who wrote the code patches in `p100-series-v5.77` (git authorship; carried commits link their originals):
>
> | Author | Patches | What |
> |---|---|---|
> | [wispoffates](https://github.com/wispoffates) (maintainer, with AI assistants) | 296 | Pascal kernels, two-GPU tensor-split engine, expert cache, Flash-Next, checkpoint staging, Qwen4 hyper-connection fusions, multi-token kernels, MTP drafting, `GGML_OP_OFFLOAD_MIN_BATCH`, on-demand vision VMM borrowing, zero-copy LRU handoff & per-pool DMA overlap, NemoChonk layer-by-layer multi-chunk prefill + double-buffered async HtoD DMA layer prefetch (`LLAMA_NC_LP_PREFETCH=1`), discard-mode LRU lending (`LLAMA_MOE_LRU_LEND_DISCARD=1`), Pascal `HFMA2` `fattn-tile` & `lightning-indexer`, adaptive linear/`sqrt` INT8 AllReduce (`GGML_CUDA_AR_WIRE=3`), opt-in dynamic MoE expert pruning (`GGML_CUDA_MOE_PRUNE_THRESH`), and standalone file extractions; 26 of them also credit [qr0n](https://github.com/qr0n/p100-llama-cpp), [buun](https://github.com/spiritbuun/buun-llama-cpp), [Keoian](https://github.com/Keoian), [Tom1tk](https://github.com/Tom1tk/llama.cpp-Pascal), [AlexSkellington](https://github.com/AlexSkellington/llama.cpp-pascal), [sbendhiba](https://github.com/sbendhiba/llama-cpp-pascal-patches), [stew675](https://github.com/stew675/llama-cpp-rdna-boosts), [Megla123](https://github.com/Megla123/Scream-P100), [shinbunbun](https://github.com/shinbunbun/llama-cpp-p100-patches), [Kmic-68](https://github.com/Kmic-68/llama.cpp) or upstream PR [#33707](https://github.com/ggml-org/llama.cpp/pull/33707) as co-author / source |
> | Kaden ([Kmic-68](https://github.com/Kmic-68/llama.cpp)) | 24 | the original sm_60 matvec rebuild, fp16 Q6_K verify matvecs, cuBLAS ALGO6, sampler prefilter, fp32 fold of the tile-FA accumulator (since v5.57 the fold and one rms_norm commit, since v5.60 five more matvec commits, live inside rebase commits that link them) |
> | [drrros](https://github.com/ggml-org/llama.cpp/pull/29963) | 5 | pipeline parallelism with MoE experts in host memory (upstream PR #29963) |
> | [Keoian](https://github.com/Keoian) (via Kmic-68) | 4 | faster repetition penalties, LoRA under tensor split, cheaper chat-turn checkpoints |
> | [Kane](https://github.com/KaneQuah/p100-optimization-q8) | 2 | gated-delta-net decode chain fused into 4 kernels, IQ matvec tuning for sm_60 (their per-expert MoE MMQ tile, v5.37-v5.40, is upstream since #31047) |
> | [lich-77](https://github.com/lich-77/llama.cpp) | 2 | the GPU-resident MoE expert LRU cache our expert cache builds on |
> | [wrj97](https://github.com/ggml-org/llama.cpp/pull/29509) | 1 | draft KV kept out of context checkpoints (upstream PR #29509) |
> | [Glittering](https://github.com/ggml-org/llama.cpp/pull/35817) | 1 | flash attention through K/V row lists on Pascal (upstream PR #35817) |
> | [h0rban](https://github.com/ggml-org/llama.cpp/pull/35838) | 1 | images of different shapes are not batched together (upstream PR #35838) |
> | [router0mail](https://github.com/ggml-org/llama.cpp/pull/35873) | 1 | a taken-over slot is freed before a prompt restore is retried (upstream PR #35873) |
> | [am17an](https://github.com/ggml-org/llama.cpp/pull/36036) | 1 | 16-byte vectorized `DSV4_HC_PRE` and `DSV4_HC_POST` prompt kernels (upstream PR #36036) |
> | [huadeng408](https://github.com/ggml-org/llama.cpp/pull/36024) | 1 | bound speculative drafts by decode batch capacity and rotate `--parallel` slots (upstream PR #36024) |
> | [thelittlefireman](https://github.com/ggml-org/llama.cpp/pull/35995) | 1 | skip unused `J` cols in MoE MMQ (upstream PR #35995) |
> | [LfWhat](https://github.com/ggml-org/llama.cpp/pull/36265) | 1 | sliding window in fused CUDA SSM convolution (upstream PR #36265) |
> | [LLLeix](https://github.com/ggml-org/llama.cpp/pull/36394) | 2 | fused single-block radix `TOP_K` kernel (#36394) and `--cache-type-k-indexer` (`-ctki`, #36378) |
> | [ruanslv](https://github.com/ggml-org/llama.cpp/pull/35154), [kungfudaibi](https://github.com/ggml-org/llama.cpp/pull/36363), [pmeenan](https://github.com/ggml-org/llama.cpp/pull/34607), [diabluz](https://github.com/ggml-org/llama.cpp/pull/36299), [jjlien06](https://github.com/ggml-org/llama.cpp/pull/36389) | 5 | SWA KV cache types (#35154), vectorized `moe_weighted_reduction` (#36363), masked-tile skip in `fattn-vec` (#34607), mtmd reservation restore (#36299), `SOFT_MAX` >65K grid fix (#36389) |
>
> Everything below this note is upstream's README.

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
