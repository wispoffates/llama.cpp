# Bench and serving settings

The exact settings behind every number in [PERFORMANCE.md](PERFORMANCE.md): model files, llama-bench flags, serving command lines and
environment, and the accuracy (KL divergence) sets. Measured 2026-10-23 on `p100-series-v5.28` code; `v5.29` is the same code on a newer
upstream base and gave identical outputs in its gate. Paths are shortened; ports and hosts are omitted.

## Hardware and common rules

- 2x Tesla P100-PCIE-16GB (VBIOS 86.00.41.00.06, 150 W cap) on one PCIe switch with peer-to-peer access, passed through to an 8-vCPU
  Ubuntu 26.04 VM on a Ryzen 7 2700 with 46 GiB RAM. NVIDIA driver 580.178.04; built with the CUDA 12.4 toolchain
  (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60`).
- `GGML_CUDA_P2P=1` in every run (without it the two cards reduce through the host and tensor split is ~20 % slower).
- Fans on automatic control; every run waits until both GPUs are at or below 65 °C; one warm-up run per model before measuring.
- Steps are run forward and then in reverse order (mirrored), so slow drift cancels out; a result is the mean of both passes.
- Since v5.34, the fused top-k MoE router always runs for prompt batches: when its outputs would overlap a live input it writes to
  scratch buffers and copies them back, instead of falling back to the separate softmax / argsort / get_rows / norm kernels. The two
  paths round differently, and which one ran depended on buffer placement, so output could depend on what a server had served before
  (Flash-Next's first request after a load). MoE prompt processing changes slightly (KL divergence neutral, qwen36 / ornith pp512
  +1.3-1.5 %); decode is unchanged. `GGML_CUDA_TOPK_MOE_STAGE=0` restores the old fallback.
- Since v5.35, the decode chain of a gated-delta-net layer (qwen36, ornith, Swift, Flash-Next) runs in fewer kernels: the recurrent
  state is read inside the GDN kernel, and where the graph matches, the conv-state update + conv + silu and the gated output norm are
  fused too (Flash-Next, including the extra state copies MTP keeps for rollback). Outputs are bit-identical; decode +2-5 % on
  qwen36 / ornith, Flash-Next verify pass -10 %. `GGML_CUDA_GDN_FUSE=0` switches the fusions off. IQ-type matvecs (Flash-Next's
  experts) use Kane's sm_60 tuning (bit-identical, IQ kernel time -6 %).
- Since v5.36, the tile flash-attention kernel adds its fp16 output accumulator into an fp32 sum after every KV tile (Kaden's fold
  from Kmic-68's fork) for multi-row tiles, i.e. prompt processing. Prefill is closer to full precision (gemma4 KL divergence -20 %
  at 16 x 1K, -35 % at 8K, `-ub 1536`); decode and verify are bit-identical; prefill speed -0.3 % (-0.9 % at 16K depth). Long-prompt
  outputs change slightly. Build switch `GGML_CUDA_FA_TILE_FOLD` (0 off, 1 multi-row tiles = default, 2 every tile).
- Since v5.36, the deferred GLU of gemma4's short expert matvecs (v5.19, multi-token since v5.33) is kept as a separate launch when
  the graph allocator placed the matvec's output over the GLU's inputs; before, 2..8-token batches at long context could read
  overwritten activations (gemma4 8K `-ub 4` KL divergence 0.038 -> 0.0006). The server log names the node once
  (`GLU kept as a launch: ... overlaps its operands`). `GGML_CUDA_MMVQ_H1S_GLU=0` disables the deferral entirely.
- Since v5.37, dense q6_K matvecs with 6..8 columns (Swift / glimmer verify batches of 6..8 tokens, n-gram drafts) run on the fp16
  path like 1..5 columns, instead of the integer path with 8-bit activations: KL divergence of those batches 0.00028 -> 0.000002
  against full precision, speed equal or better. `GGML_CUDA_MMVQ_F16_MAXCOLS=5` restores the old routing.
- Since v5.37, MoE matmuls that go through MMQ (nemotron) size their tile by the tokens each expert sees, not the whole batch (Kane's
  change, as RDNA3/4 already did): nemotron prompt processing +28 %, outputs identical. `GGML_CUDA_MMQ_MOE_TPE=0` switches it off.
  Since v5.41 upstream does this on every GPU (#31047) and the series carries only the switch.
- Debugging aid since v5.37: `GGML_ALLOC_NO_REUSE=2` makes the graph allocator free nothing (`=1` also skips in-place reuse). A
  correct backend gives the same logits either way; a fused or deferred kernel that reads memory the allocator already handed to
  another tensor does not. It costs memory -- for tests, not serving. `GGML_CUDA_H1S_GUARD=0` turns off the v5.36 overlap check, to
  reproduce that bug.
- Since v5.38, the qwen35 / qwen35moe graphs (qwen36, ornith, Swift) add their q/k/v, gate, alpha and beta matmuls to the graph
  right after building them, as qwen4exp already did. Before, ggml placed each matmul inside a chain the CUDA backend fuses, so the
  conv-state, gated-delta-net input and gated-norm fusions never fired on these models. Same ops, outputs identical; decode qwen36
  +8 %, ornith +10 %, Swift +3.4 %. `GGML_CUDA_GDN_FUSE=0` still switches the fusions off (and then matches v5.37 exactly).
- Since v5.39 (upstream `bbb02c93e`), qwen35 / qwen35moe servers that draft (MTP or n-gram: all Swift entries) save the conv
  state's rollback slots with one `set_rows`; the conv-state fusion matches that form too, so it still fires. Upstream's Q8_1
  quantization now stores the block sum of the rounded values (#31247): nemotron's KL divergence against full-F32 references drops
  25-37 % and its outputs change; every other production model gives identical outputs.
- Since v5.40 (upstream `9c9074e14`), every drafting server (all Swift entries and Flash-Next MTP) builds the conv-state slot order
  in the graph (#31660) instead of reading it from a host input; the conv-state fusion matches that form too and skips the three
  index nodes on decode, so decode runs the same kernels as v5.39. Prefill batches run the three small index kernels (+0.7 %
  launches on Swift). Outputs identical on every production model.
- Since v5.41 (upstream `cf659f240`), upstream lays out MoE MMQ batches per expert itself (#31047), so Kane's tile is dropped and
  the tile GEMM builds its own expert bounds; context checkpoints are shared immutable buffers (#30137), which the checkpoint pool
  now holds. Outputs identical on every production model, same kernels launched; nemotron prompt processing +0.8 %. llama-bench
  decode reads 0.6-0.8 % lower on gemma4 / qwen36 (not host work, cause not identified); serving decode shows no change.
- Since v5.42 (upstream `cd4ed902e`): upstream's MTP draft rows on the device (#31927) are switched off in the series for now -- that
  path skips the series' draft position pairing -- so Swift and Flash-Next drafting run exactly as in v5.41. The radix top-k picks ties
  deterministically (#31084; one kernel fewer per sampled step on the Swift MTP entries), and the user-input pre-upload skips inputs no
  computed node reads (#31419). Outputs and draft acceptance identical on every production model; speed equal or up to +1.6 %. Vision
  encoders kept on the CPU (`--no-mmproj-offload`) give slightly different answers, because the CPU backend now keeps F16 matmul
  inputs in F32 (#31854).
- Since v5.43 (upstream `32bdc3a89`, ggml 1.0.0): RMS_NORM stays F32 on the series' norm kernels (upstream's BF16 RMS_NORM, #32135,
  is not carried over to them), the expert cache no longer checks a warmup flag upstream removed (#30565), and upstream's removal of the
  unfused GDN path (#32078) changes nothing at runtime because the series already ran the fused one. #31927's MTP device rows stay off.
  Outputs, draft acceptance and the kernels launched are identical to v5.42 on every production model; speed equal (within 0.4 %).
- Since v5.44 (upstream `41d8297fe`): norm and conversion work on the P100s got cheaper, and a few kernels round differently.
  - **Rounding changes:** float4 RMSNorm (upstream #29720), the qwen35-family q/k RMSNorm + IMROPE fusion with tuned blocks (#32500),
    norm blocks sized to the row, the GDN gated norm one warp per row, and a float4 h1 decode norm.
    - The narrow blocks and the multi-row norm kernels apply only to large launches (256 / 1024 rows); on sm_60 they lose below that.
    - Accuracy against F32 references is equal within noise, and better at long gemma4 prompts.
  - **Bit-identical:** the qwen35moe / qwen4exp shared-expert gate tail fused into the next norm, the cuBLAS fp16 input conversion
    reused across matmuls of one activation, gate / up results fed to SWIGLU in fp16, and the tile GEMM prep / MoE routing reused for
    gate and up.
  - Upstream's LayerNorm * w + b fusion (#32454) runs as a separate kernel, so the plain LayerNorm keeps its v5.43 code.
  - **Gate R44:**
    - serving decode qwen36 +6..8 %, ornith +7..8 %, gemma4 +3..4 %, nemotron +1..2 %; Swift and glimmer flat.
    - Flash-Next MTP acceptance 0.61 -> 0.57 (rounding), with decode still about +2 %; its caches use about 150 MiB more VRAM per GPU.
  - **Opt-outs** (all of them together reproduce v5.43 bit for bit): `GGML_CUDA_RMS_NORM_VEC=0`, `GGML_CUDA_NORM_ROPE_MROPE=0`,
    `GGML_CUDA_NORM_ROPE_TUNE=0`, `GGML_CUDA_SHEXP_GATE=0`, `GGML_CUDA_NORM_BS=0`, `GGML_CUDA_NORM_ROWS=1`, `GGML_CUDA_GDN_NORM_ROWS=0`,
    `GGML_CUDA_H1_NORM_VEC=0`, `GGML_CUDA_CUBLAS_SRC1_CACHE=0`, `GGML_CUDA_CUBLAS_GLU_F16=0`, `GGML_CUDA_TILE_PREP_CACHE=0`,
    `GGML_CUDA_NORM_MUL_FUSE=0`.
- Since v5.45 (upstream `41d8297fe`, unchanged): Flash-Next can read prompts in 2048-token chunks without giving up decode slots.
  - **Lending** (`LLAMA_MOE_LRU_LEND_MIB`, off unless set): before a prompt batch larger than 512 tokens, the expert cache parks the
    experts of its biggest per-layer pools in pinned host memory and lends their VRAM to the prompt pass; the pass reads parked experts
    by DMA. Before the next batch of 512 tokens or fewer (decode, drafts) the VRAM is taken back and the experts restored. Each switch
    takes about 0.2 s. Outputs are bit-identical with and without lending.
  - **Smaller AllReduce buffers under `-sm tensor`:** the receive / step buffers are sized by the node that is actually reduced, not by
    every partial node (the MoE per-expert partials made them about 10x too big). -360 MiB per GPU at `-ub 2048`; gemma4 -114 MiB per
    GPU at its production settings. Opt-out: `GGML_META_TMP_DELAYED=0`.
  - `GGML_CUDA_LEND_LOG=1` logs each lend / return step and slow gaps between prompt chunks (diagnostics only).
  - **Gates R45 / R46:** every other production model is bit-identical to v5.44 (KL divergence, served texts, kernel census). Flash-Next
    with `-ub 2048 --spec-draft-n-ubatch 512` and `LLAMA_MOE_LRU_LEND_MIB=600` (762 MiB lent per GPU, 256 slots kept) vs the v5.44
    setup: prefill x1.35-1.72 at 2.4K-15K tokens, a 5.5K prompt's first token -27 %, decode equal within load-to-load noise, peak
    VRAM +90..100 MiB. MTP acceptance 0.57 -> 0.55 because 2048-token chunks round differently.
  - Prompt reads still wait on disk when n-gram rows of the lazily read table are not in the page cache (production had this before
    too); capping a prompt's first chunk at 512 tokens was tried and dropped (no net gain, R46).
- Since v5.46 (upstream `af5c58347`): drafting qwen35-family servers (all Swift entries and Flash-Next MTP) keep their recurrent
  state with upstream's GDN replay (#31669, no opt-out) instead of per-draft snapshots; recurrent-state memory drops about 70 %.
  - **Fusions re-matched on the replay graph:** the GDN decode fusions take the replay's pending gathers, and the replay conv window
    (gathers + concat + transpose + conv + silu) runs as one kernel. `GGML_CUDA_GDN_FUSE=0` switches them off; outputs are the same
    either way. `GGML_CUDA_GDN_FUSE_MASK` and `GGML_CUDA_GDN_DEBUG` are bisect / diagnostic knobs.
  - **Rounding:** the GDN kernel's in-kernel q/k norm is now bit-exact with the separate norm, so fused == unfused. v5.45's fused
    path rounded differently, so qwen36 / ornith / Swift decode outputs change: KL divergence vs F32 equal or better (qwen36 decode
    0.00154 -> 0.00129, ornith 0.0131 -> 0.0100), prefill identical; Flash-Next MTP acceptance 0.55 -> 0.59.
  - **Segmented state copies batched:** under `-sm tensor`, reading or writing a split tensor stored in segments (state saves /
    restores, the fused qkv weights at load) is one 2D copy per segment and device instead of one per repeat -- about 12x fewer
    host copies per Swift state save, same bytes (save files byte-identical). Opt-out: `GGML_META_SEG_2D=0`.
  - **Gates G46 / G46B:** gemma4, nemotron and glimmer bit-identical to v5.45; every fused path equal to unfused; the batched copies
    equal to the old loop bit for bit. Swift serving decode -2..-5 % vs v5.45 from the replay's extra work (no opt-out upstream);
    the copy batching wins back the multi-turn prompt time (follow-up prompt median 709 -> 677 ms; v5.45 670).
- Since v5.47 (upstream `918fe468d`): recurrent states are read in place from the cache when they already sit at the cache head
  (#30139, no opt-out); nemotron launches about 3 % fewer kernels.
  - **Fusions follow the in-place reads:** the GDN decode / replay and conv fusions match the new graph (state read from the cache
    view, no gather). `GGML_CUDA_GDN_FUSE=0` still switches them off; outputs are the same either way.
  - **FA mask scan:** upstream's indexed-bias FA (#33063) disabled the KV range scan for partial last tiles; the series bounds the scan
    by the mask's rows instead, so gemma4 prompt edits keep their prefill speed.
  - **Per-expert weight scales** (#28898) run through the series' row kernel on Pascal (upstream's kernel is about 3.6x slower on
    sm_60); bit-identical.
  - **Rounding:** upstream's FA changes (#32901 / #33063 / #32626) move the last digits of 2-token batches and of 8K-context sets
    (gemma4 2-token KLD vs F32 0.000371 -> 0.000418 on 1K, inside its error bars; 0.000256 -> 0.000245 at 8K). Every 1-, 4- and
    8-token 1K set is identical to v5.46.
  - **Gates Q47 / Q47B / Q47C / G47 + bisect P47:** Flash-Next MTP decode +5 %, gemma4 batched +1..4 %, qwen36 / ornith / Swift serving
    +1..3 %; llama-bench decode at empty context qwen36 -1.8 % / ornith -1.1 % (host side; GPU time -2.25 %).
- Since v5.48 (upstream `918fe468d`, unchanged): less host work per request and per graph rebuild, plus three hardening checks.
  - **Host work:** under `-sm tensor` the split-state cache recomputes the one tensor whose shape changed instead of wiping the cache
    (Tom1tk / AlexSkellington; opt-out `GGML_META_SS_REFRESH=0`); MTP verify rows are read after one synchronize per batch, not one
    per row (AlexSkellington); the scheduler reset restores only the hash entries the last graph used (sbendhiba; opt-out
    `GGML_SCHED_RESET_FULL=1`).
  - **Hardening** (no production entry triggers these; each logs when it does): the graph allocator makes a new plan when a node's
    output flag differs from the plan's (sacroferno); the per-expert MUL_MAT_ID fallback starts and ends with every activation cache
    invalid; the fused GDN kernels refuse when a node they run overlaps the state row ids. A first version that also compared input
    flags re-planned on every vision request for no gain and was narrowed before release.
  - **Gates G48 / HC48:** outputs bit-identical to v5.47 on every production model (KL divergence, served texts including vision, draft
    acceptance, multi-turn chats, Flash-Next, kernel census). A new gate row runs the same binary twice and requires byte-identical
    logits: 10 / 10 identical (5 models, 512- and 4-token batches).
  - **Serving:** Swift MTP decode +1..3 %, n-gram Swift +2.4..4.9 %, qwen36 / ornith +1..2 %, prompt processing +1..4 %; Swift
    multi-turn follow-up prompt 682 -> 640 ms (median) and regenerate -19 %; Flash-Next MTP decode about +5 %; gemma4, glimmer and
    nemotron decode flat.
- Since v5.49 (upstream `ee4671584`): an opt-in 16-bit AllReduce wire for mid-size reductions, on in production for the Swift
  entries, and Flash-Next's PLE convolution back in f32.
  - **`GGML_CUDA_AR_WIRE_MIN`** (bytes, 0 .. 1 MiB, default 1 MiB = v5.48): reductions above it take the scaled fp16 wire instead of
    the f32 flag path. Swift's 4-token MTP verify reductions (82 KB) spent ~20 us per call in the system fence that waits for the data
    to reach the other card; the wire halves the bytes. Production sets `GGML_CUDA_AR_WIRE_MIN=0` on the Swift entries only:
    serving decode +0.8..1.9 %, single-turn served texts and draft acceptance identical, KL divergence equal (not bit-exact at verify
    widths, so a multi-turn chat can reword from its second turn). On gemma4 its 3-slot decode reductions (34 KB) lose 1.4 %, so it
    stays per entry.
  - **Flash-Next PLE convolution:** upstream #33380 turned the four per-tap f32 multiply-adds into one batched matmul on the F16
    weight, which sm_60 runs in fp16 (cuBLAS 16F for prompts, half x half matvecs for decode). The series tags that matmul
    `GGML_PREC_F32`: prompt logits are bit-identical to v5.48 again and an 11.5K-token prompt reads 7 % faster than without the tag.
    Decode and verify accumulate in f32 in a different order than v5.48's per-tap adds, so Flash-Next texts reword at temperature 0
    (deterministic run to run).
  - **Other upstream changes seen in the gate:** qwen36 with `GGML_CUDA_TOPK_MOE_STAGE=0` (its production env) sums its 8 routing
    weights in a different order (#33187), so its served texts reword; every other model is bit-identical to v5.48.
  - **Gates G49 / PLE1 / PLE2:** KL divergence, long-context sets, allocator audit and repeat determinism all identical or passing;
    kernel census changes explained (template renames, the wire replacing the flag-path AllReduce kernel launch for launch);
    soaks 0 failed.
- Since v5.50 (upstream `59b716523`, 24 commits past v5.49; series code unchanged): **Qwen4** (upstream #33626, the qwen4exp
  architecture Flash-Next already runs). This release is NOT fully gated: v5.49's patches replay onto the new base without a
  conflict and the tree equals the merge that was tested on Qwen4 (phases QW1 / QW2 below); the other production models were not
  re-gated. The upstream delta besides Qwen4 is small on CUDA: internal ops (#33000 / #33600), a flat CONCAT kernel for small
  non-contiguous concats (#33389), an Inkling 2 kernel (#33507).
  - **Qwen4-35B-A3B vs stock master `59b716523`** (same files and flags, 128K ctx, warm, median of 18 prompts x 256 tokens):
    decode UD-Q4_K_XL 43.5 -> 63.2 t/s (+45 %), Q4_K_M 37.5 -> 64.5 (+72 %); a 20K-token prompt 654 -> 799 t/s, decode at that depth
    42.5 -> 58.4; llama-bench (warm) pp512 792 -> 900, tg128 45 -> 67.
  - **MTP:** the draft head adds ~8 % on stock but costs the series 10-18 % at ~45 % acceptance (the 1-token decode is fast enough that
    the 4-token verify step does not pay yet) -- serve without MTP for now.
- Since v5.51 (upstream `59b716523`, unchanged): **Qwen4 decode +8 %** from three hyper-connection fusions, and v5.50 is now fully
  gated (gemma4, nemotron and glimmer are bit-identical to v5.49).
  - **What fuses (`GGML_CUDA_HC_FUSE`, a bit mask; unset = all on):** bit 1 = SIGMOID -> SCALE -> DSV4_HC_POST in one launch
    (port of upstream #33707; Qwen4 files merge `hc_*_down_inject`, so the old 4-op matcher never fired); bit 2 = the RMS norm after
    hc_post, its gamma multiply and the GP100 matvec activation prep in one launch, each stream's row split over
    `GGML_CUDA_HC_NORM_SPLIT` blocks (default 8: at decode size width beats launch count, 6.4 -> 4.0 us); bit 4 = the hc mix tail
    (scale, silu, the q8_0 up matvec and hc_pre) in one GP100 launch. One-token graphs only; prompts keep the unfused path.
  - **Numerics:** every bit alone and all together are bit-identical to v5.50 (KL divergence vs full-F32 references, served texts,
    long-context sets). `GGML_CUDA_HC_FUSE=0` restores v5.50's graph exactly.
  - **Speed (Qwen4-35B-A3B UD-Q4_K_XL, production flags):** served decode 65.5-66.2 -> 70.8-71.6 t/s (+7.5..8.1 %), llama-bench tg128
    67.3 -> 72.6 (+7.8 %; +6.3 % at 16K depth), prefill unchanged; kernel launches -24 %. Other models unchanged.
  - Flash-Next (also qwen4exp) can take bits 2 and 4 but was not re-gated with them; set `GGML_CUDA_HC_FUSE=0` there to stay on v5.50's path.
- Since v5.52 (upstream `0c602eb62`, 67 commits past v5.51's base; includes upstream's own #33707 and the id -1 skip #33618):
  **Qwen4 multi-token batches** -- MTP verify, `--parallel 2` decode and the server's 4-token checkpoint batch -- get the one-token
  kernels' layouts, plus a faster one-token step. gemma4, nemotron and glimmer give KL divergence identical to v5.51.
  - **Hyper-connections on 2..8 tokens (`GGML_CUDA_HC_FUSE` bits 8 and 16, idea from buun `7b7fa9163`):** bit 8 = the hc mix tail
    fusion (bit 4) for 2..8 tokens, bit 16 = the hc norm fusion (bit 2) for 2..8 tokens with the h1 multi-column activations.
    **Bit 32** folds the gated hc_post into the hc_norm launch that follows it (needs bits 1 and 2; idea from Megla123/Scream-P100's
    hc read); the graph keeps the fold's inputs allocated until its MUL (`GGML_CUDA_HC_FOLD_DEPS`, diagnostic: 0 none, 1 every chain =
    default, 2 / 3 decode-sized only; under `-sm tensor` this runs through the meta backend's new graph_optimize hook,
    `GGML_META_GRAPH_OPTIMIZE=0` = none). `GGML_CUDA_HC_FUSE=7` restores v5.51's fusions.
  - **Multi-token MoE experts:** the GP100 MUL_MAT_ID kernels take up to `GGML_CUDA_GP100_ID_MT` tokens (default 8; 1 = v5.51, where
    2..8-token batches ran `mul_mat_vec_q_moe` at x9.6 the one-token cost). Skipped expert slots (id -1) are zeroed / skipped in
    every P100 MoE path (tile-mm, matvecs, weighted sum).
  - **Q8_0 2..8-column matvecs** with at most `GGML_CUDA_B32_NC_MAXROWS` rows (default 2047; 0 = v5.51's `mmvq_h1_qn`) run on the
    one-column GP100 geometry (`gp100_mmvq_b32_nc`). This also takes glimmer's small Q8_0 matmuls in its 2..4-token batches.
  - **Activation cache:** the GP100 matvec activation prep is cached in `GGML_CUDA_GP100_ACT_CACHE_N` entries (default 4, 1 = v5.51);
    the hc norm (`GGML_CUDA_HC_NORM_GP100=0` = off) and the h1 multi-column Q8_0 prep (`GGML_CUDA_MMVQ_H1_DUAL=0` = off) write it
    directly, so consumers don't prep the same activation twice. Values are bit-identical to a fresh prep.
  - **One-token kernels (ideas from Megla123/Scream-P100):** hc_up does one (row, block) dot per lane (`GGML_CUDA_HC_UP_REMAP=0` = the
    v5.51 lane layout); MUL_MAT_ID with K = one super-block (Qwen4's routed ffn_down per card) uses one 8-lane group per row,
    `GGML_CUDA_ID_GS1` 0 = v5.51, 1 / 2 = variants, 3 = Q6_K as 1 and K-quants as 2 (default). All bit-identical.
  - **AllReduce host fence** (ported from Kmic-68 `6127d4059`): both GPUs enqueue their half of the in-kernel AllReduce before either
    thread issues more work, which fixes a 2-GPU hang during lazy weight loads. `GGML_META_AR_FENCE=0` disables it (measurement only).
  - **Cheaper graph rebuilds under `-sm tensor`:** the meta backend's split state shrinks with the CMake option
    `GGML_META_MAX_DEVICES` (release builds use 2: 328 instead of 1096 bytes per tensor), its per-device tensors live inline: host
    cost per rebuild 24.0 -> 18.1 ms (MTP drafting rebuilds often). Builds for more than two GPUs leave it unset (default 8).
  - **Diagnostics (off by default):** `GGML_ALLOC_TRACE` (allocator plans), `GGML_CUDA_FUSE_TRACE` (fusion refusals, capped at 20000
    lines), `LLAMA_GRAPH_TIMING=1` / `GGML_META_TIMING=1` (host time per graph build / allocation / meta rebuild, every 500 ubatches).
  - **Numerics:** with every switch above at its v5.51 value (`GGML_CUDA_HC_FUSE=7 GGML_CUDA_GP100_ID_MT=1 GGML_CUDA_B32_NC_MAXROWS=0
    GGML_CUDA_GP100_ACT_CACHE_N=1 GGML_CUDA_MMVQ_H1_DUAL=0 GGML_CUDA_HC_NORM_GP100=0 GGML_CUDA_HC_UP_REMAP=0 GGML_CUDA_ID_GS1=0
    GGML_META_AR_FENCE=0 GGML_META_GRAPH_OPTIMIZE=0`) Qwen4 is bit-identical to v5.51 (KL divergence rows, served texts). With the
    defaults, one-token decode and prompts are identical; 2..8-token batches round differently: against full-F32 references on an
    8K set, `-ub 2` 0.01436 -> 0.01259 and `-ub 8` 0.01424 -> 0.01280 (closer). Served Qwen4 texts reword early (the 4-token
    checkpoint batch), glimmer's late or in whitespace only.
  - **Speed (Qwen4-35B-A3B UD-Q4_K_XL, production flags, gate G52):** llama-bench tg128 +6.0 % (+5.6 % at 16K depth), 2..8-token
    batches -29..-30 % time; served decode +2.9..5.6 %, prompts +3..9 %; `--parallel 2` concurrent +31..39 %; with the MTP head
    (n 3, ctx 65536, not the production config) +12.7 % vs v5.51 with MTP. gemma4 served +0.3..1.8 %, nemotron and glimmer flat.
- Since v5.53 (upstream `d26407674`, 79 commits past v5.52's base): a rebase release with no new switches. On every gated model
  (gemma4, Qwen4, nemotron, glimmer) the kernels and launch counts match v5.52, KL divergence is identical on every set and served
  texts are identical (gate G53 + G53B).
  - **Declined upstream** (reverted on the base, each revert says why): #33868 and #34076, upstream's CUDA gated-delta-net / conv-state
    fusions -- the series' own fused GDN chain is 4.2 % faster in Qwen4 decode on sm_60 and the two don't combine; #34030, the graph
    allocator reusing view parents in place -- in gemma4 it moves the MoE gate/up buffer so the deferred GLU falls back to a separate
    launch (served decode -2.3 %). #30572 stays declined (tile FA, changes gemma4 prefill numerics on Pascal).
  - **Adapted:** #34089's alias check for the gate/up GLU matvec fusion keeps the series' rule for quantized dense weights (q4_0 / q8_0
    on Pascal; without it gemma4 loses its fused GLU matvec, -3.5 %). #34101's checkpoint thinning counts the checkpoint a slot has
    claimed as its own (Qwen4 chat turns identical). The RMS_NORM + MUL + ROPE (+ SET_ROWS) fusion now refuses graphs that read the
    norm or mul result again (the new #33234 test cases; no model builds such a graph).
  - **Tried and dropped:** MUL_MAT_ID kernels without the id -1 check for router ids: +1.6..2 % in llama-batched-bench but -1.3..-1.9 %
    in served gemma4 decode (same machine code; the AllReduce waits moved), so v5.52's checking kernels stay.
  - **Speed (gate G53, production flags):** served decode gemma4 -0.1..+0.2 % (8 arms), Qwen4, nemotron and glimmer within +-0.4 %;
    llama-bench within +-1 %.
- Since v5.54 (upstream `62e9a6c56`, 66 commits past v5.53's base): a rebase release with one new switch. On gemma4, nemotron and
  glimmer the kernels and launch counts match v5.53, KL divergence is identical on every set and served texts are identical (gates
  G54 + G54C). Qwen4 changes only through upstream #34164.
  - **Qwen4 PLE conv (#34164):** the n-gram conv is now one direct depthwise conv (F16 weights, fp32 sums) instead of im2col + a
    matmul. KL divergence against the F32 reference moves within its error bars in both directions (decode 0.0127 -> 0.0087, 4-token
    verify 0.0251 -> 0.0224, two-sequence 2-token decode 0.0178 -> 0.0223); served prompts +2..6 %, decode unchanged.
    `LLAMA_PLE_CONV_DW=0` keeps the previous conv and gives v5.53's outputs bit for bit (every Qwen4 set, served text and chat turn).
  - **QSA through K/V row lists (#33007):** upstream's row-list flash attention needs tensor cores. With #35817 the tile kernel reads the
    lists on Pascal too (v5.63 to v5.67 scanned the whole cache instead: prompts at 32K / 64K ran 30 % / 49 % slower than v5.62).
    Prompts use the lists from 6144 cells on (`LLAMA_KV_ROWS_MIN_KV`), decode from 32768 (`LLAMA_KV_ROWS_MIN_KV_DECODE`); below that
    the dense mask is as fast or faster. `LLAMA_KV_ROWS_DISABLE=1` turns them off.
    The other models' attention layers do not use the lists (`LLAMA_KV_ROWS_PER_SEQ=1` turns them on for a unified cache): each decode
    step would also scan the mask, which cost Glimmer 1.7 % and Nemotron 1.3 %.
  - **Adapted:** #33256's per-split host weight copies sit beside the series' pipeline-parallel host weights (#29963): one host-weight
    check that also follows views, user inputs are still uploaded once per device. #33963's MoE-cache join runs before the series'
    deferred-node skips in the CUDA graph loop. The series' port of #33707 (hc_post gate fusion) gave way to upstream's identical
    fusion (now also BF16, #34062), and its RMS_NORM + MUL + ROPE reuse refusal to upstream's broader #34163.
  - **Declined, unchanged:** #33868, #34076, #34030, #30572 (reasons under v5.53).
  - **Speed (gate G54, production flags):** served decode gemma4 -0.4..+0.6 % (8 arms), nemotron and glimmer within +-0.7 %, Qwen4
    decode flat and prompts +2..6 %; llama-bench gemma4 prompt +1.5 %, nemotron and glimmer flat.
- Since v5.55 (same upstream base as v5.54, `62e9a6c56`): less host work between two tokens, no numeric change. KL divergence is
  identical to v5.54 on every set, and so are the served texts, chat turns and MTP drafts (gate G55); with all switches below off the
  KL divergence is the same again. New kernel `k_ggml_cuda_ib_scatter`; host-to-device copies -60..-76 % under `-sm tensor`. Nemotron
  (`-sm layer`) keeps v5.54's launches.
  - **Async host inputs for `-sm tensor`:** the meta backend uploads a split's inputs without a synchronize of both GPUs per input
    (upstream #30685 left it on the blocking path). `GGML_META_ASYNC_INPUT=0` restores the blocking copy; `GGML_SCHED_INPUT_TRACE=N`
    logs the path of every input for the first N graphs.
  - **Staged input batch:** small inputs are packed into one pinned upload and one scatter kernel per device.
    `GGML_CUDA_INPUT_BATCH=0` turns it off; `GGML_CUDA_INPUT_BATCH_MAX` is the largest input that is staged (default 256 KiB).
  - **Lazy server yield:** the server's worker thread is woken during a decode only when a task arrives (about 100 us per token less
    handshake in our VM). `LLAMA_SERVER_LAZY_YIELD=0` restores the wake-up on every token.
  - **Qwen4 graph rebuilds:** the QSA pool list now grows together with the KV window: one rebuild per 256 tokens instead of two.
    `LLAMA_KPOOL_ALIGN=0` restores the old step.
  - **Qwen4 pool scratch:** the per-cell scratch is kept across batches instead of allocated and zeroed for every token.
    `LLAMA_KPOOL_SCRATCH=0` restores that. `ggml_cpu_init` also returns early after its first call (no switch).
  - **Speed (gate G55, production flags):** served decode gemma4 +1.8..+3.3 % (8 arms), llama-bench gemma4 +1.6 %, nemotron and glimmer
    flat. Qwen4 was not resolved in the gate (its n-gram table was not resident in the page cache); the mirrored A/B runs of the
    single steps gave decode +2.7, +0.6, +0.9 and +0.3 %.
- Since v5.56 (upstream `0f8f3d7b9`, 73 commits past v5.55's base): a rebase release with no new switches and no change on the gated
  models. KL divergence, served texts, chat turns, MTP drafts and the kernel census (same kernels, same launch counts) are identical to
  v5.55 (gate G56).
  - **Adapted:** #34398 grows the scheduler in place (`set_graph_size`) where the series created a new one; #34597's flash attention
    mask scan for masks shared by every sequence is merged with the series' bounded scan.
  - **Tried and dropped:** summing the selected router weights in SUM_ROWS order inside the fused top-k MoE kernel. It did not make the
    fused and separate router kernels agree, and KL divergence against the F32 references showed no winner.
  - **Declined, unchanged:** #33868, #34076, #34030, #30572 (reasons under v5.53).
  - **Speed (production flags):** served decode gemma4 -0.5..+0.2 % (6 runs per build, texts identical); llama-bench gemma4, nemotron and
    glimmer within +-0.4 %.
- Since v5.57 (upstream `821bf42f9`, 79 commits past v5.56's base): faster Qwen4 hyper-connections and opt-in MTP drafting switches.
  Gemma4, nemotron and glimmer are identical to v5.56: KL divergence on every set, served texts, and the kernel census apart from
  upstream's template renames (gate G57 + G57B).
  - **Qwen4 mixer v2 (`GGML_CUDA_HC_MIX`, default 5 = up to 5 tokens; 0 = v5.56's kernels, bit for bit):** the hyper-connection mixer
    in two launches a layer with fp32 activations (v5.56 rounded them to 8 bits from 2 tokens on), bank-padded shared memory and 32
    warps a block (`GGML_CUDA_HC_MIX_WPB` 8 / 16 / 32). Launches -9 %. KL divergence: decode within error, the short 2/4-token verify
    set 0.0224 -> 0.0123, the 8K-position sets within error.
  - **Routed expert gate/up/GLU merged at 2..8 tokens (`GGML_CUDA_GLU_ID_MT`, default 8; 1 = off):** bit-identical, ~0.25 ms a pass.
  - **MTP drafting (all opt-in):** `LLAMA_MTP_FOLD=1` lets the catch-up of accepted tokens ride on the next draft (one draft pass a
    round, idea from Megla123's q4e engine); the draft head scores the first `LLAMA_MTP_DRAFT_VOCAB` output rows (default 81920; 0 = the
    full vocabulary); `LLAMA_SHARD_MTP_OVERRIDE=1` with `--shard <file>` replaces the model's own MTP block with the one in that file;
    `--spec-draft-n-ubatch` now sizes the MTP draft context too (the 131K Qwen4 context fits with it); with `--model-draft` the target
    skips its own MTP layers. Our Qwen4 entry adds `--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0.0
    --spec-draft-n-ubatch 128` with the fold and a Q5_K MTP head: served +26..38 % over no drafting; the target's logits are unchanged
    (KL divergence bit-identical), texts can differ from plain decode by verify-batch rounding.
  - **Carried upstream PR:** #34770, the reserve-time pool estimate under a unified KV cache: -210 MiB per GPU (Qwen4), -300 with MTP,
    outputs identical.
  - **Adapted:** #34725 / #34513 (CUDA header and template-instance splits); #33024 (BF16 destination types: the series' matvec, MoE
    and cuBLAS paths take `type_dst`); #31234 (q4_0 / q8_0 K/V in the tile flash attention, merged with the series' tile kernel; the
    sparse path stays F16); #34207 (hc_pre weights).
  - **Not ported:** #34122's q8_1 rows written by RMS_NORM and #33356's BF16 rope input / CPY output: the series keeps v5.56's norm and
    rope kernels and limits those fusion matchers to F32 / SET_ROWS; #34122's convert scratch is off by default
    (`GGML_CUDA_CONVERT_SCRATCH=1` turns it on).
  - **Declined, unchanged:** #33868, #34076, #34030, #30572 (reasons under v5.53).
  - **Speed (production flags):** served Qwen4 with MTP: chat +3.4 %, PR triage +10.1 %, edit +5.2 %, vision flat, multi-turn decode
    +11 %; gemma4 -0.3..+1.9 % (6 runs per build, texts identical); nemotron and glimmer within +-1.8 %; llama-bench gemma4, nemotron
    and glimmer within +-0.6 % (Qwen4 llama-bench is page-cache bound, see its serving section).
- Since v5.58 (upstream `821bf42f9`, as v5.57): one change, in `common/common.h`. With a draft model (MTP) and n-gram drafters
  (`--spec-type ngram-mod` etc.) together, the recurrent rollback was sized for the draft model's width only (`--spec-draft-n-max`, 1 for
  our Qwen4 entry), so every round that used a longer n-gram draft saved a full host checkpoint of the sequence state (8.5 ms a round on
  Qwen4). `need_n_rs_seq()` now takes the longest draft any configured drafter can make; `LLAMA_RS_SEQ_NGRAM=0` restores the old size.
  - **Outputs:** without n-gram drafters nothing changes (KL divergence on every set, kernel census, served texts and multi-turn
    identical to v5.57, gate G58). With them, rolled-back tokens are replayed instead of restored, so a reply can differ from v5.57 by
    rounding; with `LLAMA_RS_SEQ_NGRAM=0` it is v5.57 exactly. PR-triage accuracy unchanged (631 PRs, 0.808 both). +10 MiB per GPU.
  - **Our Qwen4 entry** adds `--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 7`
    beside MTP n1. Served vs v5.57 with the same flags: edit +20 %, alerts +13.5 %, PR triage +4 %, chat +2.5 %; edit +54 % over MTP
    alone. 100K-token prompts and two concurrent 30K prompts unchanged.
- Since v5.59 (upstream `821bf42f9`, as v5.58): opt-in token split for Qwen4 prompt batches (`LLAMA_TOKEN_SPLIT=1`). Under
  `-sm tensor` both GPUs used to run the same per-token work on every row: the hyper-connection mixers, `hc_post` and the shared expert.
  For batches of at least 256 tokens (`LLAMA_TOKEN_SPLIT_MIN` raises it) layers 2-38 now give each GPU half of the rows and exchange
  the results with a reduce-scatter + all-gather on the copy engine, in scaled fp16, beside compute. After a split batch the server
  plans the regular graph once more, so later small batches don't re-plan memory. Without `LLAMA_TOKEN_SPLIT=1` nothing changes.
  - **Outputs:** split off = v5.58 exactly (KL divergence on every set, kernel census, served texts, turns; gates G59D + TSF). Split on:
    KL divergence vs F32 inside the error bars at 14 sizes / layouts; texts can differ from v5.58 by rounding (fp16 rows).
    `GGML_META_TS_OVERLAP=0` exchanges in f32 inside the kernels instead and is bit-identical to no split. +12 MiB per GPU.
  - **Speed (our Qwen4 entry, split on):** prompts 8K / 31K +10.9 % / +10.2 %, warm 3.5K / 1.2K-token prompts +9 % / +7 %; decode
    unchanged; two users with mixed long and short prompts equal to split off (same work in every run) and +6 % with production
    drafting (within run-to-run noise).
- Since v5.60 (upstream `8142a9c76`, 113 commits past v5.59's base): a rebase release. KL divergence identical to v5.59 on every set,
  served texts identical on all four production entries, turns and soaks clean (gates G60 + G60C).
  - **Draft-context buffer sharing off under `-sm tensor`:** upstream #34202 lets a draft context (MTP) share its target's compute
    buffers. Under tensor split the meta buffer's reset frees its per-GPU split tensors, so every allocation invalidated the shared
    pool and neither context ever reused a graph: Qwen4 served decode -27..-44 % with MTP.
  - **Not ported:** #34215 BF16 SSM_CONV / gated-delta-net (the series' fused F32 kernels stay), #33137 BF16 norm tweak, #33019
    small-K gate split. Upstream #34964 bounds the k-pool reserve and replaces the carried #34770.
  - **Declined, unchanged:** #33868, #34076, #34030, #30572 (reasons under v5.53).
- Since v5.61 (upstream `18e1bd7e51`, 98 commits past v5.60's base): unified rebase release (gate G61).
  - **`GGML_OP_OFFLOAD_MIN_BATCH` (pipeline-parallel host-weight MoE offload):** honours `GGML_OP_OFFLOAD_MIN_BATCH` instead of
    hard-coding 32, so short prompts on CPU-offloaded MoE models (e.g. NemoChonk Nano 95B-A7B on 2× P100) stay on CPU experts while
    longer batches (`>= 512`) copy once per 2048-token ubatch. Combined with hybrid GPU-resident + upstream `--moe-cache-mib 6500`
    (`h7v_c65`), NemoChonk Nano reaches `27.0 t/s` median decode (+25-28 % vs `--fit on`) with GPU vision and 128K context.
  - **Upstream wins picked up:** #34863 (supersedes our v5.60 `#34202` draft-buffer guard, dropped), #35153 + #35195 (Glimmer 1.5
    vision + BF16 ViT accumulation on `sm_60`), #35206 (NemoChonk recurrent rollback — mid-prompt edits reuse prefix cache),
    #35118 (drops 3,692 `cpy_scalar_fastdiv` launches on Qwen4), #34577 (`moe-cache` in-graph lookup after pinning), #35163
    (Tekken Unicode case splitting), #31512 (`TQ1_0`/`TQ2_0` added to `mmvq.cu` block-size table), #35075 (`GGML_OP_COUNT = 104`).
  - **Gate G61:** 10,826/10,826 `test-backend-ops` PASS; `longctx`, `audit` (`NO_REUSE=2`), `det` (byte-identical), and `par2`
    identical to v5.60; 5/5 production kernel censuses clean (`0 NEW`, `0 GONE` except Qwen4's `-3,692` `#35118` copy drop).
- Since v5.62 (same upstream base `18e1bd7e51`): maintenance & rebase-surface reduction release (gates G62B + G62C).
  - **Verbatim upstream `norm.cu` restored (`#28175` revert retired):** independent ABBA re-testing showed upstream's current `norm.cu`
    (`#28175` + `#29720` float4 + `#34667` `__launch_bounds__`) now beats the old `v5.11` revert on Gemma 4 (`+0.70%` `llama-bench`),
    is flat on NemoChonk (`0 MiB` VRAM delta), and drops `10,685` launches on Qwen 4 (`-1.30%` non-MTP `llama-bench`). Custom fused
    norm helpers (`rms_norm_mul_gated`, `add_rms_norm_mul`, `shexp_gate`, `hc_rms_mul_prep`) live in standalone `norm-gp100.cu`.
  - **12 standalone files extracted (`-76.8%` upstream-file diff across the 6 hottest modified files, `8,527 → 1,974` lines):**
    `norm-gp100.cu`, `mmvf-gp100.cuh`, `top-k-gp100.{cu,cuh}`, `ggml-cuda-{lend,ib,lru,p100-api}.cuh`,
    `fusion-{hc,gdn,shexp}-p100.cuh`, and `src/llama-context-p100-{timing,ple}.h`.
  - **Kept after independent A/B:** custom GDN fusion (`#33868` added `+61K` Qwen 4 launches, `-3.5%` Qwen 4 `tg128`, and `+194 MiB`
    `CUDA0` VRAM on Nano → vision OOM in G62) and `#34030` revert.
  - **Gates G62B + G62C:** 3,905/3,905 `test-backend-ops` PASS, 5/5 kernel censuses `COUNT 0`, bit-identical MD5s on Gemma 4 & Qwen 4,
    NemoChonk `h7v_c65` (`15381 / 16097 MiB`, `nvs-big.png` PASS, `#35206` rollback `cache_n=236`) and Glimmer 1.5 vision PASS.
- Since v5.63 (same upstream base `18e1bd7e51`): 6-step upstream-footprint reduction release (gates G63 + G63B; **74 modified upstream
  files**, **5,852 churn lines**, **-64.4% vs v5.61**, **-72.3% fewer upstream deletions**).
  - **#33868 / #34076 Volta+ guard + standalone GDN/SSM (`SHK1`):** restored 7 upstream files (`gated_delta_net.{cu,cuh}`,
    `gated-delta-net-mma.{cu,cuh}`, `ssm-conv.{cu,cuh}`, `tests/test-backend-ops/fusion.cpp`) to literal 0 diff and guarded upstream's
    `#33868` matchers with `cc >= GGML_CUDA_CC_VOLTA`, moving our Pascal fused-cache kernels to standalone `ssm-conv-p100.{cu,cuh}` and
    `gated-delta-net-p100.{cu,cuh}` (`-1,748` upstream churn).
  - **Verbatim upstream `fattn-tile`/`fattn-vec`/`fattn.cu` (`SHK4` + `G63B`):** clean-room ABBA at `d=0` and `d=4096` showed upstream
    FlashAttention beats our custom SWA/QSA patches across all 6 Gemma 4 points (`+0.27%` to `+0.72%`) and `+2.58%` on Qwen 4
    `tg128@d4096`. Kept the 60-line `flash_attn_combine_results_h1` merge in `fattn-common.cuh` after `G63` census caught `+17K` launches
    without it.
  - **Kept Pascal `rope.cu` (`SHK2`):** clean-room ABBA caught `-1.86%` Gemma 4 / `-1.20%` Qwen 4 `tg128` on upstream `rope.cu` — rejected.
  - **Dropped opt-in `LLAMA_TOKEN_SPLIT=1` (`SHK3`, `-1,151` lines)** and **dev-only timers/dumps (`SHK5`, `-771` lines; kept
    `GGML_ALLOC_NO_REUSE` for `audit_block.sh`)**.
  - **Retired legacy `--moe-lru` (`SHK6`, `-3,356` lines across 29 files):** superseded by upstream `--moe-cache-mib`; removes all 3
    custom `GGML_OP_LRU_*` ops and restores upstream `GGML_OP_COUNT == 101`.
  - **Gates G63 + G63B:** 13,022/13,022 `test-backend-ops` PASS; `longctx` (Gemma 4 8K/16K, Nemotron 8K), `audit` (6/6), `det` (4/4
    bit-identical), `par2` (`3/3` `par2srv` OK), and 5/5 `nvprof` censuses clean (`gemma4` `-60`, `qwen4` `-7,728`, `nano` `-60`,
    `nemotron` / `glimmer` `0` delta); NemoChonk `h7v_c65` (`0 MiB` delta, `nvs-big.png` PASS `24.53 t/s`, `#35206` rollback
    `cache_n=236`) and Glimmer 1.5 vision PASS (`30.05 t/s`).
- Since v5.64 (rebased onto upstream `ca717f3052`, +20 commits; gate G64):
  - **Upstream wins picked up:** `#35314` (`mul_mat_small_k` — cuts `43,874` launches on NemoChonk Nano by replacing 91–95% of
    `maxwell_hgemm` + `fp16↔fp32` converts, cutting `nvs-big.png` wall time `-40.7%` (`54.1 s → 32.1 s`), `prompt120` `+29.8%`,
    `decode256` `+46.8%`), `#35367` (`ggml-backend-meta` `graph_optimize` forwarding — supersedes our custom `875acc376b` meta
    forwarding and fuses 336 `k_bin_bcast` adds into `moe_weighted_reduction` on Gemma 4, `-368` launches; `-1,372` on Qwen 4),
    `#35301` (MoE cache warmup), `#35356` (mmproj VRAM with `--moe-cache-fit`), `#35378` (older-driver internal ops fix), `#35142`
    (simplified `mmvq.cu` launches).
  - **Gate G64:** 12,048/12,048 `test-backend-ops` PASS (incl. +131 new `#35314` tests); `longctx` (Gemma 4 8K/16K, Nemotron 8K),
    `audit` (6/6 `KLD 0.000000`), `det` (4/4 bit-identical), and `par2` (3/3 KLD identical, 3/3 `par2srv` OK) PASS; 5/5 `nvprof`
    censuses clean or improved; NemoChonk `h7v_c65` (`15369 / 14351 MiB`, `nvs-big.png` PASS `32.1 s`, `#35206` rollback
    `cache_n=236`) and Glimmer 1.5 vision PASS (`30.91 t/s`).
- Since v5.65 (on upstream `ca717f3052`; gate G65):
  - **Multi-GPU MoE cache borrow fix (`ggml-backend.cpp`):** Allocates `graph->leafs` before pipeline `input_cpy` buffers so borrowed compute-buffer MoE cache banks stay pinned at `offset 0` across `n_tokens ∈ [1..32]` (`123× → 33×` refills, `0` `borrow_prepare` warnings).
  - **GP100 FP16 `Q3_K` decode & prefill (`mmvq-gp100.cu`, `mmvq.cu`, `tile-mm.cu`):** Adds `gp100_mmvq_q3_K_id` (`-29.5%` on `ffn_up_exps`), enables `gp100_mmvq_q3_K` for large dense matrices (`nrows >= 2048`), and adds `tile_mm<Q3_K>` (`-38%` `Q3_K` prefill compute per token).
  - **Async host-weight prefetch (`ggml-cuda.cu`, `common-context.cuh`, `ggml-backend.cpp`):** `GGML_SCHED_HW_PREFETCH=1` (default on) pre-allocates the next split's large host weight (`>= 64 MiB`) and DMAs it on a dedicated `hw_copy_stream` overlapped with the current split's GPU compute (`98.7%` hardware overlap on GP100).
  - **NemoChonk Nano `Q3_K_M` prod config (`-ub 4096 -b 4096 --moe-cache-mib 3600 --moe-cache-cpu-share 0.30`, `GGML_CUDA_TILE_PREP_CACHE=0`, `GGML_SCHED_HW_PREFETCH=1`):** `64K` needle (`71.5K` tok) **`324.7 t/s` (`220 s`, `+81%` vs `-ub 2048`)**, `32K` needle **`267.8 t/s` (`142 s`, `+41%` vs `v5.64`)**, 36-prompt wall `536 s` (`-40 s`), peak VRAM `16,107 / 15,327 MiB`.
  - **Gate G65:** 12,048/12,048 `test-backend-ops` PASS; `longctx`, `audit` (6/6), `det` (4/4), `par2` (3/3 KLD + 3/3 `par2srv`) PASS; 5/5 `nvprof` censuses clean (`nano` `-8,896` launches); NemoChonk & Glimmer 1.5 vision PASS.
- Since v5.66 (on upstream `d5805a3105`; gates GSA + GSB, **NemoChonk Nano only**; the other models stay on v5.65 until a full gate on this base):
  - **NemoChonk under `-sm tensor`:** split rules for the GDP / MQA layers and `ssm_a`; `LLAMA_NC_MQA_DEV=1` keeps the MQA layers whole on one
    device (KV cache once instead of mirrored). `LLAMA_BATCH_EMBD_HOST=1` keeps image embedding rows in host memory (upstream `#35273` otherwise
    re-reserves `+816 MiB` at the first image).
  - **`--moe-lru-slots` restored (retired in v5.63) for gate-less experts:** per-layer pools of recently used experts on both cards
    (`104` slots = the experts of `10` tokens), the rest in pinned host memory. `LLAMA_MOE_LRU_DOWN_DEVLAYOUT=1` stores the host down experts per
    device, `GGML_CUDA_LRU_FILL_DMA=1` fills a slot with one copy-engine transfer, `LLAMA_MOE_LRU_LEND_MIB=600` lends pool memory to prompt batches.
  - **Sparse expert assembly (`LLAMA_MOE_LRU_SPARSE=1`):** a prompt batch larger than the pools used to rebuild the full `512`-expert table of
    all `21` pooled layers (`12.4 GiB` per card per pass over PCIe Gen3 x8 = `2.4 s`). Now only the experts the batch selected are copied:
    `~103` of `512` for `32` tokens, `~151` for `480`, `286-346` for a `2048`-token chunk of varied text. Same build, full vs sparse: identical KLD;
    first token `36` tok `2.4 → 0.65 s`, `480` tok `3.0 → 1.4 s`; varied-text prefill `362 → 427 t/s` at `29K` tokens.
    `LLAMA_MOE_LRU_SMALL_N` / `_SMALL_UB` (short prompts in small pieces) is the older workaround, off by default and not needed with sparse.
  - **Nano prod config:** `--split-mode tensor --no-repack --moe-lru-slots 104 -ub 2048 -b 2048 --load-mode mmap`, `21` layers' `ffn_(up|down)_exps`
    on the host, mmproj on GPU. Decode `43-48 t/s` (v5.65: `~28`), needle `76K` `228 s`, `119K` `435 s`, big image `17 s`, 36-prompt wall `320 s`
    (v5.65: `536 s`), peak VRAM `15,643 / 14,433 MiB`. Load takes about `6.5 min`.
  - **Gates GSA + GSB:** no F32 reference fits (95B), so the yardstick is v5.65 against itself at other ubatch sizes (KLD `0.00076-0.00109`).
    v5.66 against v5.65 bases: `0.00057-0.00090` over 14 rows (prefill `ub 256/1024/2048`, decode `ub 1/2/4/8/16/64`, `8K` context), repeat run
    identical, sparse = full copy bit for bit; needles exact at `76K` / `119K`; vision ×2; 36/36 prompts. Not run: `par2` (Nano serves one slot),
    kernel census, and the other models.
- Since v5.67 (same upstream `d5805a3105`; gate GSC, **NemoChonk Nano only**; the other models stay on v5.65):
  - **NemoChonk decode fusions (`GGML_CUDA_NC_FUSE`, bit mask, default `127`, `0` = off):** at one token per batch a NemoChonk token is
    ~104 sub-graphs of tiny kernels, and decode speed is bound by launches, not GPU time. Default bits: stream read + norm, the delta-net
    gate chains, the output tail and the MQA q/k norms each run as one kernel and also write the fp16 activation prep of the matvec behind them.
  - **Opt-in bits:** `128` = the six matvecs of a recurrent layer that read the same activations in one launch; `2048` (needs `128`) = one
    token of a recurrent layer (prep, gate, sigmoid, gated delta net + state store, output tail) in one launch. Mask `2303` = default + both:
    text and KLD bit-identical to mask `127`, decode `50.1 → 55.6 t/s`, launches per token and card `1,453 → 1,129`.
    Bits `256` / `512` (softcap chain / norm also write the prep) remove 85 more launches without a measurable gain, `512` is not bit-identical;
    bit `1024` (stream write + reads) cannot match yet. All three stay off.
  - **`GGML_CUDA_HYBRID_Q3K_MIN_ROWS=1`:** smallest `Q3_K` matrix that takes the GP100 fp16 matvec path (used with the fusions above).
  - **Nano prod config:** v5.66 config + `GGML_CUDA_NC_FUSE=2303 GGML_CUDA_HYBRID_Q3K_MIN_ROWS=1`. Decode `55.5 t/s` (v5.66: `43-48`), 36-prompt
    workload decode median `48.7 t/s` (v5.66: `43.1`); prefill, first-token times, needles (`76K` `227 s`, `119K` `435 s`) and peak VRAM
    (`15,643 / 14,433 MiB`) unchanged. Decode speed follows the host's single-thread clock (about `4 %` between boost states on a Ryzen 7 2700).
  - **Gate GSC:** KLD against the v5.65 bases `0.00059-0.00090` over 12 rows (prefill `ub 256/1024/2048`, decode `ub 1/2/4/8/16/64`, `8K`
    context; yardstick v5.65 against itself `0.00076-0.00109`), needles exact at `76K` / `119K`, vision ×2, 36/36 prompts, no server errors.
    Not run: `par2` (Nano serves one slot) and the other models.
- Since v5.68 (merge with upstream `525dba5653` / `b13719`; gate GMA, **all production models**):
  - **Nemotron prompt accuracy fixed:** since v5.65 the pipeline copies of a user input shared one address, so with a layer split a prompt of
    more than one ubatch overwrote inputs of graphs still in flight. KLD `0.113 → 0.0033`, top token `88.9 % → 97.8 %`. v5.65, v5.66 and
    v5.67 are affected; `-sm tensor` entries are not. Regression test: `test_user_input_pipeline_slots` in `test-backend-sched`.
  - **Qwen4 K/V row lists on Pascal (#35817):** switches and limits under v5.54. Read speed `32K` `690 → 966 t/s`, `64K` `489 → 904 t/s`; decode
    `32K` `68.1 → 69.9`, `64K` `61.5 → 65.4 t/s`. Prompts below the 6144-cell limit read 1-2 % slower (`LLAMA_KV_ROWS_DISABLE=1` avoids it).
  - **Fusion negative cache (since v5.67):** no longer hides the flash-attention activation merge (Gemma 4), and its signature now includes weight types
    and addresses (Glimmer's gate/up/GLU fusion). The expert GLU deferral works again with upstream's in-place GLU (#34944).
  - **Also carried:** #35838 (no batching of images with different shapes), #35873 and #35898 (server prompt cache).
- Since v5.69 (on upstream `525dba5653` / `b13719`; full gate V569G/V569H, **all production models**):
  - **Shared-key `LIGHTNING_INDEXER` for 1–7 token batches (`GGML_CUDA_INDEXER_SHARE_KEYS=0` disables):** ported from `shinbunbun/llama-cpp-p100-patches` PR #18 patch 67 (plus `GGML_TYPE_F8_E4M3` coverage). Replaces `lightning_indexer_kernel_vec` 1-for-1 on Qwen4 (`3,298` launches) and NemoChonk Nano (`1,024` launches) with bit-identical results.
  - **Strided `[ne0, ne1]` `UNARY -> MUL` fusion (`GGML_CUDA_FUSE_UNARY_MUL_SLICES=0` disables):** ported from `shinbunbun/llama-cpp-p100-patches` PR #18 patch 68 into `fusion.cu`/`unary.cu`, fusing contiguous-slice unary+mul chains (e.g. recurrent output gates at `>= 2` tokens).
  - **Strided batched GEMM for `MUL_MAT` dim-3 broadcast:** carried upstream PR #35989 (`ServeurpersoCom`).
  - **Measured gains (bit-identical KLD/MD5 across all 6 production entries):** Qwen4-35B-A3B `tg@32K +1.3–1.4 %` (`79.4` MTP / `70.8` 1-tok), `tg@64K +1.1–2.3 %` (`65.7` MTP / `66.1` 1-tok); NemoChonk Nano prod config switched to `--load-mode dio --cache-ram 4096 --moe-lru-slots 114` (load time `298 s → 93 s` standalone / `~125 s` swap).
- Since v5.70 (on upstream `525dba5653` / `b13719`; Nano gate V570G):
  - **On-demand vision VRAM borrowing (`LLAMA_MMPROJ_LEND=1`, opt-in):** extends CUDA VMM lending to a second group (`group 2`) for multimodal (`mtmd`) GPU buffers. At startup and after each `mtmd_batch_encode`, `mmproj` weights + compute buffers are parked in pinned host RAM (`0 MiB` VRAM on `CUDA0` during text turns); when an image arrives, `llama-server` lends MoE LRU pools (`LLAMA_MOE_LRU_LEND_MIB=1400`), unparks `mmproj` to the same VMM addresses, encodes at full GPU speed, re-parks `mmproj`, and restores the MoE LRU pools (`~1.7 s` borrow/return overhead on image turns, `0 ms` on text turns; `ggml_backend_cuda_buffer_get_tensor` reads parked output tensors directly from host parking memory).
  - **Nano prod config (`LLAMA_MMPROJ_LEND=1 LLAMA_MOE_LRU_LEND_MIB=1400 --moe-lru-slots 148`):** frees `1,222 MiB` on `CUDA0` (`14,649 / 15,775 MiB` idle, `410 MiB` free on tighter card after vision + `90.5K` needle), boosting decode `+9–11 %` (`51.3 → 57.0 t/s` short, `42.2 → 46.6 t/s` 78K T1, `44.2 → 48.2 t/s` 78K–90K T2) with bit-identical vision output and `NEW 0 / GONE 0 / COUNT 0` kernel census vs v5.69.
- Since v5.71 (on upstream `525dba5653` / `b13719`; **full 6-model gate V571G PASS**):
  - **2-op gate-less `LRU_FILL` fusion + per-pool DMA overlap events + zero-copy `k_lru_decide` host handoff (`GGML_CUDA_LRU_FL_PINNED=3`, default-ON; `=0` disables):** fuses `up`/`down` fills on gate-less (`relu²`) MoE models, records per-pool events so `MUL_MAT_ID(up_exps)` waits only for `up` DMA while `down` DMA overlaps with `up_exps` + activation, and posts the decode fill list directly from `k_lru_decide` into mapped pinned host memory (`-91–94 %` DtoH calls, `-73 %` `cudaStreamSynchronize`). NemoChonk Nano decode `58.6 → 60.0 t/s` (`+2.4 %`, `62.05 t/s` peak), 6/6 bit-identical MD5s.
  - **Carried upstream PRs:** `#36036` (`am17an`, 16-byte vectorized `DSV4_HC_PRE`/`POST` prompt kernels; exact 1-for-1 swap on Qwen4 in `census`) and `#36024` (`huadeng408`, speculative draft batch bounding + slot rotation; Qwen4 `--parallel 2` concurrent MTP decode `33.8 → 40.0` / `58.7 → 69.1 t/s`, **`+18 %`**, bit-identical MD5s).
- Since v5.72 (on upstream `525dba5653` / `b13719`; **full 6-model gate G72 PASS**):
  - **NemoChonk layer-by-layer multi-chunk prefill (`LLAMA_NC_LAYER_PREFILL=1`, opt-in; `LLAMA_NC_LP_FP16=0/1` for F32/F16 inter-slice residual streams):** when a single `llama_decode()` carries `K >= 2` prompt ubatches (`--batch-size K*ub`, e.g. `-b 16384 -ub 2048` -> `K=8`), lends the MoE LRU pools (`LLAMA_MOE_LRU_LEND_MIB=1400`), allocates temporary per-chunk residual stream buffers + a single reusable assembled-expert buffer on the `Meta()` buffer type, and runs all `K` chunks through each pooled MoE layer slice before advancing to the next layer — assembling each pooled layer's 512 host experts once per group instead of `K` times (`0 MiB` extra steady-state VRAM; per-chunk `n_kv` / `n_kv_rows` snapshotted and restored on `seek_ubatch()`).
  - **Nano prod config (`LLAMA_NC_LAYER_PREFILL=1 LLAMA_NC_LP_FP16=1 --batch-size 16384 --ubatch-size 2048`):** 41K prefill `386.1 → 466.8 t/s` (**`+20.9 %`**, `-18.1 s`; `K=6` FP16 `-b 12288`: `460.0 t/s` `+19.1 %`; `K=4` F32 `-b 8192`: `445.0 t/s` `+15.3 %`); 11K prefill `448.9 → 520.6 t/s` (`+16.0 %`, 48/48 exact token match, `tok0 KLD = -0.00018`); `G72` census `NEW 0 / GONE 0 / COUNT 0` across all 6 production entries; `LLAMA_NC_LAYER_PREFILL=1` + `LLAMA_MMPROJ_LEND=1` vision coexistence PASS.
- Since v5.73 (merge with upstream `6a1e889f72` / `b13747`, +28 commits; **full 6-model gate G73 PASS**):
  - **Upstream wins picked up:** `#36042` (`nvcc <= 12.6` `#pragma unroll` workaround in `fattn-*`/`mmvf.cu`), `#36083` (restore scheduler reservation after device embeddings), `#32458` (upstream top-k prefilter — merged while keeping our `prefilter_dry` fast path for Gemma4 `--dry-multiplier 0.8`), `#36014` (`mul_mat_small_m`/`mul_mat_gemv16` skinny F32 matmuls); drops carried `#35898` and `#35989` now upstream.
  - **Discard-mode LRU lending (`LLAMA_MOE_LRU_LEND_DISCARD=1`, opt-in, VMM group 1 only):** skips the `4.4 GiB` `cudaMallocHost` parking allocation and DtoH/HtoD copies on lend/return, resetting lent layers' LRU tables in `~0.05 ms` so they refill lazily on demand during decode (never touches `group 2` `mmproj`). Host RSS **`39.5 → 35.2 GiB` (`-4.3 GiB`)**, lend `451 → 102 ms` (`park 0.0 ms`), return `373 → 28 ms` (`restore 0.0 ms`), `1280×960` vision **`12.57 → 11.19 s` (`-11.0 %`)**, bit-identical 41K output (`md5=285094b7e5`).
  - **Nano prod config (`LLAMA_NC_MQA_DEV=-1 LLAMA_MOE_LRU_LEND_MIB=2200 LLAMA_MOE_LRU_LEND_DISCARD=1`):** splits NemoChonk Nano's 32 query heads 16/16 across both P100s with pure F16 KV, eliminating the `~11 s` GPU0 spin stall waiting for GPU1's 10 MQA layers under `LLAMA_NC_MQA_DEV=1`. 40.4K prefill **`466.8 → 541.2 t/s`** (`86.6 → 74.7 s`, **`+15.9 %` / `-11.9 s`** vs `v5.72`, **`+40.2 %` / `-30.0 s`** vs `v5.70`), symmetric VRAM `15,771 / 15,771 MiB` (`~480 MiB` free/card), `IMG1280` vision PASS (`10.7–11.2 s`).
  - **Gate G73 (`v573b` vs `v5.72`):** `test-backend-ops` (`CPY`, `MUL_MAT`, `FLASH_ATTN_EXT`) 3/3 PASS; `longctx` 5/5 PASS (`qwen4-16k` KLD improved `0.00677 → 0.00658`, `p999 0.291 → 0.219`); `audit` 9/9 PASS (`KLD 0.000000`, `guard 0`); `det` 6/6 byte-identical; `par2` KLD + `par2srv` 3/3 OK (`qwen4-prod` concurrent MTP decode `34.0 → 42.9` / `58.3 → 68.3 t/s`, solo `76.0 → 99.3` / `96.9 → 104.8 t/s`); `census` 5/6 `NEW 0 / GONE 0 / COUNT 0` (Qwen4 shows exact expected `#36014` swap).
- Since v5.74 (merge with upstream `4ce0974e70` / `b13792`, +45 commits):
  - **Upstream wins picked up:** `#36068` (MMVQ config refactor — adapted and restored our P100 `sm_60` `nthreads`/rows geometry in `mmvq-config-pascal-older.cuh` so Nemotron `tg128` stays at `110.5 t/s`), `#34469` (`--swa-full` slot save/restore), `#35795` (Glimmer 1.5 `response_format`), `#36012` (RoPE K-shift).
  - **Carried upstream PR `#35995` (`@thelittlefireman`):** skip unused `J` columns in MoE MMQ — **Nemotron `pp512` `758.8 → 811.7 t/s` (`+7.0 %`), `pp4096` `1299.5 → 1408.7 t/s` (`+8.4 %`)**, `1791/1791` `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`) PASS.
  - **Double-buffered async HtoD DMA layer prefetch (`LLAMA_NC_LP_PREFETCH=1`, opt-in inside `LLAMA_NC_LAYER_PREFILL=1`):** unwraps `Meta(CUDA0,CUDA1)` `asmb_buf_ptr[0..1]` into per-device pointers via `ggml_backend_meta_get_simple_tensors` and overlaps slice `s+1`'s `cudaMemcpy2DAsync` on a dedicated non-blocking `lp_copy_stream` behind slice `s`'s `K`-chunk GPU compute with `lp.assemble_write = false` (eliminates `k_lru_assemble` + `ggml_cpy` completely; falls back cleanly to `DMA1` or `off` if VRAM is tight or layouts are non-uniform). On 2× Tesla P100 (`1518 MHz` / `769.5–783.0 MHz` HBM2 / `210 W`): **NemoChonk Nano 16K prefill `735.1 → 800.9 t/s` (`+8.95 %`), 45K prefill `605.9 → 646.7 t/s` (`+6.73 %`, `-4.68 s`)**, bit-identical MD5 (`64d3367ea17a`), `+0 MiB` peak VRAM (`15,763 / 15,763 MiB`). **Gate G74 PASS** (6/6 models, `COUNT 0`).
- Since v5.75 (on upstream `4ce0974e70` / `b13792`; **full 6-model gate G75 PASS**):
  - **Pascal `HFMA2` `KQ` accumulation in `fattn-tile.cuh`:** replaces `ggml_cuda_mad(float, half2, half2)`'s 5-instruction `HMUL2 + 2×F2F + 2×FADD` expansion on Pascal with single-instruction `__hfma2` accumulation over each `nbatch_K` slice (`Q` is already prescaled `0.25f`), folding `half2 → float` once per slice (**`flash_attn_tile` `2.03×` faster** prefill, `22.09 → 10.91 s` 2-GPU; `1.13×` faster decode).
  - **Pascal `half2` `HFMA2` tile in `lightning-indexer.cu`:** stages `q_shared` as `half2` (`0.25f` prescale), dropping SMEM from `32.25 → 24.25 KB` (unlocking **2 blocks/SM** on Pascal's 64 KB SMEM) and running the 128-dim dot product on `__hfma2` (**`lightning_indexer_kernel_tile` `1.77×` faster**, `6.41 → 3.61 s` 2-GPU).
  - **Fleet-wide gains & Gate G75 (`v575fa1` vs `v5.74`):** **NemoChonk-Nano 45K prefill `646.7 → 709.2 t/s` (`+9.67 %`, `-6.13 s`; 32K→43K batch `+15.7 %`, bit-exact MD5 `64d3367ea17a`)**, `IMG1280` vision `9.6 → 8.9 s`; **Gemma 4 `pp4096 +5.6 %`, `tg128 +5.9 %` (`138.1 → 146.2 t/s`)**; `par2srv` `gemma4-prod` solo **`114.0/114.3 → 125.8/124.7 t/s` (`+10.4 % / +9.1 %`)**, conc `+8.4 % / +5.7 %`; `qwen4-prod` solo **`103.5/105.5 → 111.9/115.9 t/s` (`+8.1 % / +9.9 %`)**; `test-backend-ops` 3/3 PASS; `longctx` 5/5 PASS (KLD improved on `gemma4-16k` `0.00067 → 0.00026`, `qwen4-8k` `0.00604 → 0.00581`, `nemotron-8k` `0.00768 → 0.00688`); `audit` 9/9 PASS (`KLD 0.000000`); `det` 6/6 byte-identical; `census` `NEW 0 / GONE 0` on all 6 models.
- Since v5.76 (merge with upstream `533fce6b4d` / `b13810`; **full 6-model gate G76 PASS**):
  - **Upstream sync (`b13810`) + PR `#36265`:** picks up `#36036` (16-byte vector paths for `DSV4_HC_PRE`/`DSV4_HC_POST`, `+1.0 %` on Nano 16K prefill), `#35700` (`--cache-disk` mode `0600`), and carries `#36265` (CUDA sliding-window fused SSM conv). Reverted `#36163` (`single_iter` small-K MMVQ) after `test-backend-ops` `MUL_MAT` caught `k=1024, n=1` mismatches under P100 `sm_60` `nthreads` geometry.
  - **Opt-in adaptive linear/`sqrt` INT8 AllReduce (`GGML_CUDA_AR_WIRE=3` in `ar-rank.cu`, inspired by `AlexSkellington/llama.cpp-pascal` PR #188):** uses the free sign bit of each 16-element block's FP32 scale to select linear vs `sqrt` companding (`max > 4 * mean(|x|)`), cutting wire bytes by 37.5 % while keeping `ranks=identical` symmetry. **NemoChonk-Nano 16K prefill `682.9 → 715.6 t/s` (`+4.8 %` vs `v5.75`, bit-exact MD5)**; KLD `0.00092` (Gemma 4), `0.00643` (Qwen 4). Default stays `WIRE=2` (Gemma 4 keeps `1,461 t/s`); enabled on both Nano entries.
  - **`LLAMA_NC_LAYER_PREFILL` down to `ub >= 256` + `process_ubatch` `set_lent` guard fix:** prevents `process_ubatch` from reclaiming lent LRU VRAM while `nc_lp` holds temporary prefill buffers and enables `DMA2` layer-prefill at `-ub 256` — unlocking **full 1M (`1,048,576`) in-VRAM context** on NemoChonk-Nano (`Q4_0` KV, KLD `0.0033`, `120` LRU slots) at **`324.9 / 429.1 t/s` prefill (`+60–80 %`) and `43.3 t/s` decode**.
  - **Gate G76 (`v576b` vs `v5.75`):** `test-backend-ops` 4/4 PASS (`CPY`, `MUL_MAT`, `FLASH_ATTN_EXT`, `SSM_CONV`), `longctx` 5/5 exact 6-decimal match, `audit` 9/9 PASS (`KLD 0.000000`), `det` 6/6 byte-identical, `par2` 6/6 + `par2srv` 3/3 OK (`qwen4-prod` solo `71.2/80.0 → 92.2/84.9 t/s`), `census` 7/7 `NEW 0 / GONE 0 / COUNT 0`, `NANO_SMOKE` PASS (`IMG1280 8.9 s`, `prefetch=DMA2`, `0/0` ECC).
- Since v5.77 (merge with upstream `456ae7db98` / `b13857`; **full 6-model gate G77 PASS**):
  - **Upstream sync (`b13857`, +46 commits):** `#36189` (counting sort in `ggml_cuda_mul_mat_id`), `#36190` (vectorized `DSV4_HC_PRE`/`POST`), `#36325` (FA F16 accumulator overflow guard — `gemma4-8k ub16` KLD `0.00162 → 0.00045`, `par2` `gemma4-pf16-2seq-kvu` KLD `0.00327 → 0.00195`), `#36267` (misaligned `MUL_MAT` view guard), `#36248` (lazy yield worker, superseding our local `server_lazy_yield`), and `#36126` (fusion debug API).
  - **Carried open upstream PRs:** `#36394` (fused single-block radix `TOP_K`, cutting `-5,808` launches per run on Nano), `#36363` (16-byte vectorized `moe_weighted_reduction` for `n_tokens >= 32`, adapted to preserve P100 `ids` + `__fmul_rn`/`__fadd_rn` bit-exactness, replacing 40–59 % of scalar launches), `#34607` (skip fully masked tiles in `fattn-vec`), `#36299` (restore scheduler reservation after `mtmd` media batches under `-sm tensor`), `#36389` (`SOFT_MAX` >65K grid fix), **`#35154` (`--cache-type-k-swa` / `--cache-type-v-swa`: cuts Glimmer 1M Mean KLD `0.0120 → 0.0028` (`-76.4 %`, Same top-p `96.5 → 98.3 %`) for `+32 MiB/GPU`)**, and `#36378` (`-ctki` sparse indexer K type).
  - **Opt-in dynamic MoE expert pruning (`GGML_CUDA_MOE_PRUNE_THRESH`, default `0.0` = lossless) + LRU `-1` fix (`ggml-cuda-lru.cuh`):** drops selected tail experts (`idx >= GGML_CUDA_MOE_PRUNE_MIN_K`, default `2`) whose weight share `< thresh` by emitting `id = -1` and renormalizing kept weights (optional `GGML_CUDA_MOE_PRUNE_MAX_ROWS` for decode-only). Fixed latent `ggml-cuda-lru.cuh:57` bug where `e < 0` left `slot_ids[i]` uninitialized. On **NemoChonk-Nano 95B**, `GGML_CUDA_MOE_PRUNE_THRESH=0.05` yields **`+20.0 %` short-ctx decode (`49.5 → 59.5 t/s`), `+11.7 %` 17K-ctx decode (`47.6 → 53.2 t/s`), and `+2.6 %` 17K prefill (`716 → 734 t/s`) at `Mean KLD 0.0065` (`97.59 %` Same top-p)**.
  - **Production tuning verified in v5.77:** `glimmer-p100` adds `--cache-type-k-swa f16 --cache-type-v-swa f16`; `nemochonk-nano-p100` & `nemochonk-nano-1m-p100` add `GGML_CUDA_MOE_PRUNE_THRESH=0.05`; `qwen4-35b-p100` adds `GGML_CUDA_AR_WIRE=3` (`+3.2 %` `pp2048`, `979 → 1011 t/s`).
  - **Gate G77 (`v577p1` vs `v5.76`):** `test-backend-ops` 8/8 PASS, `longctx` 5/5 PASS, `audit` 9/9 PASS (`KLD 0.000000`), `det` 6/6 byte-identical, `par2` 6/6 + `par2srv` 3/3 OK, `census` 7/7 explained, `NANO_SMOKE` PASS (`IMG1280 8.8 s`, `tg=57.1 t/s`, `15,779/15,761 MiB`, `prefetch=DMA2`), `GLIMMER_1M_SWAF16_SMOKE` PASS (`15,215/15,215 MiB`, `tg=32.9 t/s`), `0/0` ECC.
  - **Gate GMA:** op tests pass; KLD identical to v5.65 except Nemotron prompts (fixed), Nemotron 8-token prefill (`0.0091 → 0.0090`) and Qwen4 `8K`
    prefill (`0.0037 → 0.0039`, row lists); long contexts, two streams, repeatability and kernel census pass; soaks 0 failed of 1,325 requests.
    Served decode: Gemma 4 `-0.1..+0.2 %`, Qwen4 `-0.8..+0.4 %`, Glimmer `-0.4..-0.5 %`. NemoChonk Nano: KLD as v5.67, needles at `64K` / `100K`,
    vision and 36/36 prompts pass, 36-prompt decode median `47.9 t/s` (v5.67: `48.7`, cause of the difference not known).
- Every step of the ladder, stock llama.cpp and Kmic-68's fork used the same flags below. Flags a build doesn't know would be dropped and
  listed; none were.

## llama-bench (speed tables)

Common: `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 3`, plus per model:

| model | extra flags |
|---|---|
| gemma4 26B-A4B | `-sm tensor -ub 1536 -b 2048 -d 0,16384` |
| Swift 27B | `-sm tensor -ts 49.3/50.7` |
| qwen36 35B-A3B | `-sm tensor -d 0,16384` |
| ornith 35B | `-sm tensor` |
| glimmer 30B | `-sm tensor` |
| nemotron 30B-A3B | `-sm layer` (tensor split is not implemented for this architecture) |

The "what each feature is worth today" table re-runs gemma4, Swift and qwen36 (depth 0) on v5.28 with one environment switch off at a
time; the base run is repeated at the start and the end.

## Serving (serving tables)

Each model runs with its production `llama-server` command line and environment (below), one server per measurement:

- **Decode:** three requests at temperature 0 with `cache_prompt: false` after one warm-up request: a chat prompt (512 tokens out), a
  pull-request triage prompt (384) and a code-edit prompt (384). The tables report decode tokens/s, the mean of the three; draft
  acceptance and an md5 of the output are recorded too.
- **Prefill:** one request each with ~1K, ~5-6K and ~11-13K prompt tokens (the count depends on the tokenizer) from a fixed corpus of
  pull-request texts with a short completion; prompt tokens/s.

### gemma4 26B-A4B (MoE)

- Model: `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (UD-Q4_K_XL, QAT; 14.25 GB) sha256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`
- Vision projector: `mmproj-gemma4qat-F16.gguf` sha256 `d00f211a7d4f7fb19bd9b75d8e9342eccffb5920b08fd9562167560fdfcc5dd1`

```bash
GGML_CUDA_P2P=1 \
llama-server --model gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf --mmproj mmproj-gemma4qat-F16.gguf \
  --ctx-size 458752 --kv-unified --n-gpu-layers 99 --split-mode tensor --flash-attn on --parallel 3 \
  --batch-size 2048 --ubatch-size 1536 --jinja --reasoning-budget 4096 --n-predict 8192 \
  --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2
```

- Since v5.33, the fp16 expert matvecs (q4_0 / q8_0 gate/up, the short-K down and its deferred GLU) also take 2..8 tokens per
  launch, so concurrent requests decode with the same numerics as a single one (2-stream decode KL divergence 0.0024 -> 0.0003) and
  batched decode is ~8 % faster. `GGML_CUDA_MMVQ_H1_MT=0` restores the v5.32 routing (2..8 tokens on the integer q8_1 path).

### Swift 27B (dense), MTP + ngram-mod speculation

- Model: `Swift-1.5-Qwen3.8-27B-Q6_K.gguf` (Q6_K; 23.86 GB) sha256 `cd2eb6597026ce4eb86100e830be24f01461f84b89d4708634c2ec3d43b67fa8`
- MTP draft: `mtp-Qwen3.8-27B-Q4_0.gguf` (Q4_0; 1.37 GB) sha256 `50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e`
- Vision projector: `mmproj-Swift-1.5-Qwen3.8-27B-F16.gguf` sha256 `daa1116c9422fa390cc8688495da0e91781f92841dfc3b31a378ff252571745a`

Production (since 2026-10-26):

```bash
GGML_CUDA_P2P=1 LLAMA_MTP_DRAFT_VOCAB=98304 GGML_CUDA_AR_WIRE_MIN=0 \
llama-server --model Swift-1.5-Qwen3.8-27B-Q6_K.gguf --mmproj mmproj-Swift-1.5-Qwen3.8-27B-F16.gguf --mmproj-device CUDA1 \
  --chat-template-kwargs '{"reasoning_effort":"medium"}' --model-draft mtp-Qwen3.8-27B-Q4_0.gguf --device-draft CUDA0 \
  --ctx-size 24576 --n-gpu-layers 99 --fit off --flash-attn on --split-mode tensor --parallel 2 --kv-unified --jinja \
  --spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-max 63
```

Swift rows in the serving tables measured before these two changes used `--tensor-split 49.3,50.7`, no `--mmproj-device` /
`--device-draft`, and no `LLAMA_MTP_DRAFT_VOCAB`.

- `GGML_CUDA_AR_WIRE_MIN=0` (since v5.49, every Swift entry): verify-width AllReduces on the 16-bit wire (+0.8..1.9 % decode).
- `LLAMA_MTP_DRAFT_VOCAB=98304` (since 2026-10-24): the MTP draft scores the first 98,304 token ids instead of the default 81,920
  (+0.7 % decode on average, +1.5 % on triage, identical output).
- Even split with the devices pinned (since 2026-10-26), replacing `--tensor-split 49.3,50.7`. The tensor split
rounds each GPU's share down to whole split units (4 KV-head groups on the attention layers, 16 key heads on the GDN layers), so 49.3
made every other attention layer 25/75 and every other GDN layer 7/9, and GPU 0 waited ~3.3 ms per token at the AllReduce. An even
split has no imbalance (decode +3.3 % in llama-bench, +2-3 % serving); VRAM stays balanced by putting the vision projector on GPU 1 and
the MTP draft on GPU 0 (worst-case peak 14.4 / 14.3 GB per GPU, more headroom than before).

Two more Swift entries run in production, same model files and flags as above unless listed:

- **MTP + ngram-simple:** `--spec-type draft-mtp,ngram-simple` (no `--spec-ngram-mod-n-max`), `--ctx-size 32768`, no `--mmproj-device` /
  `--device-draft`; same `LLAMA_MTP_DRAFT_VOCAB=98304`.
- **MTP only:** no `--spec-type` (the MTP draft alone), no `--chat-template-kwargs`, `--ctx-size 32768`, no `--mmproj-device` /
  `--device-draft`, and no `LLAMA_MTP_DRAFT_VOCAB` (default 81,920 rows).

### qwen36 35B-A3B (MoE)

- Model: `Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf` (UD-Q5_K_XL; 26.59 GB) sha256 `25233af7642e3a91bd52cc4aeefdbd4a117479088e06cf1aea5b6bedb443c506`
- Vision projector: `mmproj-qwen36-F16.gguf` sha256 `8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f`

```bash
GGML_CUDA_P2P=1 GGML_CUDA_FUSE_ADD_NORM=0 GGML_CUDA_TOPK_MOE_STAGE=0 \
llama-server --model Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf --mmproj mmproj-qwen36-F16.gguf --no-mmproj-offload \
  --ctx-size 163840 --n-gpu-layers 99 --split-mode tensor --flash-attn on --parallel 2 --kv-unified --jinja
```

- `GGML_CUDA_FUSE_ADD_NORM=0` (since v5.15): the residual add + RMS norm fusion cost this model ~1.2 % in serving; output identical
  either way. Since v5.44, the shared-expert gate fusion still folds the layer's last adds into the next norm, bit-identically.
- `GGML_CUDA_TOPK_MOE_STAGE=0` (since v5.34): keeps the v5.33 top-k MoE router fallback. With the staged (always-fused) router, qwen36
  looped in its think block on a short "count from 1 to 20" smoke prompt; the v5.33 path gives the same output as before.

### ornith 35B (MoE)

- Model: `Ornith-1.5-35B-Q5_K_M.gguf` (Q5_K_M; 25.35 GB) sha256 `91df97de5845100e850b4b5ec5ff35695382020b880fad6f7f51787b3a953bd0`
- Vision projector: `mmproj-Ornith-1.5-35B-BF16.gguf` sha256 `1921a36a85aee56cd2abd27f46701802c9d85a33474792e600df6c3b282a135d`

```bash
GGML_CUDA_P2P=1 \
llama-server --model Ornith-1.5-35B-Q5_K_M.gguf --mmproj mmproj-Ornith-1.5-35B-BF16.gguf --no-mmproj-offload \
  --ctx-size 163840 --n-gpu-layers 99 --split-mode tensor --flash-attn on --parallel 2 --kv-unified --jinja
```

### glimmer 30B

- Model: `Muse-Glimmer-30B-UD-Q6_K_XL.gguf` (UD-Q6_K_XL; 26.27 GB) sha256 `fb5f80d110c4fa932cc652e70873c0bd12c0954009038aa675e65086104c2739`
- Vision projector: `mmproj-Muse-Glimmer-30B-Q8_0.gguf` sha256 `01ff73c95108e1754a4c145176c6d3ba44338942285cb87dcac7f4f193192ea2`

```bash
GGML_CUDA_P2P=1 \
llama-server --model Muse-Glimmer-30B-UD-Q6_K_XL.gguf --mmproj mmproj-Muse-Glimmer-30B-Q8_0.gguf \
  --ctx-size 32768 --n-gpu-layers 99 --fit off --flash-attn on --split-mode tensor --parallel 2 --kv-unified --jinja
```

### nemotron 30B-A3B (MoE, layer split)

- Model: `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf` (UD-Q4_K_XL; 25.51 GB) sha256
  `112bf957489a497c18f60bf8bd44ee1dfa05e87368b8ed7f68998a4e38f275c9`

```bash
GGML_CUDA_P2P=1 \
llama-server --model NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf \
  --ctx-size 262144 --n-gpu-layers 99 --flash-attn on --parallel 2 --kv-unified --jinja
```

(no `--split-mode`: the default layer split; tensor split is not implemented for `nemotron_h_moe`.)

### Qwen 3.8 Flash-Next (512 experts, 68 GB; experts in host RAM)

- Model: `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf` + `-00002-of-00002.gguf` (IQ2_XS; 39.8 + 28.4 GB) sha256
  `ca3b302d3d1eb6eddce3ea4acc79854e6cc5fdc0583e374a6a8b6bb67327743b` / `e4996a6de18fd49c58d9a0040fcfd73787db6407c51973f29884bee7b14c9dbb`
- MTP heads: `mtp-Qwen3.8-Flash-Next-Q5_K-frspec-65k-conv.gguf` (frequency-ranked 65k rows, converted for the reduced-vocabulary loader)
  sha256 `4166a416e7b0b8b821dcac203e18819de82a03982b04235dd0bb4dbac5b9e932` (before conversion:
  `282764bf3ce11b1ff6c715d65b37d7d690eb782734127429d2af6bd72b4c48b9`); `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (full vocabulary)
  sha256 `b9880220df29fc224bbce408c867cd5d9c021263b754033ea624b669e374f4ec`

**p100-series (v5.45 and later), production:**

```bash
GGML_CUDA_P2P=1 LLAMA_MOE_LRU_EXCLUSIVE=1 GGML_CUDA_LRU_DMA=1 LLAMA_MOE_LRU_PREFETCH=1 GGML_CUDA_LRU_ASYNC=1 \
GGML_CUDA_LRU_STASH=48 GGML_CUDA_LRU_STASH_CE=1 LLAMA_MOE_LRU_LEND_MIB=600 \
LLAMA_MOE_LRU_PROFILE=profile-flashnext.txt LLAMA_MOE_LRU_SLOTS=slots-flashnext.txt \
llama-server --model Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --model-draft mtp-Qwen3.8-Flash-Next-Q5_K-frspec-65k-conv.gguf --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.0 \
  --ctx-size 16384 --n-gpu-layers 99 --fit off --flash-attn on --split-mode tensor -lzm on --no-repack \
  --n-cpu-moe 999 --moe-lru-slots 256 -ub 2048 -b 2048 --spec-draft-n-ubatch 512 --parallel 1 --jinja
```

- v5.28-v5.44 ran the same line with `-ub 512` and without `LLAMA_MOE_LRU_LEND_MIB` / `--spec-draft-n-ubatch` (still valid).
- `LLAMA_MOE_LRU_LEND_MIB=600` (since v5.45) lends about 762 MiB of expert-cache VRAM per GPU to prompt chunks larger than 512 tokens
  (see the v5.45 note above); without it, `-ub 2048` fits only about 224 slots. `--spec-draft-n-ubatch 512` keeps the MTP draft
  context's batches at 512 tokens.

- Tensor split is required: the expert cache and the Flash-Next kernels are built and measured for `-sm tensor` only.
- Experts go to host memory with `--n-cpu-moe 999` (not `-ot`); the model is memory-mapped (default load mode).
- `LLAMA_MOE_LRU_PROFILE` = [flashnext/profile-flashnext.txt](flashnext/profile-flashnext.txt): one line per layer, the layer number and
  then the expert ids from most to least used in our routing traces; the cache pre-loads the hottest experts at start (warm start).
- `LLAMA_MOE_LRU_SLOTS` = [flashnext/slots-flashnext.txt](flashnext/slots-flashnext.txt): `<layer> <slots>` budgets (384 for layer 0 down
  to 256) from an offline cache simulation at the same VRAM as 256 uniform slots (-14.9 % expert fills).
- `GGML_CUDA_LRU_STASH=48 GGML_CUDA_LRU_STASH_CE=1` (since v5.32): decode fills park evicted experts in a 48 MiB VRAM ring per GPU
  and the copy engine writes them back to host memory off the critical path (a worker thread per device issues the copies), instead of
  swapping each victim out inside the fill. Draft + verify cycle about -2 ms (~3 %), output identical; costs 48 MiB per GPU. Leave both
  out to get the v5.31 behaviour.
- Without the two files the cache starts cold with 256 uniform slots (a few % slower decode, slower first request).
- "No speculation" rows: the same line without `--model-draft` and the `--spec-*` flags.

**Comparison setups in the Flash-Next table** (same prompts, `--ctx-size 16384 -ub 512 -b 2048 --parallel 1 --jinja`, `GGML_CUDA_P2P=1`):

| setup | flags that differ |
|---|---|
| stock llama.cpp | `--split-mode layer --n-cpu-moe 999 --moe-cache-mib 14000` (upstream's own MoE cache; it refuses tensor split), MTP head Q8_0 |
| lich-77 LRU cache base (step R9) | `--split-mode tensor --n-cpu-moe 999 --moe-lru-slots 256 --load-mode none`, no MTP (the MTP draft crashes at that commit) |
| Kmic-68 fork | `--split-mode layer --flash-attn off --n-cpu-moe 36`, no MTP (its loader cannot read the standalone MTP head; flash attention on aborts in the QSA layers; fewer CPU expert layers run out of VRAM) |

### Qwen4-35B-A3B (MoE, 256 experts top-8; since v5.50, gated since v5.51; multi-token kernels since v5.52)

- Models tested: ggml-org `Qwen4-35B-A3B-Q4_K_M.gguf` (36.0 GB, sha256 `064e8f1ca0dd...`) and unsloth `UD-Q4_K_XL` (2 shards, 24.7 +
  11.5 GB, MTP layer inside); vision projector unsloth `mmproj-F16.gguf`.
- The PLE n-gram table (`per_layer_token_embd`, 160M rows: 10.7 GiB in UD-Q4_K_XL, 13.1 GiB in Q4_K_M) stays in host memory like the
  token embeddings, so the GPUs hold ~20-23 GiB of weights. Context costs ~36 KiB per token (10 of 40 layers keep K/V plus the QSA
  indexer rows): at 128K, 13.5 GB (Q4_K_M) / 14.5 GB (UD-Q4_K_XL) per GPU; Q4_K_M fits 256K (15.8 GB, tight).
- The table is read row by row from the page cache: the first prompts after loading another large model read it from disk, and
  llama-bench (which re-reads the whole file every run) can be page-cache bound -- measure warm.
- Reasoning effort: `off` / `low` / `high` (default) / `xhigh` (no `medium`). Turn thinking off with
  `"chat_template_kwargs": {"enable_thinking": false}`; `"reasoning_effort": "off"` alone is rejected by the template on llama-server,
  which sends `enable_thinking=true` by default.

```bash
GGML_CUDA_P2P=1 \
llama-server --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mmproj mmproj-F16.gguf --no-mmproj-offload \
  --ctx-size 131072 --n-gpu-layers 99 --fit off --split-mode tensor --flash-attn on --parallel 2 --kv-unified --jinja
```

## Accuracy (KL divergence tables)

`llama-perplexity ... -ngl 99 --fit off -fa 1 --kl-divergence-base <ref> --kl-divergence`, against full-F32 GPU reference logits
computed once on the same text. The chat sets are chat-formatted text: the F32 reference build tokenizes their chat markers as special tokens
(`LLAMA_PPL_PARSE_SPECIAL=1`, read only by that build) and every scored binary reads the tokens from the reference file; glimmer uses
`wiki.test.raw`.

| set | flags |
|---|---|
| prefill | `-c 2048 --chunks 4` |
| decode | `-c 1024 --chunks 3 -b 1024 -ub 1` (one token at a time) |
| verify4 | `-c 1024 --chunks 3 -b 1024 -ub 4` (the speculative-verify width) |
| glimmer prefill | `-f wiki.test.raw -c 2048 --chunks 3` |

Split flags as in production: `-sm tensor` (Swift adds `-ts 49.3,50.7`), nemotron layer split.

## Builds

- p100-series and every ladder step: `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_BUILD_TYPE=Release`, CUDA 12.4,
  gcc 15.2 (Ubuntu 26.04 toolchain). Since v5.52 the p100-series release adds `-DGGML_META_MAX_DEVICES=2` (two-GPU builds only).
- Kmic-68's fork (tip `d90ec36a3`): the same plus `-DGGML_CUDA_FA_QUANTS=all` (its documented flag) and a one-line `#include <algorithm>`
  in `src/llama-context.cpp` so it builds with gcc 15; no other change.
