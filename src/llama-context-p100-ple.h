// Extracted from llama-context.cpp (p100-series)
// LPW/LP4/SC: in a long Flash-Next prefill the CPU gathered each ubatch's n-gram embedding rows from the mmapped 28 GB table
// at the start of the graph (ggml_get_rows on a host buffer, ~n_heads random 90-byte rows per token), faulting pages in while
// both GPUs waited (~1.25 s per 4096-token ubatch; the per-ubatch MADV_WILLNEED came too late). The rows depend only on the
// token ids, so for a multi-ubatch batch a background thread computes them for every token after the first ubatch (the
// n-gram window inside the batch; predecessors before it read as EOS -- only a prefetch, a wrong row stays cold) and touches
// their pages ahead of the compute. Same hashing as llm_graph_input_qwen4exp_ple::set_input.
// SFA/PWS (10-14): touching the rows one by one is queue depth 1 -- a cold 36K prompt (~570K rows, one 4 KB page each, the range
// is MADV_RANDOM) still left ~30 s of host-side GPU idle. LLAMA_PLE_PREWARM=1 (default) now issues MADV_WILLNEED per ubatch-sized
// chunk (sorted + coalesced by llama_prefetch_rows), which submits the reads without waiting: many in flight, ascending offsets.
// 2 = the old touch loop, 0 = off.
void llama_context::ple_prewarm(const llama_batch_ext & batch) {
    // a prompt-level hint (llama_prefetch_tokens) already covers these tokens: never block decode on its thread
    if (ple_running.load() || batch.tokens.size() <= cparams.n_ubatch) {
        return;
    }
    std::vector<llama_token> toks;
    toks.reserve(batch.tokens.size());
    for (const auto & t : batch.tokens) {
        toks.push_back(t.id);
    }
    ple_prefetch(std::move(toks), cparams.n_ubatch, false);
}

// PWM2 follow-up (10-14): llama-server hands llama_decode at most n_batch tokens, so with -b == -ub every decode is one ubatch
// and ple_prewarm never engaged -- no n-gram row was ever requested ahead. The server now passes the whole prompt once
// (llama_prefetch_tokens) when a slot starts it; tokens [0, first) are only n-gram context (already in the KV cache).
void llama_context::ple_prefetch(std::vector<llama_token> toks, size_t first, bool hint) {
    static const int mode = [] { const char * e = getenv("LLAMA_PLE_PREWARM"); return e == nullptr ? 1 : atoi(e); }();
    static const bool log = [] { const char * e = getenv("LLAMA_PLE_PREFETCH_LOG"); return e != nullptr && atoi(e) != 0; }();
    const ggml_tensor * ple = model.per_layer_tok_embd;
    if (mode == 0 || ple == nullptr || ple->data == nullptr || !model.can_prefetch.count(ple) || first >= toks.size()) {
        return;
    }
    if (ple_warm.joinable()) {
        ple_cancel.store(true);   // a newer prompt supersedes the old one's remaining chunks
        ple_warm.join();
    }
    ple_cancel.store(false);
    ple_running.store(true);
    const auto & hp = model.hparams;
    const size_t chunk = cparams.n_ubatch;
    const bool touch = mode == 2;
    ple_warm = std::thread([this, toks = std::move(toks), ple, &hp, first, chunk, touch, hint]() {
        const auto t0 = ggml_time_us();
        const int64_t n_gram = hp.ple_ngram_size, per_gram = hp.ple_heads_per_ngram;
        const int64_t eos = hp.ple_eos_token_id;
        const char * base = (const char *) ple->data;
        const size_t nb1 = ple->nb[1];
        std::vector<int64_t> ctx(n_gram);
        std::vector<int32_t> rows;
        size_t n_rows = 0;
        bool cancelled = false;
        volatile char sink = 0;
        for (size_t i = first; i < toks.size(); ++i) {
            if (!rows.empty() && (i - first) % chunk == 0) {
                llama_prefetch_rows(ple, rows.data(), rows.size());
                n_rows += rows.size();
                rows.clear();
                if (ple_cancel.load()) {
                    cancelled = true;
                    break;
                }
            }
            ctx[0] = toks[i] >= 0 ? toks[i] : eos;
            bool cut = false;
            for (int64_t s = 1; s < n_gram; ++s) {
                const int64_t j = (int64_t) i - s;
                const llama_token t = (cut || j < 0) ? LLAMA_TOKEN_NULL : toks[j];
                cut = cut || t < 0 || t == eos;
                ctx[s] = cut ? eos : t;
            }
            for (int64_t n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
                for (int64_t j = 1; j < n; ++j) {
                    mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
                }
                const int64_t b0 = (n - 2) * per_gram;
                for (int64_t g = 0; g < per_gram; ++g) {
                    const int64_t h = b0 + g;
                    const int64_t row = (int64_t) (mixed % hp.ple_head_vocab_sizes[h] + hp.ple_head_offsets[h]);
                    if (row >= 0 && row < ple->ne[1]) {
                        if (touch) {
                            sink = sink ^ base[(size_t) row * nb1];   // fault the page in (queue depth 1)
                            ++n_rows;
                        } else {
                            rows.push_back((int32_t) row);
                        }
                    }
                }
            }
        }
        if (!cancelled && !rows.empty()) {
            llama_prefetch_rows(ple, rows.data(), rows.size());
            n_rows += rows.size();
        }
        (void) sink;
        if (log) {
            fprintf(stderr, "ple_prefetch: %s, %zu tokens (from %zu), %zu rows %s in %.1f ms%s\n", hint ? "hint" : "batch",
                    toks.size() - first, first, n_rows, touch ? "touched" : "requested", (ggml_time_us() - t0)/1000.0,
                    cancelled ? " (cancelled)" : "");
        }
        ple_running.store(false);
    });
}

void llama_context::prefetch_tokens(const llama_token * tokens, int32_t n_tokens, int32_t n_skip) {
    if (tokens == nullptr || n_tokens <= 0 || n_skip >= n_tokens) {
        return;
    }
    ple_prefetch(std::vector<llama_token>(tokens, tokens + n_tokens), (size_t) std::max(0, n_skip), true);
}

