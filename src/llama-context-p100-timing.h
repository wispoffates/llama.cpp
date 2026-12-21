// Extracted from llama-context.cpp (p100-series)
// p100-series (phase GRT, 12-08): LLAMA_GRAPH_TIMING=1 -> per context, host time of each process_ubatch step for reused vs rebuilt
// graphs (reset + build_graph, sched alloc, set_inputs, compute issue) and the rebuilds per ubatch width, printed every 500 ubatches.
// What a verify-width change costs end to end on the host (the meta backend's own split: GGML_META_TIMING).
struct llama_graph_timing {
    uint64_t n = 0, n_reuse = 0, n_build = 0;
    double   t_build = 0, t_alloc = 0, t_in_b = 0, t_cmp_b = 0, t_in_r = 0, t_cmp_r = 0;   // ms
    std::map<uint32_t, std::pair<uint64_t, uint64_t>> by_width;   // n_tokens -> (reused, rebuilt)
};
static bool llama_graph_timing_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_GRAPH_TIMING"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static void llama_graph_timing_add(const void * ctx, const uint32_t n_tokens, const bool reused, const int64_t t0, const int64_t t_built,
                                   const int64_t t_alloc, const int64_t t_in, const int64_t t_cmp) {
    static std::map<const void *, llama_graph_timing> all;
    llama_graph_timing & T = all[ctx];
    T.n++;
    auto & w = T.by_width[n_tokens];
    if (reused) {
        T.n_reuse++; w.first++;
        T.t_in_r  += (t_in - t0) / 1000.0;
        T.t_cmp_r += (t_cmp - t_in) / 1000.0;
    } else {
        T.n_build++; w.second++;
        T.t_build += (t_built - t0) / 1000.0;
        T.t_alloc += (t_alloc - t_built) / 1000.0;
        T.t_in_b  += (t_in - t_alloc) / 1000.0;
        T.t_cmp_b += (t_cmp - t_in) / 1000.0;
    }
    if (T.n % 500 == 0) {
        std::string ws;
        for (const auto & kv : T.by_width) {
            ws += " " + std::to_string(kv.first) + ":" + std::to_string(kv.second.first) + "/" + std::to_string(kv.second.second);
        }
        const double nb = T.n_build ? (double) T.n_build : 1.0, nr = T.n_reuse ? (double) T.n_reuse : 1.0;
        LLAMA_LOG_WARN("graph-timing %p: %llu ubatches; rebuilt %llu: reset+build %.3f, sched alloc %.3f, inputs %.3f, compute issue %.3f ms avg; "
                       "reused %llu: inputs %.3f, compute issue %.3f ms avg; width reused/rebuilt:%s\n", ctx, (unsigned long long) T.n,
                       (unsigned long long) T.n_build, T.t_build / nb, T.t_alloc / nb, T.t_in_b / nb, T.t_cmp_b / nb,
                       (unsigned long long) T.n_reuse, T.t_in_r / nr, T.t_cmp_r / nr, ws.c_str());
    }
}

