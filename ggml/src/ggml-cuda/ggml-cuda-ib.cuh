// Extracted from ggml-cuda.cu (p100-series)
// p100-series: host mirrors of the LRU states, so the host can issue copy-engine transfers for the experts a prefill assembly
// misses. A state changes only when LRU_DECIDE runs on it (marked dirty there); a dirty mirror is re-read after one stream sync.
struct ggml_cuda_lru_mirror {
    struct entry { const ggml_tensor * state; std::vector<int32_t> h; bool dirty; };
    std::vector<entry> entries;
    entry * find(const ggml_tensor * s) {
        for (auto & e : entries) {
            if (e.state == s) {
                return &e;
            }
        }
        return nullptr;
    }
};

static void ggml_cuda_lru_stash_flush_ce(ggml_backend_cuda_context & ctx);
static void ggml_cuda_lru_stash_worker_stop(ggml_backend_cuda_context & ctx);

// p100-series (A3, phase MAB): staged host-input batch. While a scheduler split copies its host inputs (ggml_backend_input_batch
// open on this thread), small ggml_backend_cuda_set_tensor_async calls are packed into a pinned staging slot of their context
// instead of one cudaMemcpyAsync each; closing the batch issues ONE H2D copy per context plus ONE scatter kernel on the context's
// stream. The source bytes are copied at enqueue time, so the caller's host memory is free on return and the scheduler can skip
// its post-copy synchronize (under -sm tensor a sync of both GPUs every token). Two slots per context; a slot is reused only
// after the event recorded behind its previous scatter. Opt-out: GGML_CUDA_INPUT_BATCH=0; per-tensor limit
// GGML_CUDA_INPUT_BATCH_MAX bytes (default 256 KiB; larger inputs take the direct copy and keep the synchronize).
struct ggml_cuda_ib_desc {
    const char * src;
    char *       dst;
    size_t       size;
};

struct ggml_cuda_ib {
    static constexpr size_t cap = 2u << 20;
    char *      host[2]   = { nullptr, nullptr };
    char *      dev[2]    = { nullptr, nullptr };
    cudaEvent_t ev[2]     = { nullptr, nullptr };
    bool        ev_rec[2] = { false, false };
    int         cur       = 0;
    size_t      used      = 0;
    bool        failed    = false;
    std::vector<ggml_cuda_ib_desc> desc;
};

static thread_local bool ggml_cuda_ib_open   = false;
static thread_local bool ggml_cuda_ib_direct = false;
static thread_local std::vector<ggml_backend_cuda_context *> ggml_cuda_ib_ctxs;

static __global__ void k_ggml_cuda_ib_scatter(const ggml_cuda_ib_desc * __restrict__ d) {
    const ggml_cuda_ib_desc c = d[blockIdx.x];
    size_t done = 0;
    if ((((uintptr_t) c.src | (uintptr_t) c.dst) & 15) == 0) {
        const size_t n16 = c.size / 16;
        for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
            ((int4 *) c.dst)[i] = ((const int4 *) c.src)[i];
        }
        done = n16 * 16;
    }
    for (size_t i = done + threadIdx.x; i < c.size; i += blockDim.x) {
        c.dst[i] = c.src[i];
    }
}

static void ggml_cuda_ib_free(ggml_backend_cuda_context & ctx) {
    ggml_cuda_ib * ib = (ggml_cuda_ib *) ctx.input_batch;
    if (ib == nullptr) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    for (int k = 0; k < 2; ++k) {
        if (ib->ev[k] != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(ib->ev[k]));
            CUDA_CHECK(cudaEventDestroy(ib->ev[k]));
        }
        if (ib->host[k] != nullptr) {
            CUDA_CHECK(cudaFreeHost(ib->host[k]));
        }
        if (ib->dev[k] != nullptr) {
            CUDA_CHECK(cudaFree(ib->dev[k]));
        }
    }
    delete ib;
    ctx.input_batch = nullptr;
}

// true = staged (the copy is issued when the batch closes)
static bool ggml_cuda_ib_stage(ggml_backend_cuda_context * ctx, void * dst, const void * src, size_t size) {
    static const size_t max_tensor = [] {
        const char * e = getenv("GGML_CUDA_INPUT_BATCH_MAX");
        return e != nullptr ? (size_t) atoll(e) : (size_t) 256*1024;
    }();
    if (size == 0 || size > max_tensor) {
        return false;
    }
    ggml_cuda_ib * ib = (ggml_cuda_ib *) ctx->input_batch;
    if (ib == nullptr) {
        ib = new ggml_cuda_ib();
        ctx->input_batch = ib;
        ggml_cuda_set_device(ctx->device);
        bool ok = true;
        for (int k = 0; k < 2 && ok; ++k) {
            ok = cudaMallocHost((void **) &ib->host[k], ggml_cuda_ib::cap) == cudaSuccess &&
                 cudaMalloc((void **) &ib->dev[k], ggml_cuda_ib::cap) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ib->ev[k], cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) {
            (void) cudaGetLastError();
            ib->failed = true;
            GGML_LOG_WARN("%s: device %d: no staging buffers, host inputs use direct copies\n", __func__, ctx->device);
        }
    }
    if (ib->failed) {
        return false;
    }
    if (ib->desc.empty()) {
        if (ib->ev_rec[ib->cur]) {
            CUDA_CHECK(cudaEventSynchronize(ib->ev[ib->cur]));
        }
        ib->used = 0;
    }
    const size_t off        = GGML_PAD(ib->used, 16);
    const size_t desc_bytes = (ib->desc.size() + 1) * sizeof(ggml_cuda_ib_desc);
    if (off + size + 16 + desc_bytes > ggml_cuda_ib::cap) {
        return false;
    }
    memcpy(ib->host[ib->cur] + off, src, size);
    if (ib->desc.empty()) {
        ggml_cuda_ib_ctxs.push_back(ctx);
    }
    ib->desc.push_back({ ib->dev[ib->cur] + off, (char *) dst, size });
    ib->used = off + size;
    return true;
}

// begin: opens the batch on this thread, returns whether batching is enabled.
// end:   issues the staged copies, returns true when host reads may still be pending (direct async copies were issued, or the
//        batch was not open) -> the caller must synchronize before reusing the host data.
bool ggml_backend_cuda_input_batch(bool begin) {
    if (begin) {
        static const bool enabled = [] {
            const char * e = getenv("GGML_CUDA_INPUT_BATCH");
            return e == nullptr || atoi(e) != 0;
        }();
        ggml_cuda_ib_open   = enabled;
        ggml_cuda_ib_direct = false;
        ggml_cuda_ib_ctxs.clear();
        return enabled;
    }
    if (!ggml_cuda_ib_open) {
        return true;
    }
    ggml_cuda_ib_open = false;
    for (ggml_backend_cuda_context * ctx : ggml_cuda_ib_ctxs) {
        ggml_cuda_ib * ib = (ggml_cuda_ib *) ctx->input_batch;
        const size_t n = ib->desc.size();
        if (n == 0) {
            continue;
        }
        ggml_cuda_set_device(ctx->device);
        char * h = ib->host[ib->cur];
        char * d = ib->dev[ib->cur];
        const size_t doff = GGML_PAD(ib->used, 16);
        memcpy(h + doff, ib->desc.data(), n * sizeof(ggml_cuda_ib_desc));
        cudaStream_t stream = ctx->stream();
        CUDA_CHECK(cudaMemcpyAsync(d, h, doff + n * sizeof(ggml_cuda_ib_desc), cudaMemcpyHostToDevice, stream));
        k_ggml_cuda_ib_scatter<<<(unsigned) n, 128, 0, stream>>>((const ggml_cuda_ib_desc *) (d + doff));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ib->ev[ib->cur], stream));   // covers the H2D (host slot) and the scatter (device slot)
        ib->ev_rec[ib->cur] = true;
        ib->desc.clear();
        ib->cur ^= 1;
    }
    ggml_cuda_ib_ctxs.clear();
    return ggml_cuda_ib_direct;
}

