// Extracted from ggml-cuda.cu (p100-series)
// p100-series: per-device AllReduce for the meta backend's threaded dispatch (ar-rank.cu). Returns nullptr unless both backends are
// CUDA devices with peer access (GGML_CUDA_P2P). GGML_META_AR_MAX_BYTES: largest reduction taken (default 32 MiB with the 16-bit wire
// for prefill reductions (GGML_CUDA_AR_WIRE, default on), 1 MiB without it; larger ones keep the peer copy + ADD path).
static void * ggml_backend_cuda_ar_rank_create(ggml_backend_t b0, ggml_backend_t b1) {
    if (!ggml_backend_is_cuda(b0) || !ggml_backend_is_cuda(b1)) {
        return nullptr;
    }
    const int d0 = ((ggml_backend_cuda_context *) b0->context)->device;
    const int d1 = ((ggml_backend_cuda_context *) b1->context)->device;
    if (d0 == d1) {
        return nullptr;
    }
    const char * env = getenv("GGML_META_AR_MAX_BYTES");
    const size_t max_bytes = env ? (size_t) strtoull(env, nullptr, 10) : ggml_cuda_ar_rank_wire() != 0 ? (size_t) 32 << 20 : (size_t) 1 << 20;
    return max_bytes > 0 ? ggml_cuda_ar_rank_init(d0, d1, max_bytes) : nullptr;
}

static void ggml_backend_cuda_ar_rank_destroy(void * c) {
    ggml_cuda_ar_rank_free((ggml_cuda_ar_rank_ctx *) c);
}

static bool ggml_backend_cuda_ar_rank_can(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_rank_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static void ggml_backend_cuda_ar_rank_run(void * c, int rank, ggml_backend_t backend, ggml_tensor * t) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_rank_reduce((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), t);
}

// per-pass timer / A/B switch hooks for the meta backend (pass-timer.cu)
static void ggml_backend_cuda_lru_pass(ggml_backend_t backend, int k) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_lru_stash_pass(*ctx, k);
}

static void ggml_backend_cuda_pass_mark(ggml_backend_t backend, int k) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_pass_mark(ctx->device, ctx->stream(), k);
}

// p100-series token split: in-place AllGather of a token-row-split tensor (t = the device's full region; byte ranges in it)
static bool ggml_backend_cuda_ar_rank_can_ag(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_rank_gather_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static void ggml_backend_cuda_ar_rank_run_ag(void * c, int rank, ggml_backend_t backend, ggml_tensor * t,
                                             size_t own_off, size_t own_bytes, size_t peer_off, size_t peer_bytes) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_rank_gather((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), (char *) t->data, own_off, own_bytes, peer_off, peer_bytes);
}

// p100-series token split stage 2: ReduceScatter by element ranges of t
static bool ggml_backend_cuda_ar_rank_can_rs(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_rank_rs_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static void ggml_backend_cuda_ar_rank_run_rs(void * c, int rank, ggml_backend_t backend, ggml_tensor * t,
                                             int64_t own_off, int64_t own_n, int64_t peer_off, int64_t peer_n) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_rank_reduce_scatter((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), t, own_off, own_n, peer_off, peer_n);
}

// p100-series overlapped exchange (ar-rank.cu)
static bool ggml_backend_cuda_ar_ce_can(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_ce_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static bool ggml_backend_cuda_ar_ce_prepare(void * c, int64_t max_elems) {
    return ggml_cuda_ar_ce_prepare((ggml_cuda_ar_rank_ctx *) c, max_elems);
}

static void ggml_backend_cuda_ar_ce_send(void * c, int rank, ggml_backend_t backend, int kind, float * x, int64_t n) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_ce_send((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), kind, x, n);
}

static void ggml_backend_cuda_ar_ce_recv(void * c, int rank, ggml_backend_t backend, int kind, float * x, int64_t n) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_ce_recv((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), kind, x, n);
}

static bool ggml_backend_cuda_ar_rank_can_norm(void * c, const ggml_tensor * t) {
    return ggml_cuda_ar_rank_norm_eligible((const ggml_cuda_ar_rank_ctx *) c, t);
}

static void ggml_backend_cuda_ar_rank_run_norm(void * c, int rank, ggml_backend_t backend, ggml_tensor * t, const float * res, float * x_out,
                                               const float * w, const float * add2, float * y, float eps) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_rank_norm_args a;
    a.res = res; a.x_out = x_out; a.w = w; a.add2 = add2; a.y = y; a.eps = eps;
    ggml_cuda_ar_rank_reduce_norm((ggml_cuda_ar_rank_ctx *) c, rank, ctx->stream(), t, a);
}

// p100-series (phase LND): free what large batches grew in a context (device idle, between graphs)
static void ggml_cuda_ctx_trim(ggml_backend_cuda_context & ctx) {
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_tile_mm_cache_free(ctx);
    if (ctx.cublas_f16_cache != nullptr) {
        cublas_f16_cache * c = (cublas_f16_cache *) ctx.cublas_f16_cache;
        for (cublas_f16_entry & e : c->e) {
            if (e.buf) {
                CUDA_CHECK(cudaFree(e.buf));
            }
        }
        delete c;
        ctx.cublas_f16_cache = nullptr;
    }
    for (int k = 0; k < 2; ++k) {
        if (ctx.cublas_defer_buf[k] != nullptr) {
            CUDA_CHECK(cudaFree(ctx.cublas_defer_buf[k]));
            ctx.cublas_defer_buf[k] = nullptr;
            ctx.cublas_defer_cap[k] = 0;
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        if (ctx.mmvq_q8_1_ptr[i] != nullptr) {
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaFree(ctx.mmvq_q8_1_ptr[i]));
            ctx.mmvq_q8_1_ptr[i] = nullptr;
            ctx.mmvq_q8_1_cap[i] = 0;
        }
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            ctx.pools[i][j].reset();
        }
    }
    ggml_cuda_set_device(ctx.device);
}

static void ggml_cuda_lend_sync_all() {
    for (int id = 0; id < ggml_cuda_info().device_count; ++id) {
        ggml_cuda_set_device(id);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// lend = 1: park the lendable pools and release their VRAM; 0: trim every context, take the VRAM back, restore. All devices
// must be idle apart from work this call waits for (llama_context synchronizes its scheduler first). Returns false when the
// loan cannot be returned (VRAM taken by something else) -- the pools then stay lent and the caller must not decide.
static bool ggml_backend_cuda_lend(int lend) {
#if defined(GGML_USE_VMM)
    static const bool lend_log = [] { const char * e = getenv("GGML_CUDA_LEND_LOG"); return e != nullptr && atoi(e) != 0; }();
    using lclock = std::chrono::steady_clock;
    const auto lt0 = lclock::now();
    auto lms = [&](lclock::time_point a, lclock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::lock_guard<std::mutex> lock(ggml_cuda_lend_mtx);
    ggml_cuda_lend_sync_all();
    const auto lt1 = lclock::now();
    static cudaStream_t streams[GGML_CUDA_MAX_DEVICES] = {};
    auto stream_of = [&](int dev) {
        if (streams[dev] == nullptr) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[dev], cudaStreamNonBlocking));
        }
        return streams[dev];
    };
    if (lend) {
        for (ggml_cuda_lend_entry & e : ggml_cuda_lend_entries) {   // devices copy in parallel, one stream each
            if (!e.lent) {
                ggml_cuda_set_device(e.device);
                CUDA_CHECK(cudaMemcpyAsync(e.park, (const void *) e.ptr, e.size, cudaMemcpyDeviceToHost, stream_of(e.device)));
            }
        }
        ggml_cuda_lend_sync_all();
        const auto lt2 = lclock::now();
        size_t bytes = 0;
        for (ggml_cuda_lend_entry & e : ggml_cuda_lend_entries) {
            if (!e.lent) {
                ggml_cuda_set_device(e.device);
                CU_CHECK(cuMemUnmap(e.ptr, e.map_size));
                e.lent = true;
                ggml_cuda_lend_n_lent++;
                bytes += e.map_size;
            }
        }
        if (lend_log) {
            size_t fr[GGML_CUDA_MAX_DEVICES] = {}, tot = 0;
            for (int id = 0; id < ggml_cuda_info().device_count; ++id) {
                ggml_cuda_set_device(id);
                cudaMemGetInfo(&fr[id], &tot);
            }
            GGML_LOG_WARN("lend: %.0f MiB (all devices): sync %.1f ms, park %.1f ms, unmap %.1f ms; free MiB %.0f / %.0f\n",
                          bytes / 1048576.0, lms(lt0, lt1), lms(lt1, lt2), lms(lt2, lclock::now()), fr[0] / 1048576.0, fr[1] / 1048576.0);
        }
        return true;
    }
    size_t fr0[GGML_CUDA_MAX_DEVICES] = {};
    if (lend_log) {
        size_t tot = 0;
        for (int id = 0; id < ggml_cuda_info().device_count; ++id) {
            ggml_cuda_set_device(id);
            cudaMemGetInfo(&fr0[id], &tot);
        }
    }
    {
        std::lock_guard<std::mutex> rl(ggml_cuda_ctx_reg_mtx);
        for (ggml_backend_cuda_context * c : ggml_cuda_ctx_reg) {
            ggml_cuda_ctx_trim(*c);
        }
    }
    const auto lt2 = lclock::now();
    size_t fr1[GGML_CUDA_MAX_DEVICES] = {};
    if (lend_log) {
        size_t tot = 0;
        for (int id = 0; id < ggml_cuda_info().device_count; ++id) {
            ggml_cuda_set_device(id);
            cudaMemGetInfo(&fr1[id], &tot);
        }
    }
    bool ok = true;
    for (ggml_cuda_lend_entry & e : ggml_cuda_lend_entries) {
        if (!e.lent) {
            continue;
        }
        ggml_cuda_set_device(e.device);
        if (!ggml_cuda_lend_map(e)) {
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            GGML_LOG_ERROR("%s: cannot take back %.2f MiB of lent expert-pool VRAM on device %d (free %.2f MiB)\n", __func__,
                           e.map_size / 1048576.0, e.device, fr / 1048576.0);
            ok = false;
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync((void *) e.ptr, e.park, e.size, cudaMemcpyHostToDevice, stream_of(e.device)));
        e.lent = false;
        ggml_cuda_lend_n_lent--;
    }
    const auto lt3 = lclock::now();
    ggml_cuda_lend_sync_all();
    if (lend_log) {
        GGML_LOG_WARN("return: sync %.1f ms, trim %.1f ms (free MiB %.0f / %.0f -> %.0f / %.0f), map %.1f ms, restore %.1f ms\n",
                      lms(lt0, lt1), lms(lt1, lt2), fr0[0] / 1048576.0, fr0[1] / 1048576.0, fr1[0] / 1048576.0, fr1[1] / 1048576.0,
                      lms(lt2, lt3), lms(lt3, lclock::now()));
    }
    return ok;
#else
    GGML_UNUSED(lend);
    return false;
#endif // defined(GGML_USE_VMM)
}

// set around the allocation of the lendable pools (same thread); returns false if this build cannot lend (no VMM)
static bool ggml_backend_cuda_lend_alloc(int on) {
#if defined(GGML_USE_VMM)
    ggml_cuda_lend_alloc_on.store(on);
    return true;
#else
    GGML_UNUSED(on);
    return false;
#endif
}

// lendable bytes per device (registered allocations)
static size_t ggml_backend_cuda_lend_bytes(int device) {
    std::lock_guard<std::mutex> lock(ggml_cuda_lend_mtx);
    size_t n = 0;
    for (const ggml_cuda_lend_entry & e : ggml_cuda_lend_entries) {
        if (e.device == device) {
            n += e.map_size;
        }
    }
    return n;
}

