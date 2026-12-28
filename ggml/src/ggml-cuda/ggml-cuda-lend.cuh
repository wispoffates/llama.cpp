// Extracted from ggml-cuda.cu (p100-series)
// p100-series (phase LND): lendable VRAM for the MoE expert-cache pools (llama_moe_lru, LLAMA_MOE_LRU_LEND_MIB). While
// ggml_backend_cuda_lend_alloc(1) is set, CUDA buffers are VMM allocations with a fixed virtual range plus a pinned host
// "parking" copy of the same size. ggml_backend_cuda_lend(1) (devices idle) parks their contents and unmaps the physical
// memory, so a large prompt batch can use it for its compute buffers and caches; the expert assembly then reads the lent pools
// from the parking copy (same bytes). ggml_backend_cuda_lend(0) frees the caches big batches grew (tile prep, cuBLAS fp16,
// q8_1 scratch, the memory pools), maps the physical memory back at the same addresses and restores the contents: the pools
// and every pointer to them are exactly as before the loan.
struct ggml_cuda_lend_entry {
    int         device   = -1;
    int         physical = -1;
    int         group    = 1;   // 1 = llama_moe_lru, 2 = mmproj/mtmd
    CUdeviceptr ptr      = 0;
    size_t      size     = 0;   // buffer bytes
    size_t      map_size = 0;   // rounded to the VMM granularity
    void *      park     = nullptr;
    bool        no_park  = false;
    bool        lent     = false;
};
static std::mutex                        ggml_cuda_lend_mtx;
static std::vector<ggml_cuda_lend_entry> ggml_cuda_lend_entries;
static std::atomic<int>                  ggml_cuda_lend_alloc_on{0};
static std::atomic<int>                  ggml_cuda_lend_n_lent{0};
// every live CUDA backend context (the unlend frees what big batches grew in each of them)
static std::mutex                               ggml_cuda_ctx_reg_mtx;
static std::vector<ggml_backend_cuda_context *> ggml_cuda_ctx_reg;

// the expert assembly's pool source: the parking copy while the pool is lent
static const void * ggml_cuda_lend_redirect(const void * p, bool * lent = nullptr) {
    if (lent) {
        *lent = false;
    }
    if (ggml_cuda_lend_n_lent.load(std::memory_order_acquire) == 0) {
        return p;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_lend_mtx);
    for (const ggml_cuda_lend_entry & e : ggml_cuda_lend_entries) {
        const char * b = (const char *) e.ptr;
        if (e.lent && (const char *) p >= b && (const char *) p < b + e.size) {
            if (lent) {
                *lent = true;
            }
            return e.park ? (const char *) e.park + ((const char *) p - b) : nullptr;
        }
    }
    return p;
}

#if defined(GGML_USE_VMM)
static void ggml_cuda_lend_set_access(CUdeviceptr p, size_t sz, int physical_device) {
    std::vector<CUmemAccessDesc> descs;
    const int device_count = ggml_cuda_info().device_count;
    bool seen[GGML_CUDA_MAX_DEVICES] = {};
    for (int id = 0; id < device_count; ++id) {
        const int idp = ggml_cuda_get_physical_device(id);
        if (seen[idp]) {
            continue;
        }
        if (idp != physical_device) {
            int can = 0;
            if (!ggml_cuda_p2p_enabled() || cudaDeviceCanAccessPeer(&can, idp, physical_device) != cudaSuccess || !can) {
                continue;
            }
        }
        seen[idp] = true;
        CUmemAccessDesc a = {};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id   = idp;
        a.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        descs.push_back(a);
    }
    CU_CHECK(cuMemSetAccess(p, sz, descs.data(), descs.size()));
}

static bool ggml_cuda_lend_map(ggml_cuda_lend_entry & e) {
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = e.physical;
    CUmemGenericAllocationHandle h;
    if (cuMemCreate(&h, e.map_size, &prop, 0) != CUDA_SUCCESS) {
        return false;
    }
    const CUresult r = cuMemMap(e.ptr, e.map_size, 0, h, 0);
    CU_CHECK(cuMemRelease(h));   // the mapping keeps the memory
    if (r != CUDA_SUCCESS) {
        return false;
    }
    ggml_cuda_lend_set_access(e.ptr, e.map_size, e.physical);
    return true;
}
#endif // defined(GGML_USE_VMM)

static cudaError_t ggml_cuda_lend_malloc(void ** ptr, size_t size, int device) {
#if defined(GGML_USE_VMM)
    if (!ggml_cuda_info().devices[device].vmm) {
        return cudaErrorNotSupported;
    }
    ggml_cuda_set_device(device);
    const size_t g = ggml_cuda_info().devices[device].vmm_granularity;
    ggml_cuda_lend_entry e;
    e.device   = device;
    e.physical = ggml_cuda_get_physical_device(device);
    e.group    = std::max(1, ggml_cuda_lend_alloc_on.load());
    e.size     = size;
    e.map_size = g * ((size + g - 1) / g);
    if (cuMemAddressReserve(&e.ptr, e.map_size, 0, 0, 0) != CUDA_SUCCESS) {
        return cudaErrorMemoryAllocation;
    }
    if (!ggml_cuda_lend_map(e)) {
        CU_CHECK(cuMemAddressFree(e.ptr, e.map_size));
        return cudaErrorMemoryAllocation;
    }
    static const bool lend_discard = [] {
        const char * ed = getenv("LLAMA_MOE_LRU_LEND_DISCARD");
        const char * ex = getenv("LLAMA_MOE_LRU_EXCLUSIVE");
        return ed != nullptr && atoi(ed) != 0 && !(ex != nullptr && atoi(ex) != 0);
    }();
    e.no_park = (e.group == 1 && lend_discard);
    if (!e.no_park && cudaMallocHost(&e.park, e.size) != cudaSuccess) {
        (void) cudaGetLastError();
        CU_CHECK(cuMemUnmap(e.ptr, e.map_size));
        CU_CHECK(cuMemAddressFree(e.ptr, e.map_size));
        return cudaErrorMemoryAllocation;
    }
    *ptr = (void *) e.ptr;
    std::lock_guard<std::mutex> lock(ggml_cuda_lend_mtx);
    ggml_cuda_lend_entries.push_back(e);
    return cudaSuccess;
#else
    GGML_UNUSED(ptr); GGML_UNUSED(size); GGML_UNUSED(device);
    return cudaErrorNotSupported;
#endif // defined(GGML_USE_VMM)
}

// true if ptr was a lendable allocation (now freed)
static bool ggml_cuda_lend_free(void * ptr) {
#if defined(GGML_USE_VMM)
    std::lock_guard<std::mutex> lock(ggml_cuda_lend_mtx);
    for (size_t i = 0; i < ggml_cuda_lend_entries.size(); ++i) {
        ggml_cuda_lend_entry & e = ggml_cuda_lend_entries[i];
        if ((void *) e.ptr == ptr) {
            ggml_cuda_set_device(e.device);
            if (!e.lent) {
                CU_CHECK(cuMemUnmap(e.ptr, e.map_size));
            } else {
                ggml_cuda_lend_n_lent--;
            }
            CU_CHECK(cuMemAddressFree(e.ptr, e.map_size));
            if (e.park) {
                CUDA_CHECK(cudaFreeHost(e.park));
            }
            ggml_cuda_lend_entries.erase(ggml_cuda_lend_entries.begin() + i);
            return true;
        }
    }
#else
    GGML_UNUSED(ptr);
#endif // defined(GGML_USE_VMM)
    return false;
}

