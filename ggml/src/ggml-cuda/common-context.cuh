#pragma once

#include "common.cuh"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000 || defined(GGML_USE_HGGC)

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present
    int driver_version;         // can be older than CUDART_VERSION; 0 with HIP and MUSA
    int runtime_version;        // 0 with HIP and MUSA

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// p100-series LRU victim stash (exclusive cache, GGML_CUDA_LRU_STASH=<MiB>): ring control block in device memory
struct lru_stash_ctl {
    uint32_t counter;      // entries allocated by the decides (monotonic; ring slot = entry % cap)
    uint32_t flushed;      // entries written back to the host slots (set by the last block of a flush)
    uint32_t snap;         // entries whose fills have completed (every decide and the end of a pass write it)
    uint32_t done;         // flush last-block counter
    uint32_t a, b;         // range of the next flush (latched on the flush stream)
    uint32_t cap;          // ring entries (0 = no ring yet)
    uint32_t pad;
    uint32_t last[1024];   // per LRU layer index: its newest entry + 1 (0 = none)
};
// one ring entry: where each of the (up to 3) slices of the victim goes; bytes 0 = nothing to write
struct lru_stash_rec {
    char *   dst[3];
    uint32_t off[3];
    uint32_t bytes[3];
};
// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

struct ggml_backend_cuda_context {
    // advanced on every graph_compute: lets the GP100 fp16 MMVQ path (mmvq-gp100.cu, from qr0n/p100-llama-cpp 0007)
    // reuse an activation conversion only within one graph evaluation
    uint64_t graph_epoch = 0;

    // p100-series: per-context activation caches of mmvq-h1.cu / mmvq-f16.cu (owned there; were global maps keyed by the context,
    // which two dispatch threads -- one per device -- would race on)
    void * mmvq_h1_cache  = nullptr;
    void * mmvq_f16_cache = nullptr;

    // p100-series (phase CVT): the cuBLAS fp16 path's src1 conversions, reused within one graph evaluation (ggml-cuda.cu), and
    // matmul outputs whose fp16 -> f32 conversion a fused consumer takes over (gate / up -> SWIGLU): while cublas_defer[k] is set,
    // a cuBLAS fp16 GEMM producing that tensor leaves its fp16 result in cublas_defer_buf[k] and sets cublas_deferred[k]
    void *              cublas_f16_cache      = nullptr;
    void *              tile_mm_cache         = nullptr;   // tile-mm.cu: prepared activations (+ MUL_MAT_ID routing), per graph_epoch
    void *              input_batch           = nullptr;   // p100-series: staged host-input batch (ggml_cuda_ib, ggml-cuda.cu)
    const ggml_tensor * cublas_defer[2]       = { nullptr, nullptr };
    void *              cublas_defer_buf[2]   = { nullptr, nullptr };
    size_t              cublas_defer_cap[2]   = { 0, 0 };
    bool                cublas_deferred[2]    = { false, false };

    // p100-series: nodes a fusion already computed out of order (e.g. a SET_ROWS a few nodes after the norm that wrote its rows);
    // the graph loop skips them. Cleared at the start of every graph evaluation.
    const ggml_tensor * fuse_skip[8] = { nullptr };
    int n_fuse_skip = 0;

    // p100-series: the FLASH_ATTN_EXT node whose combine kernel should also write the h1 prep (mmvq-h1.cu, launch_fattn)
    const ggml_tensor * fa_h1_dst = nullptr;

    // p100-series: GLU node whose launch was skipped because the h1s matvec reading it computes it (mmvq-h1.cu)
    const ggml_tensor * h1s_glu = nullptr;

    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;
    cudaStream_t hw_copy_stream = nullptr; // p100-series (P3): async host-weight prefetch stream
    cudaEvent_t  hw_free_event  = nullptr;
    cudaEvent_t  hw_ready_event = nullptr;
    bool         hw_prefetch_pending = false;

    // p100-series (LP_PREFETCH): double-buffered async HtoD DMA stream for LLAMA_NC_LAYER_PREFILL
    cudaStream_t lp_copy_stream   = nullptr;
    cudaEvent_t  lp_free_ev[2]    = {};
    cudaEvent_t  lp_ready_ev[2]   = {};

    // p100-series LRU fill overlap (GGML_CUDA_LRU_OVERLAP=1): the decode fill runs on a high-priority side stream; the expert
    // matvec computes the resident entries first, waits for lru_ovl_fill_event, then the filled ones
    cudaStream_t lru_ovl_stream = nullptr;
    cudaEvent_t  lru_ovl_dec_event = nullptr;
    cudaEvent_t  lru_ovl_fill_event = nullptr;
    cudaEvent_t  lru_ovl_pool_event[3] = {};
    bool         lru_ovl_pool_joined[3] = {};
    bool         lru_ovl_per_pool = false;
    bool         lru_ovl_active = false;
    const int32_t * lru_ovl_fill = nullptr;
    int          lru_ovl_nslot = 0;
    int          lru_ovl_npools = 0;
    const char * lru_ovl_pool[3] = {};
    size_t       lru_ovl_pool_bytes[3] = {};

    // p100-series: LRU_ASSEMBLE runs on a side stream (prefill copy/compute overlap); the side stream first waits for the main
    // stream's position (the allocator may reuse memory of earlier nodes), a consumer waits for the assembly's event. Pending
    // assemblies are drained into the main stream at the end of every graph evaluation.
    static constexpr int LRU_MAX_PENDING = 16;
    cudaStream_t lru_stream = nullptr;
    cudaEvent_t  lru_fork_event = nullptr;
    cudaEvent_t  lru_events[LRU_MAX_PENDING] = {};
    const ggml_tensor * lru_pending[LRU_MAX_PENDING] = {};   // nullptr = slot free
    int n_lru_pending = 0;
    // host mirrors of LRU states for the copy-engine assembly (ggml_cuda_lru_mirror in ggml-cuda.cu)
    void * lru_mirror = nullptr;
    // exclusive LRU: a fill saves its victims to a VRAM staging buffer, a side-stream kernel writes them back to the host slots
    // while the matmuls run; the next fill (and any host-slot reader) waits for lru_wb_event
    void *       lru_staging = nullptr;
    size_t       lru_staging_size = 0;
    cudaStream_t lru_wb_stream = nullptr;
    cudaEvent_t  lru_wb_event = nullptr;
    cudaEvent_t  lru_fill_event = nullptr;
    bool         lru_wb_pending = false;
    // exclusive LRU with disk refill: last-block counter of the fill kernel (device memory, reset by the last block)
    unsigned int * lru_counter = nullptr;
    // p100-series LRU victim stash (GGML_CUDA_LRU_STASH=<MiB>, exclusive cache): a decode fill parks each victim in a VRAM ring
    // instead of writing it back over PCIe inside the fill; small flush kernels on lru_wb_stream drain the ring every few fill
    // calls and at the end of the pass (meta backend hook); a decide only waits until its own layer's earlier victims have landed
    lru_stash_ctl * lru_stash_ctl = nullptr;   // device memory
    lru_stash_rec * lru_stash_rec = nullptr;   // device memory, cap entries
    char *       lru_stash = nullptr;          // cap x lru_stash_stride bytes
    size_t       lru_stash_stride = 0;         // bytes per entry (the largest fill seen when the ring was sized)
    size_t       lru_stash_need = 0;           // largest fill seen so far
    uint32_t     lru_stash_cap = 0;
    bool         lru_stash_armed = false;      // inside a meta pass: decides may allocate entries
    bool         lru_stash_dirty = false;      // entries allocated since the last flush
    bool         lru_stash_flushed = false;    // a flush has been issued (host-slot readers wait for lru_stash_event)
    int          lru_stash_calls = 0;          // fill calls since the last flush
    cudaEvent_t  lru_stash_main_event = nullptr;
    cudaEvent_t  lru_stash_event = nullptr;
    // copy-engine flush (GGML_CUDA_LRU_STASH_CE=1): records + snapshot in mapped pinned memory, the host issues the write-back
    // copies at the next pass once this one has completed
    uint32_t *   lru_stash_hsnap = nullptr;
    uint32_t     lru_stash_hflushed = 0;       // entries covered by issued copy-engine flushes
    bool         lru_stash_ce_pending = false;
    cudaEvent_t  lru_stash_ce_event = nullptr;
    void *       lru_stash_worker = nullptr;   // ggml_cuda_stash_worker (ggml-cuda.cu): issues the copies off the host's critical path

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from first_node_ptr to cuda_graph - allows multiple graphs per context
    // when the computation is split across CPU/GPU (e.g., with --n-cpu-moe)
    std::unordered_map<const void *, std::unique_ptr<ggml_cuda_graph>> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const void * first_node_ptr, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    // Cache of the q8_1-quantized activation used by mul_mat_vec_q. Several matmuls in a
    // transformer block share one activation -- q/k/v read the same normed input, gate/up read
    // another -- and it was being re-quantized once per matmul (quantize_q8_1 was called exactly
    // as many times as mul_mat_vec_q). Keyed on the src1 *node* pointer, which ggml computes
    // once per graph evaluation so its contents are fixed, plus everything the quantization
    // depends on. Invalidated at the start of every graph compute, because node pointers are
    // reused across evaluations with new data.
    // Per device: one context serves every device it was given work for.
    const ggml_tensor * mmvq_q8_1_src1[GGML_CUDA_MAX_DEVICES] = { nullptr };
    const void *        mmvq_q8_1_data[GGML_CUDA_MAX_DEVICES] = { nullptr };
    ggml_type           mmvq_q8_1_type[GGML_CUDA_MAX_DEVICES];
    size_t              mmvq_q8_1_need[GGML_CUDA_MAX_DEVICES] = { 0 };
    void *              mmvq_q8_1_ptr [GGML_CUDA_MAX_DEVICES] = { nullptr };
    size_t              mmvq_q8_1_cap [GGML_CUDA_MAX_DEVICES] = { 0 };

    void mmvq_q8_1_invalidate() {
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            mmvq_q8_1_src1[i] = nullptr;
            mmvq_q8_1_data[i] = nullptr;
            mmvq_q8_1_type[i] = GGML_TYPE_COUNT;
        }
    }

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle() {
        if (cublas_handles[device][curr_stream_no] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[device][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[device][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[device][curr_stream_no], stream()));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[device] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[device] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[device].cc;
                cublas_workspace_sizes[device] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][curr_stream_no], cublas_workspaces[device][curr_stream_no], cublas_workspace_sizes[device]));
#endif
        }
        return cublas_handles[device][curr_stream_no];
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
