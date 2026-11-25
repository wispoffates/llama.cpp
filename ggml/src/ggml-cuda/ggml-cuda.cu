#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/ar-rank.cuh"
#include "ggml-cuda/pass-timer.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-f16.cuh"
#include "ggml-cuda/mmvq-h1.cuh"
#include "ggml-cuda/tile-mm.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// p100-series: the current CUDA device of this thread, as last set through ggml_cuda_set_device (-1 = unknown, ask the
// runtime). Saves a cudaGetDevice per op on the host-bound decode path (perf 10-05: get/set device ~4 % of the main thread).
// Raw cudaSetDevice calls (ggml_cuda_init) reset it to -1.
static thread_local int ggml_cuda_cur_device = -1;

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    if (ggml_cuda_cur_device < 0) {
        CUDA_CHECK(cudaGetDevice(&ggml_cuda_cur_device));
    }

    if (physical_device == ggml_cuda_cur_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
    ggml_cuda_cur_device = physical_device;
}

int ggml_cuda_get_device() {
    if (ggml_cuda_cur_device < 0) {
        CUDA_CHECK(cudaGetDevice(&ggml_cuda_cur_device));
    }
    return ggml_cuda_cur_device;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    ggml_cuda_cur_device = -1; // raw cudaSetDevice calls above
    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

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
    CUdeviceptr ptr      = 0;
    size_t      size     = 0;   // buffer bytes
    size_t      map_size = 0;   // rounded to the VMM granularity
    void *      park     = nullptr;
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
            return (const char *) e.park + ((const char *) p - b);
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
    e.size     = size;
    e.map_size = g * ((size + g - 1) / g);
    if (cuMemAddressReserve(&e.ptr, e.map_size, 0, 0, 0) != CUDA_SUCCESS) {
        return cudaErrorMemoryAllocation;
    }
    if (!ggml_cuda_lend_map(e)) {
        CU_CHECK(cuMemAddressFree(e.ptr, e.map_size));
        return cudaErrorMemoryAllocation;
    }
    if (cudaMallocHost(&e.park, e.size) != cudaSuccess) {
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
            CUDA_CHECK(cudaFreeHost(e.park));
            ggml_cuda_lend_entries.erase(ggml_cuda_lend_entries.begin() + i);
            return true;
        }
    }
#else
    GGML_UNUSED(ptr);
#endif // defined(GGML_USE_VMM)
    return false;
}

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {
    mmvq_q8_1_invalidate();
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    // p100-series: no PDL below Hopper -- answer before the global mutex + hash lookup below, which every kernel launch through
    // ggml_cuda_kernel_launch paid (~5 % of the decode host thread on the P100s) and which dispatch threads would contend on
    if (ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return false;
    }

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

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

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_ctx_reg_mtx);
        ggml_cuda_ctx_reg.erase(std::remove(ggml_cuda_ctx_reg.begin(), ggml_cuda_ctx_reg.end(), this), ggml_cuda_ctx_reg.end());
    }
    ggml_cuda_lru_stash_worker_stop(*this);
    delete (ggml_cuda_lru_mirror *) lru_mirror;
    if (lru_wb_stream != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(lru_wb_stream));
        CUDA_CHECK(cudaStreamDestroy(lru_wb_stream));
        CUDA_CHECK(cudaEventDestroy(lru_wb_event));
        CUDA_CHECK(cudaEventDestroy(lru_fill_event));
    }
    if (lru_staging != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(lru_staging));
    }
    if (lru_stash_ctl != nullptr) {   // the flushes ran on lru_wb_stream (synchronized above)
        ggml_cuda_set_device(device);
        if (lru_stash_ce_pending) {    // copy-engine mode: the last pass's victims are still in the ring
            ggml_cuda_lru_stash_flush_ce(*this);
            CUDA_CHECK(cudaStreamSynchronize(lru_wb_stream));
        }
        CUDA_CHECK(cudaFree(lru_stash_ctl));
        if (lru_stash_rec != nullptr) {
            if (lru_stash_hsnap != nullptr) {
                CUDA_CHECK(cudaFreeHost(lru_stash_rec));
            } else {
                CUDA_CHECK(cudaFree(lru_stash_rec));
            }
            CUDA_CHECK(cudaFree(lru_stash));
        }
        if (lru_stash_hsnap != nullptr) {
            CUDA_CHECK(cudaFreeHost(lru_stash_hsnap));
            CUDA_CHECK(cudaEventDestroy(lru_stash_ce_event));
        }
        CUDA_CHECK(cudaEventDestroy(lru_stash_main_event));
        CUDA_CHECK(cudaEventDestroy(lru_stash_event));
    }
    if (lru_counter != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(lru_counter));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        if (mmvq_q8_1_ptr[i] != nullptr) {
            ggml_cuda_set_device(i);
            CUDA_CHECK(cudaFree(mmvq_q8_1_ptr[i]));
            mmvq_q8_1_ptr[i] = nullptr;
        }
    }

    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (lru_stream != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(lru_stream));
        CUDA_CHECK(cudaStreamDestroy(lru_stream));
        CUDA_CHECK(cudaEventDestroy(lru_fork_event));
        for (int i = 0; i < LRU_MAX_PENDING; ++i) {
            CUDA_CHECK(cudaEventDestroy(lru_events[i]));
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        if (!ggml_cuda_lend_free(dev_ptr)) {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && tensor->data != nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

// Copy batching for host <-> device state transfers (llama checkpoint save / restore): while a batch is open on this thread, the
// buffer get/set calls below issue their copy on cudaStreamPerThread and only record the device; closing the batch synchronizes
// each recorded device once. With a pinned host side the copies of both GPUs (and of all the state tensors) overlap instead of
// one synchronized copy per tensor per device. Only for callers that keep the host memory alive until the batch is closed.
static thread_local bool     ggml_cuda_copy_batch_open    = false;
static thread_local uint64_t ggml_cuda_copy_batch_devices = 0;

static void ggml_cuda_copy_sync_or_defer(int device) {
    if (ggml_cuda_copy_batch_open && device < 64) {
        ggml_cuda_copy_batch_devices |= (uint64_t) 1 << device;
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

void ggml_backend_cuda_copy_batch(bool begin) {
    if (begin) {
        ggml_cuda_copy_batch_open    = true;
        ggml_cuda_copy_batch_devices = 0;
        return;
    }
    ggml_cuda_copy_batch_open = false;
    for (int dev = 0; dev < 64 && ggml_cuda_copy_batch_devices != 0; ++dev) {
        if (ggml_cuda_copy_batch_devices & ((uint64_t) 1 << dev)) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            ggml_cuda_copy_batch_devices &= ~((uint64_t) 1 << dev);
        }
    }
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    ggml_cuda_copy_sync_or_defer(ctx->device);
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    ggml_cuda_copy_sync_or_defer(ctx->device);
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    ggml_cuda_copy_sync_or_defer(ctx->device);
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    ggml_cuda_copy_sync_or_defer(ctx->device);
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    ggml_cuda_copy_sync_or_defer(ctx->device);
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    ggml_cuda_copy_sync_or_defer(ctx->device);
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = cudaErrorNotSupported;
    if (ggml_cuda_lend_alloc_on.load() && size > 0) {   // p100-series (phase LND): lendable expert-pool memory
        err = ggml_cuda_lend_malloc(&dev_ptr, size, buft_ctx->device);
        if (err != cudaSuccess) {
            GGML_LOG_WARN("%s: lendable allocation of %.2f MiB on device %d failed (%s), using cudaMalloc\n", __func__,
                          size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        }
    }
    if (err != cudaSuccess) {
        err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    }
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 600
        // The Pascal mul_mat_vec_q staging reads whole 16-byte units, rounding each block run
        // up: up to 15 bytes past the last block of the last row. Those bytes are never used,
        // but when ne0 is already a multiple of MATRIX_ROW_PADDING (5120 and 8704 both are)
        // nothing above adds slack, so the read can leave the allocation. Same gate as the
        // staging code in mmvq.cu. Costs 16 bytes per quantized tensor; zero-filled by
        // ggml_backend_cuda_buffer_init_tensor like the rest of the padding.
        size += 16;
#endif
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

// one warp: hits are looked up in parallel, misses are handled in order (each eviction depends on the previous one) with the
// least-recently-used slot found by a warp argmin (lowest slot on ties, as a sequential scan would pick). The state update is
// deterministic. ids may be a strided view (nb[1] != n_used*4), so every read goes through the row stride
static __device__ unsigned long long lru_tail_skipped = 0, lru_tail_filled = 0, lru_tail_calls = 0;   // GGML_CUDA_LRU_TAIL_STATS

static __global__ void k_lru_decide(
        const int32_t * __restrict__ ids, int32_t * slot_ids,   // no __restrict__: lanes read what lane 0 wrote
        int32_t * state, int32_t * fill_list,
        int n_used, int n_tokens, int n_expert, int n_slot, int ids_stride, int exclusive,
        ggml_lru_ctrl * ctrl, int layer, int log_dev, int log_dev_index, int remap,
        int tail, int32_t * keep, int tail_stats, unsigned long long * pass_fills,
        lru_stash_ctl * stash, int stash_alloc) {
    const int lane = threadIdx.x;
    int32_t * owner    = state;                     // expert -> slot
    int32_t * slot_of  = state + n_expert;          // slot -> expert
    int32_t * last_use = state + n_expert + n_slot; // tick of the last use per slot
    int32_t * hslot    = state + n_expert + 2 * n_slot + 3; // exclusive: expert -> host slot, -1 while in a pool
    int32_t * hexpert  = state + 2 * n_expert + 2 * n_slot + 4; // exclusive: host slot -> expert
    const int32_t t0   = state[n_expert + 2 * n_slot];
    const int n_total = n_used * n_tokens;

    if (remap) {   // exclusive, large batch: ids in the assembled [pool slots | host slots] layout, state untouched
        for (int i = lane; i < n_total; i += WARP_SIZE) {
            const int32_t e = ids[(i / n_used) * ids_stride + i % n_used];
            slot_ids[i] = (e < 0 || e >= n_expert) ? e : (owner[e] >= 0 ? owner[e] : n_slot + hslot[e]);
        }
        return;
    }

    if (stash != nullptr) {
        // victim stash: every fill launched before this kernel has completed -> the flushes may take its entries; this layer's
        // host slots must hold what the state says before a fill reads them -> wait until its newest entry has been written back
        // (normally a pass ago; the flush for it was issued before this kernel, so it can always run)
        if (lane == 0) {
            volatile lru_stash_ctl * vs = stash;
            vs->snap = vs->counter;
            const uint32_t need = layer < 1024 ? vs->last[layer] : 0;
            if (need != 0) {
                while ((int32_t) (vs->flushed - need) < 0) {
                }
            }
        }
        __syncwarp();
    }

    for (int i = lane; i < n_total; i += WARP_SIZE) {
        const int32_t e = ids[(i / n_used) * ids_stride + i % n_used];
        if (keep) keep[i] = 1;
        if (e < 0 || e >= n_expert) continue;
        const int32_t s = owner[e];
        slot_ids[i] = s;
        if (s >= 0) last_use[s] = t0;
    }
    __syncwarp();

    int n_fill = 0;
    int n_skip = 0;
    for (int i = 0; i < n_total; i++) {
        if (slot_ids[i] >= 0) continue;
        const int32_t e = ids[(i / n_used) * ids_stride + i % n_used];
        if (e < 0 || e >= n_expert) continue;
        const int32_t own = owner[e];
        if (own >= 0) {                              // a duplicate of an expert filled earlier in this batch
            if (lane == 0) slot_ids[i] = own;
            __syncwarp();
            continue;
        }
        if (tail > 0) {
            // p100-series route-tail skip (Strata's rule): a missing expert that every entry of the batch ranks >= tail is neither
            // filled nor computed; its entries read the token's rank-0 slot (resolved earlier in this loop) with keep = 0
            bool tail_only = true;
            for (int j = lane; j < n_total; j += WARP_SIZE) {
                if (ids[(j / n_used) * ids_stride + j % n_used] == e && j % n_used < tail) tail_only = false;
            }
            tail_only = __all_sync(0xffffffff, tail_only);
            if (tail_only) {
                if (lane == 0) {
                    // the entry must read an owned slot (finite data; weight 0) that is NOT already in this token's row: duplicate ids
                    // in a row break the multi-token MUL_MAT_ID ids helper (RTD: illegal address in tile_mm_id with the rank-0 slot).
                    // Refreshing its recency keeps a later fill of this batch from evicting it into another duplicate.
                    const int base = (i / n_used) * n_used;
                    int c = -1;
                    for (int m = 0; m < n_slot && c < 0; ++m) {
                        const int cand = (slot_ids[base] + 1 + m) % n_slot;
                        if (slot_of[cand] < 0) continue;
                        bool used = false;
                        for (int q = 0; q < n_used; ++q) {
                            if (slot_ids[base + q] == cand) { used = true; break; }
                        }
                        if (!used) c = cand;
                    }
                    if (c < 0) c = slot_ids[base];   // unreachable with n_slot > n_used owned slots
                    last_use[c] = t0;
                    slot_ids[i] = c;
                    keep[i] = 0;
                }
                n_skip++;
                __syncwarp();
                continue;
            }
        }
        int32_t bv = INT_MAX; int bs = n_slot;
        for (int s = lane; s < n_slot; s += WARP_SIZE) {
            const int32_t v = last_use[s];
            if (v < bv) { bv = v; bs = s; }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const int32_t ov = __shfl_down_sync(0xffffffff, bv, off);
            const int     os = __shfl_down_sync(0xffffffff, bs, off);
            if (ov < bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
        }
        const int best = __shfl_sync(0xffffffff, bs, 0);
        if (lane == 0) {
            const int32_t prev = slot_of[best];
            if (prev >= 0) owner[prev] = -1;
            // exclusive: the incoming expert's host slot receives the victim (the fill swaps the two)
            int32_t h = e;
            if (exclusive) {
                h = hslot[e];
                hslot[e] = -1;
                if (prev >= 0) { hslot[prev] = h; hexpert[h] = prev; }
                // disk refill: tell the host which slot the victim gets. Hybrid: when the host is behind (ring backlog >=
                // swap_backlog) this device writes the victim back itself (swap) instead of leaving it to the host
                if (ctrl != nullptr && prev >= 0) {
                    volatile uint32_t * lcount = ctrl->lcount + log_dev_index;  // this device's ring index (all layers)
                    const uint32_t idx = *lcount;
                    uint32_t tl = ctrl->tail;
                    while (idx - tl >= ctrl->cap) {         // ring full: wait for the refill thread
                        tl = ctrl->tail;
                    }
                    const int swap = (idx - tl) >= ctrl->swap_backlog;
                    ctrl->mode[(size_t) log_dev_index * ctrl->cap + idx % ctrl->cap] = swap;
                    if (log_dev) {
                        int32_t * en = ctrl->entries + 4 * (size_t) (idx % ctrl->cap);
                        en[0] = layer; en[1] = prev; en[2] = h; en[3] = t0;
                    }
                    __threadfence_system();
                    if (log_dev) {
                        ctrl->head = idx + 1;
                        __threadfence_system();
                    }
                    *lcount = idx + 1;
                    if (swap) {
                        h |= 1 << 30;                      // the fill swaps this entry
                    }
                }
                // victim stash: take a ring entry (none free -> the fill writes this victim back itself); host slot < 4096,
                // ring slot + 1 in bits 12..29
                if (stash_alloc && prev >= 0) {
                    volatile lru_stash_ctl * vs = stash;
                    const uint32_t k = vs->counter;
                    if (k - vs->flushed < vs->cap) {
                        vs->counter = k + 1;
                        vs->last[layer] = k + 1;
                        h |= (int32_t) ((k % vs->cap + 1) << 12);
                    }
                }
            }
            slot_of[best] = e;
            owner[e] = best;
            last_use[best] = t0;
            slot_ids[i] = best;
            fill_list[3 * n_fill + 0] = e;
            fill_list[3 * n_fill + 1] = best;
            fill_list[3 * n_fill + 2] = h;
        }
        n_fill++;
        __syncwarp();
    }
    if (lane == 0) {
        state[n_expert + 2 * n_slot] = t0 + 1;
        state[n_expert + 2 * n_slot + 1] += n_total;
        state[n_expert + 2 * n_slot + 2] += n_fill;
        fill_list[3 * n_slot] = n_fill;
        if (pass_fills != nullptr) {   // GGML_CUDA_PASS_TIMER: fills per pass
            atomicAdd(pass_fills, (unsigned long long) n_fill);
        }
        if (tail_stats) {   // GGML_CUDA_LRU_TAIL_STATS=1: cumulative skipped / filled entries (device 0, layer 0 calls)
            lru_tail_skipped += n_skip; lru_tail_filled += n_fill;
            if (log_dev && (++lru_tail_calls % 4096) == 0) {
                printf("LRU_TAIL calls=%llu skipped=%llu filled=%llu\n", lru_tail_calls, lru_tail_skipped, lru_tail_filled);
            }
        }
    }
}


// copy n_rows row slices of seg_bytes each (rstride apart in src, packed in dst) when the slices are not 16-byte aligned, e.g.
// the per-device half of a Q2_0 ffn_down row (640 values = 180 B -> 90 B per device). Byte-wide reads of pinned host memory
// become 32-byte PCIe requests (~1/4 of the bandwidth); instead every thread reads aligned 16-byte words covering the slices
// (words with no needed byte are skipped) and scatters the needed bytes into device memory. The words stay inside the source
// tensor's allocation: its base is 16-byte aligned and ggml pads tensor sizes.
static __device__ __forceinline__ void lru_copy_rows_unaligned(
        char * __restrict__ dst, const char * __restrict__ src, size_t n_rows, size_t seg, size_t rstride,
        size_t tid, size_t nthr) {
    if (rstride == seg) {                       // packed rows: one contiguous run
        seg = n_rows * seg; rstride = seg; n_rows = 1;
    }
    const uintptr_t a0   = (uintptr_t) src & ~(uintptr_t) 15;
    const int64_t   head = (int64_t) ((uintptr_t) src - a0);
    const int64_t   len  = (int64_t) ((n_rows - 1) * rstride + seg);
    const int64_t   n_w  = (head + len + 15) / 16;
    for (int64_t w = tid; w < n_w; w += nthr) {
        const int64_t p = 16 * w - head;        // offset of the word's first byte relative to src
        int64_t q0 = p < 0 ? 0 : p;
        int64_t row = q0 / (int64_t) rstride;
        int64_t col = q0 - row * (int64_t) rstride;
        if (col >= (int64_t) seg && col + (16 - (q0 - p)) <= (int64_t) rstride) {
            continue;                           // the word lies in the gap between two slices
        }
        const uint4 v = *(const uint4 *) (a0 + 16 * w);
        const uint8_t * b = (const uint8_t *) &v;
        for (int i = (int) (q0 - p); i < 16; i++) {
            const int64_t q = p + i;
            if (q >= len) break;
            if (col < (int64_t) seg) {
                dst[row * seg + col] = (char) b[i];
            }
            if (++col == (int64_t) rstride) { col = 0; row++; }
        }
    }
}

// disk refill: block-wide wait until host slot h of layer `layer` holds expert e (the refill thread sets content after the copy)
static __device__ __forceinline__ void lru_wait_content(const ggml_lru_ctrl * ctrl, int layer, int32_t h, int32_t e) {
    if (threadIdx.x == 0) {
        const volatile int32_t * c = ctrl->content + (size_t) layer * ctrl->n_host + h;
        while (*c != e) {
        }
        __threadfence_system();
    }
    __syncthreads();
}

// one fill descriptor: the expert slice of one pool. Row mode: n_rows = 1, seg_bytes = the slice. Column split (ne[0]): every
// local row is a seg_bytes slice at src_off of a source row (src_row_stride apart). vec: all strides/offsets 16-byte aligned.
struct lru_fill_desc {
    char * src; char * pool;
    size_t src_estride, estride, seg_bytes, n_rows, src_row_stride, src_off;
    int vec;
    int swap; // exclusive cache: the pool slot's victim goes back into the host slot (each device writes its own slice bytes)
};
struct lru_fill_descs { lru_fill_desc d[3]; };

// victim stash for one fill launch. decode: the fill list carries ring slots (bits 12..29 of the host slot); use: victims go to
// the ring (otherwise the fill swaps in place and marks the entry empty for the flush)
struct lru_stash_args {
    lru_stash_rec * rec;
    char * buf;
    size_t stride;
    uint32_t koff[3];
    int decode, use;
};

// blockIdx.z = descriptor, block rows walk the fill list (the grid is sized by the batch's ids, not by the slot count:
// most decode steps fill nothing, and 16K blocks that only read the count cost ~45 us per launch on sm_60)
static __global__ void k_lru_fill(const int32_t * __restrict__ fill_list, int n_slot, const lru_fill_descs descs,
                                  ggml_lru_ctrl * ctrl, int layer, int dev, unsigned int * counter, const lru_stash_args st) {
    const lru_fill_desc & d = descs.d[blockIdx.z];
    const int n_fill = fill_list[3 * n_slot];
    for (int j = blockIdx.y; j < n_fill; j += gridDim.y) {
        const int32_t s = fill_list[3 * j + 1];
        const int32_t hraw = fill_list[3 * j + 2];  // inclusive: the expert id (row of the model tensor)
        int32_t h = hraw & 0x3fffffff;
        int sl = 0;                                 // victim stash: ring slot + 1
        if (st.decode) {
            sl = (h >> 12) & 0x3ffff;
            h &= 0xfff;
        }
        const bool swap = d.swap || ((hraw >> 30) & 1);   // hybrid refill: this device writes the victim back itself
        if (ctrl != nullptr) {
            lru_wait_content(ctrl, layer, h, fill_list[3 * j + 0]);
        }
        char * src_e = d.src + (size_t) h * d.src_estride + d.src_off;
        char * dst_e = d.pool + (size_t) s * d.estride;
        char * wb_e  = nullptr;                     // victim stash: this slice's place in the ring entry
        if (sl != 0) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                lru_stash_rec & r = st.rec[sl - 1];
                r.dst[blockIdx.z]   = src_e;
                r.off[blockIdx.z]   = st.koff[blockIdx.z];
                r.bytes[blockIdx.z] = st.use ? (uint32_t) (d.n_rows * d.seg_bytes) : 0;
                if (blockIdx.z == 0) {
                    for (int z = gridDim.z; z < 3; ++z) {
                        r.bytes[z] = 0;
                    }
                }
            }
            if (st.use) {
                wb_e = st.buf + (size_t) (sl - 1) * st.stride + st.koff[blockIdx.z];
            }
        }
        if (d.vec) {
            const size_t seg16 = d.seg_bytes / 16, total = d.n_rows * seg16;
            for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
                const size_t row = i / seg16, c = i % seg16;
                uint4 * pd = (uint4 *) (dst_e + row * d.seg_bytes) + c;
                uint4 * ps = (uint4 *) (src_e + row * d.src_row_stride) + c;
                const uint4 incoming = *ps;
                if (wb_e != nullptr) {
                    ((uint4 *) (wb_e + row * d.seg_bytes))[c] = *pd;
                } else if (swap) {
                    *ps = *pd;
                }
                *pd = incoming;
            }
        } else if (swap) {
            // byte-wise swap of unaligned slices (decode moves only a few experts per token)
            const size_t rs = d.n_rows > 1 ? d.src_row_stride : d.seg_bytes, total = d.n_rows * d.seg_bytes;
            for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
                const size_t row = i / d.seg_bytes, b = i % d.seg_bytes;
                char * pd = dst_e + row * d.seg_bytes + b;
                char * ps = src_e + row * rs + b;
                const char incoming = *ps;
                *ps = *pd;
                *pd = incoming;
            }
        } else {
            lru_copy_rows_unaligned(dst_e, src_e, d.n_rows, d.seg_bytes, d.n_rows > 1 ? d.src_row_stride : d.seg_bytes,
                                    blockIdx.x * (size_t) blockDim.x + threadIdx.x, (size_t) gridDim.x * blockDim.x);
        }
    }
    // disk refill: the last block to finish tells the host that this device is done reading the step's host slots
    if (ctrl != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned int total = gridDim.x * gridDim.y * gridDim.z;
            if (atomicAdd(counter, 1u) == total - 1) {
                *counter = 0;
                volatile uint32_t * dn = ctrl->done + (size_t) dev * ctrl->n_layer + layer;
                *dn = *dn + gridDim.z;
                __threadfence_system();
            }
        }
    }
}

// victim stash: snapshot of the completed entries at the end of a pass, latch of the next flush range, and the flush itself
// (each block takes whole slices; the last block publishes the new flushed count after a system fence)
static __global__ void k_lru_stash_snap(lru_stash_ctl * s, uint32_t * hsnap) {
    volatile lru_stash_ctl * v = s;
    v->snap = v->counter;
    if (hsnap != nullptr) {   // copy-engine mode: the host reads it once the pass has completed
        *(volatile uint32_t *) hsnap = v->snap;
        __threadfence_system();
    }
}

// copy-engine mode: after the write-back copies on this stream
static __global__ void k_lru_stash_set(lru_stash_ctl * s, uint32_t flushed) {
    __threadfence_system();
    ((volatile lru_stash_ctl *) s)->flushed = flushed;
}

static __global__ void k_lru_stash_latch(lru_stash_ctl * s) {
    volatile lru_stash_ctl * v = s;
    v->a = v->flushed;
    v->b = v->snap;
}

static __global__ void k_lru_stash_flush(lru_stash_ctl * s, const lru_stash_rec * rec, const char * __restrict__ buf, size_t stride) {
    const uint32_t a = s->a, b = s->b, cap = s->cap;
    const uint32_t n = b - a;
    for (uint32_t w = blockIdx.x; w < 3 * n; w += gridDim.x) {
        const uint32_t sl = (a + w / 3) % cap;
        const int z = w % 3;
        const volatile lru_stash_rec * r = rec + sl;
        const uint32_t bytes = r->bytes[z];
        if (bytes == 0) {
            continue;
        }
        const uint4 * src = (const uint4 *) (buf + (size_t) sl * stride + r->off[z]);
        uint4 * dst = (uint4 *) r->dst[z];
        for (uint32_t i = threadIdx.x; i < bytes / 16; i += blockDim.x) {
            dst[i] = __ldcg(src + i);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&s->done, 1u) == gridDim.x - 1) {
        s->done = 0;
        __threadfence_system();
        ((volatile lru_stash_ctl *) s)->flushed = b;
    }
}

// prefill through the pools: one block row per expert of the assembled tensor. A pooled expert (owner[e] = slot) is copied
// from the pool in device memory, a missing one is read from the pinned host tensor in place. Under a device split the
// pool, dst and the src offsets are this device's slice (row split: src_off = first row; column split: every local row is a
// seg_bytes column slice at src_off of a source row). vec: 16-byte copies (all strides / offsets 16-byte aligned).
template <bool vec>
static __global__ void k_lru_assemble(
        const int32_t * __restrict__ owner, int n_slot,
        const char * __restrict__ src, const char * __restrict__ pool, char * __restrict__ dst,
        size_t src_estride, size_t estride, size_t seg_bytes, size_t n_rows, size_t src_row_stride, size_t src_off,
        const int32_t * __restrict__ hslot, int pooled_only, const ggml_lru_ctrl * ctrl, int layer) {
    const int e = blockIdx.y;
    const int32_t s = owner[e];
    char * dst_e = dst + (size_t) e * estride;
    const bool pooled = s >= 0 && s < n_slot;
    if (pooled_only && !pooled) {
        return;                                  // the copy engine brings this one
    }
    const size_t h = hslot ? (size_t) hslot[e] : (size_t) e;   // exclusive: the expert's host slot
    if (!pooled && ctrl != nullptr) {
        lru_wait_content(ctrl, layer, (int32_t) h, e);
    }
    const char * src_e = pooled ? pool + (size_t) s * estride : src + h * src_estride + src_off;
    const size_t rstride = pooled ? seg_bytes : src_row_stride;   // pool slices are packed
    if (vec) {
        const size_t seg16 = seg_bytes / 16, total = n_rows * seg16;
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
            const size_t row = i / seg16, c = i % seg16;
            ((uint4 *) (dst_e + row * seg_bytes))[c] = ((const uint4 *) (src_e + row * rstride))[c];
        }
    } else {
        lru_copy_rows_unaligned(dst_e, src_e, n_rows, seg_bytes, n_rows > 1 ? rstride : seg_bytes,
                                blockIdx.x * (size_t) blockDim.x + threadIdx.x, (size_t) gridDim.x * blockDim.x);
    }
}

// exclusive cache, large batch: the assembled tensor is [pool slots | host slots] (the ids are remapped to match), so entry j
// is pool slot j (j < n_slot) or host slot j - n_slot of this device's contiguous host region; every copy is one contiguous
// slice. Disk refill: a host slot is read once it holds the expert the state says it holds.
template <bool vec>
static __global__ void k_lru_assemble_sliced(
        const char * __restrict__ pool, const char * __restrict__ hbase, char * __restrict__ dst, size_t es, int n_slot, int j0,
        const int32_t * __restrict__ hexpert, const ggml_lru_ctrl * ctrl, int layer) {
    const int j = j0 + blockIdx.y;
    const char * src_e;
    if (j < n_slot) {
        src_e = pool + (size_t) j * es;
    } else {
        const int hs = j - n_slot;
        if (ctrl != nullptr) {
            lru_wait_content(ctrl, layer, hs, hexpert[hs]);
        }
        src_e = hbase + (size_t) hs * es;
    }
    char * dst_e = dst + (size_t) j * es;
    if (vec) {
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < es / 16; i += (size_t) gridDim.x * blockDim.x) {
            ((uint4 *) dst_e)[i] = ((const uint4 *) src_e)[i];
        }
    } else {
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < es; i += (size_t) gridDim.x * blockDim.x) {
            dst_e[i] = src_e[i];
        }
    }
}

// exclusive LRU: a stream about to read host slots waits until the pending victim write-back has landed
static void ggml_cuda_lru_wb_wait(ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    if (ctx.lru_wb_pending) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.lru_wb_event, 0));
    }
}

// p100-series LRU victim stash (GGML_CUDA_LRU_STASH=<MiB> of VRAM per device, exclusive cache, decode fills inside meta passes).
// PTM2: a fill moves 755 KB in 166 us; read-only it would run at link speed, the in-kernel victim write-back adds ~48 us (+40 %),
// ~1.8 ms of a ~55 ms Flash-Next verify pass. The 10-13 staged write-back (GGML_CUDA_LRU_STAGED) lost on a main/side event round
// trip per layer. Here nothing on the main stream waits for a write-back: decides allocate ring entries and fills park victims
// in them; every GGML_CUDA_LRU_STASH_CHUNK fill calls (default 8) and at the end of the pass a latch + flush kernel pair on
// lru_wb_stream writes the completed entries back (GGML_CUDA_LRU_STASH_BLOCKS blocks, default 16). A decide spins only while its
// own layer's newest entry is unflushed (a fill would read a stale host slot); prefill readers wait for the last flush event.
// Off with GGML_CUDA_LRU_STAGED / GGML_CUDA_LRU_OVERLAP; A/B feature "stash".
static size_t ggml_cuda_lru_stash_bytes() {
    static const size_t b = [] {
        const char * e = getenv("GGML_CUDA_LRU_STASH");
        const char * st = getenv("GGML_CUDA_LRU_STAGED");
        const char * ov = getenv("GGML_CUDA_LRU_OVERLAP");
        if (e == nullptr || atoi(e) <= 0 || (st != nullptr && atoi(st) != 0) || (ov != nullptr && atoi(ov) != 0)) {
            return (size_t) 0;
        }
        return (size_t) atoi(e) << 20;
    }();
    return b;
}

// final: at the end of a pass, after k_lru_stash_snap (takes every entry); a mid-pass flush only takes the entries of the fills
// before the current layer (its decide's snapshot), so the pass stays dirty until the final flush
static void ggml_cuda_lru_stash_flush(ggml_backend_cuda_context & ctx, bool final) {
    static const int blocks = [] { const char * e = getenv("GGML_CUDA_LRU_STASH_BLOCKS"); return e && atoi(e) > 0 ? atoi(e) : 16; }();
    CUDA_CHECK(cudaEventRecord(ctx.lru_stash_main_event, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.lru_wb_stream, ctx.lru_stash_main_event, 0));
    k_lru_stash_latch<<<1, 1, 0, ctx.lru_wb_stream>>>(ctx.lru_stash_ctl);
    k_lru_stash_flush<<<blocks, 256, 0, ctx.lru_wb_stream>>>(ctx.lru_stash_ctl, ctx.lru_stash_rec, ctx.lru_stash, ctx.lru_stash_stride);
    CUDA_CHECK(cudaEventRecord(ctx.lru_stash_event, ctx.lru_wb_stream));
    if (final) {
        ctx.lru_stash_dirty = false;
    }
    ctx.lru_stash_flushed = true;
    ctx.lru_stash_calls   = 0;
}

// a stream about to read host slots outside the decode fills (assembly, DMA) waits for the last flush
static void ggml_cuda_lru_stash_worker_wait(ggml_backend_cuda_context & ctx);

static void ggml_cuda_lru_stash_wait(ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    if (ctx.lru_stash_flushed) {
        ggml_cuda_lru_stash_worker_wait(ctx);   // copy-engine mode: the event is recorded once the copies are issued
        CUDA_CHECK(cudaStreamWaitEvent(stream, ctx.lru_stash_event, 0));
    }
}

// GGML_CUDA_LRU_STASH_CE=1 (PTS2: flush kernels slow whatever runs beside them almost 1:1 -> test DMA instead of SM stores):
// no flush kernels; at the end of a pass the snapshot also goes to mapped host memory, and at the next pass (the host has
// read the logits, so the pass has completed) the host reads the ring records and issues one D2H copy per slice on
// lru_wb_stream, then a 1-thread kernel publishes the flushed count
static bool ggml_cuda_lru_stash_ce() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LRU_STASH_CE"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// PTS4: issuing ~125 copies + publishes inside synchronize() cost ~0.9 ms of host time per cycle -> a worker thread per device
// issues them (GGML_CUDA_LRU_STASH_CE_THREAD=0: inline). Everything else that touches the ring's host side (readers of host
// slots, the next pass's inline flush, a resize, teardown) first waits until the worker is idle.
struct ggml_cuda_stash_worker {
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    bool job = false, quit = false;
    uint32_t b = 0;
};

static void ggml_cuda_lru_stash_flush_ce_issue(ggml_backend_cuda_context & ctx, uint32_t b);

static void ggml_cuda_lru_stash_worker_wait(ggml_backend_cuda_context & ctx) {
    auto * w = (ggml_cuda_stash_worker *) ctx.lru_stash_worker;
    if (w != nullptr) {
        std::unique_lock<std::mutex> lk(w->m);
        w->cv.wait(lk, [w] { return !w->job; });
    }
}

static void ggml_cuda_lru_stash_worker_stop(ggml_backend_cuda_context & ctx) {
    auto * w = (ggml_cuda_stash_worker *) ctx.lru_stash_worker;
    if (w != nullptr) {
        {
            std::lock_guard<std::mutex> lk(w->m);
            w->quit = true;
        }
        w->cv.notify_all();
        w->th.join();
        delete w;
        ctx.lru_stash_worker = nullptr;
    }
}

// hand [hflushed, b) to the worker (started on first use); false = inline
static bool ggml_cuda_lru_stash_worker_post(ggml_backend_cuda_context & ctx, uint32_t b) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LRU_STASH_CE_THREAD"); return e == nullptr || atoi(e) != 0; }();
    if (!on) {
        return false;
    }
    auto * w = (ggml_cuda_stash_worker *) ctx.lru_stash_worker;
    if (w == nullptr) {
        w = new ggml_cuda_stash_worker;
        ctx.lru_stash_worker = w;
        ggml_backend_cuda_context * c = &ctx;
        w->th = std::thread([w, c] {
            ggml_cuda_set_device(c->device);
            std::unique_lock<std::mutex> lk(w->m);
            while (true) {
                w->cv.wait(lk, [w] { return w->job || w->quit; });
                if (!w->job) {
                    return;
                }
                const uint32_t jb = w->b;
                lk.unlock();
                ggml_cuda_lru_stash_flush_ce_issue(*c, jb);
                lk.lock();
                w->job = false;
                w->cv.notify_all();
            }
        });
    }
    {
        std::unique_lock<std::mutex> lk(w->m);
        w->cv.wait(lk, [w] { return !w->job; });
        w->b = b;
        w->job = true;
    }
    w->cv.notify_all();
    return true;
}

// inline flush (next pass, teardown): the pass must have completed
static void ggml_cuda_lru_stash_flush_ce(ggml_backend_cuda_context & ctx) {
    ggml_cuda_lru_stash_worker_wait(ctx);
    if (cudaEventQuery(ctx.lru_stash_ce_event) != cudaSuccess) {
        CUDA_CHECK(cudaEventSynchronize(ctx.lru_stash_ce_event));   // no sync since the pass (not the decode loop): wait for it
    }
    ggml_cuda_lru_stash_flush_ce_issue(ctx, *(volatile uint32_t *) ctx.lru_stash_hsnap);
    ctx.lru_stash_flushed    = true;
    ctx.lru_stash_ce_pending = false;
}

static void ggml_cuda_lru_stash_flush_ce_issue(ggml_backend_cuda_context & ctx, uint32_t b) {
    // PTS3: one flushed count after the whole flush made layer 0 of the next pass wait for all of it -> publish every
    // GGML_CUDA_LRU_STASH_CE_STEP entries (default 4; entries are in layer order). GGML_CUDA_LRU_STASH_STATS=1: flush timing
    static const uint32_t step = [] { const char * e = getenv("GGML_CUDA_LRU_STASH_CE_STEP"); return e && atoi(e) > 0 ? (uint32_t) atoi(e) : 4u; }();
    static const bool stats = [] { const char * e = getenv("GGML_CUDA_LRU_STASH_STATS"); return e != nullptr && atoi(e) != 0; }();
    struct ce_stats { cudaEvent_t e0 = nullptr, e1 = nullptr; bool live = false; double ms = 0, bytes = 0, n = 0, entries = 0; };
    static thread_local ce_stats cs[GGML_CUDA_MAX_DEVICES];
    ce_stats & S = cs[ctx.device];
    if (stats) {
        if (S.e0 == nullptr) {
            CUDA_CHECK(cudaEventCreate(&S.e0));
            CUDA_CHECK(cudaEventCreate(&S.e1));
        }
        if (S.live && cudaEventQuery(S.e1) == cudaSuccess) {   // the previous flush, if done (never blocks)
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, S.e0, S.e1));
            S.ms += ms; S.n += 1;
            if ((int) S.n % 200 == 0) {
                GGML_LOG_INFO("%s: device %d: %.0f flushes, mean %.2f ms, %.1f entries, %.2f MB, %.2f GB/s\n", __func__, ctx.device, S.n,
                              S.ms / S.n, S.entries / S.n, S.bytes / S.n / 1e6, S.bytes / (S.ms * 1e6));
            }
            S.live = false;
        }
    }
    const volatile lru_stash_rec * rec = ctx.lru_stash_rec;
    const bool time_it = stats && !S.live && b != ctx.lru_stash_hflushed;
    if (time_it) {
        CUDA_CHECK(cudaEventRecord(S.e0, ctx.lru_wb_stream));
    }
    double bytes_all = 0;
    for (uint32_t k = ctx.lru_stash_hflushed; k != b; ++k) {
        const uint32_t sl = k % ctx.lru_stash_cap;
        for (int z = 0; z < 3; ++z) {
            const uint32_t bytes = rec[sl].bytes[z];
            if (bytes != 0) {
                CUDA_CHECK(cudaMemcpyAsync((void *) rec[sl].dst[z], ctx.lru_stash + (size_t) sl * ctx.lru_stash_stride + rec[sl].off[z],
                                           bytes, cudaMemcpyDeviceToHost, ctx.lru_wb_stream));
                bytes_all += bytes;
            }
        }
        if (k + 1 != b && (k + 1 - ctx.lru_stash_hflushed) % step == 0) {
            k_lru_stash_set<<<1, 1, 0, ctx.lru_wb_stream>>>(ctx.lru_stash_ctl, k + 1);
        }
    }
    k_lru_stash_set<<<1, 1, 0, ctx.lru_wb_stream>>>(ctx.lru_stash_ctl, b);
    if (time_it) {
        CUDA_CHECK(cudaEventRecord(S.e1, ctx.lru_wb_stream));
        S.live = true; S.bytes += bytes_all; S.entries += b - ctx.lru_stash_hflushed;
    }
    CUDA_CHECK(cudaEventRecord(ctx.lru_stash_event, ctx.lru_wb_stream));
    ctx.lru_stash_hflushed = b;
}

// meta backend pass hook (threaded dispatch, on the device's thread): k = 0 before the device issues the pass, 1 after
static void ggml_cuda_lru_stash_pass(ggml_backend_cuda_context & ctx, int k) {
    const size_t bytes = ggml_cuda_lru_stash_bytes();
    if (bytes == 0) {
        return;
    }
    if (k == 1) {
        if (ctx.lru_stash_dirty && ctx.lru_stash_hsnap != nullptr) {
            k_lru_stash_snap<<<1, 1, 0, ctx.stream()>>>(ctx.lru_stash_ctl, ctx.lru_stash_hsnap);
            CUDA_CHECK(cudaEventRecord(ctx.lru_stash_ce_event, ctx.stream()));
            ctx.lru_stash_ce_pending = true;
            ctx.lru_stash_dirty      = false;
        } else if (ctx.lru_stash_dirty) {
            k_lru_stash_snap<<<1, 1, 0, ctx.stream()>>>(ctx.lru_stash_ctl, nullptr);
            ggml_cuda_lru_stash_flush(ctx, true);
        }
        ctx.lru_stash_armed = false;
        return;
    }
    if (ctx.lru_stash_ctl == nullptr) {
        ggml_cuda_set_device(ctx.device);
        if (ctx.lru_wb_stream == nullptr) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.lru_wb_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_wb_event, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_fill_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_stash_main_event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_stash_event, cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc(&ctx.lru_stash_ctl, sizeof(lru_stash_ctl)));
        CUDA_CHECK(cudaMemset(ctx.lru_stash_ctl, 0, sizeof(lru_stash_ctl)));   // cap 0: no entries until a fill size is known
        if (ggml_cuda_lru_stash_ce()) {
            CUDA_CHECK(cudaHostAlloc((void **) &ctx.lru_stash_hsnap, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
            *ctx.lru_stash_hsnap = 0;
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_stash_ce_event, cudaEventDisableTiming));
        }
    }
    if (ctx.lru_stash_ce_pending) {
        ggml_cuda_lru_stash_flush_ce(ctx);   // the previous pass's victims (before any resize below)
    }
    if (ctx.lru_stash_need > ctx.lru_stash_stride) {
        // (re)size the ring for the largest fill seen (the first passes visit every layer): everything in flight must be done
        ggml_cuda_lru_stash_worker_wait(ctx);
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.lru_wb_stream));
        if (ctx.lru_stash_rec != nullptr) {
            if (ctx.lru_stash_hsnap != nullptr) {
                CUDA_CHECK(cudaFreeHost(ctx.lru_stash_rec));
            } else {
                CUDA_CHECK(cudaFree(ctx.lru_stash_rec));
            }
            CUDA_CHECK(cudaFree(ctx.lru_stash));
            ctx.lru_stash_rec = nullptr;
            ctx.lru_stash = nullptr;
        }
        const size_t stride = (ctx.lru_stash_need + 255) & ~(size_t) 255;
        const uint32_t cap = (uint32_t) std::min<size_t>(bytes / stride, (1u << 18) - 2);
        if (cap > 0) {
            CUDA_CHECK(cudaMalloc(&ctx.lru_stash, (size_t) cap * stride));
            if (ctx.lru_stash_hsnap != nullptr) {   // copy-engine mode: the host reads the records
                CUDA_CHECK(cudaHostAlloc((void **) &ctx.lru_stash_rec, (size_t) cap * sizeof(lru_stash_rec), cudaHostAllocMapped | cudaHostAllocPortable));
                memset((void *) ctx.lru_stash_rec, 0, (size_t) cap * sizeof(lru_stash_rec));
            } else {
                CUDA_CHECK(cudaMalloc(&ctx.lru_stash_rec, (size_t) cap * sizeof(lru_stash_rec)));
                CUDA_CHECK(cudaMemset(ctx.lru_stash_rec, 0, (size_t) cap * sizeof(lru_stash_rec)));
            }
        }
        ctx.lru_stash_stride = stride;
        ctx.lru_stash_cap = cap;
        CUDA_CHECK(cudaMemcpy((char *) ctx.lru_stash_ctl + offsetof(lru_stash_ctl, cap), &cap, sizeof(cap), cudaMemcpyHostToDevice));
        GGML_LOG_INFO("%s: device %d: LRU victim stash %u entries x %zu KiB\n", __func__, ctx.device, cap, stride >> 10);
    }
    static const bool stash_ab = ggml_cuda_ab_listed("stash");
    ctx.lru_stash_armed = ctx.lru_stash_cap > 0 && !(stash_ab && ggml_cuda_ab_arm() == 1);
    ctx.lru_stash_calls = 0;
}

static void ggml_cuda_lru_assemble(ggml_backend_cuda_context & ctx, ggml_tensor * dst, cudaStream_t stream = nullptr, int gx = 32, int pooled_only = 0) {
    if (stream == nullptr) {
        stream = ctx.stream();
    }
    if (!pooled_only) {
        ggml_cuda_lru_wb_wait(ctx, stream);
        ggml_cuda_lru_stash_wait(ctx, stream);
    }
    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * pool  = dst->src[1];
    const char * pool_data = (const char *) ggml_cuda_lend_redirect(pool->data);   // phase LND: parking copy while lent

    ggml_tensor * src;
    memcpy(&src, dst->op_params, sizeof(src));

    {   // exclusive: [pool slots | host slots] from the per-device host layout
        const int n_expert_x = (int) dst->ne[2], n_slot_x = (int) pool->ne[2];
        if (ggml_nelements(state) >= 2 * (int64_t) n_expert_x + 2 * (int64_t) n_slot_x + 3) {
            ggml_lru_ctrl * xctrl;
            memcpy(&xctrl, (const char *) dst->op_params + 8, sizeof(xctrl));
            const int xlayer = ggml_get_op_params_i32(dst, 4);
            const size_t es = pool->nb[2];
            int dev = 0;
            if (src->nb[2] != es) {
                cudaGetDevice(&dev);
            }
            const char * hbase = (const char *) src->data + (size_t) dev * (size_t) src->ne[2] * es;
            const int32_t * hexpert = (const int32_t *) state->data + 2 * n_expert_x + 2 * n_slot_x + 4;
            const int j0 = 0, nj = pooled_only ? n_slot_x : n_expert_x;
            const dim3 grid(gx, nj), block(256);
            if (es % 16 == 0) {
                k_lru_assemble_sliced<true><<<grid, block, 0, stream>>>(pool_data, hbase, (char *) dst->data, es,
                    n_slot_x, j0, hexpert, xctrl, xlayer);
            } else {
                k_lru_assemble_sliced<false><<<grid, block, 0, stream>>>(pool_data, hbase, (char *) dst->data, es,
                    n_slot_x, j0, hexpert, xctrl, xlayer);
            }
            return;
        }
    }

    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(pool));
    GGML_ASSERT(dst->nb[1] == pool->nb[1] && dst->nb[2] == pool->nb[2] && dst->ne[1] == pool->ne[1]);
    const int n_expert = (int) dst->ne[2];
    const int n_slot   = (int) pool->ne[2];
    const bool exclusive = ggml_nelements(state) >= 2 * (int64_t) n_expert + 2 * (int64_t) n_slot + 3;
    const int32_t * hslot = exclusive ? (const int32_t *) state->data + n_expert + 2 * n_slot + 3 : nullptr;
    ggml_lru_ctrl * ctrl;
    memcpy(&ctrl, (const char *) dst->op_params + 8, sizeof(ctrl));
    const int layer = ggml_get_op_params_i32(dst, 4);

    // same device-index rule as ggml_cuda_lru_fill: device i holds slice i of an even split
    int dev = 0;
    size_t seg_bytes, n_rows, src_row_stride, src_off;
    if (pool->nb[1] != src->nb[1]) {          // column split (ne[0]): each local row is a slice of a source row
        cudaGetDevice(&dev);
        seg_bytes = pool->nb[1]; n_rows = pool->ne[1]; src_row_stride = src->nb[1]; src_off = (size_t) dev * pool->nb[1];
    } else {                                  // whole rows: one contiguous run per expert
        if (pool->ne[1] != src->ne[1]) {
            cudaGetDevice(&dev);
        }
        seg_bytes = pool->nb[2]; n_rows = 1; src_row_stride = 0; src_off = (size_t) dev * pool->ne[1] * pool->nb[1];
    }
    const bool vec = seg_bytes % 16 == 0 && src_row_stride % 16 == 0 && src_off % 16 == 0 && src->nb[2] % 16 == 0 &&
                     pool->nb[2] % 16 == 0 && (uintptr_t) src->data % 16 == 0;
    const dim3 grid(gx, n_expert), block(256);
    if (vec) {
        k_lru_assemble<true><<<grid, block, 0, stream>>>((const int32_t *) state->data, n_slot,
            (const char *) src->data, pool_data, (char *) dst->data,
            src->nb[2], dst->nb[2], seg_bytes, n_rows, src_row_stride, src_off, hslot, pooled_only, ctrl, layer);
    } else {
        k_lru_assemble<false><<<grid, block, 0, stream>>>((const int32_t *) state->data, n_slot,
            (const char *) src->data, pool_data, (char *) dst->data,
            src->nb[2], dst->nb[2], seg_bytes, n_rows, src_row_stride, src_off, hslot, pooled_only, ctrl, layer);
    }
}

// p100-series: copy-engine assembly (GGML_CUDA_LRU_DMA=1). The zero-copy assembly kernel reads host memory on the SMs, so it
// cannot overlap the matmuls (FZD); here the experts a prefill misses are moved by DMA (cudaMemcpy2DAsync per run of
// consecutive experts) on copy_stream, and only the pooled experts are gathered by the kernel on the main stream.
static bool ggml_cuda_lru_dma_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LRU_DMA"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

static void ggml_cuda_lru_mirror_mark_dirty(ggml_backend_cuda_context & ctx, const ggml_tensor * state) {
    auto * m = (ggml_cuda_lru_mirror *) ctx.lru_mirror;
    if (m != nullptr) {
        if (auto * e = m->find(state)) {
            e->dirty = true;
        }
    }
}

// the host copy of a state: missing or dirty -> one sync of the main stream, then every dirty mirror is re-read
static const std::vector<int32_t> & ggml_cuda_lru_mirror_get(ggml_backend_cuda_context & ctx, const ggml_tensor * state) {
    if (ctx.lru_mirror == nullptr) {
        ctx.lru_mirror = new ggml_cuda_lru_mirror;
    }
    auto * m = (ggml_cuda_lru_mirror *) ctx.lru_mirror;
    auto * me = m->find(state);
    if (me == nullptr) {
        m->entries.push_back({ state, std::vector<int32_t>(ggml_nelements(state)), true });
        me = &m->entries.back();
    }
    if (me->dirty) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        for (auto & e : m->entries) {
            if (e.dirty) {
                CUDA_CHECK(cudaMemcpy(e.h.data(), e.state->data, ggml_nbytes(e.state), cudaMemcpyDeviceToHost));
                e.dirty = false;
            }
        }
    }
    return me->h;
}

static void ggml_cuda_lru_assemble_dma(ggml_backend_cuda_context & ctx, ggml_tensor * dst, cudaStream_t copy_stream) {
    const ggml_tensor * state = dst->src[0];
    const ggml_tensor * pool  = dst->src[1];
    ggml_tensor * src;
    memcpy(&src, dst->op_params, sizeof(src));

    const int n_expert = (int) dst->ne[2];
    const int n_slot   = (int) pool->ne[2];
    const bool exclusive = ggml_nelements(state) >= 2 * (int64_t) n_expert + 2 * (int64_t) n_slot + 3;

    int dev = 0;
    size_t seg_bytes, n_rows, src_row_stride, src_off;
    if (pool->nb[1] != src->nb[1]) {
        cudaGetDevice(&dev);
        seg_bytes = pool->nb[1]; n_rows = pool->ne[1]; src_row_stride = src->nb[1]; src_off = (size_t) dev * pool->nb[1];
        GGML_ASSERT(src->nb[2] == (size_t) src->ne[1] * src->nb[1]);   // rows continue across experts
    } else {
        if (pool->ne[1] != src->ne[1]) {
            cudaGetDevice(&dev);
        }
        seg_bytes = pool->nb[2]; n_rows = 1; src_row_stride = 0; src_off = (size_t) dev * pool->ne[1] * pool->nb[1];
    }

    const std::vector<int32_t> & m = ggml_cuda_lru_mirror_get(ctx, state);
    ggml_cuda_lru_wb_wait(ctx, copy_stream);
    ggml_cuda_lru_stash_wait(ctx, copy_stream);
    ggml_lru_ctrl * dctrl;
    memcpy(&dctrl, (const char *) dst->op_params + 8, sizeof(dctrl));
    const int dlayer = ggml_get_op_params_i32(dst, 4);

    if (exclusive) {
        // [pool slots | host slots]: the host part is this device's contiguous host region -> ONE copy-engine transfer; the
        // pool part one device-to-device copy (DS: the scattered path issued ~127 copies per assembly at ~250 us each)
        const size_t es = pool->nb[2];
        const int64_t n_host = src->ne[2];
        int xdev = 0;
        if (src->nb[2] != es) {
            cudaGetDevice(&xdev);
        }
        if (dctrl != nullptr) {   // disk refill: every host slot must hold the expert the state says it holds
            const int32_t * hexp = m.data() + 2 * n_expert + 2 * n_slot + 4;
            for (int64_t hs = 0; hs < n_host; hs++) {
                const volatile int32_t * c = dctrl->content + (size_t) dlayer * dctrl->n_host + hs;
                while (*c != hexp[hs]) {
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + (size_t) n_slot * es,
            (const char *) src->data + (size_t) xdev * (size_t) n_host * es, (size_t) n_host * es, cudaMemcpyHostToDevice, copy_stream));
        bool lent = false;   // phase LND: a lent pool comes from its parking copy, by DMA beside the host part
        const void * pool_src = ggml_cuda_lend_redirect(pool->data, &lent);
        if (lent) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, pool_src, (size_t) n_slot * es, cudaMemcpyHostToDevice, copy_stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, pool->data, (size_t) n_slot * es, cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        return;
    }
    const int32_t * owner = m.data();
    const int32_t * hslot = exclusive ? m.data() + n_expert + 2 * n_slot + 3 : nullptr;
    auto pooled = [&](int e) { return owner[e] >= 0 && owner[e] < n_slot; };
    auto hidx   = [&](int e) { return hslot ? (int64_t) hslot[e] : (int64_t) e; };

    // GGML_CUDA_LRU_DMA_STATS=1: host time spent issuing the copies (submission cost on the dispatching thread)
    static const bool dma_stats = [] { const char * e = getenv("GGML_CUDA_LRU_DMA_STATS"); return e != nullptr && atoi(e) != 0; }();
    static std::atomic<int64_t> st_ns{0}, st_calls{0}, st_copies{0}, st_bytes{0};
    const auto st_t0 = std::chrono::steady_clock::now();
    int64_t n_copies = 0, n_bytes = 0;
    for (int e = 0; e < n_expert; ) {
        if (pooled(e)) {
            e++;
            continue;
        }
        const int64_t h0 = hidx(e);
        int k = 1;
        while (e + k < n_expert && !pooled(e + k) && hidx(e + k) == h0 + k) {
            k++;
        }
        if (dctrl != nullptr) {   // disk refill: every slot of the run must hold its expert
            for (int q = 0; q < k; q++) {
                const volatile int32_t * c = dctrl->content + (size_t) dlayer * dctrl->n_host + (h0 + q);
                while (*c != e + q) {
                }
            }
        }
        const char * s0 = (const char *) src->data + h0 * src->nb[2] + src_off;
        char * d0 = (char *) dst->data + (size_t) e * dst->nb[2];
        if (n_rows == 1) {
            CUDA_CHECK(cudaMemcpy2DAsync(d0, dst->nb[2], s0, src->nb[2], seg_bytes, k, cudaMemcpyHostToDevice, copy_stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(d0, seg_bytes, s0, src_row_stride, seg_bytes, (size_t) k * n_rows,
                                         cudaMemcpyHostToDevice, copy_stream));
        }
        e += k;
        n_copies++;
        n_bytes += (int64_t) k * (n_rows == 1 ? (int64_t) seg_bytes : (int64_t) (seg_bytes * n_rows));
    }
    if (dma_stats) {
        const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - st_t0).count();
        st_ns += ns; st_copies += n_copies; st_bytes += n_bytes;
        const int64_t c = ++st_calls;
        if (c % 2000 == 0) {
            fprintf(stderr, "lru dma stats: %lld assemblies, %lld copies (%.1f per assembly), %.2f GB, issue time %.2f s (%.1f us per copy)\n",
                (long long) c, (long long) st_copies.load(), (double) st_copies.load() / c, st_bytes.load() / 1e9, st_ns.load() / 1e9,
                st_ns.load() / 1e3 / std::max<int64_t>(1, st_copies.load()));
        }
    }
    ggml_cuda_lru_assemble(ctx, dst, ctx.stream(), 32, /*pooled_only =*/ 1);
}

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// p100-series (phase CVT): fp16 copy of a contiguous F32 src1 for the cuBLAS fp16 path, kept for the rest of the graph evaluation
// so the next matmuls reading the same activation (q / k / v, qkv / z, gate / up) skip their conversion. Entries are valid only for
// the graph_epoch they were made in; keys are the view base at offset 0 (a reshape of the norm output finds it). Same conversion
// kernel, so bit-identical. GGML_CUDA_CUBLAS_SRC1_CACHE=0 off.
struct cublas_f16_entry {
    const ggml_tensor * key  = nullptr;
    const void *        data = nullptr;
    int64_t             n    = 0;
    uint64_t            epoch = 0;
    void *              buf  = nullptr;
    size_t              cap  = 0;
};
struct cublas_f16_cache {
    cublas_f16_entry e[3];
    int              next   = 0;
    int              device = -1;
};
static const half * ggml_cuda_cublas_src1_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CUBLAS_SRC1_CACHE"); return !e || atoi(e) != 0; }();
    if (!on || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }
    if (ctx.cublas_f16_cache == nullptr) {
        ctx.cublas_f16_cache = new cublas_f16_cache();
    }
    cublas_f16_cache & c = *(cublas_f16_cache *) ctx.cublas_f16_cache;
    if (c.device != ctx.device) {   // one context per device; never seen to change, but buffers belong to their device
        c = cublas_f16_cache();
        c.device = ctx.device;
    }
    const ggml_tensor * key = src1->view_src != nullptr && src1->view_offs == 0 ? src1->view_src : src1;
    const int64_t n = ggml_nelements(src1);
    for (cublas_f16_entry & e : c.e) {
        if (e.key == key && e.data == src1->data && e.n == n && e.epoch == ctx.graph_epoch) {
            return (const half *) e.buf;
        }
    }
    cublas_f16_entry & e = c.e[c.next];
    c.next = (c.next + 1) % 3;
    const size_t need = (size_t) n*sizeof(half);
    if (e.cap < need) {
        if (e.buf) {
            CUDA_CHECK(cudaFree(e.buf));   // synchronizes; only when the buffer grows
        }
        CUDA_CHECK(cudaMalloc(&e.buf, need));
        e.cap = need;
    }
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    to_fp16(src1->data, (half *) e.buf, n, ctx.stream());
    e.key = key; e.data = src1->data; e.n = n; e.epoch = ctx.graph_epoch;
    return (const half *) e.buf;
}

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else if (traits::convert_nc(src0->type) == nullptr && ggml_is_quantized(src0->type)) {
            // p100-series: no strided converter for this type (K-quants, ...) -> pack the rows (whole blocks) into a contiguous copy and
            // convert that. Stock asserts here when MMQ does not take the matmul (Pascal in an sm_60-only build: K-quant row views)
            const size_t row_size = ggml_row_size(src0->type, ne00);
            ggml_cuda_pool_alloc<char> src0_packed(ctx.pool(), row_size*ne01*ne02*ne03);
            for (int64_t i03 = 0; i03 < ne03; ++i03) {
                for (int64_t i02 = 0; i02 < ne02; ++i02) {
                    CUDA_CHECK(cudaMemcpy2DAsync(src0_packed.get() + (i03*ne02 + i02)*ne01*row_size, row_size,
                        (const char *) src0->data + i03*nb03 + i02*nb02, nb01, row_size, ne01, cudaMemcpyDeviceToDevice, main_stream));
                }
            }
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0_packed.get(), src0_alloc.get(), ggml_nelements(src0), main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    const cuda_t * src1_cached = nullptr;
    if constexpr (compute_type == GGML_TYPE_F16) {
        src1_cached = (const cuda_t *) ggml_cuda_cublas_src1_f16(ctx, src1);   // contiguous: element strides unchanged
    }
    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else if (src1_cached != nullptr) {
        src1_ptr = src1_cached;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            // p100-series (phase CVT): a fused consumer (gate / up -> SWIGLU) reads this fp16 result itself
            int k_def = -1;
            if constexpr (compute_type == GGML_TYPE_F16) {
                for (int k = 0; k < 2; ++k) {
                    if (ctx.cublas_defer[k] == dst && ggml_is_contiguous(dst)) {
                        k_def = k;
                    }
                }
            }
            if (k_def >= 0) {
                const size_t need = (size_t) ne_dst*sizeof(cuda_t);
                if (ctx.cublas_defer_cap[k_def] < need) {
                    if (ctx.cublas_defer_buf[k_def]) {
                        CUDA_CHECK(cudaFree(ctx.cublas_defer_buf[k_def]));
                    }
                    CUDA_CHECK(cudaMalloc(&ctx.cublas_defer_buf[k_def], need));
                    ctx.cublas_defer_cap[k_def] = need;
                }
                dst_ptr = (char *) ctx.cublas_defer_buf[k_def];
                ctx.cublas_deferred[k_def] = true;
            } else {
                dst_ptr = (char *) dst_temp.alloc(ne_dst);
            }
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        // Pascal P100 (cc 6.0), COMPUTE_16F: cuBLAS's COMPUTE_16F algorithms fall into two accuracy
        // families on this card -- ALGO1-3 accumulate each output in one long fp16 chain, ALGO4-6 in
        // blocks -- and DEFAULT_TENSOR_OP picks the long chains from ~256 rows up (64 for an LM head).
        // At this path's shapes (every prefill matmul of a quantized weight: MMQ is never chosen on
        // sm_60) that is NMSE ~2.2e-8*k against an fp64 product of the same fp16 inputs, 7e-5 to 2e-4
        // for k = 3072..8704, where the blocked ALGO6 gives 1.2-1.3e-5 at every shape. At 512 and 1024
        // rows the default is also the slow kernel: pp512 240 -> 391 t/s, pp1024 318 -> 412, pp2048
        // level (Qwen3.8-27B Q6_K, -sm tensor). OPTLOG attempt 153. Any failure falls back to the
        // default.
        const cublasGemmAlgo_t algo = cu_compute_type == CUBLAS_COMPUTE_16F && cc == GGML_CUDA_CC_PASCAL ?
            CUBLAS_GEMM_ALGO6 : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        cublasStatus_t st = cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    algo);
        if (st != CUBLAS_STATUS_SUCCESS && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
            st = cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        CUBLAS_CHECK(st);
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed (not when a fused consumer took the fp16 result)
    if (cu_data_type != CUDA_R_32F && dst_ptr == (char *) dst_temp.get()) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || compute_type == GGML_TYPE_F8_E4M3) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal, except through the hybrid sm_60 kernels (GGML_CUDA_HYBRID_GLU=0 turns that off)
    // p100-series (opt-in GGML_CUDA_PASCAL_MOE_GLU): low-bit MoE experts (Flash-Next gate/up = IQ2_S / IQ2_XXS / IQ1_M) through the
    // generic kernels' has_fusion variants -- the multi-token MoE kernel computes gate and up in one loop (two independent weight
    // streams for a latency-bound kernel) and applies the GLU before the store: 1 launch instead of gate + up + GLU
    const int moe_glu = cc == GGML_CUDA_CC_PASCAL && tensor->op == GGML_OP_MUL_MAT_ID ? ggml_cuda_pascal_moe_glu_mode() : 0;
    const bool low_bit_moe = src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
                             src0->type == GGML_TYPE_IQ1_M || src0->type == GGML_TYPE_IQ1_S;
    const bool pascal_moe_glu = moe_glu > 0 && low_bit_moe && (dst->ne[2] > 1 || moe_glu >= 2);
    if (cc < GGML_CUDA_CC_VOLTA && !pascal_moe_glu &&
                                     !(cc == GGML_CUDA_CC_PASCAL && ggml_cuda_hybrid_glu_enabled() && ggml_cuda_hybrid_mmvq_enabled() &&
                                       (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) &&
                                       (tensor->op == GGML_OP_MUL_MAT ? dst->ne[1] == 1 : dst->ne[2] == 1))) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    if (pascal_moe_glu && use_mul_mat_vec_q) {
        static bool logged = false;   // proof in the server log that the opt-in path fires (stderr: INFO is filtered there)
        if (!logged) {
            logged = true;
            fprintf(stderr, "p100-series: Pascal MoE gate/up/GLU fusion active (mode %d, first: %s, %lld tokens)\n",
                    moe_glu, ggml_type_name(src0->type), (long long) dst->ne[2]);
        }
    }
    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    // Pascal: the hybrid sm_60 matvec has no shared-expert slot, and its re-enabled gate/up fusion would otherwise let
    // this match through (e.g. Ornith: routed and shared experts both Q5_K 2048x512). Routed and shared run separately.
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_PASCAL) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
// up_scale/gate_scale: the MUL nodes that apply the NVFP4 weight scales (per tensor or per expert) between the MUL_MATs and the GLU.
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, up_scale, gate_scale)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device, up_scale, gate_scale) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne11)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, cc, warp_size, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    // Pascal, q6_K batches just past the matvec limit (9..GGML_CUDA_MMVQ_CHUNK_MAX columns, default 14: a short chat turn): run the
    // fp16 matvec over balanced column chunks of at most GGML_CUDA_MMVQ_CHUNK (default 5 = the widest the fp16 path takes; 6..8
    // columns go to the integer path, which measured KLD 0.00026 vs 0.000002) instead of the tile kernel. At 9..16 columns
    // tile_mm<q6_K, TN=1> reads Swift's weights at ~95 GB/s (decode + split-K for a quarter of a tile's math) where the 4..5-column
    // matvec reaches ~430 GB/s. Phase SBQ (Swift, llama-bench): pp9 53 -> 84 t/s, pp10 59 -> 92, pp12 70 -> 89, pp14 80 -> 91;
    // pp16 even, pp20+ the tile kernel wins. Other types: gemma4 / qwen36 (q8_0 / q5_K dense weights) had no cliff and lose with it.
    // GGML_CUDA_MMVQ_CHUNK_MAX=0 turns it off.
    if (cc == GGML_CUDA_CC_PASCAL && src0->type == GGML_TYPE_Q6_K && ne11 > MMVQ_MAX_BATCH_SIZE &&
            ne2 == 1 && ne3 == 1 && src1->ne[2] == 1 && src1->ne[3] == 1) {
        static const int chunk_max = [] { const char * e = getenv("GGML_CUDA_MMVQ_CHUNK_MAX"); return e ? atoi(e) : 14; }();
        static const int chunk     = [] { const char * e = getenv("GGML_CUDA_MMVQ_CHUNK"); return std::max(1, std::min(e ? atoi(e) : 5, MMVQ_MAX_BATCH_SIZE)); }();
        if (ne11 <= chunk_max && ggml_cuda_should_use_mmvq(src0->type, cc, chunk)) {
            // the activation caches of the matvec paths are keyed on the src1 node; the chunk views below are stack copies at one
            // address, so a cached entry from another node that reused this buffer could match -- start each chunked matmul clean
            ctx.mmvq_q8_1_invalidate();
            ggml_cuda_mmvq_f16_invalidate(ctx);
            ggml_cuda_mmvq_h1_invalidate(ctx);
            // balanced chunks of at most `chunk` columns (e.g. 9 -> 5 + 4 at chunk 5)
            const int64_t n_chunks = (ne11 + chunk - 1)/chunk;
            int64_t c0 = 0;
            for (int64_t i = 0; i < n_chunks; ++i) {
                const int64_t n = (ne11 - c0)/(n_chunks - i);
                ggml_tensor src1_c = *src1;
                ggml_tensor dst_c  = *dst;
                src1_c.ne[1] = n;
                src1_c.data  = (char *) src1->data + c0*src1->nb[1];
                dst_c.ne[1]  = n;
                dst_c.data   = (char *) dst->data + c0*dst->nb[1];
                ggml_cuda_mul_mat_vec_q(ctx, src0, &src1_c, nullptr, &dst_c);
                c0 += n;
            }
            return;
        }
    }
    // Pascal has no MMQ: quantized batches of 9..127 columns (verify batches, short prompts, follow-up chat turns) take the fused tile kernel (tile-mm.cu)
    if (ggml_cuda_tile_mm_try(ctx, src0, src1, dst)) {
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst)) {
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, cc, warp_size, dst->ne[2])) {
            return false;
        } else if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && src0->ne[0] % 2 == 0) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_lru_decide(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids  = dst->src[0];
    ggml_tensor * state      = dst->src[1];

    const int n_expert = ggml_get_op_params_i32(dst, 0);
    const int n_slot   = ggml_get_op_params_i32(dst, 1);

    GGML_ASSERT(ids->nb[0] == ggml_type_size(ids->type));
    const int ids_stride = (int) (ids->nb[1] / ggml_type_size(ids->type));

    const int n_used   = (int) ids->ne[0];
    const int n_tokens = (int) ids->ne[1];
    int32_t * fill_list = (int32_t *) dst->data + (size_t) n_used * n_tokens;
    const int exclusive = ggml_nelements(state) >= 2 * (int64_t) n_expert + 2 * (int64_t) n_slot + 3;
    const int remap = ggml_get_op_params_i32(dst, 5);
    if (!remap) {
        ggml_cuda_lru_mirror_mark_dirty(ctx, state);
    }
    ggml_lru_ctrl * ctrl;
    memcpy(&ctrl, (const char *) dst->op_params + 8, sizeof(ctrl));
    const int layer = ggml_get_op_params_i32(dst, 4);
    const int tail  = remap ? 0 : ggml_get_op_params_i32(dst, 6);
    int32_t * keep  = tail > 0 ? fill_list + 3 * (size_t) n_slot + 1 : nullptr;
    static const int tail_stats = [] { const char * e = getenv("GGML_CUDA_LRU_TAIL_STATS"); return e && atoi(e) != 0; }();
    int dev = 0;
    cudaGetDevice(&dev);
    // victim stash: every decide of an exclusive cache keeps the ring's hazard rule once a ring exists; allocation only in a pass
    lru_stash_ctl * stash = exclusive && !remap && ctrl == nullptr && n_expert <= 4096 ? ctx.lru_stash_ctl : nullptr;
    const int stash_alloc = stash != nullptr && ctx.lru_stash_armed && layer < 1024;
    if (stash_alloc) {
        ctx.lru_stash_dirty = true;
    }

    k_lru_decide<<<1, WARP_SIZE, 0, ctx.stream()>>>(
        (const int32_t *) ids->data, (int32_t *) dst->data,
        (int32_t *) state->data, fill_list,
        n_used, n_tokens, n_expert, n_slot, ids_stride, exclusive, remap ? nullptr : ctrl, layer, dev == 0, dev, remap,
        tail, keep, tail > 0 && tail_stats, ggml_cuda_pass_fill_counter(dev), stash, stash_alloc);
}

static lru_fill_desc ggml_cuda_lru_fill_desc(const ggml_tensor * dst) {
    const ggml_tensor * pool = dst->src[1];
    ggml_tensor * src;
    memcpy(&src, dst->op_params, sizeof(src));
    GGML_ASSERT(pool->nb[2] % 16 == 0);
    GGML_ASSERT(src->nb[2] % 16 == 0);
    {   // phase LND: a lent pool has no device memory -- llama_context returns the loan before any batch that decides
        bool lent = false;
        ggml_cuda_lend_redirect(pool->data, &lent);
        GGML_ASSERT(!lent && "LRU fill into a lent expert pool");
    }

    // under a device split this dispatch runs once per device with a pool view of that device's slice, so the source offset
    // needs the device index (device i holds slice i of an even split)
    lru_fill_desc d{};
    d.src = (char *) src->data; d.pool = (char *) pool->data;
    d.swap = ggml_get_op_params_i32(dst, 3);
    d.src_estride = src->nb[2]; d.estride = pool->nb[2];
    int dev = 0;
    if (ggml_get_op_params_i32(dst, 7)) {
        // exclusive: the host pool holds each device's slices contiguously ([device][host slot][slice]), slice = this
        // device's pool slot bytes; the number of devices = full expert bytes / slice
        const size_t es = pool->nb[2];
        if (src->nb[2] != es) {
            cudaGetDevice(&dev);
        }
        d.src_estride = es; d.seg_bytes = es; d.n_rows = 1; d.src_row_stride = 0;
        d.src_off = (size_t) dev * (size_t) src->ne[2] * es;
        d.vec = es % 16 == 0 && (uintptr_t) src->data % 16 == 0;
        return d;
    }
    if (pool->nb[1] != src->nb[1]) {          // columnar: local rows are column slices of the source rows (ne[0] split)
        cudaGetDevice(&dev);
        d.seg_bytes = pool->nb[1]; d.n_rows = pool->ne[1]; d.src_row_stride = src->nb[1]; d.src_off = (size_t) dev * pool->nb[1];
    } else {                                  // whole rows: this device holds a slice of the row set (or the whole pool)
        if (pool->ne[1] != src->ne[1]) {
            cudaGetDevice(&dev);
        }
        d.seg_bytes = pool->nb[2]; d.n_rows = 1; d.src_row_stride = 0; d.src_off = (size_t) dev * pool->ne[1] * pool->nb[1];
    }
    d.vec = d.seg_bytes % 16 == 0 && d.src_row_stride % 16 == 0 && d.src_off % 16 == 0 && (uintptr_t) src->data % 16 == 0;
    return d;
}

// exclusive LRU, staged write-back: save each fill's victim (pool slot, this device's slice) to staging[k][j] (device memory),
// before the fill overwrites the slot ...
static __global__ void k_lru_save_victims(const int32_t * __restrict__ fill_list, int n_slot, const lru_fill_descs descs,
                                          char * __restrict__ staging, const size_t koff0, const size_t koff1, const size_t koff2) {
    const lru_fill_desc & d = descs.d[blockIdx.z];
    const size_t koff = blockIdx.z == 0 ? koff0 : blockIdx.z == 1 ? koff1 : koff2;
    const int n_fill = fill_list[3 * n_slot];
    for (int j = blockIdx.y; j < n_fill; j += gridDim.y) {
        const int32_t s = fill_list[3 * j + 1];
        const uint4 * ps = (const uint4 *) (d.pool + (size_t) s * d.estride);
        uint4 * pd = (uint4 *) (staging + koff + (size_t) j * d.estride);
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < d.estride / 16; i += (size_t) gridDim.x * blockDim.x) {
            pd[i] = ps[i];
        }
    }
}

// ... and write them to their host slots on a side stream while the matmuls run (each device writes its own slice bytes)
static __global__ void k_lru_write_back(const int32_t * __restrict__ fill_list, int n_slot, const lru_fill_descs descs,
                                        const char * __restrict__ staging, const size_t koff0, const size_t koff1, const size_t koff2) {
    const lru_fill_desc & d = descs.d[blockIdx.z];
    const size_t koff = blockIdx.z == 0 ? koff0 : blockIdx.z == 1 ? koff1 : koff2;
    const int n_fill = fill_list[3 * n_slot];
    for (int j = blockIdx.y; j < n_fill; j += gridDim.y) {
        const int32_t h = fill_list[3 * j + 2];
        const char * st = staging + koff + (size_t) j * d.estride;
        char * hd = d.src + (size_t) h * d.src_estride + d.src_off;
        const size_t rs = d.n_rows > 1 ? d.src_row_stride : d.seg_bytes;
        if (d.vec) {
            const size_t seg16 = d.seg_bytes / 16, total = d.n_rows * seg16;
            for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
                const size_t row = i / seg16, c = i % seg16;
                ((uint4 *) (hd + row * rs))[c] = ((const uint4 *) (st + row * d.seg_bytes))[c];
            }
        } else {
            const size_t total = d.n_rows * d.seg_bytes;
            for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < total; i += (size_t) gridDim.x * blockDim.x) {
                const size_t row = i / d.seg_bytes, b = i % d.seg_bytes;
                hd[row * rs + b] = st[row * d.seg_bytes + b];
            }
        }
    }
}

static constexpr int LRU_STAGING_FILLS = 32;   // fills per call the staging buffer holds; more -> in-place swap

// fills nodes[0..n) share one fill list (the gate/up/down fills of a layer): one launch
// p100-series LRU fill overlap (GGML_CUDA_LRU_OVERLAP=1, opt-in): the decode fill (in-place swap) runs on a high-priority side
// stream; the expert matvec on that pool computes its resident entries first, then waits for the fill (mmvq.cu); every other reader
// of a filled pool, LRU_ASSEMBLE, the end of the graph and synchronize wait for the fill first. Off with GGML_CUDA_MMVQ_LB (that path
// could take the matvec without the split).
static bool ggml_cuda_lru_overlap_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_LRU_OVERLAP");
        const char * lb = getenv("GGML_CUDA_MMVQ_LB");
        return e != nullptr && atoi(e) != 0 && !(lb != nullptr && atoi(lb) != 0);
    }();
    return on;
}

void ggml_cuda_lru_ovl_join(ggml_backend_cuda_context & ctx) {
    if (ctx.lru_ovl_active) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), ctx.lru_ovl_fill_event, 0));
        ctx.lru_ovl_active = false;
    }
}

bool ggml_cuda_lru_ovl_reads_pool(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (!ctx.lru_ovl_active || t == nullptr || t->data == nullptr) {
        return false;
    }
    const char * d = (const char *) t->data;
    for (int k = 0; k < ctx.lru_ovl_npools; ++k) {
        if (d >= ctx.lru_ovl_pool[k] && d < ctx.lru_ovl_pool[k] + ctx.lru_ovl_pool_bytes[k]) {
            return true;
        }
    }
    return false;
}

// before node i (and the nodes a fusion may take with it): wait for an in-flight fill unless the only pool readers are expert
// matvecs that split themselves (MUL_MAT_ID with <= MMVQ_MAX_BATCH_SIZE tokens)
static void ggml_cuda_lru_ovl_guard(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const int last = std::min(cgraph->n_nodes, i + 4);
    for (int n = i; n < last && ctx.lru_ovl_active; ++n) {
        const ggml_tensor * node = cgraph->nodes[n];
        if (node->op == GGML_OP_LRU_ASSEMBLE) {
            ggml_cuda_lru_ovl_join(ctx);
            return;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (ggml_cuda_lru_ovl_reads_pool(ctx, node->src[j]) &&
                    !(node->op == GGML_OP_MUL_MAT_ID && node->ne[2] <= MMVQ_MAX_BATCH_SIZE)) {
                ggml_cuda_lru_ovl_join(ctx);
                return;
            }
        }
    }
}

static void ggml_cuda_lru_fill_n(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n) {
    const ggml_tensor * fill_list = nodes[0]->src[0];
    const int n_slot = (int) ((fill_list->ne[0] - 1) / 3);
    const int n_ids  = ggml_get_op_params_i32(nodes[0], 2);   // at most this many fills (0: unknown -> n_slot)
    int rows = std::max(1, std::min(n_slot, n_ids > 0 ? n_ids : n_slot));
    lru_fill_descs descs{};
    for (int k = 0; k < n; k++) {
        descs.d[k] = ggml_cuda_lru_fill_desc(nodes[k]);
    }
    // p100-series fill grid (PTM2): blocks whose fill-list row is past n_fill only read the count and exit, but sm_60 still
    // dispatches every one (~36 ns per block): 64 x 40 x 3 blocks at a 4-token verify = ~277 us per layer with nothing to fill.
    // The block rows walk the fill list, so a few rows cover any count; GGML_CUDA_LRU_FILL_ROWS (default 4, 0 = one row per id as
    // before), GGML_CUDA_LRU_FILL_BX blocks per slice (default 32; fillbench: 32 moves a fill faster than 64 or 128)
    static const int fill_rows = [] { const char * e = getenv("GGML_CUDA_LRU_FILL_ROWS"); return e ? atoi(e) : 4; }();
    static const int fill_bx   = [] { const char * e = getenv("GGML_CUDA_LRU_FILL_BX"); return e && atoi(e) > 0 ? atoi(e) : 32; }();
    static const bool fill_ab  = ggml_cuda_ab_listed("fillgrid");
    const bool old_grid = fill_rows <= 0 || (fill_ab && ggml_cuda_ab_arm() == 1);
    if (!old_grid) {
        rows = std::min(rows, fill_rows);
    }
    const dim3 grid(old_grid ? 64 : fill_bx, rows, n), block(256);
    const int32_t * fl = (const int32_t *) fill_list->data;
    ggml_lru_ctrl * ctrl;
    memcpy(&ctrl, (const char *) nodes[0]->op_params + 16, sizeof(ctrl));
    const int layer = ggml_get_op_params_i32(nodes[0], 6);

    // victim stash: the decide encoded ring slots when the cache is exclusive (same condition as in ggml_cuda_lru_decide)
    lru_stash_args st{};
    {
        ggml_tensor * src0;
        memcpy(&src0, nodes[0]->op_params, sizeof(src0));
        st.decode = ctx.lru_stash_ctl != nullptr && ctrl == nullptr && ggml_get_op_params_i32(nodes[0], 7) && src0->ne[2] <= 4096;
        if (st.decode) {
            size_t sum = 0;
            bool ok = true;
            for (int k = 0; k < n; k++) {
                st.koff[k] = (uint32_t) sum;
                sum += descs.d[k].n_rows * descs.d[k].seg_bytes;
                ok = ok && descs.d[k].vec && descs.d[k].swap && descs.d[k].n_rows == 1;
            }
            ctx.lru_stash_need = std::max(ctx.lru_stash_need, sum);
            st.use    = ok && ctx.lru_stash != nullptr && sum <= ctx.lru_stash_stride;
            st.rec    = ctx.lru_stash_rec;
            st.buf    = ctx.lru_stash;
            st.stride = ctx.lru_stash_stride;
        }
    }
    int dev = 0;
    if (ctrl != nullptr) {
        cudaGetDevice(&dev);
        if (ctx.lru_counter == nullptr) {
            CUDA_CHECK(cudaMalloc(&ctx.lru_counter, sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(ctx.lru_counter, 0, sizeof(unsigned int)));
        }
    }

    // exclusive: staged write-back, opt-in (GGML_CUDA_LRU_STAGED=1). WB (10-13): identical text but SLOWER than the in-place
    // swap (Flash-Next 288 slots 22.5 vs 28.4 t/s, Qwen Q5 96 slots 28.1 vs 34.3): two extra kernels + a main/side-stream
    // event round trip per layer cost more than the write-back they hide on the decode path
    static const bool staged_on = [] { const char * e = getenv("GGML_CUDA_LRU_STAGED"); return e != nullptr && atoi(e) != 0; }();
    bool staged = staged_on && descs.d[0].swap && rows <= LRU_STAGING_FILLS;
    for (int k = 0; k < n && staged; k++) {
        staged = descs.d[k].estride % 16 == 0;
    }
    if (!staged) {
        if (ggml_cuda_lru_overlap_enabled() && ctrl == nullptr) {
            if (ctx.lru_ovl_stream == nullptr) {
                ggml_cuda_set_device(ctx.device);
                int lo = 0, hi = 0;
                CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
                CUDA_CHECK(cudaStreamCreateWithPriority(&ctx.lru_ovl_stream, cudaStreamNonBlocking, hi));
                CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_ovl_dec_event, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_ovl_fill_event, cudaEventDisableTiming));
            }
            ggml_cuda_lru_ovl_join(ctx);   // one fill in flight at a time
            CUDA_CHECK(cudaEventRecord(ctx.lru_ovl_dec_event, ctx.stream()));
            CUDA_CHECK(cudaStreamWaitEvent(ctx.lru_ovl_stream, ctx.lru_ovl_dec_event, 0));
            ggml_cuda_lru_wb_wait(ctx, ctx.lru_ovl_stream);
            k_lru_fill<<<grid, block, 0, ctx.lru_ovl_stream>>>(fl, n_slot, descs, ctrl, layer, dev, ctx.lru_counter, st);
            CUDA_CHECK(cudaEventRecord(ctx.lru_ovl_fill_event, ctx.lru_ovl_stream));
            ctx.lru_ovl_active = true;
            ctx.lru_ovl_fill   = fl;
            ctx.lru_ovl_nslot  = n_slot;
            ctx.lru_ovl_npools = n;
            for (int k = 0; k < n; k++) {
                ctx.lru_ovl_pool[k]       = descs.d[k].pool;
                ctx.lru_ovl_pool_bytes[k] = (size_t) n_slot * descs.d[k].estride;
            }
            return;
        }
        ggml_cuda_lru_wb_wait(ctx, ctx.stream());
        k_lru_fill<<<grid, block, 0, ctx.stream()>>>(fl, n_slot, descs, ctrl, layer, dev, ctx.lru_counter, st);
        static const int stash_chunk = [] { const char * e = getenv("GGML_CUDA_LRU_STASH_CHUNK"); return e && atoi(e) > 0 ? atoi(e) : 8; }();
        if (ctx.lru_stash_armed && ctx.lru_stash_dirty && ctx.lru_stash_hsnap == nullptr && ++ctx.lru_stash_calls >= stash_chunk) {
            ggml_cuda_lru_stash_flush(ctx, false);   // takes the entries of the fills before this one (this decide's snapshot)
        }
        return;
    }
    size_t koff[3] = { 0, 0, 0 }, need = 0;
    for (int k = 0; k < n; k++) {
        koff[k] = need;
        need += (size_t) LRU_STAGING_FILLS * descs.d[k].estride;
    }
    if (ctx.lru_wb_stream == nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.lru_wb_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_wb_event, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_fill_event, cudaEventDisableTiming));
    }
    if (need > ctx.lru_staging_size) {
        if (ctx.lru_staging != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.lru_wb_stream));
            CUDA_CHECK(cudaFree(ctx.lru_staging));
        }
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaMalloc(&ctx.lru_staging, need));
        ctx.lru_staging_size = need;
    }
    // the staging buffer and the host slots of the previous write-back must be free
    ggml_cuda_lru_wb_wait(ctx, ctx.stream());
    k_lru_save_victims<<<grid, block, 0, ctx.stream()>>>(fl, n_slot, descs, (char *) ctx.lru_staging, koff[0], koff[1], koff[2]);
    lru_fill_descs plain = descs;
    for (int k = 0; k < n; k++) {
        plain.d[k].swap = 0;
    }
    k_lru_fill<<<grid, block, 0, ctx.stream()>>>(fl, n_slot, plain, nullptr, 0, 0, nullptr, st);
    CUDA_CHECK(cudaEventRecord(ctx.lru_fill_event, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.lru_wb_stream, ctx.lru_fill_event, 0));
    const dim3 grid_wb(8, rows, n);
    k_lru_write_back<<<grid_wb, block, 0, ctx.lru_wb_stream>>>(fl, n_slot, descs, (const char *) ctx.lru_staging, koff[0], koff[1], koff[2]);
    CUDA_CHECK(cudaEventRecord(ctx.lru_wb_event, ctx.lru_wb_stream));
    ctx.lru_wb_pending = true;
}

static void ggml_cuda_lru_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_lru_fill_n(ctx, &dst, 1);
}

// per-pass timer op marks (GGML_CUDA_PASS_TIMER_OPS): layer from the "<name>-<il>" suffix, fill bytes per fill on this device
static int ggml_cuda_pt_layer(const char * name) {
    const char * d = strrchr(name, '-');
    return d != nullptr && d[1] >= '0' && d[1] <= '9' ? atoi(d + 1) : -1;
}

struct ggml_cuda_pt_op_scope {
    int idx = -1;
    cudaStream_t stream = nullptr;
    const int32_t * fill_count = nullptr;
    ~ggml_cuda_pt_op_scope() {
        ggml_cuda_pass_op_end(idx, stream, fill_count);
    }
    void begin(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
        const ggml_tensor * node = cgraph->nodes[i];
        int kind = 0, ntok = 0;
        long long bytes = 0;
        switch (node->op) {
            case GGML_OP_LRU_DECIDE:
                ntok = (int) node->src[0]->ne[1];
                break;
            case GGML_OP_LRU_FILL: {
                kind = 1;
                const ggml_tensor * fl = node->src[0];
                int n = 1;
                if (i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 1]->src[0] == fl &&
                        cgraph->nodes[i + 2]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 2]->src[0] == fl) {
                    n = 3;   // fused gate/up/down fill (ggml_cuda_try_fuse)
                }
                for (int k = 0; k < n; k++) {
                    const lru_fill_desc d = ggml_cuda_lru_fill_desc(cgraph->nodes[i + k]);
                    bytes += (long long) (d.seg_bytes * d.n_rows);
                }
                fill_count = (const int32_t *) fl->data + 3 * ((fl->ne[0] - 1) / 3);
                ntok = ggml_get_op_params_i32(node, 2);
                break;
            }
            case GGML_OP_MUL_MAT_ID:
                kind = 2;
                ntok = (int) node->ne[2];
                break;
            default:
                return;
        }
        stream = ctx.stream();
        idx = ggml_cuda_pass_op_begin(ctx.device, stream, kind, ggml_cuda_pt_layer(node->name), bytes, ntok);
    }
};

// p100-series: prefill copy/compute overlap for LRU_ASSEMBLE (GGML_CUDA_LRU_ASYNC=0: on the main stream). The side stream gets
// a narrow grid (GGML_CUDA_LRU_ASYNC_GX, default 4 blocks per expert): zero-copy reads need only a few warps in flight to fill
// PCIe, and every SM the assembly takes is one the overlapped compute does not get.
static bool ggml_cuda_lru_async_enabled() {
    // opt-in (FZD: no gain; useful only with LLAMA_MOE_LRU_PREFETCH=1)
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LRU_ASYNC"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

static int ggml_cuda_lru_async_gx() {
    static const int gx = [] { const char * e = getenv("GGML_CUDA_LRU_ASYNC_GX"); return e ? std::max(1, atoi(e)) : 4; }();
    return gx;
}

static void ggml_cuda_lru_assemble_async(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    int slot = -1;
    for (int k = 0; k < ggml_backend_cuda_context::LRU_MAX_PENDING && cap == cudaStreamCaptureStatusNone; ++k) {
        if (ctx.lru_pending[k] == nullptr) {
            slot = k;
            break;
        }
    }
    if (slot < 0) {                      // capturing a CUDA graph, or too many in flight: in order on the main stream
        ggml_cuda_lru_assemble(ctx, dst);
        return;
    }
    if (ctx.lru_stream == nullptr) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.lru_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_fork_event, cudaEventDisableTiming));
        for (int k = 0; k < ggml_backend_cuda_context::LRU_MAX_PENDING; ++k) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx.lru_events[k], cudaEventDisableTiming));
        }
    }
    CUDA_CHECK(cudaEventRecord(ctx.lru_fork_event, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(ctx.lru_stream, ctx.lru_fork_event, 0));
    if (ggml_cuda_lru_dma_enabled()) {
        ggml_cuda_lru_assemble_dma(ctx, dst, ctx.lru_stream);   // missing experts by DMA on the side stream, pooled gather on main
    } else {
        ggml_cuda_lru_assemble(ctx, dst, ctx.lru_stream, ggml_cuda_lru_async_gx());
    }
    CUDA_CHECK(cudaEventRecord(ctx.lru_events[slot], ctx.lru_stream));
    ctx.lru_pending[slot] = dst;
    ctx.n_lru_pending++;
}

// before computing node i (and the nodes a fusion may take with it, at most a few): wait for any pending assembly they read.
// The window must stay small: the wait lands at the first node whose window reaches the reader, and a wide window (64)
// moved it to the start of the next layer, halving the overlap (LPF: 32.6 s of GPU idle in a 36K prefill). FZD showed the
// FZ run 2 mismatch was the slot count, not a race.
static void ggml_cuda_lru_wait_srcs(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const int last = std::min(cgraph->n_nodes, i + 8);
    for (int n = i; n < last && ctx.n_lru_pending > 0; ++n) {
        const ggml_tensor * node = cgraph->nodes[n];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src == nullptr) {
                continue;
            }
            for (int k = 0; k < ggml_backend_cuda_context::LRU_MAX_PENDING; ++k) {
                const ggml_tensor * p = ctx.lru_pending[k];
                if (p != nullptr && (src == p || src->view_src == p)) {
                    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), ctx.lru_events[k], 0));
                    ctx.lru_pending[k] = nullptr;
                    ctx.n_lru_pending--;
                }
            }
        }
    }
}

static void ggml_cuda_lru_drain(ggml_backend_cuda_context & ctx) {
    for (int k = 0; k < ggml_backend_cuda_context::LRU_MAX_PENDING && ctx.n_lru_pending > 0; ++k) {
        if (ctx.lru_pending[k] != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(ctx.device, 0), ctx.lru_events[k], 0));
            ctx.lru_pending[k] = nullptr;
            ctx.n_lru_pending--;
        }
    }
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne2)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return;
            } else {
                // MMVF reads src0 in pairs of values, so it needs an even number of columns
                if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && ne00 % 2 == 0) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return;
        }

        // Pascal: fp16 tile GEMM over all experts (tile-mm.cu) instead of MMQ's emulated-DP4A integer path
        if (ggml_cuda_tile_mm_id_try(ctx, src0, src1, ids, dst)) {
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_LRU_DECIDE:
            ggml_cuda_lru_decide(ctx, dst);
            break;
        case GGML_OP_LRU_FILL:
            ggml_cuda_lru_fill(ctx, dst);
            break;
        case GGML_OP_LRU_ASSEMBLE:
            if (ggml_cuda_lru_dma_enabled()) {
                ggml_cuda_lru_assemble_dma(ctx, dst, ctx.stream());
            } else {
                ggml_cuda_lru_assemble(ctx, dst);
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_lru_drain(*cuda_ctx);
    ggml_cuda_lru_ovl_join(*cuda_ctx);
    if (cuda_ctx->lru_wb_pending) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->lru_wb_event, 0));
        cuda_ctx->lru_wb_pending = false;
    }
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    if (cuda_ctx->lru_stash_ce_pending) {
        // victim stash, copy-engine mode: the pass has completed -> start the write-back now (the host samples meanwhile),
        // not at the next pass
        ggml_cuda_set_device(cuda_ctx->device);
        if (ggml_cuda_lru_stash_worker_post(*cuda_ctx, *(volatile uint32_t *) cuda_ctx->lru_stash_hsnap)) {
            cuda_ctx->lru_stash_flushed    = true;
            cuda_ctx->lru_stash_ce_pending = false;
        } else {
            ggml_cuda_lru_stash_flush_ce(*cuda_ctx);
        }
    }

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes, and MROPE / IMROPE (#32500 port; GGML_CUDA_NORM_ROPE_MROPE=0 turns those off)
    const int mode = ((const int32_t *) rope->op_params)[2];
    static const bool fuse_mrope = [] { const char * e = getenv("GGML_CUDA_NORM_ROPE_MROPE"); return !(e && atoi(e) == 0); }();
    const bool mrope_ok = fuse_mrope && (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !mrope_ok) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
        // p100-series: the #28175 guard kernel (grid.y/z > 65535) has no MROPE path
        if (rms_norm->src[0]->ne[2] > UINT16_MAX || rms_norm->src[0]->ne[3] > UINT16_MAX) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

// true if nodes[idx] is not a graph output and all its uses are by nodes[lo..hi]
static bool ggml_cuda_uses_within(const ggml_cgraph * cgraph, int idx, int lo, int hi) {
    const ggml_tensor * t = cgraph->nodes[idx];
    if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    int n = 0;
    for (int j = lo; j <= hi; ++j) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            n += cgraph->nodes[j]->src[s] == t;
        }
    }
    return n == ggml_node_get_use_count(cgraph, idx);
}

// indices of the next n nodes after node_idx that are not views/no-ops (within `window` positions)
static int ggml_cuda_next_real_nodes(const ggml_cgraph * cgraph, int node_idx, int * idx, int n, int window = 32) {
    int found = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j <= node_idx + window && found < n; ++j) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            idx[found++] = j;
        }
    }
    return found;
}

// rs_replay (#31669): build_rs wraps every gather in ~9 view / empty nodes (states reshape, zero-fill view + its empty fill, output
// view, extra-state view + destination view + empty cpy, reshape_4d), so the state gather, the 3 pending gathers and the gdn span
// ~40 graph positions; the matchers still check every real node they skip
// (GGML_CUDA_GDN_WINDOW=<positions> overrides it, e.g. 32 = the generic window, for an A/B)
static int ggml_cuda_gdn_window() {
    static const int w = [] { const char * e = getenv("GGML_CUDA_GDN_WINDOW"); return e ? std::max(1, atoi(e)) : 128; }();
    return w;
}
#define GGML_CUDA_GDN_WINDOW ggml_cuda_gdn_window()

// a and b are the same tensor memory or do not overlap
static bool ggml_cuda_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 == b0 || a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
}

// one sequence: get_rows(conv state) -> concat(state, x^T) -> K x cpy(last columns -> cache slot) -> ssm_conv -> silu
// runs as one kernel that reads and writes the cache rows directly (ggml_cuda_op_ssm_conv_state).
// p100-series: K = n_rs_seq + 1 rollback slots (slot s ends s tokens earlier, [TAG_RECURRENT_ROLLBACK_SPLITS]); each slot copy may
// go through a cont of its view (qwen4exp's build_conv_state_at); x may be a strided view (qwen4exp's merged qkv|z matmul); since #30878 qwen35's
// slots arrive as one set_rows over overlapping windows instead (matched below)
// rs_s_slot_rev is a host input: the scheduler hands the CUDA graph its copy, named "<backend>#rs_s_slot_rev#<n>"
static bool ggml_cuda_is_slot_rev(const ggml_tensor * t) {
    const char * p = strstr(t->name, "rs_s_slot_rev");
    if (p == nullptr) {
        return false;
    }
    const char e = p[strlen("rs_s_slot_rev")];
    return (p == t->name && e == '\0') || (p > t->name && p[-1] == '#' && e == '#');
}

// since #31660 build_conv_state_store builds the slot order in the graph, per conv layer:
// rev = view_1d(cast_i32(scale_bias(arange(0, K, 1), -1, K - 1)), Kw at offset K - Kw) = {Kw - 1, ..., 0}.
// On a match, chain = the arange / scale / cast nodes behind rev.
static bool ggml_cuda_is_slot_order(const ggml_tensor * rev, int64_t K, int64_t Kw, const ggml_tensor * chain[3]) {
    const ggml_tensor * cast = rev->view_src;
    if (rev->op != GGML_OP_VIEW || cast == nullptr || rev->src[0] != cast || rev->type != GGML_TYPE_I32 || ggml_nelements(rev) != Kw ||
        rev->view_offs != (size_t) (K - Kw) * sizeof(int32_t) ||
        cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_I32 || !ggml_is_contiguous(cast) || ggml_nelements(cast) != K) {
        return false;
    }
    const ggml_tensor * scale = cast->src[0];
    if (scale->op != GGML_OP_SCALE || scale->type != GGML_TYPE_F32 || ggml_nelements(scale) != K ||
        ggml_get_op_params_f32(scale, 0) != -1.0f || ggml_get_op_params_f32(scale, 1) != (float) (K - 1)) {
        return false;
    }
    const ggml_tensor * ar = scale->src[0];
    if (ar->op != GGML_OP_ARANGE || ar->type != GGML_TYPE_F32 || ggml_nelements(ar) != K ||
        ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 1) != (float) K || ggml_get_op_params_f32(ar, 2) != 1.0f) {
        return false;
    }
    chain[0] = ar;
    chain[1] = scale;
    chain[2] = cast;
    return true;
}

static int ggml_cuda_try_ssm_conv_state_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    constexpr int max_slots = 8;
    const ggml_tensor * rows = cgraph->nodes[i];
    // a single row: one sequence, so no other sequence writes the rows we read
    if (rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || rows->src[0]->type != GGML_TYPE_F32 ||
        rows->src[1]->type != GGML_TYPE_I32 || ggml_nrows(rows) != 1 || rows->src[0]->nb[0] != sizeof(float)) {
        return 0;
    }

    int idx[2*max_slots + 3];
    const int n_idx = ggml_cuda_next_real_nodes(cgraph, i, idx, 2*max_slots + 3);
    if (n_idx < 4) {
        return 0;
    }
    const ggml_tensor * concat = cgraph->nodes[idx[0]];
    if (concat->op != GGML_OP_CONCAT) {
        return 0;
    }

    // concat(state, transpose(x), dim 0): [d_conv - 1 + n_t, nr, 1]
    const ggml_tensor * st = concat->src[0];
    const ggml_tensor * xt = concat->src[1];
    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) ||
        st->view_src != rows || st->view_offs != 0 || !ggml_is_contiguous(st) || st->ne[2] != 1 ||
        ggml_nelements(st) != ggml_nelements(rows) ||
        xt->op != GGML_OP_TRANSPOSE) {
        return 0;
    }
    const ggml_tensor * x = xt->src[0];
    const int64_t n_t = x->ne[1];
    const int64_t nr  = x->ne[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || st->ne[1] != nr ||
        n_t > 32 || nr % 128 != 0) {
        return 0;
    }

    // the slot copies: [cont] cpy(view of d_conv - 1 columns of concat, cache row of the slot); slot s ends s tokens earlier and
    // starts at column max(0, n_t - s). qwen35's build_conv_state emits slot K-1 first, qwen4exp's build_conv_state_at slot 0 first
    const int64_t nc = st->ne[0] + 1; // d_conv
    const ggml_tensor * cache = rows->src[0]->view_src ? rows->src[0]->view_src : rows->src[0];
    size_t  offs[max_slots];
    float * dsts[max_slots];
    int K = 0;
    int j = 1;
    while (j < n_idx && K < max_slots) {
        const ggml_tensor * n = cgraph->nodes[idx[j]];
        const ggml_tensor * cont = nullptr;
        if (n->op == GGML_OP_CONT && j + 1 < n_idx) {
            cont = n;
            n = cgraph->nodes[idx[j + 1]];
        }
        if (n->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * last = cont ? cont->src[0] : n->src[0];
        const ggml_tensor * dst  = n->src[1];
        if (cont && (n->src[0] != cont || cont->type != GGML_TYPE_F32 || !ggml_are_same_shape(cont, last))) {
            return 0;
        }
        if (last->view_src != concat || last->ne[0] != nc - 1 || last->ne[1] != nr || last->ne[2] != 1 ||
            last->nb[0] != sizeof(float) || last->nb[1] != concat->nb[1] || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || ggml_nelements(dst) != (nc - 1) * nr || dst->view_src != cache) {
            return 0;
        }
        offs[K] = last->view_offs;
        dsts[K] = (float *) dst->data;
        K++;
        j += cont ? 2 : 1;
    }
    // delta_net_base's build_conv_state with rollback slots (#30878): one set_rows(slots, windows, rs_s_slot_rev) instead of the
    // copies. windows = Kw overlapping (one element apart) views of concat starting at column n_t - (Kw - 1), Kw = min(n_t + 1, K);
    // rs_s_slot_rev = {Kw - 1, ..., 0} (filled on the host; the graph sees the scheduler's copy), so slot s gets the columns starting
    // at n_t - s; slots >= Kw are not written. Matched as Kw slots, which the kernel writes the same way.
    // Since #31660 every rollback arch (qwen4exp too) stores this way with Kw = min(n_t, K), and rev is built in the graph right
    // before the set_rows (arange -> scale_bias -> cast, see ggml_cuda_is_slot_order); those nodes only feed rev and are skipped.
    const ggml_tensor * chain[3] = { nullptr, nullptr, nullptr };
    int n_chain = 0;
    if (K == 0 && j + 3 < n_idx && cgraph->nodes[idx[j]]->op == GGML_OP_ARANGE && cgraph->nodes[idx[j + 3]]->op == GGML_OP_SET_ROWS) {
        n_chain = 3;
    }
    if (K == 0 && j + n_chain < n_idx && cgraph->nodes[idx[j + n_chain]]->op == GGML_OP_SET_ROWS) {
        const ggml_tensor * sr   = cgraph->nodes[idx[j + n_chain]];
        const ggml_tensor * win  = sr->src[0];
        const ggml_tensor * rev  = sr->src[1];
        const int64_t       Kw   = win->ne[1];
        const size_t        rowb = (size_t) (nc - 1) * nr * sizeof(float);
        if (sr->type != GGML_TYPE_F32 || sr->view_src != cache || sr->ne[0] != nc - 1 || sr->ne[1] < Kw || sr->ne[2] != nr ||
            sr->ne[3] != 1 || sr->nb[0] != sizeof(float) || sr->nb[2] != (size_t) (nc - 1) * sizeof(float) ||
            sr->nb[1] % sizeof(float) != 0 || sr->nb[1] < rowb ||
            win->view_src != concat || win->type != GGML_TYPE_F32 || win->ne[0] != nc - 1 || win->ne[2] != nr || win->ne[3] != 1 ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != concat->nb[1] ||
            Kw < 1 || Kw > max_slots || win->view_offs != (size_t) (n_t - (Kw - 1)) * sizeof(float) ||
            rev->type != GGML_TYPE_I32 || ggml_nelements(rev) != Kw) {
            return 0;
        }
        const bool host_rev  = ggml_cuda_is_slot_rev(rev) && Kw == std::min<int64_t>(n_t + 1, sr->ne[1]);
        const bool graph_rev = !host_rev && Kw == std::min<int64_t>(n_t, sr->ne[1]) && ggml_cuda_is_slot_order(rev, sr->ne[1], Kw, chain);
        if (!host_rev && !graph_rev) {
            return 0;
        }
        // the chain is either exactly the nodes between concat and the set_rows (skipped), or outside this window (runs as usual)
        if (n_chain == 3 && (!graph_rev || cgraph->nodes[idx[j]] != chain[0] || cgraph->nodes[idx[j + 1]] != chain[1] ||
                cgraph->nodes[idx[j + 2]] != chain[2])) {
            return 0;
        }
        for (int k = 0; k < Kw; ++k) {
            offs[k] = (size_t) (n_t - k) * sizeof(float);
            dsts[k] = (float *) ((char *) sr->data + k * sr->nb[1]);
        }
        K = (int) Kw;
        j += n_chain + 1;
    }
    if (K == 0 || j + 1 >= n_idx) {
        return 0;
    }
    float * slot_dst[max_slots];
    bool asc = true, desc = true;
    for (int k = 0; k < K; ++k) {
        asc  = asc  && offs[k] == (size_t) std::max<int64_t>(0, n_t - k)           * sizeof(float);
        desc = desc && offs[k] == (size_t) std::max<int64_t>(0, n_t - (K - 1 - k)) * sizeof(float);
    }
    if (!asc && !desc) {
        return 0;
    }
    for (int k = 0; k < K; ++k) {
        slot_dst[asc ? k : K - 1 - k] = dsts[k];
    }
    const ggml_tensor * conv = cgraph->nodes[idx[j]];
    ggml_tensor *       silu = cgraph->nodes[idx[j + 1]];
    const int last_idx = idx[j + 1];
    if (conv->op != GGML_OP_SSM_CONV || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    // the slots are evenly spaced rows of the cache (slot s at row s * mem_size + head)
    const int64_t slot_stride = K > 1 ? (int64_t) (slot_dst[1] - slot_dst[0]) : 0;
    for (int k = 2; k < K; ++k) {
        if (slot_dst[k] - slot_dst[k - 1] != slot_stride) {
            return 0;
        }
    }

    // ssm_conv(concat, w) -> silu
    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != concat || w->type != GGML_TYPE_F32 || w->ne[0] != nc || w->ne[1] != nr ||
        nc != 4 || silu->src[0] != conv || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || silu->ne[0] != nr || silu->ne[1] != n_t || silu->ne[2] != 1) {
        return 0;
    }

    // the kernel reads x[t] before it writes dst[t] for the same element: in place only with the same layout
    if (!ggml_cuda_same_or_disjoint(x, silu) || (x->data == silu->data && !ggml_is_contiguous(x))) {
        return 0;
    }

    // the skipped nodes must not be used outside of the matched nodes (the cpys / set_rows write the cache and have no users;
    // the slot-order cast is checked like any other node)
    for (int jj = i; jj < last_idx; ++jj) {
        if ((cgraph->nodes[jj]->op == GGML_OP_CPY && cgraph->nodes[jj] != chain[2]) || cgraph->nodes[jj]->op == GGML_OP_SET_ROWS) {
            continue;
        }
        if (!ggml_cuda_uses_within(cgraph, jj, i + 1, last_idx)) {
            return 0;
        }
    }

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, x, w, rows->src[0], rows->src[1], slot_dst[0], K, slot_stride, silu);
    return last_idx - i;
}

// rs_replay (#31669) conv window of one sequence, delta_net_base::build_conv_state_replay:
//   rows = get_rows(conv cache, ids) (one row: the history [channels, n_hist], window then pending columns)
//   win  = get_rows(view of rows [channels, n_hist, 1], win_cols)   (the n_conv = d_conv - 1 window columns)
//   cols = concat(win, x, dim 1)                                     [channels, n_conv + n_t, 1]
//   cpy(view of the last n_dst columns of cols, history columns 0 .. n_dst - 1 of the cache row at head)
//   cont(transpose(cols)) -> ssm_conv(w) -> silu                     (the cpy and the cont in either order)
// runs as one kernel (ggml_cuda_op_ssm_conv_replay) that reads the window from the cache and writes the tail back.
static int ggml_cuda_try_ssm_conv_replay_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rows = cgraph->nodes[i];
    if (rows->op != GGML_OP_GET_ROWS || rows->type != GGML_TYPE_F32 || rows->src[0]->type != GGML_TYPE_F32 ||
        rows->src[1]->type != GGML_TYPE_I32 || ggml_nrows(rows) != 1 || rows->src[0]->nb[0] != sizeof(float)) {
        return 0;
    }
    int idx[6];
    if (ggml_cuda_next_real_nodes(cgraph, i, idx, 6, GGML_CUDA_GDN_WINDOW) != 6) {
        return 0;
    }
    const ggml_tensor * win    = cgraph->nodes[idx[0]];
    const ggml_tensor * concat = cgraph->nodes[idx[1]];
    if (win->op != GGML_OP_GET_ROWS || concat->op != GGML_OP_CONCAT) {
        return 0;
    }
    const ggml_tensor * hist     = win->src[0];
    const ggml_tensor * win_cols = win->src[1];
    const int64_t nr     = hist->ne[0];
    const int64_t n_conv = win->ne[1];
    // the history: a view of the gathered row, channels first, one sequence
    if (hist->view_src != rows || hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) || hist->ne[2] != 1 || hist->ne[3] != 1 ||
        hist->nb[1] < (size_t) nr * sizeof(float) || hist->view_offs + (hist->ne[1] - 1) * hist->nb[1] + nr * sizeof(float) > ggml_nbytes(rows) ||
        win_cols->type != GGML_TYPE_I32 || win_cols->ne[0] != n_conv || win_cols->nb[0] != sizeof(int32_t) ||
        win->type != GGML_TYPE_F32 || !ggml_is_contiguous(win) || win->ne[0] != nr || win->ne[2] != 1 || n_conv != 3 || nr % 128 != 0) {
        return 0;
    }
    // concat(win, x, 1)
    const ggml_tensor * x = concat->src[1];
    const int64_t n_t = x->ne[1];
    if (concat->src[0] != win || ggml_get_op_params_i32(concat, 0) != 1 || concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != nr || x->ne[2] != 1 || x->ne[3] != 1 || n_t < 1 || n_t > 32) {
        return 0;
    }
    // the tail store and the conv input, in either order
    const ggml_tensor * cpy  = cgraph->nodes[idx[2]];
    const ggml_tensor * cont = cgraph->nodes[idx[3]];
    if (cpy->op == GGML_OP_CONT && cont->op == GGML_OP_CPY) {
        std::swap(cpy, cont);
    }
    if (cpy->op != GGML_OP_CPY || cont->op != GGML_OP_CONT) {
        return 0;
    }
    const ggml_tensor * tail     = cpy->src[0];
    const ggml_tensor * hist_dst = cpy->src[1];
    const ggml_tensor * cache    = rows->src[0]->view_src ? rows->src[0]->view_src : rows->src[0];
    const int64_t       n_dst    = tail->ne[1];
    if (tail->view_src != concat || tail->ne[0] != nr || tail->ne[2] != 1 || tail->nb[0] != sizeof(float) || tail->nb[1] != concat->nb[1] ||
        n_dst < 1 || n_dst > n_conv + n_t || tail->view_offs != (size_t) (n_conv + n_t - n_dst) * concat->nb[1] ||
        hist_dst->type != GGML_TYPE_F32 || hist_dst->view_src != cache || hist_dst->nb[0] != sizeof(float) ||
        hist_dst->ne[0] != nr || hist_dst->ne[1] != n_dst || hist_dst->ne[2] != 1 || hist_dst->nb[1] % sizeof(float) != 0 ||
        (n_dst > 1 && hist_dst->nb[1] < (size_t) nr * sizeof(float))) {
        return 0;
    }
    const ggml_tensor * tr = cont->src[0];
    if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != concat || cont->type != GGML_TYPE_F32 ||
        cont->ne[0] != n_conv + n_t || cont->ne[1] != nr || cont->ne[2] != 1) {
        return 0;
    }
    // ssm_conv(cont, w) -> silu
    const ggml_tensor * conv = cgraph->nodes[idx[4]];
    ggml_tensor *       silu = cgraph->nodes[idx[5]];
    const ggml_tensor * w    = conv->src[1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cont || w->type != GGML_TYPE_F32 || w->ne[0] != n_conv + 1 || w->ne[1] != nr ||
        w->nb[0] != sizeof(float) ||
        silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || silu->ne[0] != nr || silu->ne[1] != n_t || silu->ne[2] != 1) {
        return 0;
    }
    // the kernel reads x[t] before it writes dst[t] for the same element: in place only with the same layout
    if (!ggml_cuda_same_or_disjoint(x, silu) || (x->data == silu->data && !ggml_is_contiguous(x))) {
        return 0;
    }
    const int last_idx = idx[5];
    // the matched nodes and the views of them must not be used outside of the window (the cpy writes the cache and has no
    // users). Other views and empty nodes in the window compute nothing (e.g. the window-column view that the first conv
    // layer adds for every layer, build_rs's empty extra-state copy).
    const ggml_tensor * own[6] = { rows, win, concat, cont, conv, silu };
    for (int jj = i; jj < last_idx; ++jj) {
        const ggml_tensor * n = cgraph->nodes[jj];
        if (n == cpy) {
            continue;
        }
        bool mine = false;
        for (const ggml_tensor * o : own) {
            mine = mine || n == o || (ggml_cuda_is_view_or_noop(n) && !ggml_is_empty(n) && n->view_src == o);
        }
        if (!mine) {
            if (!ggml_cuda_is_view_or_noop(n)) {
                return 0;
            }
            continue;
        }
        if (!ggml_cuda_uses_within(cgraph, jj, i + 1, last_idx)) {
            return 0;
        }
    }

    ggml_cuda_op_ssm_conv_replay(*cuda_ctx, x, w, rows->src[0], rows->src[1], hist->view_offs, hist->nb[1], win_cols,
            (float *) hist_dst->data, hist_dst->nb[1], (int) n_dst, silu);
    return last_idx - i;
}

// get_rows of one recurrent state row that only feeds the state of a single-sequence gated_delta_net decode step;
// the plain recurrence then reads the row from the cache itself (the chunked prefill form needs n_tokens >= 64)
static bool ggml_cuda_gdn_state_rows_ok(const ggml_tensor * rows, const ggml_tensor * gdn) {
    const ggml_tensor * s = gdn->src[5];
    return rows->op == GGML_OP_GET_ROWS && rows->type == GGML_TYPE_F32 && rows->src[0]->type == GGML_TYPE_F32 &&
        rows->src[1]->type == GGML_TYPE_I32 && ggml_nrows(rows) == 1 && rows->src[0]->nb[0] == sizeof(float) &&
        gdn->op == GGML_OP_GATED_DELTA_NET && gdn->type == GGML_TYPE_F32 && s->view_src == rows && s->view_offs == 0 &&
        ggml_is_contiguous(s) && ggml_nelements(s) == ggml_nelements(rows) && gdn->src[2]->ne[3] == 1 &&
        gdn->src[2]->ne[2] <= 32;
}

// rs_replay (#31669): the gdn also reads the pending k, v and gate|beta of its cells (src[6..8]), gathered by three get_rows
// with the state's row ids right before it. The fused paths run those gathers as they are (the kernel stores the new tokens'
// inputs into the same cache rows in the same launch, so reading the rows directly would race) and only fold the rest.
static bool ggml_cuda_gdn_pending_rows_ok(const ggml_cgraph * cgraph, const int * idx, const ggml_tensor * rows, const ggml_tensor * gdn) {
    if (gdn->src[6] == nullptr || gdn->src[7] == nullptr || gdn->src[8] == nullptr) {
        return false;
    }
    bool seen[3] = {};
    for (int c = 0; c < 3; ++c) {
        const ggml_tensor * pr = cgraph->nodes[idx[c]];
        if (pr->op != GGML_OP_GET_ROWS || pr->type != GGML_TYPE_F32 || pr->src[1]->type != GGML_TYPE_I32 ||
            pr->src[1]->data != rows->src[1]->data || !ggml_are_same_shape(pr->src[1], rows->src[1])) {
            return false;
        }
        int which = -1;
        for (int k = 0; k < 3; ++k) {
            const ggml_tensor * p = gdn->src[6 + k];
            if (p == pr || p->view_src == pr) {
                which = k;
            }
        }
        if (which < 0 || seen[which]) {
            return false;
        }
        seen[which] = true;
    }
    return true;
}

static void ggml_cuda_gdn_set_state_rows(ggml_cuda_gated_delta_net_fused_cache & cache, const ggml_tensor * rows) {
    cache.state_src        = (const float *) rows->src[0]->data;
    cache.state_ids        = (const int *) rows->src[1]->data;
    cache.state_row_stride = rows->src[0]->nb[1] / sizeof(float);
}

// p100-series diagnostic: GGML_CUDA_GDN_DEBUG=<n> logs (stderr) the first n refusals / hits of the GDN decode matchers with <= 8 tokens
static bool ggml_cuda_gdn_dbg(const char * what, int line, const ggml_tensor * gdn) {
    static const int lim = [] { const char * e = getenv("GGML_CUDA_GDN_DEBUG"); return e ? atoi(e) : 0; }();
    static std::atomic<int> n{0};
    if (lim > 0 && gdn != nullptr && gdn->src[2]->ne[2] <= 8 && n.fetch_add(1) < lim) {
        fprintf(stderr, "GDN_DEBUG %s line %d n_tokens %lld gdn %s\n", what, line, (long long) gdn->src[2]->ne[2], gdn->name);
    }
    return false;
}
#define GDN_REFUSE(gdn) do { ggml_cuda_gdn_dbg("refuse", __LINE__, (gdn)); return 0; } while (0)

// get_rows(recurrent state) [-> the 3 rs_replay pending get_rows] -> gated_delta_net
static int ggml_cuda_try_gdn_state_fusion(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    int nx[4];
    if (cgraph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    const int n = ggml_cuda_next_real_nodes(cgraph, i, nx, 4, GGML_CUDA_GDN_WINDOW);
    int gi = 0;
    if (n < 1) {
        return 0;
    }
    if (cgraph->nodes[nx[0]]->op != GGML_OP_GATED_DELTA_NET) {
        if (n < 4 || cgraph->nodes[nx[3]]->op != GGML_OP_GATED_DELTA_NET) {
            return 0;
        }
        gi = 3;
    }
    const int g_idx = nx[gi];
    ggml_tensor * gdn = cgraph->nodes[g_idx];
    if (!ggml_cuda_gdn_state_rows_ok(cgraph->nodes[i], gdn)) {
        GDN_REFUSE(gdn);
    }
    const bool replay = gdn->src[6] != nullptr;
    if (replay != (gi == 3) || (replay && !ggml_cuda_gdn_pending_rows_ok(cgraph, nx, cgraph->nodes[i], gdn))) {
        GDN_REFUSE(gdn);
    }
    for (int j = i; j < g_idx; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, g_idx)) {
            GDN_REFUSE(gdn);
        }
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, g_idx, cache);
    for (int c = 0; c < gi; ++c) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[nx[c]]);
    }
    ggml_cuda_gdn_dbg(cache.in_dst[0] ? "state-hit(in_dst)" : "state-hit(no in_dst)", __LINE__, gdn);
    ggml_cuda_gdn_set_state_rows(cache, cgraph->nodes[i]);
    ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
    return g_idx - i + skip;
}

// the decode pre-ops of gated_delta_net (S_v = 128, one sequence) run inside its kernel:
// q, k: scale(rms_norm(x)) (build_gdn_l2_norm), g = softplus(alpha + dt) * A, beta = sigmoid(b), state = get_rows(cache)
static int ggml_cuda_try_gdn_fusion(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM || ggml_cuda_info().devices[cuda_ctx->device].warp_size != 32) {
        return 0;
    }
    int idx[13];
    idx[0] = i;
    const int n_next = ggml_cuda_next_real_nodes(cgraph, i, idx + 1, 12, GGML_CUDA_GDN_WINDOW);
    if (n_next < 9) {
        return 0;
    }
    // rs_replay: the 3 pending get_rows sit between the state get_rows and the gdn
    const int gi = cgraph->nodes[idx[9]]->op == GGML_OP_GATED_DELTA_NET ? 9 : 12;
    if (gi == 12 && (n_next < 12 || cgraph->nodes[idx[12]]->op != GGML_OP_GATED_DELTA_NET)) {
        for (int c = 1; c <= n_next; ++c) {
            if (cgraph->nodes[idx[c]]->op == GGML_OP_GATED_DELTA_NET) {   // a gdn in reach, not where the matcher expects it
                char ops[512] = "";
                for (int d = 0; d <= n_next; ++d) {
                    const size_t l = strlen(ops);
                    snprintf(ops + l, sizeof(ops) - l, "%s%s(%s)", d ? " " : "", ggml_op_desc(cgraph->nodes[idx[d]]), cgraph->nodes[idx[d]]->name);
                }
                ggml_cuda_gdn_dbg(ops, __LINE__, cgraph->nodes[idx[c]]);
                break;
            }
        }
        return 0;
    }
    const ggml_tensor * rq   = cgraph->nodes[idx[0]];
    const ggml_tensor * sq   = cgraph->nodes[idx[1]];
    const ggml_tensor * rk   = cgraph->nodes[idx[2]];
    const ggml_tensor * sk   = cgraph->nodes[idx[3]];
    const ggml_tensor * add  = cgraph->nodes[idx[4]];
    const ggml_tensor * sp   = cgraph->nodes[idx[5]];
    const ggml_tensor * mul  = cgraph->nodes[idx[6]];
    const ggml_tensor * sig  = cgraph->nodes[idx[7]];
    const ggml_tensor * rows = cgraph->nodes[idx[8]];
    ggml_tensor *       gdn  = cgraph->nodes[idx[gi]];

    if (!ggml_cuda_gdn_state_rows_ok(rows, gdn) || gdn->src[2]->ne[0] != 128 || gdn->src[3]->ne[0] != 1) {
        GDN_REFUSE(gdn);
    }
    const bool replay = gdn->src[6] != nullptr;
    if (replay != (gi == 12) || (replay && !ggml_cuda_gdn_pending_rows_ok(cgraph, idx + 9, rows, gdn))) {
        GDN_REFUSE(gdn);
    }

    // q and k: scale(rms_norm(x), 1/sqrt(128)) over 128 columns, same eps and scale
    const ggml_tensor * q = rq->src[0];
    const ggml_tensor * k = rk->src[0];
    if (rk->op != GGML_OP_RMS_NORM || sq->op != GGML_OP_SCALE || sk->op != GGML_OP_SCALE || sq->src[0] != rq ||
        sk->src[0] != rk || gdn->src[0] != sq || gdn->src[1] != sk || rq->type != GGML_TYPE_F32 ||
        rk->type != GGML_TYPE_F32 || sq->type != GGML_TYPE_F32 || sk->type != GGML_TYPE_F32 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || q->ne[0] != 128 || !ggml_are_same_shape(q, k) ||
        !ggml_are_same_stride(q, k) || !ggml_is_contiguous_rows(q) ||
        ggml_get_op_params_f32(rq, 0) != ggml_get_op_params_f32(rk, 0) ||
        ggml_get_op_params_f32(sq, 0) != ggml_get_op_params_f32(sk, 0) ||
        ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f) {
        GDN_REFUSE(gdn);
    }

    // g = softplus(alpha + dt) * A with dt and A per head; alpha and b may be strided views (qwen4exp's merged beta|alpha matmul)
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * A     = mul->src[1];
    const int64_t       H     = gdn->src[2]->ne[1];
    if (add->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS ||
        mul->op != GGML_OP_MUL || sp->src[0] != add || mul->src[0] != sp || gdn->src[3]->view_src != mul ||
        alpha->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        alpha->nb[0] != sizeof(float) || alpha->ne[0] != H || alpha->ne[1] != gdn->src[2]->ne[2] ||
        ggml_nrows(alpha) != gdn->src[2]->ne[2] * gdn->src[2]->ne[3] || ggml_nelements(alpha) != ggml_nelements(gdn->src[3]) ||
        !ggml_is_contiguous(dt) || ggml_nelements(dt) != H || !ggml_is_contiguous(A) || ggml_nelements(A) != H ||
        !ggml_are_same_shape(alpha, add) || !ggml_are_same_shape(alpha, mul)) {
        GDN_REFUSE(gdn);
    }

    // beta = sigmoid(b)
    const ggml_tensor * b = sig->src[0];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || gdn->src[4] != sig ||
        sig->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(b, sig)) {
        GDN_REFUSE(gdn);
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, idx[gi], cache);
    // rs_replay: k, g and beta also feed the pending-input stores after the gdn; only when the kernel writes them (the stores
    // are fused: in_dst) may the pre-ops vanish, and then those stores count as uses inside the fused span
    if (replay && cache.in_dst[0] == nullptr) {
        GDN_REFUSE(gdn);
    }
    const int hi = replay ? idx[gi] + skip : idx[gi];
    for (int j = i; j < idx[gi]; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, hi)) {
            GDN_REFUSE(gdn);
        }
    }

    // the nodes this fusion still runs (the pending gathers, the state gather under mask bit 32, and the gdn's own output) write buffers
    // the allocator may have planned over inputs that are dead in the unfused order (alpha after the add, b after the sigmoid, q / k
    // after their norms; GRB3: b on nearly every Swift layer). Such an input is copied to pool scratch before those nodes run and the
    // kernel reads the copy (same bytes -> bit-exact). GGML_CUDA_GDN_DEBUG logs "preop-stash"; GGML_CUDA_GDN_FUSE_MASK bit 64 refuses
    // the fusion instead (A/B aid), bit 128 stashes every input (op-test aid).
    ggml_tensor stash_t[4];
    const ggml_tensor * ins[4] = { q, k, alpha, b };
    ggml_cuda_pool_alloc<char> stash_buf[4];  // allocated in index order, freed in reverse (LIFO for the VMM pool)
    {
        static const int ovl_mask = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE_MASK"); return e ? atoi(e) : 31; }();
        auto overl = [](const ggml_tensor * a, const ggml_tensor * t) {
            const char * a0 = (const char *) a->data;
            const char * t0 = (const char *) t->data;
            return a0 < t0 + ggml_nbytes(t) && t0 < a0 + ggml_nbytes(a);
        };
        bool hit[4] = { false, false, false, false };
        for (int c = 8; c <= gi; ++c) {
            if (c == 8 && !(ovl_mask & 32)) {
                continue;
            }
            for (int n = 0; n < 4; ++n) {
                hit[n] = hit[n] || (ovl_mask & 128) || overl(cgraph->nodes[idx[c]], ins[n]);
            }
        }
        static const char * names[4] = { "preop-stash(q)", "preop-stash(k)", "preop-stash(alpha)", "preop-stash(b)" };
        for (int n = 0; n < 4; ++n) {
            if (!hit[n]) {
                continue;
            }
            ggml_cuda_gdn_dbg(names[n], __LINE__, gdn);
            if (ovl_mask & 64) {
                return 0;
            }
            const size_t nb = ggml_nbytes(ins[n]);
            stash_buf[n].alloc(cuda_ctx->pool(), nb);
            CUDA_CHECK(cudaMemcpyAsync(stash_buf[n].get(), ins[n]->data, nb, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
            stash_t[n]      = *ins[n];
            stash_t[n].data = stash_buf[n].get();
            ins[n]          = &stash_t[n];
        }
    }

    for (int c = 9; c < gi; ++c) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[idx[c]]);
    }
    // GGML_CUDA_GDN_FUSE_MASK bit 32 (bisect aid): keep the pre-ops in the kernel but gather the state with its own get_rows
    static const bool preop_rows_copy = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE_MASK"); return e && (atoi(e) & 32); }();
    if (preop_rows_copy) {
        ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[idx[8]]);
    } else {
        ggml_cuda_gdn_set_state_rows(cache, rows);
    }
    cache.q        = ins[0];
    cache.k        = ins[1];
    cache.alpha    = ins[2];
    cache.b        = ins[3];
    cache.dt       = (const float *) dt->data;
    cache.A        = (const float *) A->data;
    cache.l2_eps   = ggml_get_op_params_f32(rq, 0);
    cache.l2_scale = ggml_get_op_params_f32(sq, 0);
    ggml_cuda_gdn_dbg("preop-hit", __LINE__, gdn);
    ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
    return idx[gi] - i + skip;
}

// rms_norm -> mul(w) -> silu(z) * (gated norm, build_norm_gated); one thread reads x[i], z[i] before it writes dst[i].
// p100-series: also sigmoid(z) (qwen4exp) and a strided z (a view of qwen4exp's merged qkv|z matmul)
static int ggml_cuda_try_rms_norm_mul_gated_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rn = cgraph->nodes[i];
    int idx[3];
    if (rn->op != GGML_OP_RMS_NORM || ggml_cuda_next_real_nodes(cgraph, i, idx, 3) != 3) {
        return 0;
    }
    const ggml_tensor * mul  = cgraph->nodes[idx[0]];
    const ggml_tensor * gate = cgraph->nodes[idx[1]];
    ggml_tensor *       out  = cgraph->nodes[idx[2]];
    const ggml_tensor * x    = rn->src[0];
    const bool sigmoid_gate = gate->op == GGML_OP_UNARY && ggml_get_unary_op(gate) == GGML_UNARY_OP_SIGMOID;
    if (mul->op != GGML_OP_MUL || gate->op != GGML_OP_UNARY ||
        (ggml_get_unary_op(gate) != GGML_UNARY_OP_SILU && !sigmoid_gate) ||
        out->op != GGML_OP_MUL || mul->src[0] != rn ||
        !((out->src[0] == mul && out->src[1] == gate) || (out->src[0] == gate && out->src[1] == mul))) {
        return 0;
    }
    const ggml_tensor * w = mul->src[1];
    const ggml_tensor * z = gate->src[0];
    if (x->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        z->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || x->ne[0] >= 1024 ||
        !ggml_is_contiguous(x) || z->nb[0] != sizeof(float) || !ggml_is_contiguous(w) || !ggml_is_contiguous(out) ||
        ggml_nelements(w) != x->ne[0] || !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, out) ||
        !ggml_cuda_same_or_disjoint(x, out) || !ggml_cuda_same_or_disjoint(z, out) ||
        (z->data == out->data && !ggml_is_contiguous(z))) {
        return 0;
    }
    for (int j = i; j < idx[2]; ++j) {
        if (!ggml_cuda_uses_within(cgraph, j, i + 1, idx[2])) {
            return 0;
        }
    }
    ggml_cuda_op_rms_norm_mul_gated(*cuda_ctx, rn, w, z, out, sigmoid_gate);
    return idx[2] - i;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const ggml_tensor * src_may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias || src == src_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// p100-series: the fused top-k MoE router rounds differently from the unfused softmax / argsort / get_rows / norm chain, and for
// batches of more than TOPK_MOE_ROWS_PER_BLOCK rows the fusion was refused whenever its outputs overlapped a live input -- so which
// path ran depended on where the allocator put the router logits. Flash-Next's output then changed with buffer placement (first
// request after load != later ones; upstream #31243 moved the layout). Instead of falling back, stage the outputs in pool memory and
// copy them into place after the kernel has read everything: always fused, placement-independent. GGML_CUDA_TOPK_MOE_STAGE=0 = old
// fallback.
static bool ggml_cuda_topk_moe_fused_or_staged(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx, int n_ops,
                                               const int * out_nodes, const ggml_tensor * logits, ggml_tensor * weights, ggml_tensor * ids,
                                               const ggml_tensor * clamp, const ggml_tensor * scale, const ggml_tensor * bias,
                                               const ggml_cuda_topk_moe_args & args) {
    if (ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, n_ops, out_nodes, 2, /*is_topk_moe=*/true)) {
        ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
        return true;
    }
    static const bool stage = [] { const char * e = getenv("GGML_CUDA_TOPK_MOE_STAGE"); return !e || atoi(e) != 0; }();
    if (!stage) {
        return false;
    }
    // ids is a view into the argsort-shaped buffer (row stride n_expert): copy its whole span, which the unfused argsort writes too
    const size_t nb_w = ggml_nbytes(weights);
    const size_t nb_i = ggml_nbytes(ids);
    ggml_cuda_pool_alloc<char> w_tmp(ctx.pool(), nb_w);
    ggml_cuda_pool_alloc<char> i_tmp(ctx.pool(), nb_i);
    ggml_tensor w_staged = *weights;
    ggml_tensor i_staged = *ids;
    w_staged.data = w_tmp.ptr;
    i_staged.data = i_tmp.ptr;
    ggml_cuda_op_topk_moe(ctx, logits, &w_staged, &i_staged, clamp, scale, bias, args);
    CUDA_CHECK(cudaMemcpyAsync(weights->data, w_tmp.ptr, nb_w, cudaMemcpyDeviceToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(ids->data,     i_tmp.ptr, nb_i, cudaMemcpyDeviceToDevice, ctx.stream()));
    return true;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            // p100-series: with quantized weights the fused launch is MMVQ (integer path or the Pascal hybrid), which reads a q8_1 /
            // fp16 copy of the shared activation made by an earlier kernel, never src1 itself -> the GLU output may reuse src1's
            // buffer (the allocator does exactly that once gate/up are its last readers; gemma4's dense FFN: rejected 100 %)
            const ggml_tensor * act = is_equal(mul_mat_glu_ops, ops) && ggml_is_quantized(ffn_up->src[0]->type) &&
                ffn_up->src[1] == ffn_gate->src[1] ? ffn_up->src[1] : nullptr;
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, false, act);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        // p100-series: our rms_norm kernels (norm.cu) are F32 only
        if (type != GGML_TYPE_F32 || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip

// p100-series: the SET_ROWS (via a flattening VIEW) of nodes[i_src]'s result a few nodes later, when nothing between reads or writes
// that cache and the source / view have no other users -> a fusion at i_src may write the cache rows itself and defer-skip the
// SET_ROWS (ctx->fuse_skip). Returns the SET_ROWS index or -1. GGML_CUDA_FUSE_SETROWS_AHEAD=0 disables.
static int ggml_cuda_find_set_rows_ahead(const ggml_cgraph * cgraph, const int i_src, const int i_from, int * i_view) {
    static const bool on = [] { const char * s = getenv("GGML_CUDA_FUSE_SETROWS_AHEAD"); return !s || atoi(s) != 0; }();
    if (!on) {
        return -1;
    }
    const ggml_tensor * src = cgraph->nodes[i_src];
    if (ggml_node_get_use_count(cgraph, i_src) != 1 || (src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int j = i_from; j < cgraph->n_nodes && j < i_from + 12; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_VIEW && t->src[0] == src) {
            if (ggml_node_get_use_count(cgraph, j) != 1 || j + 1 >= cgraph->n_nodes) {
                return -1;
            }
            // the SET_ROWS reading this view: the next non-view node that has it as src[0]
            for (int k = j + 1; k < cgraph->n_nodes && k < j + 6; ++k) {
                const ggml_tensor * sr = cgraph->nodes[k];
                if (sr->op == GGML_OP_SET_ROWS && sr->src[0] == t && (sr->flags & GGML_TENSOR_FLAG_COMPUTE) && sr->view_src != nullptr) {
                    const ggml_tensor * cache = sr->view_src;
                    // nodes i_src+1 .. k-1 must not read or write the cache (or the set_rows result)
                    for (int m = i_src + 1; m < k; ++m) {
                        const ggml_tensor * u = cgraph->nodes[m];
                        if (u == cache || u->view_src == cache) {
                            return -1;
                        }
                        for (int q = 0; q < GGML_MAX_SRC; ++q) {
                            const ggml_tensor * v = u->src[q];
                            if (v && (v == cache || v->view_src == cache || v == sr)) {
                                return -1;
                            }
                        }
                    }
                    *i_view = j;
                    return k;
                }
                if (sr->op != GGML_OP_VIEW && sr->op != GGML_OP_RESHAPE && sr->op != GGML_OP_SET_ROWS) {
                    return -1;
                }
            }
            return -1;
        }
    }
    return -1;
}

// p100-series: shared-expert gate tail. Nodes i.. = SIGMOID(g) [g: 1 x T], MUL(s, sig) [N x T, broadcast], ADD(a, mul) (moe_out +),
// ADD(add1, r) (+ residual), optionally RMS_NORM(add2) + MUL(w). The sigmoid, the gated product and moe_out + shexp are elided
// (single use, not outputs); add2 (the next residual) and the norm product are written. Returns the nodes fused (6, 4) or 0.
// GGML_CUDA_SHEXP_GATE=0 off, =2 without the norm (A/B attribution).
static int ggml_cuda_shexp_gate_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const int mode = [] { const char * e = getenv("GGML_CUDA_SHEXP_GATE"); return e ? atoi(e) : 1; }();
    // a concurrent-stream region could put the moe / shexp branches on different streams with add1 as the join
    if (mode == 0 || i + 3 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * sig  = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * add1 = cgraph->nodes[i + 2];
    ggml_tensor * add2 = cgraph->nodes[i + 3];
    auto other = [](const ggml_tensor * n, const ggml_tensor * x) -> const ggml_tensor * {
        return n->src[0] == x ? n->src[1] : (n->src[1] == x ? n->src[0] : nullptr);
    };
    if (mul->op != GGML_OP_MUL || add1->op != GGML_OP_ADD || add2->op != GGML_OP_ADD) {
        return 0;
    }
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * s = other(mul, sig);
    const ggml_tensor * a = other(add1, mul);
    const ggml_tensor * r = other(add2, add1);
    if (s == nullptr || a == nullptr || r == nullptr || s == sig || a == mul || r == add1) {
        return 0;
    }
    const int64_t N = add2->ne[0], T = add2->ne[1];
    auto rows_f32 = [&](const ggml_tensor * t) {   // N x T, contiguous rows
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == N && t->ne[1] == T && t->ne[2] == 1 &&
            t->ne[3] == 1 && t->nb[1] % sizeof(float) == 0;
    };
    if (!rows_f32(s) || !rows_f32(a) || !rows_f32(r) || !rows_f32(mul) || !rows_f32(add1) || !rows_f32(add2) ||
            sig->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || g->ne[0] != 1 || g->ne[1] != T || g->ne[2] != 1 ||
            g->ne[3] != 1 || !ggml_are_same_shape(sig, g) || g->nb[1] % sizeof(float) != 0 || T > 65535) {
        return 0;
    }
    for (int k = 0; k < 3; ++k) {   // elided: one consumer, not an output
        const ggml_tensor * t = cgraph->nodes[i + k];
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + k) != 1) {
            return 0;
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!(cgraph->nodes[i + k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    // outputs vs inputs: a written row may alias an input row exactly (each thread reads its columns before writing them, a block
    // only writes its own row); never a partial overlap, and never g (every block reads its row's gate)
    auto range_overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data, * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) { return x->data == y->data && x->nb[1] == y->nb[1]; };
    auto out_ok = [&](const ggml_tensor * o) {
        for (const ggml_tensor * in : { a, s, r }) {
            if (range_overlap(o, in) && !same(o, in)) {
                return false;
            }
        }
        return !range_overlap(o, g);
    };
    if (!out_ok(add2)) {
        return 0;
    }
    ggml_cuda_shexp_gate p;
    p.a = (const float *) a->data;  p.sa = a->nb[1]/sizeof(float);
    p.s = (const float *) s->data;  p.ss = s->nb[1]/sizeof(float);
    p.g = (const float *) g->data;  p.sg = g->nb[1]/sizeof(float);
    p.r = (const float *) r->data;  p.sr = r->nb[1]/sizeof(float);
    p.sum_out = (float *) add2->data; p.so = add2->nb[1]/sizeof(float);
    p.ncols = N; p.nrows = T;

    if (mode == 1 && i + 5 < cgraph->n_nodes) {
        ggml_tensor * rms  = cgraph->nodes[i + 4];
        ggml_tensor * mul2 = cgraph->nodes[i + 5];
        const ggml_tensor * w = mul2->op == GGML_OP_MUL ? other(mul2, rms) : nullptr;
        if (rms->op == GGML_OP_RMS_NORM && rms->src[0] == add2 && w != nullptr && w != rms && rows_f32(rms) && rows_f32(mul2) &&
                (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul2->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i + 4) == 1 &&
                out_ok(mul2) && !range_overlap(mul2, add2) && !range_overlap(mul2, w) && !range_overlap(add2, w) &&
                // an ADD of the norm product is left to rms_norm_mul_add (its FMA rounding; as the residual add+norm fusion does)
                !(i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_ADD &&
                  (cgraph->nodes[i + 6]->src[0] == mul2 || cgraph->nodes[i + 6]->src[1] == mul2))) {
            if (ggml_cuda_mmvq_h1_shexp_gate_rms_norm_mul_try(ctx, cgraph, i + 4, p) ||
                    ggml_cuda_op_shexp_gate_rms_norm_mul(ctx, p, rms, mul2)) {
                return 6;
            }
        }
    }
    ggml_cuda_op_shexp_gate_add(ctx, p);
    return 4;
}

// p100-series (phase CVT): see the caller. Runs both matmuls through the normal dispatch with their output conversion deferred; when
// both GEMMs left fp16 results, one kernel computes SWIGLU from them, else the deferred one is converted and SWIGLU runs as usual.
// GGML_CUDA_CUBLAS_GLU_F16=0 off.
static __global__ void swiglu_f16in_f32(const half * gate, const half * up, float * dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = ggml_cuda_op_silu_single(__half2float(gate[i])) * __half2float(up[i]);   // = the unfused unary_gated_op_kernel
    }
}

static bool ggml_cuda_cublas_glu_try(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CUBLAS_GLU_F16"); return !e || atoi(e) != 0; }();
    if (!on || i + 2 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_tensor * m0  = cgraph->nodes[i];
    ggml_tensor * m1  = cgraph->nodes[i + 1];
    ggml_tensor * glu = cgraph->nodes[i + 2];
    if (m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
        return false;
    }
    ggml_tensor * g = glu->src[0];   // silu(g) * u
    ggml_tensor * u = glu->src[1];
    if (!((g == m0 && u == m1) || (g == m1 && u == m0))) {
        return false;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) m0, (const ggml_tensor *) m1, (const ggml_tensor *) glu }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, glu) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
    }
    if (m0->src[1]->ne[1] < 32 || (m0->flags & GGML_TENSOR_FLAG_OUTPUT) || (m1->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;   // decode / verify batches stay with the matvec fusions; the GEMM results must have no other reader
    }
    ctx.cublas_defer[0] = g;  ctx.cublas_defer[1] = u;
    ctx.cublas_deferred[0] = ctx.cublas_deferred[1] = false;
    const bool ok0 = ggml_cuda_compute_forward(ctx, m0);
    const bool ok1 = ggml_cuda_compute_forward(ctx, m1);
    ctx.cublas_defer[0] = ctx.cublas_defer[1] = nullptr;
    GGML_ASSERT(ok0 && ok1);
    const int64_t n = ggml_nelements(glu);
    if (ctx.cublas_deferred[0] && ctx.cublas_deferred[1]) {
        swiglu_f16in_f32<<<(unsigned) ((n + 255)/256), 256, 0, ctx.stream()>>>(
            (const half *) ctx.cublas_defer_buf[0], (const half *) ctx.cublas_defer_buf[1], (float *) glu->data, n);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
        for (int k = 0; k < 2; ++k) {
            if (ctx.cublas_deferred[k]) {
                to_fp32(ctx.cublas_defer_buf[k], (float *) (k == 0 ? g : u)->data, n, ctx.stream());
            }
        }
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, glu));
    }
    ctx.cublas_deferred[0] = ctx.cublas_deferred[1] = false;
    return true;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // p100-series: the gate/up/down LRU fills of a layer (same fill list, consecutive) in one launch
    if (node->op == GGML_OP_LRU_FILL && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 1]->src[0] == node->src[0] &&
            cgraph->nodes[i + 2]->op == GGML_OP_LRU_FILL && cgraph->nodes[i + 2]->src[0] == node->src[0]) {
        ggml_cuda_lru_fill_n(*cuda_ctx, &cgraph->nodes[i], 3);
        return 2;
    }

    // p100-series: GLU read only by an h1s (fp16 short-K) MUL_MAT_ID: no launch, the matvec computes it
    if (node->op == GGML_OP_GLU && ggml_cuda_mmvq_h1s_glu_defer(*cuda_ctx, cgraph, i)) {
        return -1;
    }

    // p100-series: GEGLU feeding an integer-path MUL_MAT_ID also writes the matvec's q8_1 activation (one launch less)
    if (node->op == GGML_OP_GLU && ggml_cuda_geglu_q8_1_try(*cuda_ctx, cgraph, i)) {
        return -1;
    }

    // p100-series: flash attention feeding an h1 matvec: let the combine kernel write the h1 prep (FA itself runs normally)
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        ggml_cuda_mmvq_h1_fa_wants(*cuda_ctx, cgraph, i);
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            // p100-series: the fused kernel reads only experts, expert_scale and weights (the elided mul / views / adds may alias
            // dst freely). dst must never overlap experts; for one token the kernel stages weights + expert_scale in shared memory
            // before writing, so those may alias dst (their buffer is reused once the unfused graph's mul has read them)
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
                return a0 < b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b) && b0 < a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
            };
            const ggml_tensor * dst = cgraph->nodes[output_idx];
            const bool one_token = match.experts->ne[2] * match.experts->ne[3] == 1;
            const bool mem_ok = !overlaps(dst, match.experts) &&
                (one_token || (!overlaps(dst, match.weights) && (match.expert_scale == nullptr || !overlaps(dst, match.expert_scale))));
            if (mem_ok) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // p100-series: shared-expert tail (qwen35moe / qwen4exp): SIGMOID(gate) -> MUL(shexp, broadcast) -> ADD(moe_out) -> ADD(residual)
    // [-> RMS_NORM -> MUL(w), the next pre-norm] in one launch instead of 3 (+ the norm's), same roundings as unfused
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        const int n_fused = ggml_cuda_shexp_gate_try(*cuda_ctx, cgraph, i);
        if (n_fused > 0) {
            return n_fused - 1;
        }
    }

    // p100-series diagnostic: GGML_CUDA_GDN_DEBUG=<n> prints the nodes around the first n gated_delta_net nodes that reach this
    // point unfused with <= 8 tokens (the fusions consume a matched gdn before it gets here): the node order the matchers get
    {
        static const int gdn_debug = [] { const char * e = getenv("GGML_CUDA_GDN_DEBUG"); return e ? atoi(e) : 0; }();
        static int gdn_debug_n = 0;
        if (gdn_debug > 0 && node->op == GGML_OP_GATED_DELTA_NET && node->src[2]->ne[2] <= 8 && gdn_debug_n < gdn_debug) {
            gdn_debug_n++;
            GGML_LOG_INFO("GDN_DEBUG dev %d graph %p n_nodes %d: unfused gdn at node %d (n_tokens %lld)\n", cuda_ctx->device, (void *) cgraph,
                    cgraph->n_nodes, i, (long long) node->src[2]->ne[2]);
            for (int j = std::max(0, i - 24); j < std::min(cgraph->n_nodes, i + 8); ++j) {
                const ggml_tensor * t = cgraph->nodes[j];
                char srcs[256] = "";
                for (int k = 0; k < GGML_MAX_SRC && t->src[k]; ++k) {
                    const size_t l = strlen(srcs);
                    snprintf(srcs + l, sizeof(srcs) - l, "%s%s", k ? "," : "", t->src[k]->name);
                }
                GGML_LOG_INFO("GDN_DEBUG %c%5d %-14s %s%-36s ne=[%lld,%lld,%lld,%lld] nb1=%zu uses=%d vsrc=%s offs=%zu flags=%d data=%p srcs=%s\n",
                        j == i ? '>' : ' ', j, ggml_op_desc(t), ggml_is_empty(t) ? "(empty) " : "", t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[1],
                        ggml_node_get_use_count(cgraph, j), t->view_src ? t->view_src->name : "-", t->view_offs, t->flags, t->data, srcs);
            }
        }
    }

    // p100-series: GGML_CUDA_GDN_FUSE=0 turns the GDN decode-chain fusions off (A/B in one binary);
    // GGML_CUDA_PASS_AB=gdnfuse turns them off in arm B
    static const bool gdn_fuse    = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE"); return !e || atoi(e) != 0; }();
    static const bool gdn_fuse_ab = ggml_cuda_ab_listed("gdnfuse");
    // GGML_CUDA_GDN_FUSE_MASK (bisect aid, default all): 1 GDN pre-op, 2 gated norm, 4 conv state, 8 conv replay, 16 GDN state,
    // 32 = the pre-op fusion reads its state through the get_rows copy (not from the cache), 64 = it refuses (instead of stashing
    // the input) when a node it still runs (gathers, its own output) overlaps its inputs (allocator reuse), 128 = it stashes all
    // four inputs even without an overlap (test aid: op tests never overlap)
    static const int  gdn_mask    = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE_MASK"); return e ? atoi(e) : 31; }();

    if (gdn_fuse && (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_GET_ROWS) && gdn_fuse_ab && ggml_cuda_ab_arm() == 1) {
        // arm B: unfused
    } else if (gdn_fuse && node->op == GGML_OP_RMS_NORM) {
        int nodes_to_skip = (gdn_mask & 1) ? ggml_cuda_try_gdn_fusion(cuda_ctx, cgraph, i) : 0;
        if (nodes_to_skip == 0 && (gdn_mask & 2)) {
            nodes_to_skip = ggml_cuda_try_rms_norm_mul_gated_fusion(cuda_ctx, cgraph, i);
        }
        if (nodes_to_skip > 0) {
            return nodes_to_skip;
        }
    } else if (gdn_fuse && node->op == GGML_OP_GET_ROWS) {
        int nodes_to_skip = (gdn_mask & 4) ? ggml_cuda_try_ssm_conv_state_fusion(cuda_ctx, cgraph, i) : 0;
        if (nodes_to_skip == 0 && (gdn_mask & 8)) {
            nodes_to_skip = ggml_cuda_try_ssm_conv_replay_fusion(cuda_ctx, cgraph, i);
        }
        if (nodes_to_skip == 0 && (gdn_mask & 16)) {
            nodes_to_skip = ggml_cuda_try_gdn_state_fusion(cuda_ctx, cgraph, i);
        }
        if (nodes_to_skip > 0) {
            return nodes_to_skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_topk_moe_fused_or_staged(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, clamp, scale, bias, args)) {
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_topk_moe_fused_or_staged(*cuda_ctx, cgraph, i, ops.size(), out_nodes, logits, weights, ids, clamp, scale, bias, args)) {
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = ggml_cuda_get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            // Pascal, q4_0 / q8_0, one column: gate + up + GLU in one h1 launch (bit-identical to the three; mmvq-h1.cu)
            if (ggml_cuda_mmvq_h1_glu_ok(up, gate, glu)) {
                ggml_cuda_mmvq_h1_glu_try(*cuda_ctx, src0, src1, gate->src[0], ggml_get_glu_op(glu), glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // p100-series: MUL_MAT_ID with a per-expert weight scale (reshape -> repeat -> get_rows -> mul) on Pascal, any weight type:
    // the matvec runs unfused (keeps the short-K geometry), the scale is one launch instead of three (gemma4 ffn_down_exps_s)
    if (node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_PASCAL) {
        const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE, GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_MUL };
        const int out_nodes[] = { i + 4 };
        if (ggml_can_fuse_subgraph(cgraph, i, 5, ops, out_nodes, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_nodes, 1)) {
            const ggml_tensor * reshape = cgraph->nodes[i + 1];
            const ggml_tensor * repeat  = cgraph->nodes[i + 2];
            const ggml_tensor * getrows = cgraph->nodes[i + 3];
            ggml_tensor *       mul     = cgraph->nodes[i + 4];
            const ggml_tensor * scale   = reshape->src[0];
            const ggml_tensor * ids     = node->src[2];
            if (repeat->src[0] == reshape && getrows->src[0] == repeat && getrows->src[1] == ids &&
                    ((mul->src[0] == node && mul->src[1] == getrows) || (mul->src[0] == getrows && mul->src[1] == node)) &&
                    scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == node->src[0]->ne[2] &&
                    node->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && ggml_are_same_shape(mul, node) &&
                    node->nb[0] == sizeof(float) && mul->nb[0] == sizeof(float) && ids->type == GGML_TYPE_I32 &&
                    ids->ne[0] == node->ne[1] && ids->ne[1] == node->ne[2]) {
                // ...and when the weighted expert sum follows (one token), the scale goes into that kernel: one launch less
                // (expert_scale[ids[slot]] per slot, the same single multiply before the router weight -> same bits)
                static const bool wr_scale = [] { const char * s = getenv("GGML_CUDA_FUSE_MOE_SCALE"); return !s || atoi(s) != 0; }();
                ggml_cuda_moe_weighted_reduction_match wr;
                if (wr_scale && node->ne[2] == 1 && node->ne[3] == 1 && i + 5 < cgraph->n_nodes &&
                        ggml_cuda_match_moe_weighted_reduction(cgraph, i + 5, wr) && wr.experts == mul && wr.expert_scale == nullptr &&
                        ggml_node_get_use_count(cgraph, i + 4) == 1 && !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        (cgraph->nodes[i + 5]->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(node)) {
                    const ggml_tensor * wdst = cgraph->nodes[i + 5 + wr.node_count - 1];
                    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
                        return a0 < b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b) && b0 < a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
                    };
                    // dst must not overlap the experts (node); weights / scale / ids are staged in shared memory first (1 token)
                    if (!overlaps(wdst, node)) {
                        ggml_cuda_mul_mat_id(*cuda_ctx, node);
                        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, node, scale, wr.weights, wr.dst, ids);
                        return 4 + wr.node_count;
                    }
                }
                ggml_cuda_mul_mat_id(*cuda_ctx, node);
                ggml_cuda_mmid_slot_scale(*cuda_ctx, node, scale, ids, mul);
                return 4;
            }
        }
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = ggml_cuda_get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (!with_bias && src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool is_id = op == GGML_OP_MUL_MAT_ID;
                const int64_t ncols = is_id ? src1->ne[2] : src1->ne[1];
                const bool use_mmvq = is_id ? ncols <= get_mmvq_mmid_max_batch(src0->type, cc) :
                                            ggml_cuda_should_use_mmvq(src0->type, cc, ncols);
                const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                               ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                               src0->view_src;
                if (!use_mmvq && !bad_padding_clear &&
                        ggml_cuda_should_use_mmq(src0->type, cc, ncols, /*n_experts =*/ is_id ? src0->ne[2] : 0)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(mm_node, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                    return n_ops - 1;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // p100-series: residual ADD -> RMS_NORM -> MUL(w) (the next pre-norm) in one launch; with the h1 activation cache entry when an h1
    // matvec reads the norm. The sum stays a graph output of its own (the next residual), so this is not a plain chain for
    // ggml_can_fuse: the norm must have no other consumer, and an ADD right after the MUL is left to rms_norm_mul_add.
    // GGML_CUDA_FUSE_ADD_NORM=0 disables.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        static const bool add_norm_on = [] {
            const char * s = getenv("GGML_CUDA_FUSE_ADD_NORM");
            return s == nullptr || atoi(s) != 0;
        }();
        ggml_tensor * rms = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        if (add_norm_on && rms->op == GGML_OP_RMS_NORM && rms->src[0] == node &&
                mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) &&
                (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
                !(i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                  (cgraph->nodes[i + 3]->src[0] == mul || cgraph->nodes[i + 3]->src[1] == mul))) {
            if (ggml_cuda_mmvq_h1_add_rms_norm_mul_try(*cuda_ctx, cgraph, i) || ggml_cuda_op_add_rms_norm_mul(*cuda_ctx, node, rms, mul)) {
                return 2;
            }
        }
    }

    // p100-series: gemma4 layer tail + next attn_norm in one launch
    if (node->op == GGML_OP_RMS_NORM) {
        const int n_tail = ggml_cuda_layer_tail_try(*cuda_ctx, cgraph, i);
        if (n_tail > 0) {
            return n_tail;
        }
    }

    // p100-series: rms_norm -> mul -> rope whose SET_ROWS comes a few nodes later (gemma4 K: V's matvec and norm sit between)
    if (cuda_ctx->n_fuse_skip < 8 && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {}) &&
            !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        int i_view = -1;
        const int i_sr = ggml_cuda_find_set_rows_ahead(cgraph, i + 2, i + 3, &i_view);
        if (i_sr > 0 && ggml_cuda_should_fuse_rope_set_rows(cgraph->nodes[i + 2], cgraph->nodes[i_view], cgraph->nodes[i_sr])) {
            ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i_sr]);
            cuda_ctx->fuse_skip[cuda_ctx->n_fuse_skip++] = cgraph->nodes[i_sr];
            return 2;
        }
    }

    // p100-series: plain rms_norm whose SET_ROWS comes a few nodes later (gemma4 V)
    if (node->op == GGML_OP_RMS_NORM && cuda_ctx->n_fuse_skip < 8 && i + 1 < cgraph->n_nodes &&
            !(cgraph->nodes[i + 1]->op == GGML_OP_MUL && (cgraph->nodes[i + 1]->src[0] == node || cgraph->nodes[i + 1]->src[1] == node))) {
        int i_view = -1;
        const int i_sr = ggml_cuda_find_set_rows_ahead(cgraph, i, i + 1, &i_view);
        if (i_sr > 0 && ggml_cuda_rms_norm_set_rows_try(*cuda_ctx, node, cgraph->nodes[i_view], cgraph->nodes[i_sr])) {
            cuda_ctx->fuse_skip[cuda_ctx->n_fuse_skip++] = cgraph->nodes[i_sr];
            return -1;   // this node alone is done (its rows went to the cache, the view is a no-op)
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    // p100-series: GGML_CUDA_NORM_MUL_FUSE=0 turns the #32454 LayerNorm fusion off (in-model A/B in one binary)
    static const bool norm_mul_fuse = [] { const char * e = getenv("GGML_CUDA_NORM_MUL_FUSE"); return !(e && atoi(e) == 0); }();
    if (norm_mul_fuse && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (norm_mul_fuse && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        if (!ggml_cuda_mmvq_h1_rms_norm_mul_try(*cuda_ctx, cgraph, i)) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    // p100-series: rms_norm -> scale -> mul(w) in one launch (gemma4 MoE router input)
    if (ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL }) &&
            ggml_cuda_rms_norm_scale_mul_try(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // p100-series (phase CVT): prompt-size MUL_MAT(gate) + MUL_MAT(up) -> SWIGLU that nothing above fused: if both GEMMs take the
    // cuBLAS fp16 path, SWIGLU reads their fp16 results (no fp16 -> f32 conversion launches; exact, so bit-identical)
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_cublas_glu_try(*cuda_ctx, cgraph, i)) {
        return 2;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            // p100-series debug: GGML_CUDA_NODE_DUMP=<first>[,<count>] prints the node order of device 0's graph computes number
            // first .. first+count-1 (default count 128 ~ one gemma4 decode token under tensor split) to stderr, with fused ranges
            static const int dump_first = [] { const char * s = getenv("GGML_CUDA_NODE_DUMP"); return s ? atoi(s) : -1; }();
            static const int dump_count = [] { const char * s = getenv("GGML_CUDA_NODE_DUMP"); const char * c = s ? strchr(s, ',') : nullptr; return c ? atoi(c + 1) : 128; }();
            static int dump_idx = 0;
            const bool dump = dump_first >= 0 && cuda_ctx->device == 0 && dump_idx >= dump_first && dump_idx < dump_first + dump_count;
            if (dump_first >= 0 && cuda_ctx->device == 0) {
                if (dump) {
                    fprintf(stderr, "NODEDUMP G%d n=%d\n", dump_idx, cgraph->n_nodes);
                }
                dump_idx++;
            }
            auto dump_node = [&](int k, const char * tag) {
                const ggml_tensor * t = cgraph->nodes[k];
                fprintf(stderr, "NODEDUMP %s %4d %-14s %-28s ne=%lldx%lldx%lld s0=%s:%s s1=%s:%s s2=%s\n", tag, k, ggml_op_desc(t), t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                        t->src[0] ? ggml_op_desc(t->src[0]) : "-", t->src[0] ? t->src[0]->name : "-",
                        t->src[1] ? ggml_op_desc(t->src[1]) : "-", t->src[1] ? t->src[1]->name : "-",
                        t->src[2] ? t->src[2]->name : "-");
            };

            cuda_ctx->n_fuse_skip = 0;
            static const bool pt_ops_on = ggml_cuda_pass_ops_on();
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active) {
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                if (cuda_ctx->n_fuse_skip > 0) {
                    bool done = false;
                    for (int k = 0; k < cuda_ctx->n_fuse_skip; ++k) {
                        if (cuda_ctx->fuse_skip[k] == node) {
                            cuda_ctx->fuse_skip[k] = cuda_ctx->fuse_skip[--cuda_ctx->n_fuse_skip];
                            done = true;
                            break;
                        }
                    }
                    if (done) {
                        if (dump) {
                            dump_node(i, "S ");
                        }
                        continue;
                    }
                }

                if (cuda_ctx->n_lru_pending > 0) {
                    ggml_cuda_lru_wait_srcs(*cuda_ctx, cgraph, i);
                }
                if (cuda_ctx->lru_ovl_active) {
                    ggml_cuda_lru_ovl_guard(*cuda_ctx, cgraph, i);
                }
                if (node->op == GGML_OP_LRU_ASSEMBLE && ggml_cuda_lru_async_enabled()) {
                    ggml_cuda_lru_assemble_async(*cuda_ctx, node);
                    continue;
                }

                ggml_cuda_pt_op_scope pt_op;   // end mark when this iteration ends (every continue below)
                if (pt_ops_on) {
                    pt_op.begin(*cuda_ctx, cgraph, i);
                }
                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip < 0) {   // p100-series: the fusion handled node i only (and deferred a later node)
                    if (dump) {
                        dump_node(i, "F1");
                    }
                    continue;
                }

                if (dump) {
                    for (int k = i; k <= i + nodes_to_skip; ++k) {
                        dump_node(k, nodes_to_skip == 0 ? "K " : (k == i ? "F[" : (k == i + nodes_to_skip ? "F]" : "F ")));
                    }
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            // pending LRU assemblies are NOT drained here: the meta backend computes one device graph in several calls (one
            // per AllReduce step), and a prefetched assembly is consumed a few calls later (its reader waits for it)
            // an overlapped LRU fill is consumed by the expert matvec of the same layer = the same call; join here so no fill
            // outlives its graph call (readers outside this backend never see a half-filled pool)
            ggml_cuda_lru_ovl_join(*cuda_ctx);
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->graph_epoch++;

    // Node pointers are reused across evaluations with fresh data, so the cached quantized
    // activation is only valid within a single graph evaluation.
    cuda_ctx->mmvq_q8_1_invalidate();
    ggml_cuda_mmvq_f16_invalidate(*cuda_ctx);
    ggml_cuda_mmvq_h1_invalidate(*cuda_ctx);

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    const bool disable_fusion = ggml_cuda_fusion_disabled();

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
            // Same with the NVFP4 scales: MUL_MAT(gate), MUL(gate scale), MUL_MAT(up), MUL(up scale), GLU.
            if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 4];
                ggml_tensor * gate_scale = cgraph->nodes[i + 1];
                ggml_tensor * up_scale   = cgraph->nodes[i + 3];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 2], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_scale(gate_scale, cgraph->nodes[i]) && ggml_cuda_get_mul_mat_scale(up_scale, cgraph->nodes[i + 2])) {
                    add_alloc_deps(i, i + 4);
                    i += 4;
                    continue;
                }
            }
            // Same with per-expert NVFP4 scales: MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS, MUL for gate and for up, GLU.
            if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 10];
                ggml_tensor * gate_scale = cgraph->nodes[i + 4];
                ggml_tensor * up_scale   = cgraph->nodes[i + 9];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 5], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], gate_scale, cgraph->nodes[i]) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 6], cgraph->nodes[i + 7], cgraph->nodes[i + 8], up_scale, cgraph->nodes[i + 5])) {
                    add_alloc_deps(i, i + 10);
                    i += 10;
                    continue;
                }
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
            break;
        case GGML_OP_LRU_DECIDE:
        case GGML_OP_LRU_FILL:
        case GGML_OP_LRU_ASSEMBLE:
            return true;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2]);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            // p100-series: our rms_norm kernels (norm.cu) are F32 only
            return op->src[0]->type == GGML_TYPE_F32 && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return true;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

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

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_ar_rank_create") == 0) {
        return (void *)ggml_backend_cuda_ar_rank_create;
    }
    if (strcmp(name, "ggml_backend_ar_rank_destroy") == 0) {
        return (void *)ggml_backend_cuda_ar_rank_destroy;
    }
    if (strcmp(name, "ggml_backend_ar_rank_can") == 0) {
        return (void *)ggml_backend_cuda_ar_rank_can;
    }
    if (strcmp(name, "ggml_backend_ar_rank_run") == 0) {
        return (void *)ggml_backend_cuda_ar_rank_run;
    }
    if (strcmp(name, "ggml_backend_ar_rank_can_norm") == 0) {
        return (void *)ggml_backend_cuda_ar_rank_can_norm;
    }
    if (strcmp(name, "ggml_backend_ar_rank_run_norm") == 0) {
        return (void *)ggml_backend_cuda_ar_rank_run_norm;
    }
    if (strcmp(name, "ggml_backend_pass_active") == 0) {
        return (void *) ggml_cuda_pass_active;
    }
    if (strcmp(name, "ggml_backend_pass_begin") == 0) {
        return (void *) ggml_cuda_pass_begin;
    }
    if (strcmp(name, "ggml_backend_pass_mark") == 0) {
        return (void *) ggml_backend_cuda_pass_mark;
    }
    if (strcmp(name, "ggml_backend_pass_end") == 0) {
        return (void *) ggml_cuda_pass_end;
    }
    if (strcmp(name, "ggml_backend_lru_pass") == 0) {
        return (void *) ggml_backend_cuda_lru_pass;
    }
    if (strcmp(name, "ggml_backend_cuda_copy_batch") == 0) {
        return (void *) ggml_backend_cuda_copy_batch;
    }
    if (strcmp(name, "ggml_backend_cuda_lend") == 0) {
        return (void *) ggml_backend_cuda_lend;
    }
    if (strcmp(name, "ggml_backend_cuda_lend_alloc") == 0) {
        return (void *) ggml_backend_cuda_lend_alloc;
    }
    if (strcmp(name, "ggml_backend_cuda_lend_bytes") == 0) {
        return (void *) ggml_backend_cuda_lend_bytes;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_ctx_reg_mtx);
        ggml_cuda_ctx_reg.push_back(ctx);
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
