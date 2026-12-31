// ROCm backend for the GPU interface in gpu/backend.h. One HIP primary context, device 0.
#include "gpu/driver.h"
#include "gpu/graph.h"
#include "hip_prelude.h"
#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <immintrin.h>
#include <mutex>
#include <thread>
#include <unordered_map>
#include "platform/cpu.h"
#include "platform/fs.h"
#include "platform/io.h"
#include "gpu/amd/hip_target.h"

namespace nc::gpu {

void print_device_report() {
    // Query the same visible device the engine uses, without requiring a separate management utility.
    hipDeviceProp_t props{};
    size_t free_bytes = 0, total_bytes = 0;
    hipError_t err = hipGetDeviceProperties(&props, 0);
    if (err == hipSuccess) err = hipMemGetInfo(&free_bytes, &total_bytes);
    if (err == hipSuccess) {
        int gen = hip_generation(props.gcnArchName, props.warpSize);
        if (gen) printf("    HIP target: RDNA %d (experimental)\n", gen);
        else printf("    Unsupported HIP target or wave size\n");
        printf("    HIP: %s (%s, wave%d), %.0f MiB total, %.0f MiB free\n", props.name, props.gcnArchName,
               props.warpSize, total_bytes / 1048576.0, free_bytes / 1048576.0);
    } else {
        printf("    HIP device 0 unavailable: %s\n", hipGetErrorString(err));
    }
}

struct Module { hipModule_t mod; std::string name; };
static bool g_init = false;
static constexpr bool g_async_ok = true;
static hipDeviceProp_t g_prop{};
static int g_wall_clock_khz = 0;
static std::string g_processor;
static size_t g_total = 0;
static thread_local hipStream_t g_cur = nullptr;
static void* ptr(dptr p) { return reinterpret_cast<void*>(p); }
static hipStream_t stream(Stream s) { return static_cast<hipStream_t>(s); }
static hipEvent_t event(Event e) { return static_cast<hipEvent_t>(e); }

bool is_device_lost_error(int code) {
    switch (code) {
    case hipErrorNotInitialized:
    case hipErrorDeinitialized:
    case hipErrorPriorLaunchFailure:
    case hipErrorNoDevice:
    case hipErrorInvalidDevice:
    case hipErrorInvalidContext:
    case hipErrorECCNotCorrectable:
    case hipErrorIllegalAddress:
    case hipErrorLaunchTimeOut:
    case hipErrorContextIsDestroyed:
    case hipErrorAssert:
    case hipErrorLaunchFailure:
    case hipErrorUnknown:
    case hipErrorRuntimeMemory:
    case hipErrorRuntimeOther:
        return true;
    default:
        return false;
    }
}
static std::atomic<DeviceLostFn> g_lost_fn{nullptr};
void set_device_lost_handler(DeviceLostFn f) { g_lost_fn.store(f); }
void check(int code, const char* what) {
    if (code == hipSuccess) return;
    const char* reason = hipGetErrorString(static_cast<hipError_t>(code));
    if (is_device_lost_error(code)) {
        if (DeviceLostFn f = g_lost_fn.load()) {
            char msg[512];
            snprintf(msg, sizeof msg, "HIP error %d (%s) in %s", code, reason, what);
            f(code, msg);
        }
    }
    die("HIP error %d (%s) in %s", code, reason, what);
}
#define CK(call) check((call), #call)

static double allocation_clock_ms() {
    return plat::monotonic_ms();
}
static float probe_ms(Event a, Event b) {
    CK(hipEventSynchronize(event(b)));
    return event_ms(a, b);
}
static void driver_launch(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    CK(hipModuleLaunchKernel(static_cast<hipFunction_t>(f), gx, gy, gz, bx, by, bz, shared_bytes, g_cur, args, nullptr));
}
#include "hip_runtime.inl"

// Use the compiler's own cache and LLVM pruning policy, not a second cache of code objects.
static std::vector<std::string> g_candidates;
static u64 g_cache_limit = 0;
static std::string g_cache_dir, g_cache_desc = "COMGR default";
void set_kernel_cache(const std::vector<std::string>& candidates, u64 max_bytes) {
    NC_CHECK(!g_init, "gpu::set_kernel_cache() must be called before gpu::init()");
    g_candidates = candidates;
    g_cache_limit = max_bytes;
}
std::string kernel_cache_dir() { return g_cache_dir; }
std::string kernel_cache_desc() { return g_cache_desc; }
static void configure_cache() {
    if (const char* e = getenv("AMD_COMGR_CACHE"); e && !strcmp(e, "0")) {
        g_cache_desc = "disabled by AMD_COMGR_CACHE=0";
        return;
    }
    if (const char* e = getenv("AMD_COMGR_CACHE_DIR"); e && *e) {
        g_cache_desc = std::string("AMD_COMGR_CACHE_DIR from the environment: ") + e;
        return;
    }
    if (g_candidates.empty()) return;
    for (const std::string& dir : g_candidates) {
        if (dir.empty()) continue;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) continue;
        const auto probe = dir + "/.write_test_" + std::to_string(plat::current_process_id());
        auto h = plat::open_file(probe, plat::OPEN_WRITE | plat::OPEN_CREATE_ALWAYS | plat::OPEN_TEMP_DELETE);
        if (!h) continue;
        plat::close_file(h);
        if (!plat::set_env("AMD_COMGR_CACHE_DIR", dir.c_str())) continue;
        g_cache_dir = dir;
        g_cache_desc = dir + " (COMGR";
        if (const char* policy = getenv("AMD_COMGR_CACHE_POLICY"); policy && *policy) {
            g_cache_desc += std::string(", AMD_COMGR_CACHE_POLICY=") + policy;
        } else if (g_cache_limit) {
            const std::string limit = "prune_interval=0s:cache_size_bytes=" + std::to_string(g_cache_limit);
            if (!plat::set_env("AMD_COMGR_CACHE_POLICY", limit.c_str())) die("cannot set AMD_COMGR_CACHE_POLICY");
            g_cache_desc += ", limit " + std::to_string(g_cache_limit >> 20) + " MB";
        }
        g_cache_desc += ")";
        return;
    }
    g_cache_desc = "COMGR default (no writable engine cache folder)";
}

void init(const char* /*compiler_path*/) {
    if (g_init) return;
    configure_cache();
    CK(hipInit(0));
    CK(hipSetDevice(0));
    CK(hipGetDeviceProperties(&g_prop, 0));
    const char* arch_name = g_prop.gcnArchName;
    if (!hip_generation(arch_name, g_prop.warpSize))
        die("HIP requires gfx1030, gfx11 or gfx12 wave32; device 0 is %s (%s wave%d)", g_prop.name, arch_name, g_prop.warpSize);
    g_processor = hip_processor(arch_name);
    CK(hipDeviceGetAttribute(&g_wall_clock_khz, hipDeviceAttributeWallClockRate, 0));
    NC_CHECK(g_wall_clock_khz > 0, "invalid HIP wall clock rate: %d kHz", g_wall_clock_khz);
    size_t free_bytes;
    CK(hipMemGetInfo(&free_bytes, &g_total));
    g_init = true;
}
bool is_init() { return g_init; }
void use_context() {
    NC_CHECK(g_init, "gpu::init() not called");
    CK(hipSetDevice(0));
    g_side = true;
}
const char* device_name() { return g_prop.name; }
WorkerBinding capture_worker_context() { return [] { use_context(); }; }
int occupancy(Fn f, int threads, size_t shared) {
    int blocks = 0;
    CK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, static_cast<hipFunction_t>(f), threads, shared));
    return blocks;
}
int function_attribute(Fn f, int attr) {
    static_assert(HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK == 0 && HIP_FUNC_ATTRIBUTE_NUM_REGS == 4);
    int v = 0;
    CK(hipFuncGetAttribute(&v, static_cast<hipFunction_attribute>(attr), static_cast<hipFunction_t>(f)));
    return v;
}
ComputeLimits compute_limits() { return {sm_count(), (int)g_prop.regsPerBlock, g_prop.maxThreadsPerMultiProcessor}; }
int sm_count() { return g_prop.multiProcessorCount; }
int l2_cache_bytes() { return g_prop.l2CacheSize; }
int max_smem_per_sm() { return static_cast<int>(g_prop.sharedMemPerMultiprocessor); }
int max_smem_per_block() { return static_cast<int>(g_prop.sharedMemPerBlock); }
size_t driver_free() { return mem_free(); }
const MemoryMonitor* memory_monitor() { return nullptr; }
std::string compiler_target() { return g_processor; }
size_t mem_free() { size_t f, t; CK(hipMemGetInfo(&f, &t)); return f; }
size_t mem_total() { return g_total; }
std::string pci_bus_id() {
    char b[64] = {};
    return hipDeviceGetPCIBusId(b, sizeof b, 0) == hipSuccess ? b : "";
}

dptr try_alloc(size_t bytes) {
    void* p = nullptr;
    hipError_t r = hipMalloc(&p, bytes ? bytes : 16);
    if (r == hipErrorOutOfMemory) return 0;
    check(r, "hipMalloc");
    const dptr result = reinterpret_cast<dptr>(p);
    track_allocation(result, bytes);
    return result;
}
void release(dptr p) {
    graph_cut();
    if (!p) return;
    CK(hipFree(ptr(p)));
    forget_allocation(p);
}
void upload_async(dptr dst, const void* src, size_t bytes, Stream s) {
    graph_cut();
    if (bytes) CK(hipMemcpyAsync(ptr(dst), src, bytes, hipMemcpyHostToDevice, stream(s)));
}
void download_async(void* dst, dptr src, size_t bytes, Stream s) {
    graph_cut();
    if (bytes) CK(hipMemcpyAsync(dst, ptr(src), bytes, hipMemcpyDeviceToHost, stream(s)));
}
void upload(dptr dst, const void* src, size_t bytes) {
    if (!bytes) return;
    upload_async(dst, src, bytes, g_cur);
    CK(hipStreamSynchronize(g_cur));
}
void download(void* dst, dptr src, size_t bytes) {
    if (!bytes) return;
    download_async(dst, src, bytes, g_cur);
    CK(hipStreamSynchronize(g_cur));
}
void copy(dptr dst, dptr src, size_t bytes) {
    if (!bytes) return;
    graph_cut();
    CK(hipMemcpyAsync(ptr(dst), ptr(src), bytes, hipMemcpyDeviceToDevice, g_cur));
}
void fill8(dptr dst, u8 value, size_t bytes) {
    if (!bytes) return;
    graph_cut();
    CK(hipMemsetAsync(ptr(dst), value, bytes, g_cur));
}
void sync() { graph_cut(); CK(hipDeviceSynchronize()); }
void* alloc_pinned(size_t bytes) {
    void* p = nullptr;
    CK(hipHostMalloc(&p, bytes ? bytes : 16, hipHostMallocDefault));
    return p;
}
void* alloc_mapped(size_t bytes, dptr* dev, bool write_combined) {
    NC_CHECK(dev, "alloc_mapped: null dev");
    void *host = nullptr, *device = nullptr;
    unsigned flags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
    if (write_combined) flags |= hipHostMallocWriteCombined;
    CK(hipHostMalloc(&host, bytes ? bytes : 16, flags));
    CK(hipHostGetDevicePointer(&device, host, 0));
    *dev = reinterpret_cast<dptr>(device);
    return host;
}
void free_pinned(void* p) { graph_cut(); if (p) CK(hipHostFree(p)); }
bool host_register(void* p, size_t bytes) {
    if (!p || !bytes) return false;
    const hipError_t r = hipHostRegister(p, bytes, hipHostRegisterDefault);
    if (is_device_lost_error(r)) check(r, "hipHostRegister");
    return r == hipSuccess;
}
void host_unregister(void* p) { CK(hipHostUnregister(p)); }

// ---- HIPRTC. HIP supplies its builtin device headers; the prelude contains only device-side helpers.
static void rtc_check(hiprtcResult r, const char* what, const char* name) {
    if (r != HIPRTC_SUCCESS) die("%s failed for %s: %s", what, name, hiprtcGetErrorString(r));
}
Module* compile(const char* name, const char* source, const std::vector<std::string>& defines) {
    Timer t_all;
    begin_compile(source);
    std::string unit;
    unit.reserve(strlen(HIP_PRELUDE) + strlen(source) + 10);
    unit += HIP_PRELUDE;
    unit += "\n#line 1\n";
    unit += source;
    hiprtcProgram prog;
    rtc_check(hiprtcCreateProgram(&prog, unit.c_str(), name, 0, nullptr, nullptr), "hiprtcCreateProgram", name);
    // Explicit fma stays fused; separate operations and subnormal FP32 codebook values must survive.
    const std::string clock = "-DNC_WALL_CLOCK_KHZ=" + std::to_string(g_wall_clock_khz);
    const std::string target = "--gpu-architecture=" + g_processor;
    std::vector<const char*> opts = {target.c_str(), "-mno-wavefrontsize64", "-std=c++17", "-O3",
                                     "-ffp-contract=off", "-fno-gpu-flush-denormals-to-zero", "-DNC_HIP=1", clock.c_str()};
    std::vector<std::string> macros;
    macros.reserve(defines.size());
    opts.reserve(opts.size() + defines.size());
    for (const auto& d : defines) opts.push_back(macros.emplace_back("-D" + d).c_str());
    const hiprtcResult r = hiprtcCompileProgram(prog, (int)opts.size(), opts.data());
    if (r != HIPRTC_SUCCESS) {
        size_t len = 0;
        if (hiprtcGetProgramLogSize(prog, &len) == HIPRTC_SUCCESS && len > 1) {
            std::string log(len, '\0');
            if (hiprtcGetProgramLog(prog, log.data()) == HIPRTC_SUCCESS)
                fprintf(stderr, "---- HIPRTC log (%s) ----\n%s\n", name, log.c_str());
        }
        hiprtcDestroyProgram(&prog);
        rtc_check(r, "hiprtcCompileProgram", name);
    }
    size_t size;
    rtc_check(hiprtcGetCodeSize(prog, &size), "hiprtcGetCodeSize", name);
    std::vector<char> image(size);
    rtc_check(hiprtcGetCode(prog, image.data()), "hiprtcGetCode", name);
    rtc_check(hiprtcDestroyProgram(&prog), "hiprtcDestroyProgram", name);
    hipModule_t mod;
    check(hipModuleLoadData(&mod, image.data()), name);
    end_compile(t_all);
    return new Module{mod, name};
}
Fn function(Module* m, const char* entry) {
    hipFunction_t f = nullptr;
    hipError_t r = hipModuleGetFunction(&f, m->mod, entry);
    if (r != hipSuccess) check(r, (m->name + ":" + entry).c_str());
    return named_function(f, m, entry);
}

// ---- virtual memory: adjacent mapping handles can back one contiguous KV cache.
static hipMemAllocationProp vmm_prop() {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location = {hipMemLocationTypeDevice, 0};
    return p;
}
size_t vmm_granularity() {
    NC_CHECK(g_init, "gpu::init() not called");
    static const size_t granularity = []() -> size_t {
        int supported = 0;
        hipError_t r = hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, 0);
        if (is_device_lost_error(r)) check(r, "hipDeviceGetAttribute(VMM)");
        if (r != hipSuccess || !supported) return 0;
        const auto prop = vmm_prop();
        size_t gran = 0;
        r = hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum);
        if (is_device_lost_error(r)) check(r, "hipMemGetAllocationGranularity");
        return r == hipSuccess ? gran : 0;
    }();
    return granularity;
}
bool vmm_available() { return vmm_granularity() != 0; }
dptr vmm_reserve(size_t bytes) {
    const size_t gran = vmm_granularity();
    NC_CHECK(gran, "vmm_reserve: HIP virtual memory management unavailable");
    NC_CHECK(bytes && bytes % gran == 0, "vmm_reserve: invalid size %zu for granularity %zu", bytes, gran);
    void* p = nullptr;
    CK(hipMemAddressReserve(&p, bytes, gran, nullptr, 0));
    return reinterpret_cast<dptr>(p);
}
void vmm_unreserve(dptr p, size_t bytes) { if (p) CK(hipMemAddressFree(ptr(p), bytes)); }
u64 vmm_commit(dptr p, size_t bytes) {
    const size_t gran = vmm_granularity();
    NC_CHECK(gran, "vmm_commit: HIP virtual memory management unavailable");
    NC_CHECK(bytes && bytes % gran == 0 && p % gran == 0, "vmm_commit: unaligned address or size, granularity %zu", gran);
    graph_cut();
    const auto prop = vmm_prop();
    hipMemGenericAllocationHandle_t h = nullptr;
    hipError_t r = hipMemCreate(&h, bytes, &prop, 0);
    if (r == hipErrorOutOfMemory) return 0;
    check(r, "hipMemCreate");
    r = hipMemMap(ptr(p), bytes, 0, h, 0);
    if (r != hipSuccess) {
        CK(hipMemRelease(h));
        if (r == hipErrorOutOfMemory) return 0;
        check(r, "hipMemMap");
    }
    const hipMemAccessDesc access{prop.location, hipMemAccessFlagsProtReadWrite};
    r = hipMemSetAccess(ptr(p), bytes, &access, 1);
    if (r != hipSuccess) {
        CK(hipMemUnmap(ptr(p), bytes));
        CK(hipMemRelease(h));
        if (r == hipErrorOutOfMemory) return 0;
        check(r, "hipMemSetAccess");
    }
    held_add(bytes);
    return reinterpret_cast<u64>(h);
}
void vmm_decommit(dptr p, size_t bytes, u64 handle) {
    if (!handle) return;
    graph_cut();
    CK(hipMemUnmap(ptr(p), bytes));
    CK(hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(handle)));
    g_held_bytes -= bytes;
}

// ---- streams and events
void stream_priority_range(int* least, int* greatest) { CK(hipDeviceGetStreamPriorityRange(least, greatest)); }
Stream stream_create(bool non_blocking, int priority) {
    int least, greatest;
    stream_priority_range(&least, &greatest);
    hipStream_t s = nullptr;
    CK(hipStreamCreateWithPriority(&s, non_blocking ? hipStreamNonBlocking : hipStreamDefault, std::clamp(priority, greatest, least)));
    return s;
}
void stream_destroy(Stream s) {
    if (!s) return;
    graph_cut();
    if (g_cur == s) g_cur = nullptr;
    CK(hipStreamDestroy(stream(s)));
}
Stream current_stream() { return g_cur; }
void set_stream(Stream s) { if (g_cur != s) graph_cut(); g_cur = stream(s); }
void stream_sync(Stream s) { graph_cut(); CK(hipStreamSynchronize(stream(s))); }
bool stream_done(Stream s) {
    graph_cut();
    hipError_t r = hipStreamQuery(stream(s));
    if (r == hipErrorNotReady) return false;
    check(r, "hipStreamQuery");
    return true;
}
Event event_create(bool blocking_sync, bool timing) {
    hipEvent_t e = nullptr;
    unsigned flags = (blocking_sync ? hipEventBlockingSync : 0) | (timing ? 0 : hipEventDisableTiming);
    CK(hipEventCreateWithFlags(&e, flags));
    return e;
}
void event_destroy(Event e) { if (e) CK(hipEventDestroy(event(e))); }
void record(Event e, Stream s) { graph_cut(); CK(hipEventRecord(event(e), stream(s))); }
bool event_done(Event e) {
    graph_cut();
    hipError_t r = hipEventQuery(event(e));
    if (r == hipErrorNotReady) return false;
    check(r, "hipEventQuery");
    return true;
}
void event_wait(Event e) { graph_cut(); CK(hipEventSynchronize(event(e))); }
void stream_wait(Stream s, Event e) { graph_cut(); CK(hipStreamWaitEvent(stream(s), event(e), 0)); }
float event_ms(Event a, Event b) {
    float ms;
    CK(hipEventElapsedTime(&ms, event(a), event(b)));
    return ms;
}

} // namespace nc::gpu
