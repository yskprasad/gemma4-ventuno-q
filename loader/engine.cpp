// Gemma 4 12B NPU engine for Arduino Ventuno Q (QCS8275, Hexagon v75), Ubuntu / Linux aarch64.
//
// The model is split over several Linux worker processes. Each process gets its own NPU protection
// domain, so no single domain has to map more than about 2 GB. All tensors live in shared DMA buffers:
// a part's output is the next part's input, and the drafter reads the target model's KV cache in place.
//
// Protocol (stdin / stdout, one line each):
//   gen <max_new> <temp> <top_k> <top_p> <seed> <token ids...>   -> "tok <ids...>" lines, then "done {json}"
//   reset | quit
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <linux/dma-heap.h>
#include <map>
#include <random>
#include <sched.h>
#include <semaphore.h>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "HTP/QnnHtpContext.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

using std::string;
using std::vector;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
[[noreturn]] static void die(const char* f, ...) {
    va_list a; va_start(a, f); fprintf(stderr, "[engine] ERROR: "); vfprintf(stderr, f, a); fprintf(stderr, "\n"); va_end(a);
    exit(1);
}
#define LOG(...) (fprintf(stderr, "[engine] " __VA_ARGS__), fputc('\n', stderr))

// ---------------------------------------------------------------- tensors and graphs (metadata only)
struct Tensor {
    string name; vector<uint32_t> dims; Qnn_Tensor_t q; float scale = 1; int32_t offset = 0; size_t bytes = 0;
};
struct Graph { string name; vector<Tensor> in, out; Qnn_GraphHandle_t h = nullptr; };
struct Bin { string name, path; vector<Graph> graphs; Qnn_ContextHandle_t ctx = nullptr; };

static size_t elem_size(Qnn_DataType_t t) {
    switch (t) {
        case QNN_DATATYPE_UFIXED_POINT_8: case QNN_DATATYPE_SFIXED_POINT_8: case QNN_DATATYPE_UINT_8: case QNN_DATATYPE_INT_8: return 1;
        case QNN_DATATYPE_UFIXED_POINT_16: case QNN_DATATYPE_SFIXED_POINT_16: case QNN_DATATYPE_UINT_16: case QNN_DATATYPE_FLOAT_16: return 2;
        default: return 4;
    }
}
template <class T> static Tensor from_v(const T& v, const Qnn_Tensor_t& src) {
    Tensor t; t.q = src; t.name = v.name ? v.name : ""; t.dims.assign(v.dimensions, v.dimensions + v.rank);
    t.bytes = elem_size(v.dataType); for (auto d : t.dims) t.bytes *= d;
    if (v.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        t.scale = v.quantizeParams.scaleOffsetEncoding.scale; t.offset = v.quantizeParams.scaleOffsetEncoding.offset;
    }
    return t;
}
static Tensor make_tensor(const Qnn_Tensor_t& s) { return s.version == QNN_TENSOR_VERSION_1 ? from_v(s.v1, s) : from_v(s.v2, s); }
static void fix_ptrs(Tensor& t) {  // the names/dims in the metadata are owned by the (freed) system context
    if (t.q.version == QNN_TENSOR_VERSION_1) { t.q.v1.name = t.name.c_str(); t.q.v1.dimensions = t.dims.data(); }
    else { t.q.v2.name = t.name.c_str(); t.q.v2.dimensions = t.dims.data(); t.q.v2.isDynamicDimensions = nullptr; }
}
struct MappedFile {
    void* p = nullptr; size_t n = 0; int fd = -1;
    explicit MappedFile(const string& path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); if (fd < 0) die("cannot open %s: %s", path.c_str(), strerror(errno));
        struct stat s; fstat(fd, &s); n = s.st_size; p = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) die("mmap %s: %s", path.c_str(), strerror(errno));
    }
    void drop() { munmap(p, n); posix_fadvise(fd, 0, n, POSIX_FADV_DONTNEED); close(fd); p = nullptr; }
};
template <class G> static Graph graph_from(const G& g) {
    Graph r; r.name = g.graphName;
    for (uint32_t i = 0; i < g.numGraphInputs; i++) r.in.push_back(make_tensor(g.graphInputs[i]));
    for (uint32_t i = 0; i < g.numGraphOutputs; i++) r.out.push_back(make_tensor(g.graphOutputs[i]));
    return r;
}
static void read_meta(Bin& b, const QNN_SYSTEM_INTERFACE_VER_TYPE& sys) {
    MappedFile f(b.path); QnnSystemContext_Handle_t h = nullptr; const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t sz = 0;
    if (sys.systemContextCreate(&h) != QNN_SUCCESS) die("systemContextCreate failed");
    if (sys.systemContextGetBinaryInfo(h, f.p, f.n, &bi, &sz) != QNN_SUCCESS || !bi) die("cannot read %s (is the QAIRT runtime at least the version it was built with?)", b.path.c_str());
    uint32_t n = 0; QnnSystemContext_GraphInfo_t* g = nullptr;
    if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { n = bi->contextBinaryInfoV1.numGraphs; g = bi->contextBinaryInfoV1.graphs; }
    else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { n = bi->contextBinaryInfoV2.numGraphs; g = bi->contextBinaryInfoV2.graphs; }
    else { n = bi->contextBinaryInfoV3.numGraphs; g = bi->contextBinaryInfoV3.graphs; }
    for (uint32_t i = 0; i < n; i++)
        b.graphs.push_back(g[i].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1 ? graph_from(g[i].graphInfoV1)
                         : g[i].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2 ? graph_from(g[i].graphInfoV2) : graph_from(g[i].graphInfoV3));
    sys.systemContextFree(h); f.drop();
}

// ---------------------------------------------------------------- shared buffers
struct Buf { int fd = -1; uint8_t* p = nullptr; size_t n = 0; size_t off = 0, whole = 0; };  // slice [off, off+n) of a DMA buffer of `whole` bytes
struct Heap {
    int heap = -1; bool memfd = false; size_t total = 0;
    explicit Heap(const string& kind) {
        memfd = kind == "memfd"; if (memfd) return;
        heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
        if (heap < 0) die("cannot open /dev/dma_heap/system: %s. Run with sudo, or give your user access to it (see README).", strerror(errno));
    }
    Buf get(size_t n) {
        Buf b; b.n = (n + 4095) & ~size_t(4095);
        if (memfd) { b.fd = memfd_create("g12b", 0); if (b.fd < 0 || ftruncate(b.fd, b.n)) die("memfd: %s", strerror(errno)); }
        else { dma_heap_allocation_data r{}; r.len = b.n; r.fd_flags = O_RDWR; if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &r) < 0) die("DMA buffer of %zu bytes: %s", b.n, strerror(errno)); b.fd = r.fd; }
        b.p = (uint8_t*)mmap(nullptr, b.n, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0); if (b.p == MAP_FAILED) die("mmap buffer: %s", strerror(errno));
        memset(b.p, 0, b.n); total += b.n; return b;
    }
};

// ---------------------------------------------------------------- worker processes
enum Cmd { CMD_QUIT = 0, CMD_AR128 = 1, CMD_STEP = 2, CMD_DRAFT = 3 };
struct Shared {  // lives in anonymous shared memory
    sem_t ready, done; sem_t go[16]; volatile int cmd; volatile int with_head; volatile int error; double ms[64];
};
struct Cfg {
    string dir = ".", htp = "libQnnHtp.so", sys = "libQnnSystem.so", heap = "dma"; int ctx = 4096; int step = 8; int spill_mb = 72; int K = 7; bool verbose = false;
    vector<vector<string>> groups; float dh_scale = 0; int dh_off = 0;
};
static volatile sig_atomic_t g_stop = 0;
static void on_stop(int) { g_stop = 1; }
static void qnn_log(const char* f, QnnLog_Level_t l, uint64_t, va_list a) { if (l <= QNN_LOG_LEVEL_ERROR) { fprintf(stderr, "[QNN %d] ", getpid()); vfprintf(stderr, f, a); fputc('\n', stderr); } }

static void burst(const QNN_INTERFACE_VER_TYPE& q) {
    QnnDevice_Infrastructure_t inf = nullptr; if (!q.deviceGetInfrastructure || q.deviceGetInfrastructure(&inf) != QNN_SUCCESS || !inf) return;
    auto* h = (QnnHtpDevice_Infrastructure_t*)inf; if (h->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return;
    uint32_t id = 0; if (h->perfInfra.createPowerConfigId(0, 0, &id) != QNN_SUCCESS) return;
    QnnHtpPerfInfrastructure_PowerConfig_t d = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT, r = d, p = d;
    const auto V = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER; auto& c = d.dcvsV3Config; d.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    c = {}; c.contextId = id; c.setDcvsEnable = 1; c.dcvsEnable = 0; c.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    c.setSleepLatency = 1; c.sleepLatency = 40; c.setSleepDisable = 1; c.sleepDisable = 1; c.setBusParams = 1; c.setCoreParams = 1;
    c.busVoltageCornerMin = c.busVoltageCornerTarget = c.busVoltageCornerMax = V; c.coreVoltageCornerMin = c.coreVoltageCornerTarget = c.coreVoltageCornerMax = V;
    r.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY; r.rpcControlLatencyConfig = 100;
    p.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME; p.rpcPollingTimeConfig = 9999;
    const QnnHtpPerfInfrastructure_PowerConfig_t* all[] = {&d, &r, &p, nullptr}; h->perfInfra.setPowerConfig(id, all);
}

struct Worker {
    const Cfg& c; vector<Bin*> bins; std::map<string, Buf>& bufs; Shared* sh; int id, n; QNN_INTERFACE_VER_TYPE q{}; Qnn_BackendHandle_t be = nullptr; Qnn_DeviceHandle_t dev = nullptr; Qnn_LogHandle_t lg = nullptr;
    vector<Qnn_MemHandle_t> mems;
    int fail(const char* what, const string& who, Qnn_ErrorHandle_t e) { LOG("worker %d: %s failed for %s (QNN error %lu)", id, what, who.c_str(), (unsigned long)QNN_GET_ERROR_CODE(e)); return 1; }
    int load() {
        void* l = dlopen(c.htp.c_str(), RTLD_NOW | RTLD_LOCAL); if (!l) { LOG("worker %d: %s", id, dlerror()); return 1; }
        auto gp = (decltype(&QnnInterface_getProviders))dlsym(l, "QnnInterface_getProviders"); const QnnInterface_t** pr = nullptr; uint32_t np = 0;
        if (!gp || gp(&pr, &np) != QNN_SUCCESS || !np) { LOG("no QNN provider in %s", c.htp.c_str()); return 1; }
        q = pr[0]->QNN_INTERFACE_VER_NAME; for (uint32_t i = 0; i < np; i++) if (pr[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR && pr[i]->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) q = pr[i]->QNN_INTERFACE_VER_NAME;
        q.logCreate(qnn_log, QNN_LOG_LEVEL_ERROR, &lg); Qnn_ErrorHandle_t e;
        if ((e = q.backendCreate(lg, nullptr, &be)) != QNN_SUCCESS) return fail("backendCreate", c.htp, e);
        if (q.deviceCreate && (e = q.deviceCreate(lg, nullptr, &dev)) != QNN_SUCCESS && e != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) return fail("deviceCreate", c.htp, e);
        burst(q); Qnn_ContextHandle_t first = nullptr;
        for (auto* b : bins) {
            MappedFile f(b->path); QnnHtpContext_CustomConfig_t hc = QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT; hc.option = QNN_HTP_CONTEXT_CONFIG_OPTION_REGISTER_MULTI_CONTEXTS;
            hc.groupRegistration.firstGroupHandle = first; hc.groupRegistration.maxSpillFillBuffer = (uint64_t)c.spill_mb << 20;  // parts run one at a time: share scratch
            QnnContext_Config_t cc = QNN_CONTEXT_CONFIG_INIT; cc.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM; cc.customConfig = &hc; const QnnContext_Config_t* cfg[] = {&cc, nullptr};
            e = q.contextCreateFromBinary(be, dev, cfg, f.p, f.n, &b->ctx, nullptr); f.drop(); if (e != QNN_SUCCESS) return fail("contextCreateFromBinary", b->name, e);
            if (!first) first = b->ctx;
            std::map<std::pair<uint8_t*, vector<uint32_t>>, Qnn_MemHandle_t> reg;
            for (auto& g : b->graphs) {
                if ((e = q.graphRetrieve(b->ctx, g.name.c_str(), &g.h)) != QNN_SUCCESS) return fail("graphRetrieve", g.name, e);
                for (auto* v : {&g.in, &g.out}) for (auto& t : *v) {
                    fix_ptrs(t); Buf& bf = bufs.at(t.name); auto key = std::make_pair(bf.p, t.dims); auto& mh = reg[key];
                    if (!mh) {
                        Qnn_MemDescriptor_t d = QNN_MEM_DESCRIPTOR_INIT; d.memShape = {(uint32_t)t.dims.size(), t.dims.data(), nullptr};
                        d.dataType = t.q.version == QNN_TENSOR_VERSION_1 ? t.q.v1.dataType : t.q.v2.dataType; // one fd is used at several tensor sizes (128 / 8 / 1 tokens): always declare the whole buffer
                        QnnMemHtp_Descriptor_t hd{}; hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = bf.whole; hd.sharedBufferConfig.fd = bf.fd; hd.sharedBufferConfig.offset = bf.off;
                        d.memType = QNN_MEM_TYPE_CUSTOM; d.customInfo = &hd;
                        if ((e = q.memRegister(b->ctx, &d, 1, &mh)) != QNN_SUCCESS) return fail("memRegister", b->name + "/" + t.name, e); mems.push_back(mh);
                    }
                    if (t.q.version == QNN_TENSOR_VERSION_1) { t.q.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.q.v1.memHandle = mh; } else { t.q.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.q.v2.memHandle = mh; }
                }
            }
            LOG("worker %d: loaded %s", id, b->name.c_str());
        }
        return 0;
    }
    int exec(const string& suffix) {
        for (auto* b : bins) {
            if (sh->cmd != CMD_DRAFT && b->name == "p17" && !sh->with_head) continue;
            for (auto& g : b->graphs) {
                if (g.name.size() < suffix.size() || g.name.compare(g.name.size() - suffix.size(), suffix.size(), suffix)) continue;
                vector<Qnn_Tensor_t> i, o; for (auto& t : g.in) i.push_back(t.q); for (auto& t : g.out) o.push_back(t.q);
                auto t0 = Clock::now(); auto e = q.graphExecute(g.h, i.data(), i.size(), o.data(), o.size(), nullptr, nullptr); sh->ms[id] += ms_since(t0);
                if (e != QNN_SUCCESS) return fail("graphExecute", g.name, e);
            }
        }
        return 0;
    }
    void unload() {
        if (!mems.empty()) q.memDeRegister(mems.data(), mems.size());
        for (int i = (int)bins.size() - 1; i >= 0; i--) if (bins[i]->ctx) q.contextFree(bins[i]->ctx, nullptr);  // group owner last
        if (dev && q.deviceFree) q.deviceFree(dev);
        if (be) q.backendFree(be);
        if (lg) q.logFree(lg);
    }
    void run() {
        prctl(PR_SET_PDEATHSIG, SIGTERM); signal(SIGINT, SIG_IGN);
        struct sigaction sa{}; sa.sa_handler = on_stop; sigaction(SIGTERM, &sa, nullptr);  // no SA_RESTART: wakes sem_wait so the NPU is released cleanly
        if (load()) sh->error = 1;
        sem_post(&sh->ready);
        while (!g_stop) {
            if (sem_wait(&sh->go[id])) continue;
            int cmd = sh->cmd; if (cmd == CMD_QUIT) break;
            if (!sh->error && exec(cmd == CMD_AR128 ? "_ar128" : cmd == CMD_STEP ? (c.step == 8 ? "_ar8" : "_ar1") : "_draft")) sh->error = 1;
            // pass the baton straight to the next process instead of going through the parent
            if (cmd == CMD_DRAFT || id == n - 1) sem_post(&sh->done); else sem_post(&sh->go[id + 1]);
        }
        unload(); _exit(sh->error ? 1 : 0);
    }
};

// ---------------------------------------------------------------- host side: KV cache, masks, sampling, speculation
struct Engine {
    Cfg c; Shared* sh; vector<pid_t> kids; std::map<string, Buf> bufs; std::map<string, Tensor> meta;  // meta: AR-8 / drafter view
    int draft_worker = -1, nw = 0, n = 0, pending = -1, glb_past = 4088; bool drafting = false;
    static constexpr int WIN = 1024; int slot_pos[WIN]; MappedFile *lut = nullptr; vector<float> norm; vector<uint16_t> rope[4]; std::mt19937_64 rng{0};
    struct KV { string base; bool key, swa; int hd; uint8_t *in, *out; }; vector<KV> kv;
    double t_draft = 0, t_verify = 0; long steps = 0, accepted = 0;

    uint16_t quant(const string& name, float v) { auto& t = meta.at(name); return (uint16_t)std::clamp(std::lround(v / t.scale) - (long)t.offset, 0L, 65535L); }
    void stop_workers() {
        if (kids.empty()) return; sh->cmd = CMD_QUIT; for (int i = 0; i < nw; i++) sem_post(&sh->go[i]);
        for (auto k : kids) waitpid(k, nullptr, 0); kids.clear();  // never SIGKILL: that can leave NPU memory mapped until reboot
    }
    void wait_sem(sem_t* s) {
        for (;;) {
            timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_sec += 1; if (!sem_timedwait(s, &ts)) return;
            for (size_t i = 0; i < kids.size(); i++) { int st; if (waitpid(kids[i], &st, WNOHANG) == kids[i]) { kids.erase(kids.begin() + i); sh->error = 1; LOG("a worker process died (status %d)", st); stop_workers(); exit(1); } }
        }
    }
    void run(Cmd cmd, bool head = true) {
        sh->cmd = cmd; sh->with_head = head; sem_post(&sh->go[cmd == CMD_DRAFT ? draft_worker : 0]); wait_sem(&sh->done);
        if (sh->error) { stop_workers(); die("NPU execution failed"); }
    }
    static string swap_suffix(const string& s, const char* a, const char* b) { return s.substr(0, s.size() - strlen(a)) + b; }

    void init() {
        void* l = dlopen(c.sys.c_str(), RTLD_NOW | RTLD_LOCAL); if (!l) die("%s", dlerror());
        auto gp = (decltype(&QnnSystemInterface_getProviders))dlsym(l, "QnnSystemInterface_getProviders"); const QnnSystemInterface_t** pr = nullptr; uint32_t np = 0;
        if (!gp || gp(&pr, &np) != QNN_SUCCESS || !np) die("no QNN system provider"); auto sys = pr[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
        vector<Bin> bins; vector<std::pair<int, int>> own; size_t cnt = 0; for (auto& g : c.groups) cnt += g.size(); bins.reserve(cnt);
        for (size_t w = 0; w < c.groups.size(); w++) for (auto& p : c.groups[w]) {
            Bin b; b.name = p; b.path = c.dir + "/gemma4_12b_" + p + ".bin"; read_meta(b, sys); if (p == "draft") { draft_worker = w; drafting = c.K > 0; } bins.push_back(b); own.push_back({(int)w, (int)bins.size() - 1});
        }
        // one buffer per tensor name, sized for the larger graph variant
        std::map<string, size_t> need; for (auto& b : bins) for (auto& g : b.graphs) for (auto* v : {&g.in, &g.out}) for (auto& t : *v) {
            need[t.name] = std::max(need[t.name], t.bytes); bool ar128 = g.name.find("_ar128") != string::npos;
            auto it = meta.find(t.name);
            if (it != meta.end() && (std::fabs(it->second.scale - t.scale) > 1e-5f * t.scale || it->second.offset != t.offset) && t.name != "logits") die("quantization mismatch for %s in %s", t.name.c_str(), g.name.c_str());
            if (it == meta.end() || !ar128) { if (t.name != "logits" || g.name.find("_ar") != string::npos) meta[t.name] = t; }
        }
        // the drafter has its own logits / one-token inputs: rename them so they never collide with the target's
        for (auto& b : bins) if (b.name == "draft") for (auto& g : b.graphs) for (auto* v : {&g.in, &g.out}) for (auto& t : *v)
            if (t.name == "logits" || t.name == "inputs_embeds" || t.name.find("attention_mask") != string::npos || t.name.find("position_ids") != string::npos) { t.name = "draft/" + t.name; need[t.name] = t.bytes; meta[t.name] = t; }
        // FastRPC only handles file descriptors below 1024, so tensors are packed into a few buffers: one per set of
        // processes that use them. No process then maps memory it does not need.
        std::map<string, string> users; for (size_t i = 0; i < bins.size(); i++) for (auto& g : bins[i].graphs) for (auto* v : {&g.in, &g.out}) for (auto& t : *v) { auto& u = users[t.name]; string w = std::to_string(own[i].first) + ","; if (u.find(w) == string::npos) u += w; }
        std::map<string, size_t> asize; std::map<string, Buf> arena; auto pad = [](size_t n) { return (n + 4095) & ~size_t(4095); };
        for (auto& x : need) { Buf b; b.off = asize[users[x.first]]; b.n = x.second; bufs[x.first] = b; asize[users[x.first]] += pad(x.second); }
        Heap heap(c.heap); for (auto& a : asize) { arena[a.first] = heap.get(a.second); if (c.verbose) LOG("buffer for processes %s %.1f MB", a.first.c_str(), a.second / 1e6); }
        for (auto& x : bufs) { auto& a = arena[users[x.first]]; x.second.fd = a.fd; x.second.whole = a.n; x.second.p = a.p + x.second.off; }
        for (auto& x : bufs) if (x.first.size() > 3 && x.first.compare(x.first.size() - 3, 3, "_in") == 0 && (x.first.rfind("swa_", 0) == 0 || x.first.rfind("past_", 0) == 0)) {
            bool key = x.first.find("_key_") != string::npos, swa = x.first[0] == 's'; string o = swap_suffix(x.first, "_in", "_out"); if (!bufs.count(o)) die("no producer for %s", x.first.c_str());
            memset(x.second.p, 128, x.second.n); kv.push_back({x.first, key, swa, swa ? 256 : 512, x.second.p, bufs[o].p});
        }
        LOG("%zu parts, %zu tensors in %zu shared buffers (%.0f MB), %zu worker processes, drafting %s", bins.size(), bufs.size(), arena.size(), heap.total / 1e6, c.groups.size(), drafting ? "on" : "off");
        sh = (Shared*)mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); sem_init(&sh->ready, 1, 0); sem_init(&sh->done, 1, 0); for (auto& s : sh->go) sem_init(&s, 1, 0);
        nw = c.groups.size(); glb_past = c.ctx - c.step; fflush(nullptr); auto t0 = Clock::now();
        for (int w = 0; w < nw; w++) {
            pid_t p = fork(); if (p < 0) die("fork: %s", strerror(errno));
            if (!p) { vector<Bin*> mine; for (auto& o : own) if (o.first == w) mine.push_back(&bins[o.second]); Worker k{c, mine, bufs, sh, w, 0}; k.n = nw; k.run(); }
            kids.push_back(p); wait_sem(&sh->ready);  // load one group at a time to keep peak RAM low
            if (sh->error) { stop_workers(); die("loading failed; the lines above say why"); }
        }
        LOG("model loaded in %.1f s", ms_since(t0) / 1000);
        lut = new MappedFile(c.dir + "/embedding_uint16_lut.bin"); if (lut->n != size_t(262144) * 3840 * 2) die("bad embedding table"); madvise(lut->p, lut->n, MADV_RANDOM);
        { std::ifstream f(c.dir + "/final_norm.f32", std::ios::binary); norm.resize(3840); if (!f.read((char*)norm.data(), 3840 * 4)) die("cannot read final_norm.f32"); }
        make_rope(); reset();
    }
    void make_rope() {
        const char* nm[] = {"swa_position_ids_cos", "swa_position_ids_sin", "position_ids_cos", "position_ids_sin"};
        for (int k = 0; k < 4; k++) {
            bool swa = k < 2; int hd = swa ? 256 : 512, half = hd / 2; rope[k].resize(size_t(c.ctx) * half);
            for (int p = 0; p < c.ctx; p++) for (int i = 0; i < half; i++) {
                double f = swa ? std::pow(1e4, -2.0 * i / hd) : (i < 64 ? std::pow(1e6, -2.0 * i / hd) : 0.0); rope[k][size_t(p) * half + i] = quant(nm[k], float(k & 1 ? std::sin(p * f) : std::cos(p * f)));
            }
        }
    }
    void reset() { n = 0; pending = -1; for (auto& s : slot_pos) s = -1; }
    void embed(int tok, uint8_t* dst) { if (tok < 0 || tok >= 262144) die("token id %d out of range", tok); memcpy(dst, (uint8_t*)lut->p + size_t(tok) * 7680, 7680); }

    // Global keys are stored [512, past]; the row stride depends on the graph variant.
    void set_glb_layout(int past) {
        if (past == glb_past) return;
        int m = std::min(past, glb_past);
        for (auto& k : kv) if (k.key && !k.swa) {
            if (past > glb_past) for (int r = k.hd - 1; r >= 0; r--) { memmove(k.in + size_t(r) * past, k.in + size_t(r) * glb_past, m); }
            else for (int r = 0; r < k.hd; r++) memmove(k.in + size_t(r) * past, k.in + size_t(r) * glb_past, m);
        }
        glb_past = past;
    }
    void fill_mask(uint16_t* m, int rows, int past, int ar, bool swa, int n_new) {  // rows of [past slots | new tokens]
        const string nm = swa ? "swa_attention_mask" : "attention_mask"; const uint16_t on = quant(nm, 0), off = quant(nm, -1000);
        for (int r = 0; r < rows; r++) {
            uint16_t* w = m + size_t(r) * (past + ar); int P = n + r;
            if (r >= n_new) { std::fill(w, w + past + ar, off); w[past + r] = on; continue; }
            if (swa) for (int s = 0; s < past; s++) w[s] = slot_pos[s] >= 0 && slot_pos[s] > P - WIN ? on : off;
            else { int k = std::min(n, past); std::fill(w, w + k, on); std::fill(w + k, w + past, off); }
            for (int s = 0; s < ar; s++) w[past + s] = s <= r ? on : off;
        }
    }
    void forward(const int* t, int cnt, int ar, bool head) {
        int past = c.ctx - ar; set_glb_layout(past); uint8_t* e = bufs["inputs_embeds"].p; for (int i = 0; i < ar; i++) embed(i < cnt ? t[i] : 0, e + size_t(i) * 7680);
        fill_mask((uint16_t*)bufs["swa_attention_mask"].p, ar, WIN, ar, true, cnt); fill_mask((uint16_t*)bufs["attention_mask"].p, ar, past, ar, false, cnt);
        const char* nm[] = {"swa_position_ids_cos", "swa_position_ids_sin", "position_ids_cos", "position_ids_sin"};
        for (int k = 0; k < 4; k++) { int half = k < 2 ? 128 : 256; for (int i = 0; i < ar; i++) memcpy(bufs[nm[k]].p + size_t(i) * half * 2, &rope[k][size_t(std::min(n + i, c.ctx - 1)) * half], half * 2); }
        run(ar == 128 ? CMD_AR128 : CMD_STEP, head);
    }
    void commit(int cnt, int ar) {  // keep only the first cnt new tokens; rejected drafts are simply never written
        for (auto& k : kv) for (int i = 0; i < cnt; i++) {
            int s = k.swa ? (n + i) % WIN : n + i;
            if (k.key) { int st = k.swa ? WIN : glb_past; const uint8_t* o = k.out + i; uint8_t* d = k.in + s; for (int r = 0; r < k.hd; r++) d[size_t(r) * st] = o[size_t(r) * ar]; }
            else memcpy(k.in + size_t(s) * k.hd, k.out + size_t(i) * k.hd, k.hd);
        }
        for (int i = 0; i < cnt; i++) slot_pos[(n + i) % WIN] = n + i;
        n += cnt;
    }
    struct Samp { float temp; int top_k; float top_p; };
    int pick(uint16_t* z, const Samp& s) {
        z[258882] = z[258883] = 0;  // suppress_tokens from the model's generation_config
        constexpr int V = 262144; if (s.temp <= 0) {
            uint16_t m = 0; for (int i = 0; i < V; i++) m = std::max(m, z[i]);
            int t = int(std::find(z, z + V, m) - z);
            if (c.verbose) { uint16_t b = 0; for (int i = 0; i < V; i++) if (i != t) b = std::max(b, z[i]); LOG("pick %d margin %.3f", t, (m - b) * meta.at("logits").scale); }
            return t;
        }
        vector<uint32_t> h(65536, 0); for (int i = 0; i < V; i++) h[z[i]]++;
        int want = s.top_k > 0 ? s.top_k : 1024, th = 65535; for (uint32_t cnt = 0; th > 0; th--) if ((cnt += h[th]) >= (uint32_t)want) break;
        vector<std::pair<uint16_t, int>> v; for (int i = 0; i < V; i++) if (z[i] >= th) v.push_back({z[i], i});
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; }); if ((int)v.size() > want) v.resize(want);
        float sc = meta.at("logits").scale / s.temp; vector<double> p; double sum = 0; for (auto& x : v) { p.push_back(std::exp((x.first - (int)v[0].first) * sc)); sum += p.back(); }
        double cum = 0; size_t k = 0; for (; k < p.size(); k++) { cum += p[k]; if (cum >= s.top_p * sum) { k++; break; } }
        k = std::min(k, p.size()); double u = std::uniform_real_distribution<double>(0, std::min(cum, sum))(rng); for (size_t i = 0; i < k; i++) if ((u -= p[i]) <= 0) return v[i].second;
        return v[k - 1].second;
    }
    void hidden_to_draft(int row) {  // final RMSNorm of the target, re-quantized for the drafter
        auto& t = meta.at("hidden_states_p16"); const uint16_t* h = (const uint16_t*)bufs["hidden_states_p16"].p + size_t(row) * 3840; float x[3840]; double ss = 0;
        for (int i = 0; i < 3840; i++) { x[i] = (int(h[i]) + t.offset) * t.scale; ss += double(x[i]) * x[i]; } float k = 1.f / std::sqrt(float(ss / 3840) + 1e-6f);
        auto& d = meta.at("draft_hidden_in"); uint16_t* o = (uint16_t*)bufs["draft_hidden_in"].p; for (int i = 0; i < 3840; i++) o[i] = (uint16_t)std::clamp(std::lround(x[i] * k * norm[i] / d.scale) - (long)d.offset, 0L, 65535L);
    }
    void draft(int cur, int k, int* out) {
        set_glb_layout(4088); auto* sm = (uint16_t*)bufs["draft/swa_attention_mask"].p; auto* gm = (uint16_t*)bufs["draft/attention_mask"].p;
        uint16_t so = quant("draft/swa_attention_mask", 0), sf = quant("draft/swa_attention_mask", -1000), go = quant("draft/attention_mask", 0), gf = quant("draft/attention_mask", -1000);
        for (int s = 0; s < WIN; s++) sm[s] = slot_pos[s] >= 0 && slot_pos[s] > n - WIN ? so : sf; for (int s = 0; s < 4088; s++) gm[s] = s < n ? go : gf;
        const char* nm[] = {"draft/swa_position_ids_cos", "draft/swa_position_ids_sin", "draft/position_ids_cos", "draft/position_ids_sin"};
        for (int q = 0; q < 4; q++) { int half = q < 2 ? 128 : 256; memcpy(bufs[nm[q]].p, &rope[q][size_t(n) * half], half * 2); }
        for (int j = 0; j < k; j++) {
            embed(cur, bufs["draft/inputs_embeds"].p); run(CMD_DRAFT); bool v = c.verbose; c.verbose = false; cur = out[j] = pick((uint16_t*)bufs["draft/logits"].p, {0, 0, 0}); c.verbose = v;
            memcpy(bufs["draft_hidden_in"].p, bufs["draft_hidden_out"].p, 7680);  // same encoding on both sides
        }
    }
    void generate(int max_new, Samp s, vector<int> in) {
        if (pending >= 0) in.insert(in.begin(), pending); pending = -1; steps = accepted = 0; t_draft = t_verify = 0; for (auto& m : sh->ms) m = 0;
        if (in.empty()) { printf("done {\"error\":\"empty prompt\"}\n"); fflush(stdout); return; }
        if (n + (int)in.size() + 8 > c.ctx - 8) { printf("done {\"error\":\"context full: %d used + %zu new of %d tokens\"}\n", n, in.size(), c.ctx); fflush(stdout); return; }
        auto t0 = Clock::now(); size_t i = 0; int row = 0;
        while (i < in.size()) {
            int left = in.size() - i, ar = (left <= c.step || n > c.ctx - 128) ? c.step : 128, k = std::min(left, ar); bool last = k == left; forward(&in[i], k, ar, last); commit(k, ar); i += k; row = k - 1;
        }
        uint16_t* z = (uint16_t*)bufs["logits"].p; int cur = pick(z + size_t(row) * 262144, s); double tp = ms_since(t0); if (drafting) hidden_to_draft(row);
        printf("tok %d\n", cur); fflush(stdout); int made = 1; auto t1 = Clock::now(); auto eos = [](int t) { return t == 1 || t == 106 || t == 50; };
        while (made < max_new && !eos(cur) && !g_stop && n + 8 <= c.ctx - 8) {
            int b[8] = {cur}, k = drafting ? c.K : 0; auto a = Clock::now(); if (k) draft(cur, k, b + 1); t_draft += ms_since(a); a = Clock::now();
            forward(b, k + 1, c.step, true); int g = 0; string line = "tok";
            // Sampling the target at every position and accepting only exact matches keeps the target's own distribution.
            for (;; g++) { cur = pick(z + size_t(g) * 262144, s); line += " " + std::to_string(cur); made++; if (g == k || cur != b[g + 1] || eos(cur) || made >= max_new) break; }
            commit(g + 1, c.step); if (k) hidden_to_draft(g); t_verify += ms_since(a); steps++; accepted += g; puts(line.c_str()); fflush(stdout);
        }
        pending = cur; double td = ms_since(t1), npu = 0; for (int w = 0; w < nw; w++) npu += sh->ms[w];
        printf("done {\"prompt_tokens\":%zu,\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,\"new_tokens\":%d,\"decode_ms\":%.1f,\"decode_tps\":%.2f,\"steps\":%ld,\"tokens_per_step\":%.2f,\"draft_ms_per_step\":%.1f,\"verify_ms_per_step\":%.1f,\"npu_ms\":%.1f,\"context_used\":%d}\n",
               in.size(), tp, in.size() * 1000 / tp, made, td, made > 1 ? (made - 1) * 1000 / td : 0., steps, steps ? double(made - 1) / steps : 0., steps ? t_draft / steps : 0., steps ? t_verify / steps : 0., npu, n);
        fflush(stdout);
    }
};

int main(int argc, char** argv) {
    Cfg c; string cfgf;
    for (int i = 1; i < argc; i++) {
        string a = argv[i]; auto nx = [&]() -> string { if (++i >= argc) die("missing value for %s", a.c_str()); return argv[i]; };
        if (a == "--model") c.dir = nx(); else if (a == "--config") cfgf = nx(); else if (a == "--htp") c.htp = nx(); else if (a == "--system") c.sys = nx(); else if (a == "--heap") c.heap = nx();
        else if (a == "--verbose") c.verbose = true; else if (a == "--draft") c.K = std::stoi(nx()); else die("unknown option %s\nusage: gemma-npu --model DIR [--config FILE] [--draft 0..7] [--htp libQnnHtp.so] [--system libQnnSystem.so] [--heap dma|memfd]", a.c_str());
    }
    if (c.K < 0 || c.K > 7) die("--draft must be 0 to 7");
    std::ifstream f(cfgf.empty() ? c.dir + "/loader.cfg" : cfgf); if (!f) die("cannot read loader.cfg"); string line;
    while (std::getline(f, line)) { std::istringstream s(line); string k; if (!(s >> k) || k[0] == '#') continue; if (k == "ctx") s >> c.ctx; else if (k == "spill_mb") s >> c.spill_mb; else if (k == "step") s >> c.step; else if (k == "group") { vector<string> g; string p; while (s >> p) if (p != "draft" || c.K) g.push_back(p); if (!g.empty()) c.groups.push_back(g); } else die("loader.cfg: unknown key %s", k.c_str()); }
    if (c.step != 1 && c.step != 8) die("loader.cfg: step must be 1 or 8");
    if (c.step == 1) { c.K = 0; for (auto& g : c.groups) g.erase(std::remove(g.begin(), g.end(), string("draft")), g.end()); }
    if (c.groups.empty() || c.groups.size() > 16) die("loader.cfg: need 1 to 16 groups");
    struct sigaction sa{}; sa.sa_handler = on_stop; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr); signal(SIGPIPE, SIG_IGN);
    rlimit rl; getrlimit(RLIMIT_NOFILE, &rl); rl.rlim_cur = std::min<rlim_t>(rl.rlim_max, 65536); setrlimit(RLIMIT_NOFILE, &rl);  // about 1,350 buffers; the usual soft limit is 1,024
    if (rl.rlim_cur < 2048) die("open-file limit is %lu, need 2048 (ulimit -n)", (unsigned long)rl.rlim_cur);
    Engine e; e.c = c; e.init(); puts("ready"); fflush(stdout);
    while (!g_stop && std::getline(std::cin, line)) {
        std::istringstream s(line); string k; s >> k;
        if (k == "quit") break; else if (k == "reset") { e.reset(); puts("ok"); fflush(stdout); }
        else if (k == "gen") { int m; Engine::Samp p; uint64_t seed; if (!(s >> m >> p.temp >> p.top_k >> p.top_p >> seed)) { puts("done {\"error\":\"bad request\"}"); fflush(stdout); continue; } vector<int> t; int x; while (s >> x) t.push_back(x); e.rng.seed(seed); e.generate(m, p, t); }
    }
    e.stop_workers(); return 0;
}
