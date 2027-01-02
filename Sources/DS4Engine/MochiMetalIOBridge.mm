#import "MochiMetalIOBridge.h"
#include "llama.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>
#import <fcntl.h>
#import <mach/mach.h>
#import <sys/stat.h>
#import <unistd.h>
#include <dispatch/dispatch.h>
#include <CommonCrypto/CommonDigest.h>
#if TARGET_OS_IPHONE
#import <os/proc.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t kPageAlign = 4096;
// Real DS-1214 IQ1_M tensor slice (4 KiB-aligned: 630 * 4096 B = 2.461 MiB; 15/120 routed tensors).
// Note: 83/120 are IQ1_S (2,304,000 B), 20/120 IQ2_XXS (3,041,280 B), 2/120 IQ2_S (3,778,560 B).
constexpr size_t kBenchChunkBytes = 2580480;
// Default 4 MiB per staging slot covers max DS-1214 expert slice (3,778,560 B + <= 8,192 B 4 KiB align pad).
// Qwen4-35B-A3B configures a fallback staging ring via mochi_mtlio_configure_ring_ex() (default 4 x 1 MiB; aligned slices bypass it via zero-copy).
constexpr size_t kDefaultStagingSlotBytes = 4 * 1024 * 1024;
constexpr size_t kMinStagingSlotBytes = 256 * 1024;
constexpr size_t kMaxStagingSlotBytes = 4 * 1024 * 1024;
constexpr size_t kMaxTotalRingBytes = 64 * 1024 * 1024;
constexpr size_t kDefaultStagingSlots = 8;
constexpr size_t kMinStagingSlots = 4;
constexpr size_t kMaxStagingSlots = 64;
// Default reserve of min(4, ringDepth / 2) foreground sync slots so async prefetch never starves reads.
constexpr size_t kDefaultMinSyncReserveSlots = 4;
// Merge adjacent/overlapping 4 KiB-aligned extents from the same shard when the gap <= 64 KiB and total <= slotBytes.
constexpr uint64_t kCoalesceGapBytes = 64 * 1024;
constexpr int32_t kMaxAsyncTickets = 16;

// Q4SP v1 companion super-pack geometry (UD-IQ4_XS trunk routed experts, 100% 16 KiB aligned).
constexpr uint32_t kQ4SPMagic = 0x50533451U; // "Q4SP" little-endian
constexpr uint32_t kQ4SPVersion = 1U;
constexpr uint32_t kQ4SPHeaderBytes = 49152U; // 3 x 16 KiB pages
constexpr uint32_t kQ4SPLayers = 40U;
constexpr uint32_t kQ4SPExperts = 256U;
constexpr uint32_t kQ4SPTableEntries = kQ4SPLayers * kQ4SPExperts;
constexpr uint32_t kQ4SPGateBytes = 557056U;
constexpr uint32_t kQ4SPUpBytes = 557056U;
constexpr uint32_t kQ4SPDownBytes = 589824U;
constexpr uint32_t kQ4SPSlotStride = kQ4SPGateBytes + kQ4SPUpBytes + kQ4SPDownBytes; // 1,703,936 B
constexpr uint64_t kQ4SPPayloadBytes = static_cast<uint64_t>(kQ4SPTableEntries) * kQ4SPSlotStride;
constexpr uint64_t kQ4SPTotalBytes = static_cast<uint64_t>(kQ4SPHeaderBytes) + kQ4SPPayloadBytes;

struct Q4SPHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t slot_stride;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t flags;
    uint64_t total_file_bytes;
    uint64_t payload_bytes;
    uint64_t shard1_size_bytes;
    uint8_t  table_sha256[32];
};
static_assert(sizeof(Q4SPHeader) == 96, "Q4SPHeader must be 96 bytes");

// Deadlock-free completion fence signaled solely from MetalIO addCompletedHandler.
// The completion block never locks MTLIOState::mu or touches shared ring state.
struct CompletionFence {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> done{false};
    std::atomic<bool> ok{false};

    void signal(bool succeeded) {
        ok.store(succeeded, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            done.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }

    bool wait_ok() {
        if (!done.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [this]() { return done.load(std::memory_order_acquire); });
        }
        return ok.load(std::memory_order_acquire);
    }
};

struct PrefetchEntry {
    std::string path;
    uint64_t reqOff = 0;
    size_t reqLen = 0;
    uint64_t alignedOff = 0;
    size_t headPad = 0;
    size_t alignedLen = 0;
    size_t slotIdx = SIZE_MAX;
    id cb = nil;
    std::shared_ptr<CompletionFence> fence;
    uint64_t stamp = 0;
    bool inUse = false;
};

struct BatchReq {
    const char * path = nullptr;
    uint64_t off = 0;
    void * dst = nullptr;
    size_t len = 0;
};

struct CoalescedOp {
    std::string path;
    uint64_t alignedOff = 0;
    size_t alignedLen = 0;
    std::vector<size_t> reqIndices;
};

struct AsyncTicket {
    bool active = false;
    std::vector<BatchReq> reqs;
    std::vector<std::string> pathOwned;
    std::vector<CoalescedOp> ops;
    struct BoundOp {
        size_t opIdx = 0;
        size_t slotIdx = SIZE_MAX;
        id<MTLBuffer> buf = nil;
        id cb = nil;
        std::shared_ptr<CompletionFence> fence;
    };
    std::vector<BoundOp> bound;
};

struct FileIdentity {
    dev_t dev = 0;
    ino_t ino = 0;
    uint64_t size = 0;
    bool valid = false;
};

struct MTLIOState {
    std::mutex mu;
    bool initialized = false;
    bool ringConfigured = false;
    size_t ringDepth = kDefaultStagingSlots;
    size_t slotBytes = kDefaultStagingSlotBytes;
    size_t reserveSyncSlots = kDefaultMinSyncReserveSlots;
    id<MTLDevice> device = nil;
    id ioQueue = nil;
    id prefetchQueue = nil;
    id lowPrefetchQueue = nil;
    std::unordered_map<std::string, id> handles;
    std::unordered_map<std::string, uint64_t> fileSizes;
    std::unordered_map<std::string, FileIdentity> handleMeta;
    std::unordered_map<std::string, int> nocacheFds;
    std::unordered_map<std::string, FileIdentity> nocacheMeta;
    std::vector<id<MTLBuffer>> stagingPool;
    std::vector<bool> slotBusy;
    std::vector<PrefetchEntry> prefetchRing;
    uint64_t prefetchClock = 0;
    AsyncTicket tickets[kMaxAsyncTickets];
    std::condition_variable slotCV;
    std::condition_variable waitPfCV;
    std::condition_variable callsCV;
    uint32_t inflightPrefetchWaiters = 0;
    uint32_t activeCalls = 0;
    bool shuttingDown = false;
    std::atomic<uint32_t> inflightCBs{0};
    std::atomic<uint32_t> inflightPrefetchCBs{0};
    bool spOpen = false;
    bool spClosing = false;
    uint32_t spActiveCalls = 0;
    std::condition_variable spCallsCV;
    bool spUseNoCache = false;
    std::string spPath;
    int spFd = -1;
    std::vector<uint32_t> spSlotTable;
};

MTLIOState & state();

struct ActiveCallGuard {
    bool entered = false;
    ActiveCallGuard() {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.shuttingDown) {
            s.activeCalls++;
            entered = true;
        }
    }
    ~ActiveCallGuard() {
        if (!entered) return;
        MTLIOState & s = state();
        bool notify = false;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            if (s.activeCalls > 0) s.activeCalls--;
            notify = (s.activeCalls == 0);
        }
        if (notify) s.callsCV.notify_all();
    }
    ActiveCallGuard(const ActiveCallGuard &) = delete;
    ActiveCallGuard & operator=(const ActiveCallGuard &) = delete;
};

size_t clamp_ring_depth(size_t depth) {
    return std::clamp<size_t>(depth, kMinStagingSlots, kMaxStagingSlots);
}

size_t clamp_reserve_slots(size_t ringDepth, size_t reqReserve) {
    const size_t maxReserve = std::max<size_t>(1, ringDepth / 2);
    // Auto reserve scales so large prefetch rings keep foreground double-buffering fed (e.g. rd=26/32 -> 12 sync slots, rd=4 -> 2, rd=8 -> 4).
    const size_t autoReserve = (ringDepth >= 24)
        ? std::min<size_t>(12, maxReserve)
        : std::min<size_t>(std::max<size_t>(kDefaultMinSyncReserveSlots, ringDepth / 2), maxReserve);
    const size_t raw = (reqReserve == 0) ? autoReserve : reqReserve;
    return std::clamp<size_t>(raw, 1, maxReserve);
}

// Caller holds s.mu. Pops cb/fence into out vectors so ARC release and fence teardown always run outside s.mu.
bool evict_one_completed_prefetch_locked(
    MTLIOState & s,
    std::vector<id> & deadCbs,
    std::vector<std::shared_ptr<CompletionFence>> & deadFences
) {
    size_t evictIdx = SIZE_MAX;
    uint64_t oldStamp = UINT64_MAX;
    for (size_t pi = 0; pi < s.prefetchRing.size(); ++pi) {
        const auto & pf = s.prefetchRing[pi];
        if (pf.inUse && pf.fence &&
            pf.fence->done.load(std::memory_order_acquire) &&
            pf.stamp < oldStamp) {
            oldStamp = pf.stamp;
            evictIdx = pi;
        }
    }
    if (evictIdx == SIZE_MAX) return false;
    auto & ev = s.prefetchRing[evictIdx];
    if (ev.slotIdx < s.slotBusy.size()) s.slotBusy[ev.slotIdx] = false;
    if (ev.cb) deadCbs.push_back(std::move(ev.cb));
    if (ev.fence) deadFences.push_back(std::move(ev.fence));
    ev.cb = nil;
    ev.fence.reset();
    ev.slotIdx = SIZE_MAX;
    ev.inUse = false;
    return true;
}

bool pop_oldest_inflight_prefetch_locked(MTLIOState & s, PrefetchEntry & out) {
    size_t oldIdx = SIZE_MAX;
    uint64_t oldStamp = UINT64_MAX;
    for (size_t pi = 0; pi < s.prefetchRing.size(); ++pi) {
        const auto & pf = s.prefetchRing[pi];
        if (pf.inUse && pf.fence && pf.slotIdx < s.slotBusy.size() && pf.stamp < oldStamp) {
            oldStamp = pf.stamp;
            oldIdx = pi;
        }
    }
    if (oldIdx == SIZE_MAX) return false;
    out = std::move(s.prefetchRing[oldIdx]);
    s.prefetchRing[oldIdx] = PrefetchEntry{};
    s.inflightPrefetchWaiters++;
    return true;
}

bool parse_env_size(const char * name, size_t * outVal) {
    const char * env = std::getenv(name);
    if (!env) return false;
    while (*env == ' ' || *env == '\t' || *env == '\r' || *env == '\n' || *env == '\v' || *env == '\f') {
        ++env;
    }
    if (*env == '\0' || *env == '-') return false;
    char * endp = nullptr;
    errno = 0;
    unsigned long v = std::strtoul(env, &endp, 10);
    if (errno != 0 || endp == env || *endp != '\0') return false;
    *outVal = static_cast<size_t>(v);
    return true;
}

void apply_env_ring_config(MTLIOState & s) {
    size_t depth = kDefaultStagingSlots;
    (void)parse_env_size("MOCHI_MTLIO_RING_DEPTH", &depth);
    size_t slotB = kDefaultStagingSlotBytes;
    size_t slotKiB = 0;
    if (parse_env_size("MOCHI_MTLIO_SLOT_KIB", &slotKiB) && slotKiB > 0) {
        const size_t clampedKiB = (slotKiB > (kMaxStagingSlotBytes / 1024)) ? (kMaxStagingSlotBytes / 1024) : slotKiB;
        slotB = std::clamp<size_t>(clampedKiB * 1024, kMinStagingSlotBytes, kMaxStagingSlotBytes);
        slotB = (slotB + kPageAlign - 1) & ~(kPageAlign - 1);
    }
    const size_t maxDepthForCap = std::max<size_t>(kMinStagingSlots, kMaxTotalRingBytes / slotB);
    s.slotBytes = slotB;
    s.ringDepth = std::min(clamp_ring_depth(depth), maxDepthForCap);
    size_t reserve = 0;
    (void)parse_env_size("MOCHI_MTLIO_RESERVE_SLOTS", &reserve);
    s.reserveSyncSlots = clamp_reserve_slots(s.ringDepth, reserve);
}

void rebuild_staging_pool_locked(MTLIOState & s) {
    s.stagingPool.clear();
    s.slotBusy.clear();
    if (!s.device || !s.ioQueue) return;
    s.stagingPool.reserve(s.ringDepth);
    for (size_t i = 0; i < s.ringDepth; ++i) {
        id<MTLBuffer> buf = [s.device newBufferWithLength:s.slotBytes
                                                  options:MTLResourceStorageModeShared];
        if (buf) {
            s.stagingPool.push_back(buf);
        }
    }
    s.slotBusy.assign(s.stagingPool.size(), false);
}

#if !TARGET_OS_SIMULATOR
API_AVAILABLE(ios(16.0), macos(13.0))
std::shared_ptr<CompletionFence> attach_fence(id<MTLIOCommandBuffer> cb, bool isPrefetch = false) {
    std::shared_ptr<CompletionFence> fence = std::make_shared<CompletionFence>();
    if (!cb) {
        fence->signal(false);
        return fence;
    }
    MTLIOState & st = state();
    st.inflightCBs.fetch_add(1, std::memory_order_acq_rel);
    if (isPrefetch) {
        st.inflightPrefetchCBs.fetch_add(1, std::memory_order_acq_rel);
    }
    [cb addCompletedHandler:^(id<MTLIOCommandBuffer> done) {
        const bool ok = (done != nil && done.status == MTLIOStatusComplete && done.error == nil);
        MTLIOState & s2 = state();
        s2.inflightCBs.fetch_sub(1, std::memory_order_acq_rel);
        if (isPrefetch) {
            s2.inflightPrefetchCBs.fetch_sub(1, std::memory_order_acq_rel);
        }
        fence->signal(ok);
    }];
    return fence;
}
#endif

MTLIOState & state() {
    static MTLIOState s;
    return s;
}

uint8_t current_thermal_u8() {
    switch (NSProcessInfo.processInfo.thermalState) {
        case NSProcessInfoThermalStateNominal:  return 0;
        case NSProcessInfoThermalStateFair:     return 1;
        case NSProcessInfoThermalStateSerious:  return 2;
        case NSProcessInfoThermalStateCritical: return 3;
        default:                                return 3;
    }
}

id get_or_open_io_handle(MTLIOState & s, const std::string & path, uint64_t * out_size = nullptr) {
    struct stat st{};
    const bool statOk = (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0);
    auto it = s.handles.find(path);
    if (it != s.handles.end()) {
        auto mit = s.handleMeta.find(path);
        const bool match = statOk && mit != s.handleMeta.end() && mit->second.valid &&
            mit->second.dev == st.st_dev &&
            mit->second.ino == st.st_ino &&
            mit->second.size == static_cast<uint64_t>(st.st_size);
        if (match) {
            if (out_size) *out_size = mit->second.size;
            return it->second;
        }
        s.handles.erase(it);
        s.fileSizes.erase(path);
        if (mit != s.handleMeta.end()) s.handleMeta.erase(mit);
    }
    if (!statOk || !s.device || !s.ioQueue) {
        return nil;
    }
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        @autoreleasepool {
            NSString * nsPath = [NSString stringWithUTF8String:path.c_str()];
            NSURL * url = [NSURL fileURLWithPath:nsPath];
            NSError * err = nil;
            id<MTLIOFileHandle> h = [s.device newIOFileHandleWithURL:url error:&err];
            if (!h || err != nil) {
                return nil;
            }
            const uint64_t fsz = static_cast<uint64_t>(st.st_size);
            s.handles.emplace(path, h);
            s.fileSizes.emplace(path, fsz);
            s.handleMeta[path] = FileIdentity{st.st_dev, st.st_ino, fsz, true};
            if (out_size) *out_size = fsz;
            return h;
        }
    }
#endif
    return nil;
}

int get_or_open_nocache_fd(MTLIOState & s, const std::string & path) {
    struct stat st{};
    const bool statOk = (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0);
    auto it = s.nocacheFds.find(path);
    if (it != s.nocacheFds.end()) {
        auto mit = s.nocacheMeta.find(path);
        const bool match = statOk && mit != s.nocacheMeta.end() && mit->second.valid &&
            mit->second.dev == st.st_dev &&
            mit->second.ino == st.st_ino &&
            mit->second.size == static_cast<uint64_t>(st.st_size);
        if (match) {
            return it->second;
        }
        if (it->second >= 0) close(it->second);
        s.nocacheFds.erase(it);
        if (mit != s.nocacheMeta.end()) s.nocacheMeta.erase(mit);
    }
    if (!statOk) {
        return -1;
    }
    int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        return -1;
    }
    struct stat fst{};
    if (fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_size <= 0 ||
        fst.st_dev != st.st_dev || fst.st_ino != st.st_ino) {
        close(fd);
        return -1;
    }
    if (fcntl(fd, F_NOCACHE, 1) != 0) {
        std::fprintf(stderr, "[mochi-mtlio] warn: F_NOCACHE failed (errno=%d)\n", errno);
    }
    if (fcntl(fd, F_RDAHEAD, 0) != 0) {
        std::fprintf(stderr, "[mochi-mtlio] warn: F_RDAHEAD failed (errno=%d)\n", errno);
    }
    s.nocacheFds.emplace(path, fd);
    s.nocacheMeta[path] = FileIdentity{fst.st_dev, fst.st_ino, static_cast<uint64_t>(fst.st_size), true};
    return fd;
}

bool align_extent_4k(
    uint64_t file_offset,
    size_t nbytes,
    uint64_t file_size,
    uint64_t * out_aoff,
    size_t * out_head,
    size_t * out_alen
) {
    if (nbytes == 0) return false;
    if (file_size > 0 && (file_offset >= file_size || nbytes > file_size - file_offset)) {
        return false;
    }
    const uint64_t mask = static_cast<uint64_t>(kPageAlign) - 1ULL;
    const uint64_t aoff = file_offset & ~mask;
    const size_t head = static_cast<size_t>(file_offset - aoff);
    const uint64_t headU = static_cast<uint64_t>(head);
    const uint64_t nbytesU = static_cast<uint64_t>(nbytes);
    if (headU > UINT64_MAX - nbytesU || (headU + nbytesU) > UINT64_MAX - mask) {
        return false;
    }
    uint64_t alen = (headU + nbytesU + mask) & ~mask;
    if (file_size > 0 && aoff + alen > file_size) {
        alen = file_size - aoff;
    }
    *out_aoff = aoff;
    *out_head = head;
    *out_alen = static_cast<size_t>(alen);
    return true;
}

std::vector<CoalescedOp> build_coalesced_ops(
    const std::vector<BatchReq> & reqs,
    const std::vector<uint64_t> & reqFileSizes,
    size_t maxOpBytes
) {
    std::vector<CoalescedOp> ops;
    for (size_t i = 0; i < reqs.size(); ++i) {
        uint64_t aoff = reqs[i].off;
        size_t head = 0;
        size_t alen = reqs[i].len;
        if (!align_extent_4k(reqs[i].off, reqs[i].len, reqFileSizes[i], &aoff, &head, &alen)) {
            alen = reqs[i].len;
            aoff = reqs[i].off;
        }
        if (!ops.empty() && ops.back().path == reqs[i].path && alen <= maxOpBytes) {
            CoalescedOp & prev = ops.back();
            const uint64_t prevEnd = prev.alignedOff + prev.alignedLen;
            const uint64_t newEnd = std::max<uint64_t>(prevEnd, aoff + alen);
            const bool closeEnough = (aoff <= prevEnd + kCoalesceGapBytes);
            if (closeEnough && (newEnd - prev.alignedOff) <= maxOpBytes) {
                prev.alignedLen = static_cast<size_t>(newEnd - prev.alignedOff);
                prev.reqIndices.push_back(i);
                continue;
            }
        }
        CoalescedOp op;
        op.path = reqs[i].path;
        op.alignedOff = aoff;
        op.alignedLen = alen;
        op.reqIndices.push_back(i);
        ops.push_back(std::move(op));
    }
    return ops;
}

int32_t pread_all_fd(int fd, uint64_t off, void * dst, size_t nbytes) {
    if (fd < 0 || !dst || nbytes == 0) {
        return -1;
    }
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < nbytes) {
        if (off > static_cast<uint64_t>(INT64_MAX) - got) {
            errno = EOVERFLOW;
            return -2;
        }
        ssize_t r = pread(fd, out + got, nbytes - got, static_cast<off_t>(off + got));
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return -2;
        }
    }
    return 0;
}

bool validate_q4sp_header_and_table(const Q4SPHeader & hdr, const uint32_t * table, uint64_t file_size) {
    if (hdr.magic != kQ4SPMagic || hdr.version != kQ4SPVersion) return false;
    if (hdr.header_bytes != kQ4SPHeaderBytes) return false;
    if (hdr.n_layers != kQ4SPLayers || hdr.n_experts != kQ4SPExperts) return false;
    if (hdr.gate_bytes != kQ4SPGateBytes || hdr.up_bytes != kQ4SPUpBytes || hdr.down_bytes != kQ4SPDownBytes) return false;
    if (hdr.slot_stride != kQ4SPSlotStride || (hdr.flags & ~1U) != 0U) return false;
    if (hdr.payload_bytes != kQ4SPPayloadBytes || hdr.total_file_bytes != kQ4SPTotalBytes) return false;
    if (file_size != kQ4SPTotalBytes) return false;
    std::vector<uint8_t> seen(kQ4SPTableEntries, 0);
    for (uint32_t i = 0; i < kQ4SPTableEntries; ++i) {
        const uint32_t sl = table[i];
        if (sl >= kQ4SPTableEntries || seen[sl]) return false;
        seen[sl] = 1;
    }
    // Fail-closed SHA-256 verification over raw LE slot_table[0..10239] (offsets [96, 41056)).
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "Q4SP table_sha256 assumes little-endian host");
    static_assert(CC_SHA256_DIGEST_LENGTH == 32, "SHA-256 digest must be 32 bytes");
    bool any_nonzero = false;
    for (size_t i = 0; i < sizeof(hdr.table_sha256); ++i) {
        if (hdr.table_sha256[i] != 0) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) return false;
    uint8_t digest[CC_SHA256_DIGEST_LENGTH] = {};
    CC_SHA256(table, static_cast<CC_LONG>(kQ4SPTableEntries * sizeof(uint32_t)), digest);
    uint8_t diff = 0;
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        diff |= static_cast<uint8_t>(digest[i] ^ hdr.table_sha256[i]);
    }
    if (diff != 0) return false;
    return true;
}

struct SuperpackCallGuard {
    bool entered = false;
    SuperpackCallGuard() {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.spOpen && !s.spClosing && s.spFd >= 0 && s.spSlotTable.size() == kQ4SPTableEntries) {
            s.spActiveCalls++;
            entered = true;
        }
    }
    ~SuperpackCallGuard() {
        if (!entered) return;
        MTLIOState & s = state();
        bool notify = false;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            if (s.spActiveCalls > 0) s.spActiveCalls--;
            notify = (s.spActiveCalls == 0);
        }
        if (notify) s.spCallsCV.notify_all();
    }
    SuperpackCallGuard(const SuperpackCallGuard &) = delete;
    SuperpackCallGuard & operator=(const SuperpackCallGuard &) = delete;
};

int32_t pread_nocache_fallback(const char * path, uint64_t off, void * dst, size_t nbytes) {
    int fd = -1;
    {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        fd = get_or_open_nocache_fd(s, path);
    }
    if (fd < 0) {
        return -1;
    }
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < nbytes) {
        if (off > static_cast<uint64_t>(INT64_MAX) - got) {
            errno = EOVERFLOW;
            return -2;
        }
        ssize_t r = pread(fd, out + got, nbytes - got, static_cast<off_t>(off + got));
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return -2;
        }
    }
    return 0;
}

// Adapter matching tandem.cpp llama_moe_apple_io_read_fn signature
int llama_apple_io_callback(const char * path, uint64_t off, void * dst, size_t nbytes) {
    return static_cast<int>(mochi_mtlio_read_chunk(path, off, dst, nbytes));
}

int llama_apple_io_batch_callback(
    const char * const * paths,
    const uint64_t * offsets,
    void * const * dsts,
    const size_t * lengths,
    int32_t count
) {
    return static_cast<int>(mochi_mtlio_read_batch(paths, offsets, dsts, lengths, count));
}

int llama_apple_io_prefetch_callback(
    const char * const * paths,
    const uint64_t * offsets,
    const size_t * lengths,
    int32_t count
) {
    return static_cast<int>(mochi_mtlio_prefetch_multi_async(paths, offsets, lengths, count));
}

// Per-chunk Metal-native purgeable Tier-2 callbacks (setPurgeableState).
// Note: Cloud Mac XNU probe (#9) showed drop=0.0 under zero pressure; callers gate allocation
// strictly via LLAMA_MOE_TIER2_MIB and os_proc_available_memory() pressure checks.
void * llama_apple_t2_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    id<MTLDevice> dev = nil;
    {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        dev = s.device;
    }
    if (!dev) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return nullptr;
        [buf setPurgeableState:MTLPurgeableStateNonVolatile];
        return (__bridge_retained void *)buf;
    }
}

void llama_apple_t2_free(void * handle) {
    if (!handle) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle;
        (void)buf;
    }
}

void * llama_apple_t2_ptr(void * handle) {
    if (!handle) return nullptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    return buf.contents;
}

int llama_apple_t2_set_volatile(void * handle) {
    if (!handle) return -1;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    MTLPurgeableState prev = [buf setPurgeableState:MTLPurgeableStateVolatile];
    return (prev == MTLPurgeableStateEmpty) ? 1 : 0;
}

int llama_apple_t2_acquire_nonvolatile(void * handle) {
    if (!handle) return -1;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
    MTLPurgeableState prev = [buf setPurgeableState:MTLPurgeableStateNonVolatile];
    return (prev == MTLPurgeableStateEmpty) ? 1 : 0;
}

const llama_moe_apple_purgeable_ops kAppleT2Ops = {
    llama_apple_t2_alloc,
    llama_apple_t2_free,
    llama_apple_t2_ptr,
    llama_apple_t2_set_volatile,
    llama_apple_t2_acquire_nonvolatile,
};

}  // namespace

extern "C" {

void mochi_mtlio_snapshot_telemetry(
    uint32_t * avail_jetsam_mib_out,
    uint32_t * phys_footprint_mib_out,
    uint8_t  * thermal_state_out
) {
    task_vm_info_data_t vmInfo{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    uint32_t footMiB = 0;
    if (task_info(mach_task_self_, TASK_VM_INFO, reinterpret_cast<task_info_t>(&vmInfo), &count) == KERN_SUCCESS) {
        footMiB = static_cast<uint32_t>(vmInfo.phys_footprint / (1024ULL * 1024ULL));
    }
    uint32_t availMiB = 0;
#if TARGET_OS_IPHONE
    availMiB = static_cast<uint32_t>(os_proc_available_memory() / (1024ULL * 1024ULL));
#else
    availMiB = static_cast<uint32_t>(NSProcessInfo.processInfo.physicalMemory / (1024ULL * 1024ULL));
#endif
    if (avail_jetsam_mib_out)   *avail_jetsam_mib_out   = availMiB;
    if (phys_footprint_mib_out) *phys_footprint_mib_out = footMiB;
    if (thermal_state_out)      *thermal_state_out      = current_thermal_u8();
}

int32_t mochi_mtlio_configure_ring_ex(uint32_t ring_depth, uint32_t reserve_sync_slots, size_t slot_bytes) {
    if (ring_depth < kMinStagingSlots || ring_depth > kMaxStagingSlots) {
        return -1;
    }
    if (slot_bytes < kMinStagingSlotBytes || slot_bytes > kMaxStagingSlotBytes || (slot_bytes % kPageAlign) != 0) {
        return -1;
    }
    if (static_cast<size_t>(ring_depth) > (kMaxTotalRingBytes / slot_bytes)) {
        return -1;
    }
    const size_t maxReserve = std::max<size_t>(1, static_cast<size_t>(ring_depth) / 2);
    if (reserve_sync_slots > maxReserve) {
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return -2;
    }
    MTLIOState & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.shuttingDown || s.activeCalls > 1) {
        return -3;
    }
    for (int32_t i = 0; i < kMaxAsyncTickets; ++i) {
        if (s.tickets[i].active) return -3;
    }
    for (const auto & pf : s.prefetchRing) {
        if (pf.inUse) return -3;
    }
    for (bool busy : s.slotBusy) {
        if (busy) return -3;
    }
    s.ringDepth = static_cast<size_t>(ring_depth);
    s.slotBytes = slot_bytes;
    s.reserveSyncSlots = clamp_reserve_slots(s.ringDepth, static_cast<size_t>(reserve_sync_slots));
    s.ringConfigured = true;
    if (s.initialized && s.device && s.ioQueue) {
        @autoreleasepool {
            rebuild_staging_pool_locked(s);
        }
    }
    return 0;
}

int32_t mochi_mtlio_configure_ring(uint32_t ring_depth, uint32_t reserve_sync_slots) {
    return mochi_mtlio_configure_ring_ex(ring_depth, reserve_sync_slots, kDefaultStagingSlotBytes);
}

void mochi_mtlio_get_ring_info(uint32_t * out_ring_depth, uint32_t * out_reserve_slots, size_t * out_slot_bytes) {
    MTLIOState & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (out_ring_depth) *out_ring_depth = static_cast<uint32_t>(s.ringDepth);
    if (out_reserve_slots) *out_reserve_slots = static_cast<uint32_t>(s.reserveSyncSlots);
    if (out_slot_bytes) *out_slot_bytes = s.slotBytes;
}

int32_t mochi_mtlio_init(void) {
    MTLIOState & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.shuttingDown) {
        return 1;
    }
    if (s.initialized) {
        return (s.ioQueue != nil) ? 0 : 1;
    }
    if (!s.ringConfigured) {
        apply_env_ring_config(s);
    }
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        @autoreleasepool {
            s.device = MTLCreateSystemDefaultDevice();
            if (s.device) {
                MTLIOCommandQueueDescriptor * desc = [[MTLIOCommandQueueDescriptor alloc] init];
                desc.type = MTLIOCommandQueueTypeConcurrent;
                desc.priority = MTLIOPriorityHigh;
                desc.maxCommandBufferCount = 64;
                NSError * err = nil;
                s.ioQueue = [s.device newIOCommandQueueWithDescriptor:desc error:&err];
                if (s.ioQueue && err == nil) {
                    MTLIOCommandQueueDescriptor * pdesc = [[MTLIOCommandQueueDescriptor alloc] init];
                    pdesc.type = MTLIOCommandQueueTypeConcurrent;
                    pdesc.priority = MTLIOPriorityNormal;
                    pdesc.maxCommandBufferCount = 32;
                    NSError * perr = nil;
                    id<MTLIOCommandQueue> pq = [s.device newIOCommandQueueWithDescriptor:pdesc error:&perr];
                    s.prefetchQueue = (pq && perr == nil) ? pq : nil;
                    MTLIOCommandQueueDescriptor * ldesc = [[MTLIOCommandQueueDescriptor alloc] init];
                    ldesc.type = MTLIOCommandQueueTypeConcurrent;
                    ldesc.priority = MTLIOPriorityLow;
                    ldesc.maxCommandBufferCount = 16;
                    NSError * lerr = nil;
                    id<MTLIOCommandQueue> lq = [s.device newIOCommandQueueWithDescriptor:ldesc error:&lerr];
                    s.lowPrefetchQueue = (lq && lerr == nil) ? lq : nil;
                    rebuild_staging_pool_locked(s);
                }
            }
        }
    }
#endif
    s.initialized = true;
    llama_moe_set_apple_io_reader(llama_apple_io_callback);
    llama_moe_set_apple_io_batch_reader(llama_apple_io_batch_callback);
    llama_moe_set_apple_io_prefetch(llama_apple_io_prefetch_callback);
    llama_moe_set_apple_purgeable_ops(&kAppleT2Ops);
    return (s.ioQueue != nil) ? 0 : 1;
}

int32_t mochi_mtlio_read_chunk(const char * path, uint64_t file_offset, void * dst, size_t nbytes) {
    if (!path || !dst || nbytes == 0) {
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return -2;
    }
    // Fail-closed thermal guard: fall back to low-power pread if critical
    if (current_thermal_u8() >= 3) {
        return pread_nocache_fallback(path, file_offset, dst, nbytes);
    }

    // Use MTLIOCommandBuffer directly whenever aligned; try zero-copy newBufferWithBytesNoCopy
    // strictly when both pointer and length are aligned to iOS arm64 vm_page_size (16 KiB)!
    MTLIOState & s = state();
    bool needInit = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        needInit = !s.initialized;
    }
    if (needInit) {
        mochi_mtlio_init();
    }
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        id<MTLDevice> dev = nil;
        id<MTLIOCommandQueue> queue = nil;
        id<MTLIOFileHandle> handle = nil;
        uint64_t fileSize = 0;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            dev = s.device;
            queue = static_cast<id<MTLIOCommandQueue>>(s.ioQueue);
            if (dev && queue) {
                handle = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, path, &fileSize));
            }
        }

        // Consume an already-submitted async prefetch slot if one matches (zero double-read).
        {
            PrefetchEntry hit;
            bool found = false;
            id<MTLBuffer> hitBuf = nil;
            {
                std::lock_guard<std::mutex> lk(s.mu);
                for (auto & pf : s.prefetchRing) {
                    if (pf.inUse && pf.path == path &&
                        file_offset >= pf.alignedOff &&
                        file_offset <= (pf.alignedOff + pf.alignedLen) &&
                        nbytes <= (pf.alignedOff + pf.alignedLen) - file_offset &&
                        pf.slotIdx < s.stagingPool.size()) {
                        hit = pf;
                        hitBuf = s.stagingPool[pf.slotIdx];
                        pf.inUse = false;
                        pf.cb = nil;
                        pf.fence.reset();
                        found = true;
                        break;
                    }
                }
            }
            if (found && hitBuf) {
                @autoreleasepool {
                    const bool ok = hit.fence ? hit.fence->wait_ok() : false;
                    hit.cb = nil;
                    hit.fence.reset();
                    if (ok) {
                        const size_t copyOff = static_cast<size_t>(file_offset - hit.alignedOff);
                        std::memcpy(dst, static_cast<const uint8_t *>(hitBuf.contents) + copyOff, nbytes);
                    }
                    {
                        std::lock_guard<std::mutex> lk(s.mu);
                        if (hit.slotIdx < s.slotBusy.size()) s.slotBusy[hit.slotIdx] = false;
                    }
                    s.slotCV.notify_one();
                    if (ok) return 0;
                }
            }
        }

        // DS-1214 routed slices are 512 B aligned (only 15/120 = 12.5% are 4 KiB aligned; 0/120 are 16 KiB aligned).
        // Align sourceHandleOffset and size up to 4 KiB boundaries on the staged path to avoid APFS/NVMe RMW bounces.
        if (!dev || !queue || !handle) {
            return pread_nocache_fallback(path, file_offset, dst, nbytes);
        }

        uint64_t alignedOff = file_offset;
        size_t headPad = 0;
        size_t alignedLen = nbytes;
        if (!align_extent_4k(file_offset, nbytes, fileSize, &alignedOff, &headPad, &alignedLen)) {
            return pread_nocache_fallback(path, file_offset, dst, nbytes);
        }

        @autoreleasepool {
            // Fast path: zero-copy MTLBuffer directly wrapping vm_page_size-aligned (16 KiB on iOS arm64) dst
            // and 4 KiB-aligned sourceHandleOffset/size.
            const size_t vmPage = static_cast<size_t>(vm_page_size);
            if (vmPage > 0 &&
                (reinterpret_cast<uintptr_t>(dst) % vmPage) == 0 &&
                (nbytes % vmPage) == 0 &&
                (file_offset % kPageAlign) == 0) {
                id<MTLBuffer> zeroCopyBuf = [dev newBufferWithBytesNoCopy:dst
                                                                  length:nbytes
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
                if (zeroCopyBuf) {
                    id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                    if (cb) {
                        [cb loadBuffer:zeroCopyBuf offset:0 size:nbytes sourceHandle:handle sourceHandleOffset:file_offset];
                        std::shared_ptr<CompletionFence> fence = attach_fence(cb);
                        [cb commit];
                        if (fence->wait_ok()) {
                            return 0;
                        }
                    }
                }
            }

            // Staged 4 KiB-aligned path for arbitrary 512 B+ slices inside slotBytes.
            size_t slotCap = kDefaultStagingSlotBytes;
            {
                std::lock_guard<std::mutex> lk(s.mu);
                slotCap = s.slotBytes;
            }
            if (alignedLen <= slotCap) {
                size_t slotIdx = SIZE_MAX;
                id<MTLBuffer> stageBuf = nil;
                for (;;) {
                    std::vector<id> deadCbs;
                    std::vector<std::shared_ptr<CompletionFence>> deadFences;
                    PrefetchEntry waitPf;
                    bool needWaitPf = false;
                    {
                        std::unique_lock<std::mutex> lk(s.mu);
                        size_t freeCnt = 0;
                        for (bool busy : s.slotBusy) if (!busy) ++freeCnt;
                        if (freeCnt == 0) {
                            (void)evict_one_completed_prefetch_locked(s, deadCbs, deadFences);
                            freeCnt = 0;
                            for (bool busy : s.slotBusy) if (!busy) ++freeCnt;
                        }
                        if (freeCnt == 0 && !s.stagingPool.empty()) {
                            needWaitPf = pop_oldest_inflight_prefetch_locked(s, waitPf);
                        }
                        if (!needWaitPf) {
                            s.slotCV.wait(lk, [&]() {
                                for (size_t i = 0; i < s.slotBusy.size(); ++i) {
                                    if (!s.slotBusy[i]) return true;
                                }
                                return s.stagingPool.empty();
                            });
                            for (size_t i = 0; i < s.slotBusy.size(); ++i) {
                                if (!s.slotBusy[i]) {
                                    s.slotBusy[i] = true;
                                    slotIdx = i;
                                    stageBuf = s.stagingPool[i];
                                    break;
                                }
                            }
                        }
                    }
                    deadCbs.clear();
                    deadFences.clear();
                    if (needWaitPf) {
                        if (waitPf.fence) (void)waitPf.fence->wait_ok();
                        waitPf.cb = nil;
                        waitPf.fence.reset();
                        bool notifyDrain = false;
                        {
                            std::lock_guard<std::mutex> lk(s.mu);
                            if (waitPf.slotIdx < s.slotBusy.size()) s.slotBusy[waitPf.slotIdx] = false;
                            if (s.inflightPrefetchWaiters > 0) s.inflightPrefetchWaiters--;
                            notifyDrain = (s.inflightPrefetchWaiters == 0);
                        }
                        if (notifyDrain) s.waitPfCV.notify_all();
                        s.slotCV.notify_all();
                        continue;
                    }
                    break;
                }
                if (stageBuf) {
                    bool ok = false;
                    id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                    if (cb) {
                        [cb loadBuffer:stageBuf offset:0 size:alignedLen sourceHandle:handle sourceHandleOffset:alignedOff];
                        std::shared_ptr<CompletionFence> fence = attach_fence(cb);
                        [cb commit];
                        ok = fence->wait_ok();
                    }
                    if (ok) {
                        std::memcpy(dst, static_cast<const uint8_t *>(stageBuf.contents) + headPad, nbytes);
                    }
                    {
                        std::lock_guard<std::mutex> lk(s.mu);
                        if (slotIdx < s.slotBusy.size()) {
                            s.slotBusy[slotIdx] = false;
                        }
                    }
                    s.slotCV.notify_one();
                    if (ok) {
                        return 0;
                    }
                }
            }
        }
    }
#endif

    return pread_nocache_fallback(path, file_offset, dst, nbytes);
}

int32_t mochi_mtlio_read_batch(
    const char * const * paths,
    const uint64_t * offsets,
    void * const * dsts,
    const size_t * lengths,
    int32_t count
) {
    if (!paths || !offsets || !dsts || !lengths || count <= 0) {
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return -2;
    }
    std::vector<BatchReq> reqs;
    reqs.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        if (!paths[i] || !dsts[i] || lengths[i] == 0) return -1;
        reqs.push_back({paths[i], offsets[i], dsts[i], lengths[i]});
    }
    // Phollama elevator sort: ascending (path, file_offset) for optimal NVMe flash channel pipelining
    std::sort(reqs.begin(), reqs.end(), [](const BatchReq & a, const BatchReq & b) {
        int cmp = std::strcmp(a.path, b.path);
        return (cmp != 0) ? (cmp < 0) : (a.off < b.off);
    });

    if (current_thermal_u8() >= 3) {
        for (const auto & r : reqs) {
            int32_t rc = pread_nocache_fallback(r.path, r.off, r.dst, r.len);
            if (rc != 0) return rc;
        }
        return 0;
    }

    MTLIOState & s = state();
    bool needInit = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        needInit = !s.initialized;
    }
    if (needInit) mochi_mtlio_init();

#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        id<MTLDevice> dev = nil;
        id<MTLIOCommandQueue> queue = nil;
        size_t poolSize = 0;
        size_t slotCap = kDefaultStagingSlotBytes;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            dev = s.device;
            queue = static_cast<id<MTLIOCommandQueue>>(s.ioQueue);
            poolSize = s.stagingPool.size();
            slotCap = s.slotBytes;
        }
        if (dev && queue && poolSize > 0) {
            // Drain matching async prefetch entries first so we never double-read the same slice.
            std::vector<bool> reqDone(reqs.size(), false);
            std::vector<uint64_t> reqFileSizes(reqs.size(), 0);
            {
                std::lock_guard<std::mutex> lk(s.mu);
                for (size_t i = 0; i < reqs.size(); ++i) {
                    uint64_t fsz = 0;
                    (void)get_or_open_io_handle(s, reqs[i].path, &fsz);
                    reqFileSizes[i] = fsz;
                }
            }
            for (size_t i = 0; i < reqs.size(); ++i) {
                PrefetchEntry hit;
                bool found = false;
                id<MTLBuffer> hitBuf = nil;
                {
                    std::lock_guard<std::mutex> lk(s.mu);
                    for (auto & pf : s.prefetchRing) {
                        if (pf.inUse && pf.path == reqs[i].path &&
                            reqs[i].off >= pf.alignedOff &&
                            reqs[i].off <= (pf.alignedOff + pf.alignedLen) &&
                            reqs[i].len <= (pf.alignedOff + pf.alignedLen) - reqs[i].off &&
                            pf.slotIdx < s.stagingPool.size()) {
                            hit = pf;
                            hitBuf = s.stagingPool[pf.slotIdx];
                            pf.inUse = false;
                            pf.cb = nil;
                            pf.fence.reset();
                            found = true;
                            break;
                        }
                    }
                }
                if (found && hitBuf) {
                    @autoreleasepool {
                        const bool ok = hit.fence ? hit.fence->wait_ok() : false;
                        hit.cb = nil;
                        hit.fence.reset();
                        if (ok) {
                            const size_t copyOff = static_cast<size_t>(reqs[i].off - hit.alignedOff);
                            std::memcpy(reqs[i].dst, static_cast<const uint8_t *>(hitBuf.contents) + copyOff, reqs[i].len);
                            reqDone[i] = true;
                        }
                        {
                            std::lock_guard<std::mutex> lk(s.mu);
                            if (hit.slotIdx < s.slotBusy.size()) s.slotBusy[hit.slotIdx] = false;
                        }
                        s.slotCV.notify_one();
                    }
                }
            }

            std::vector<BatchReq> remReqs;
            std::vector<uint64_t> remSizes;
            for (size_t i = 0; i < reqs.size(); ++i) {
                if (!reqDone[i]) {
                    remReqs.push_back(reqs[i]);
                    remSizes.push_back(reqFileSizes[i]);
                }
            }
            if (remReqs.empty()) return 0;

            // Zero-copy direct-to-bank fast path: wrap 16 KiB-aligned Metal bank pointers directly
            // with newBufferWithBytesNoCopy and submit up to 64 loads in one MTLIOCommandBuffer.
            const size_t vmPage = static_cast<size_t>(vm_page_size);
            std::vector<BatchReq> zcReqs;
            std::vector<uint64_t> zcSizes;
            std::vector<BatchReq> stagedReqs;
            std::vector<uint64_t> stagedSizes;
            zcReqs.reserve(remReqs.size());
            zcSizes.reserve(remReqs.size());
            stagedReqs.reserve(remReqs.size());
            stagedSizes.reserve(remReqs.size());
            for (size_t i = 0; i < remReqs.size(); ++i) {
                const BatchReq & r = remReqs[i];
                const uint64_t fsz = remSizes[i];
                const bool aligned_zc = (vmPage > 0) &&
                    ((reinterpret_cast<uintptr_t>(r.dst) % vmPage) == 0) &&
                    ((r.len % vmPage) == 0) &&
                    ((r.off % kPageAlign) == 0) &&
                    (fsz == 0 || (r.off < fsz && r.len <= fsz - r.off));
                if (aligned_zc) {
                    zcReqs.push_back(r);
                    zcSizes.push_back(fsz);
                } else {
                    stagedReqs.push_back(r);
                    stagedSizes.push_back(fsz);
                }
            }
            if (!zcReqs.empty()) {
                @autoreleasepool {
                    constexpr size_t kMaxZcPerCB = 64;
                    struct PendingZcCB {
                        id<MTLIOCommandBuffer> cb = nil;
                        std::shared_ptr<CompletionFence> fence;
                        std::vector<id<MTLBuffer>> bufs;
                        std::vector<size_t> idx;
                    };
                    std::vector<PendingZcCB> pendingZc;
                    size_t zcHead = 0;
                    pendingZc.reserve(std::min<size_t>(16, (zcReqs.size() + kMaxZcPerCB - 1) / kMaxZcPerCB));
                    auto popOldestZc = [&]() {
                        PendingZcCB & p = pendingZc[zcHead++];
                        const bool zok = p.fence ? p.fence->wait_ok() : false;
                        p.cb = nil;
                        p.fence.reset();
                        p.bufs.clear();
                        if (!zok) {
                            for (size_t k : p.idx) {
                                stagedReqs.push_back(zcReqs[k]);
                                stagedSizes.push_back(zcSizes[k]);
                            }
                        }
                        p.idx.clear();
                        if (zcHead == pendingZc.size()) {
                            pendingZc.clear();
                            zcHead = 0;
                        } else if (zcHead >= 16 && zcHead * 2 >= pendingZc.size()) {
                            pendingZc.erase(pendingZc.begin(), pendingZc.begin() + static_cast<std::ptrdiff_t>(zcHead));
                            zcHead = 0;
                        }
                    };
                    auto drainPendingZc = [&]() {
                        while (zcHead < pendingZc.size()) {
                            popOldestZc();
                        }
                    };
                    for (size_t beg = 0; beg < zcReqs.size(); beg += kMaxZcPerCB) {
                        while (zcHead < pendingZc.size() &&
                               ((pendingZc.size() - zcHead) >= 16 || s.inflightCBs.load(std::memory_order_acquire) >= 56)) {
                            popOldestZc();
                        }
                        const size_t end = std::min(beg + kMaxZcPerCB, zcReqs.size());
                        std::vector<id<MTLBuffer>> zcBufs;
                        std::vector<size_t> zcIdx;
                        zcBufs.reserve(end - beg);
                        zcIdx.reserve(end - beg);
                        id<MTLIOCommandBuffer> zcb = [queue commandBuffer];
                        if (!zcb) {
                            for (size_t k = beg; k < end; ++k) {
                                stagedReqs.push_back(zcReqs[k]);
                                stagedSizes.push_back(zcSizes[k]);
                            }
                            continue;
                        }
                        for (size_t k = beg; k < end; ++k) {
                            const BatchReq & r = zcReqs[k];
                            id<MTLIOFileHandle> h = nil;
                            {
                                std::lock_guard<std::mutex> lk(s.mu);
                                h = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, r.path));
                            }
                            id<MTLBuffer> zb = h ? [dev newBufferWithBytesNoCopy:r.dst
                                                                         length:r.len
                                                                        options:MTLResourceStorageModeShared
                                                                    deallocator:nil] : nil;
                            if (!h || !zb) {
                                stagedReqs.push_back(r);
                                stagedSizes.push_back(zcSizes[k]);
                                continue;
                            }
                            [zcb loadBuffer:zb offset:0 size:r.len sourceHandle:h sourceHandleOffset:r.off];
                            zcBufs.push_back(zb);
                            zcIdx.push_back(k);
                        }
                        if (!zcBufs.empty()) {
                            std::shared_ptr<CompletionFence> zf = attach_fence(zcb);
                            [zcb commit];
                            pendingZc.push_back({zcb, std::move(zf), std::move(zcBufs), std::move(zcIdx)});
                        }
                    }
                    drainPendingZc();
                }
            }
            if (stagedReqs.empty()) return 0;
            // Re-sort staged requests ascending by (path, off) in case any zcReqs fell back out of order,
            // preventing unsigned underflow in build_coalesced_ops / r.off - op.alignedOff.
            std::vector<size_t> orderIdx(stagedReqs.size());
            for (size_t i = 0; i < orderIdx.size(); ++i) orderIdx[i] = i;
            std::sort(orderIdx.begin(), orderIdx.end(), [&](size_t a, size_t b) {
                int cmp = std::strcmp(stagedReqs[a].path, stagedReqs[b].path);
                return (cmp != 0) ? (cmp < 0) : (stagedReqs[a].off < stagedReqs[b].off);
            });
            remReqs.clear();
            remSizes.clear();
            remReqs.reserve(orderIdx.size());
            remSizes.reserve(orderIdx.size());
            for (size_t idx : orderIdx) {
                remReqs.push_back(stagedReqs[idx]);
                remSizes.push_back(stagedSizes[idx]);
            }

            // Coalesce adjacent/overlapping 4 KiB-aligned extents inside slotCap.
            std::vector<CoalescedOp> ops = build_coalesced_ops(remReqs, remSizes, slotCap);

            // Double-buffered pipelining with CompletionFence: keep two banks in flight so CPU memcpy
            // of bank 0 overlaps NVMe DMA of bank 1 without draining queue depth to 0.
            struct PendingBank {
                id<MTLIOCommandBuffer> cb = nil;
                std::shared_ptr<CompletionFence> fence;
                std::vector<size_t> slots;
                std::vector<id<MTLBuffer>> bufs;
                std::vector<size_t> opIdx;
            };

            auto finish_bank = [&](PendingBank & bk) -> int32_t {
                if (bk.opIdx.empty()) return 0;
                bool ok = false;
                @autoreleasepool {
                    if (bk.fence) {
                        ok = bk.fence->wait_ok();
                        bk.fence.reset();
                        bk.cb = nil;
                    }
                    if (ok) {
                        for (size_t j = 0; j < bk.opIdx.size(); ++j) {
                            const CoalescedOp & op = ops[bk.opIdx[j]];
                            const uint8_t * base = static_cast<const uint8_t *>(bk.bufs[j].contents);
                            for (size_t ri : op.reqIndices) {
                                const BatchReq & r = remReqs[ri];
                                const size_t copyOff = static_cast<size_t>(r.off - op.alignedOff);
                                std::memcpy(r.dst, base + copyOff, r.len);
                            }
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(s.mu);
                    for (size_t sl : bk.slots) {
                        if (sl < s.slotBusy.size()) s.slotBusy[sl] = false;
                    }
                }
                s.slotCV.notify_all();
                if (!ok) {
                    for (size_t oi : bk.opIdx) {
                        for (size_t ri : ops[oi].reqIndices) {
                            const BatchReq & r = remReqs[ri];
                            int32_t rc = pread_nocache_fallback(r.path, r.off, r.dst, r.len);
                            if (rc != 0) return rc;
                        }
                    }
                }
                bk.slots.clear();
                bk.bufs.clear();
                bk.opIdx.clear();
                return 0;
            };

            @autoreleasepool {
                PendingBank banks[2];
                int active = 0;
                size_t nextOp = 0;
                const size_t maxPerBank = std::max<size_t>(1, poolSize / 2);

                while (nextOp < ops.size()) {
                    PendingBank & cur = banks[active];
                    if (!cur.opIdx.empty()) {
                        int32_t rc = finish_bank(cur);
                        if (rc != 0) {
                            (void)finish_bank(banks[active ^ 1]);
                            return rc;
                        }
                    }
                    if (ops[nextOp].alignedLen > slotCap) {
                        const CoalescedOp & big = ops[nextOp++];
                        for (size_t ri : big.reqIndices) {
                            const BatchReq & r = remReqs[ri];
                            int32_t rc = mochi_mtlio_read_chunk(r.path, r.off, r.dst, r.len);
                            if (rc != 0) {
                                (void)finish_bank(banks[active ^ 1]);
                                return rc;
                            }
                        }
                        continue;
                    }
                    size_t wantSlots = 0;
                    for (size_t oi = nextOp; oi < ops.size() && wantSlots < maxPerBank; ++oi) {
                        if (ops[oi].alignedLen > slotCap) break;
                        ++wantSlots;
                    }
                    for (;;) {
                        std::vector<id> deadCbs;
                        std::vector<std::shared_ptr<CompletionFence>> deadFences;
                        PrefetchEntry waitPf;
                        bool needWaitPf = false;
                        bool needFinishOther = false;
                        {
                            std::unique_lock<std::mutex> lk(s.mu);
                            size_t freeCnt = 0;
                            for (bool busy : s.slotBusy) if (!busy) ++freeCnt;
                            // Reclaim completed prefetch slots before falling back to finish_bank (prevents QD=2 starvation).
                            while (freeCnt < wantSlots &&
                                   evict_one_completed_prefetch_locked(s, deadCbs, deadFences)) {
                                ++freeCnt;
                            }
                            if (freeCnt == 0 && !s.stagingPool.empty()) {
                                if (!banks[active ^ 1].opIdx.empty()) {
                                    needFinishOther = true;
                                } else {
                                    needWaitPf = pop_oldest_inflight_prefetch_locked(s, waitPf);
                                }
                            }
                            if (!needFinishOther && !needWaitPf) {
                                s.slotCV.wait(lk, [&]() {
                                    for (bool busy : s.slotBusy) if (!busy) return true;
                                    return s.stagingPool.empty();
                                });
                                for (size_t sl = 0; sl < s.slotBusy.size() && nextOp < ops.size() && cur.opIdx.size() < maxPerBank; ++sl) {
                                    if (ops[nextOp].alignedLen > slotCap) break;
                                    if (!s.slotBusy[sl]) {
                                        s.slotBusy[sl] = true;
                                        cur.slots.push_back(sl);
                                        cur.bufs.push_back(s.stagingPool[sl]);
                                        cur.opIdx.push_back(nextOp++);
                                    }
                                }
                            }
                        }
                        deadCbs.clear();
                        deadFences.clear();
                        if (needFinishOther) {
                            int32_t rc = finish_bank(banks[active ^ 1]);
                            if (rc != 0) return rc;
                            continue;
                        }
                        if (needWaitPf) {
                            if (waitPf.fence) (void)waitPf.fence->wait_ok();
                            waitPf.cb = nil;
                            waitPf.fence.reset();
                            bool notifyDrain = false;
                            {
                                std::lock_guard<std::mutex> lk(s.mu);
                                if (waitPf.slotIdx < s.slotBusy.size()) s.slotBusy[waitPf.slotIdx] = false;
                                if (s.inflightPrefetchWaiters > 0) s.inflightPrefetchWaiters--;
                                notifyDrain = (s.inflightPrefetchWaiters == 0);
                            }
                            if (notifyDrain) s.waitPfCV.notify_all();
                            s.slotCV.notify_all();
                            continue;
                        }
                        break;
                    }
                    if (cur.opIdx.empty()) {
                        continue;
                    }
                    id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                    bool allQueued = (cb != nil);
                    for (size_t j = 0; j < cur.opIdx.size() && allQueued; ++j) {
                        const CoalescedOp & op = ops[cur.opIdx[j]];
                        id<MTLIOFileHandle> h = nil;
                        {
                            std::lock_guard<std::mutex> lk(s.mu);
                            h = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, op.path));
                        }
                        if (!h) { allQueued = false; break; }
                        [cb loadBuffer:cur.bufs[j] offset:0 size:op.alignedLen sourceHandle:h sourceHandleOffset:op.alignedOff];
                    }
                    if (allQueued) {
                        cur.fence = attach_fence(cb);
                        [cb commit];
                        cur.cb = cb;
                    } else {
                        cur.cb = nil;
                        cur.fence.reset();
                        int32_t rc = finish_bank(cur);
                        if (rc != 0) {
                            (void)finish_bank(banks[active ^ 1]);
                            return rc;
                        }
                    }
                    active ^= 1;
                }
                int32_t rc0 = finish_bank(banks[0]);
                int32_t rc1 = finish_bank(banks[1]);
                if (rc0 != 0) return rc0;
                if (rc1 != 0) return rc1;
            }
            return 0;
        }
    }
#endif
    for (const auto & r : reqs) {
        int32_t rc = pread_nocache_fallback(r.path, r.off, r.dst, r.len);
        if (rc != 0) return rc;
    }
    return 0;
}

static int32_t mtlio_prefetch_async_impl(const char * path, const uint64_t * offsets, const size_t * lengths, int32_t count, bool low_prio) {
    if (!path || !offsets || !lengths || count <= 0) {
        return 0;
    }
    (void)low_prio;
    if (current_thermal_u8() >= 3) {
        return 0;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return 0;
    }
    MTLIOState & s = state();
    if (s.inflightPrefetchCBs.load(std::memory_order_acquire) >= 8 ||
        s.inflightCBs.load(std::memory_order_acquire) >= 32) {
        return 0;
    }
    bool needInit = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        needInit = !s.initialized;
    }
    if (needInit) mochi_mtlio_init();

    // Real non-blocking batched prefetch into bounded stagingPool slots (reserves foreground sync
    // slots; skips advisory page-cache reads on uncached file descriptors).
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        int32_t issued = 0;
        struct StagedPrefetch {
            uint64_t reqOff = 0;
            size_t reqLen = 0;
            uint64_t alignedOff = 0;
            size_t headPad = 0;
            size_t alignedLen = 0;
            size_t slotIdx = SIZE_MAX;
            id<MTLBuffer> buf = nil;
            uint64_t stamp = 0;
        };
        @autoreleasepool {
            id<MTLIOCommandQueue> queue = nil;
            id<MTLIOFileHandle> handle = nil;
            std::vector<StagedPrefetch> batch;
            std::vector<id> deadCbs;
            std::vector<std::shared_ptr<CompletionFence>> deadFences;
            batch.reserve(static_cast<size_t>(count));
            {
                std::lock_guard<std::mutex> lk(s.mu);
                const size_t reserveSlots = clamp_reserve_slots(s.stagingPool.size(), s.reserveSyncSlots);
                id<MTLIOCommandQueue> chosenQ = static_cast<id<MTLIOCommandQueue>>(
                    low_prio ? (s.lowPrefetchQueue ? s.lowPrefetchQueue : s.prefetchQueue) : s.prefetchQueue);
                if (!s.device || !chosenQ || s.stagingPool.size() <= reserveSlots) {
                    return 0;
                }
                uint64_t fsz = 0;
                queue = chosenQ;
                handle = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, path, &fsz));
                if (!handle) {
                    return 0;
                }
                for (int32_t i = 0; i < count; ++i) {
                    if (lengths[i] == 0) continue;
                    bool dup = false;
                    for (const auto & pf : s.prefetchRing) {
                        if (pf.inUse && pf.path == path &&
                            offsets[i] >= pf.alignedOff &&
                            offsets[i] <= (pf.alignedOff + pf.alignedLen) &&
                            lengths[i] <= (pf.alignedOff + pf.alignedLen) - offsets[i]) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        for (const auto & sp : batch) {
                            if (offsets[i] >= sp.alignedOff &&
                                offsets[i] <= (sp.alignedOff + sp.alignedLen) &&
                                lengths[i] <= (sp.alignedOff + sp.alignedLen) - offsets[i]) {
                                dup = true;
                                break;
                            }
                        }
                    }
                    if (dup) { issued++; continue; }

                    uint64_t aoff = offsets[i];
                    size_t headPad = 0;
                    size_t alen = lengths[i];
                    if (!align_extent_4k(offsets[i], lengths[i], fsz, &aoff, &headPad, &alen) || alen > s.slotBytes) {
                        continue;
                    }
                    size_t freeCnt = 0;
                    for (bool b : s.slotBusy) if (!b) freeCnt++;
                    if (freeCnt <= reserveSlots) {
                        if (!evict_one_completed_prefetch_locked(s, deadCbs, deadFences)) break;
                    }
                    size_t slotIdx = SIZE_MAX;
                    id<MTLBuffer> stageBuf = nil;
                    for (size_t sl = 0; sl < s.slotBusy.size(); ++sl) {
                        if (!s.slotBusy[sl]) {
                            s.slotBusy[sl] = true;
                            slotIdx = sl;
                            stageBuf = s.stagingPool[sl];
                            break;
                        }
                    }
                    if (slotIdx == SIZE_MAX || !stageBuf) break;
                    batch.push_back({offsets[i], lengths[i], aoff, headPad, alen, slotIdx, stageBuf, ++s.prefetchClock});
                }
            }
            // Release evicted command buffers and completion fences strictly outside s.mu.
            deadCbs.clear();
            deadFences.clear();
            if (batch.empty()) return issued;

            id<MTLIOCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                std::lock_guard<std::mutex> lk(s.mu);
                for (const auto & sp : batch) {
                    if (sp.slotIdx < s.slotBusy.size()) s.slotBusy[sp.slotIdx] = false;
                }
                s.slotCV.notify_all();
                return issued;
            }
            for (const auto & sp : batch) {
                [cb loadBuffer:sp.buf offset:0 size:sp.alignedLen sourceHandle:handle sourceHandleOffset:sp.alignedOff];
            }
            std::shared_ptr<CompletionFence> fence = attach_fence(cb, true);
            [cb commit];
            {
                std::lock_guard<std::mutex> lk(s.mu);
                for (const auto & sp : batch) {
                    PrefetchEntry entry;
                    entry.path = path;
                    entry.reqOff = sp.reqOff;
                    entry.reqLen = sp.reqLen;
                    entry.alignedOff = sp.alignedOff;
                    entry.headPad = sp.headPad;
                    entry.alignedLen = sp.alignedLen;
                    entry.slotIdx = sp.slotIdx;
                    entry.cb = cb;
                    entry.fence = fence;
                    entry.stamp = sp.stamp;
                    entry.inUse = true;
                    bool placed = false;
                    for (auto & pf : s.prefetchRing) {
                        if (!pf.inUse) { pf = std::move(entry); placed = true; break; }
                    }
                    if (!placed) s.prefetchRing.push_back(std::move(entry));
                    issued++;
                }
            }
        }
        return issued;
    }
#endif
    return 0;
}

int32_t mochi_mtlio_prefetch_async(const char * path, const uint64_t * offsets, const size_t * lengths, int32_t count) {
    return mtlio_prefetch_async_impl(path, offsets, lengths, count, false);
}

int32_t mochi_mtlio_prefetch_multi_async(
    const char * const * paths,
    const uint64_t * offsets,
    const size_t * lengths,
    int32_t count
) {
    if (!paths || !offsets || !lengths || count <= 0) {
        return 0;
    }
    if (current_thermal_u8() >= 3) {
        return 0;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return 0;
    }
    MTLIOState & s = state();
    bool needInit = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        needInit = !s.initialized;
    }
    if (needInit) mochi_mtlio_init();

#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        struct MultiItem {
            std::string path;
            uint64_t off;
            size_t len;
        };
        std::vector<MultiItem> items;
        items.reserve(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            if (paths[i] && paths[i][0] != '\0' && lengths[i] > 0) {
                items.push_back({paths[i], offsets[i], lengths[i]});
            }
        }
        std::sort(items.begin(), items.end(), [](const MultiItem & a, const MultiItem & b) {
            return (a.path != b.path) ? (a.path < b.path) : (a.off < b.off);
        });
        int32_t totalIssued = 0;
        size_t i = 0;
        while (i < items.size()) {
            size_t j = i + 1;
            while (j < items.size() && items[j].path == items[i].path) ++j;
            std::vector<uint64_t> offs;
            std::vector<size_t> lens;
            offs.reserve(j - i);
            lens.reserve(j - i);
            for (size_t k = i; k < j; ++k) {
                offs.push_back(items[k].off);
                lens.push_back(items[k].len);
            }
            totalIssued += mtlio_prefetch_async_impl(items[i].path.c_str(), offs.data(), lens.data(), static_cast<int32_t>(j - i), true);
            i = j;
        }
        return totalIssued;
    }
#endif
    return 0;
}

int32_t mochi_mtlio_submit_batch_async(
    const char * const * paths,
    const uint64_t * offsets,
    void * const * dsts,
    const size_t * lengths,
    int32_t count
) {
    if (!paths || !offsets || !dsts || !lengths || count <= 0) return -1;
    if (current_thermal_u8() >= 3) return -2;
    ActiveCallGuard callGuard;
    if (!callGuard.entered) return -2;

    MTLIOState & s = state();
    bool needInit = false;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        needInit = !s.initialized;
    }
    if (needInit) mochi_mtlio_init();

#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        int32_t tid = -1;
        id<MTLIOCommandQueue> queue = nil;
        std::vector<std::string> ownedPaths(static_cast<size_t>(count));
        std::vector<BatchReq> reqs;
        reqs.reserve(static_cast<size_t>(count));
        std::vector<uint64_t> reqSizes(static_cast<size_t>(count), 0);

        {
            std::lock_guard<std::mutex> lk(s.mu);
            if (!s.device || !s.ioQueue) return -2;
            for (int32_t i = 0; i < kMaxAsyncTickets; ++i) {
                if (!s.tickets[i].active) { tid = i; break; }
            }
            if (tid < 0) return -3;
            queue = static_cast<id<MTLIOCommandQueue>>(s.ioQueue);
            for (int32_t i = 0; i < count; ++i) {
                if (!paths[i] || !dsts[i] || lengths[i] == 0) return -1;
                ownedPaths[static_cast<size_t>(i)] = paths[i];
                reqs.push_back({ownedPaths[static_cast<size_t>(i)].c_str(), offsets[i], dsts[i], lengths[i]});
                uint64_t fsz = 0;
                if (!get_or_open_io_handle(s, ownedPaths[static_cast<size_t>(i)], &fsz)) return -2;
                reqSizes[static_cast<size_t>(i)] = fsz;
            }
        }

        std::vector<size_t> order(reqs.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            int cmp = std::strcmp(reqs[a].path, reqs[b].path);
            return (cmp != 0) ? (cmp < 0) : (reqs[a].off < reqs[b].off);
        });
        std::vector<BatchReq> sortedReqs;
        std::vector<uint64_t> sortedSizes;
        sortedReqs.reserve(reqs.size());
        sortedSizes.reserve(reqs.size());
        for (size_t idx : order) {
            sortedReqs.push_back(reqs[idx]);
            sortedSizes.push_back(reqSizes[idx]);
        }
        size_t slotCap = kDefaultStagingSlotBytes;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            slotCap = s.slotBytes;
        }
        std::vector<CoalescedOp> ops = build_coalesced_ops(sortedReqs, sortedSizes, slotCap);
        for (const auto & op : ops) {
            if (op.alignedLen > slotCap) return -4;
        }

        @autoreleasepool {
            std::vector<size_t> acquired;
            std::vector<id<MTLBuffer>> acquiredBufs;
            std::vector<id> deadCbs;
            std::vector<std::shared_ptr<CompletionFence>> deadFences;
            {
                std::lock_guard<std::mutex> lk(s.mu);
                size_t freeCnt = 0;
                for (bool busy : s.slotBusy) if (!busy) freeCnt++;
                while (freeCnt < ops.size() && evict_one_completed_prefetch_locked(s, deadCbs, deadFences)) {
                    ++freeCnt;
                }
                if (freeCnt < ops.size()) {
                    deadCbs.clear();
                    deadFences.clear();
                    return -3;
                }
                for (size_t sl = 0; sl < s.slotBusy.size() && acquired.size() < ops.size(); ++sl) {
                    if (!s.slotBusy[sl]) {
                        s.slotBusy[sl] = true;
                        acquired.push_back(sl);
                        acquiredBufs.push_back(s.stagingPool[sl]);
                    }
                }
            }
            deadCbs.clear();
            deadFences.clear();
            id<MTLIOCommandBuffer> cb = [queue commandBuffer];
            bool ok = (cb != nil);
            for (size_t j = 0; j < ops.size() && ok; ++j) {
                id<MTLIOFileHandle> h = nil;
                {
                    std::lock_guard<std::mutex> lk(s.mu);
                    h = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, ops[j].path));
                }
                if (!h) { ok = false; break; }
                [cb loadBuffer:acquiredBufs[j] offset:0 size:ops[j].alignedLen sourceHandle:h sourceHandleOffset:ops[j].alignedOff];
            }
            if (!ok) {
                std::lock_guard<std::mutex> lk(s.mu);
                for (size_t sl : acquired) s.slotBusy[sl] = false;
                s.slotCV.notify_all();
                return -5;
            }
            std::shared_ptr<CompletionFence> fence = attach_fence(cb);
            [cb commit];
            {
                std::lock_guard<std::mutex> lk(s.mu);
                AsyncTicket & tk = s.tickets[tid];
                tk.active = true;
                tk.pathOwned = std::move(ownedPaths);
                tk.reqs = std::move(sortedReqs);
                tk.ops = std::move(ops);
                tk.bound.clear();
                for (size_t j = 0; j < acquired.size(); ++j) {
                    tk.bound.push_back({j, acquired[j], acquiredBufs[j], (j == 0) ? cb : nil, (j == 0) ? fence : nullptr});
                }
            }
        }
        return tid;
    }
#endif
    return -2;
}

int32_t mochi_mtlio_wait_ticket(int32_t ticket) {
    if (ticket < 0 || ticket >= kMaxAsyncTickets) return -1;
    ActiveCallGuard callGuard;
    if (!callGuard.entered) return -2;
    MTLIOState & s = state();
    AsyncTicket tk;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.tickets[ticket].active) return -1;
        tk = std::move(s.tickets[ticket]);
        s.tickets[ticket] = AsyncTicket{};
    }
    bool ok = false;
    @autoreleasepool {
#if !TARGET_OS_SIMULATOR
        if (@available(iOS 16.0, macOS 13.0, *)) {
            if (!tk.bound.empty() && tk.bound[0].fence) {
                ok = tk.bound[0].fence->wait_ok();
                tk.bound[0].cb = nil;
                tk.bound[0].fence.reset();
            } else if (!tk.bound.empty() && tk.bound[0].cb) {
                id<MTLIOCommandBuffer> cb = static_cast<id<MTLIOCommandBuffer>>(tk.bound[0].cb);
                [cb waitUntilCompleted];
                ok = (cb.status == MTLIOStatusComplete && cb.error == nil);
                tk.bound[0].cb = nil;
            }
        }
#endif
        if (ok) {
            for (const auto & b : tk.bound) {
                const CoalescedOp & op = tk.ops[b.opIdx];
                const uint8_t * base = static_cast<const uint8_t *>(b.buf.contents);
                for (size_t ri : op.reqIndices) {
                    const BatchReq & r = tk.reqs[ri];
                    const size_t copyOff = static_cast<size_t>(r.off - op.alignedOff);
                    std::memcpy(r.dst, base + copyOff, r.len);
                }
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        for (const auto & b : tk.bound) {
            if (b.slotIdx < s.slotBusy.size()) s.slotBusy[b.slotIdx] = false;
        }
    }
    s.slotCV.notify_all();
    if (!ok) {
        for (const auto & r : tk.reqs) {
            int32_t rc = pread_nocache_fallback(r.path, r.off, r.dst, r.len);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

void mochi_mtlio_drain_prefetch(void) {
    MTLIOState & s = state();
    std::vector<PrefetchEntry> active;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        for (auto & pf : s.prefetchRing) {
            if (pf.inUse) {
                active.push_back(std::move(pf));
                pf = PrefetchEntry{};
            }
        }
    }
    @autoreleasepool {
#if !TARGET_OS_SIMULATOR
        if (@available(iOS 16.0, macOS 13.0, *)) {
            for (auto & pf : active) {
                id<MTLIOCommandBuffer> cb = static_cast<id<MTLIOCommandBuffer>>(pf.cb);
                // Explicit drain sync barrier.
                if (cb) [cb waitUntilCompleted];
                pf.cb = nil;
                pf.fence.reset();
            }
        }
#endif
    }
    {
        std::unique_lock<std::mutex> lk(s.mu);
        for (const auto & pf : active) {
            if (pf.slotIdx < s.slotBusy.size()) s.slotBusy[pf.slotIdx] = false;
        }
        s.waitPfCV.wait(lk, [&]() { return s.inflightPrefetchWaiters == 0; });
    }
    s.slotCV.notify_all();
}

int32_t mochi_mtlio_bench_random_237m(
    const char * model_dir,
    uint32_t n_reads,
    uint32_t queue_depth,
    MochiMTLIOBenchResult * out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
        return -2;
    }
    mochi_mtlio_init();

    const uint32_t effReads = std::clamp<uint32_t>(n_reads ? n_reads : 64, 8, 256);
    const uint32_t effQD = std::clamp<uint32_t>(queue_depth ? queue_depth : 16, 1, 32);

    MTLIOState & s = state();
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        id<MTLDevice> dev = nil;
        id<MTLIOCommandQueue> queue = nil;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            dev = s.device;
            queue = static_cast<id<MTLIOCommandQueue>>(s.ioQueue);
        }
        if (!dev || !queue || !model_dir || model_dir[0] == '\0') {
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return -2;
        }

        @autoreleasepool {
            // Discover large DS4.1 shards (> 1 GB, i.e., shards 00004..00007 holding routed experts)
            NSString * dirStr = [NSString stringWithUTF8String:model_dir];
            NSArray<NSString *> * items = [NSFileManager.defaultManager contentsOfDirectoryAtPath:dirStr error:nil];
            struct ShardInfo { std::string path; uint64_t size; id<MTLIOFileHandle> handle; };
            std::vector<ShardInfo> shards;
#if TARGET_OS_IPHONE
            {
                uint32_t availMiB = 0, footMiB = 0;
                uint8_t therm = 0;
                mochi_mtlio_snapshot_telemetry(&availMiB, &footMiB, &therm);
                const uint32_t estMiB = static_cast<uint32_t>(
                    (static_cast<uint64_t>(std::min<uint32_t>(effQD, 24)) * static_cast<uint64_t>(kBenchChunkBytes) + (1024ULL * 1024ULL - 1ULL)) /
                    (1024ULL * 1024ULL)
                );
                if (availMiB < estMiB + 240u) {
                    out->avail_jetsam_mib = availMiB;
                    out->phys_footprint_mib = footMiB;
                    out->thermal_state = therm;
                    return -6;
                }
            }
#endif
            for (NSString * fn in items) {
                if (![fn.lowercaseString hasSuffix:@".gguf"]) continue;
                NSString * full = [dirStr stringByAppendingPathComponent:fn];
                struct stat st{};
                if (stat(full.UTF8String, &st) == 0 && S_ISREG(st.st_mode) && static_cast<uint64_t>(st.st_size) > (1ULL << 30)) {
                    id<MTLIOFileHandle> h = nil;
                    {
                        std::lock_guard<std::mutex> lk(s.mu);
                        h = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, full.UTF8String));
                    }
                    if (h) {
                        shards.push_back({full.UTF8String, static_cast<uint64_t>(st.st_size), h});
                    }
                }
            }
            if (shards.empty()) {
                mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
                return -3;
            }

            // Allocate bounded ring buffer (effQD * 2.46 MiB <= 60 MiB at cap 24)
            const uint32_t ringN = std::min<uint32_t>(effQD, 24);
            std::vector<id<MTLBuffer>> ring;
            ring.reserve(ringN);
            for (uint32_t i = 0; i < ringN; ++i) {
                id<MTLBuffer> b = [dev newBufferWithLength:kBenchChunkBytes options:MTLResourceStorageModeShared];
                if (!b) break;
                ring.push_back(b);
            }
            if (ring.empty()) {
                mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
                return -4;
            }

            // Deterministic xorshift64 random 4K-aligned offsets across real routed-expert shards
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(effReads);
            auto next_u64 = [&]() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                return rng;
            };

            const auto t0 = std::chrono::steady_clock::now();
            uint32_t done = 0;
            uint32_t issued = 0;
            while (issued < effReads) {
                const uint32_t batch = std::min<uint32_t>(static_cast<uint32_t>(ring.size()), effReads - issued);
                id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                if (!cb) break;
                for (uint32_t j = 0; j < batch; ++j) {
                    const ShardInfo & sh = shards[next_u64() % shards.size()];
                    const uint64_t maxOff = (sh.size - kBenchChunkBytes) & ~(static_cast<uint64_t>(kPageAlign) - 1);
                    const uint64_t off = (next_u64() % std::max<uint64_t>(1, maxOff / kPageAlign)) * kPageAlign;
                    [cb loadBuffer:ring[j] offset:0 size:kBenchChunkBytes sourceHandle:sh.handle sourceHandleOffset:off];
                }
                std::shared_ptr<CompletionFence> fence = attach_fence(cb);
                [cb commit];
                if (!fence->wait_ok()) {
                    break;
                }
                done += batch;
                issued += batch;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t elapsedUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()
            );
            const double totalMB = (static_cast<double>(done) * static_cast<double>(kBenchChunkBytes)) / 1e6;
            const double mbps = (elapsedUs > 0) ? (totalMB / (static_cast<double>(elapsedUs) / 1e6)) : 0.0;

            out->reads_done = done;
            out->elapsed_us = static_cast<uint32_t>(std::min<uint64_t>(elapsedUs, UINT32_MAX));
            out->mbps_x10 = static_cast<uint32_t>(mbps * 10.0 + 0.5);
            out->ok = (done == effReads) ? 1 : 0;
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return out->ok ? 0 : -5;
        }
    }
#endif
    (void)effReads;
    (void)effQD;
    (void)model_dir;
    mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
    return -2;
}

int32_t mochi_mtlio_bench_qwen4_io(
    const char * model_dir,
    uint32_t n_experts,
    uint32_t queue_depth,
    MochiMTLIOQwen4BenchResult * out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
        return -2;
    }
    mochi_mtlio_init();

    constexpr size_t kQwen4Parts[3] = {557056, 557056, 589824};
    constexpr size_t kQwen4ContigBytes = 1703936;
    const uint32_t effExperts = std::clamp<uint32_t>(n_experts ? n_experts : 64, 4, 256);
    const uint32_t effQD = std::clamp<uint32_t>(queue_depth ? queue_depth : 8, 1, 16);

    MTLIOState & s = state();
#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        id<MTLDevice> dev = nil;
        id<MTLIOCommandQueue> queue = nil;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            dev = s.device;
            queue = static_cast<id<MTLIOCommandQueue>>(s.ioQueue);
        }
        if (!dev || !queue || !model_dir || model_dir[0] == '\0') {
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return -2;
        }
        @autoreleasepool {
            NSString * dirStr = [NSString stringWithUTF8String:model_dir];
            NSArray<NSString *> * items = [NSFileManager.defaultManager contentsOfDirectoryAtPath:dirStr error:nil];
            struct ShardInfo { std::string path; uint64_t size; id<MTLIOFileHandle> handle; };
            std::vector<ShardInfo> shards;
            std::string fallbackPath;
            uint64_t fallbackSize = 0;
#if TARGET_OS_IPHONE
            {
                uint32_t availMiB = 0, footMiB = 0;
                uint8_t therm = 0;
                mochi_mtlio_snapshot_telemetry(&availMiB, &footMiB, &therm);
                const uint32_t estMiB = static_cast<uint32_t>(
                    (static_cast<uint64_t>(effQD) * static_cast<uint64_t>(kQwen4ContigBytes) + (1024ULL * 1024ULL - 1ULL)) /
                    (1024ULL * 1024ULL)
                );
                if (availMiB < estMiB + 240u) {
                    out->avail_jetsam_mib = availMiB;
                    out->phys_footprint_mib = footMiB;
                    out->thermal_state = therm;
                    return -6;
                }
            }
#endif
            for (NSString * fn in items) {
                if (![fn.lowercaseString hasSuffix:@".gguf"]) continue;
                NSString * full = [dirStr stringByAppendingPathComponent:fn];
                struct stat st{};
                if (stat(full.UTF8String, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) continue;
                const uint64_t fsz = static_cast<uint64_t>(st.st_size);
                if (fsz > (1ULL << 30)) {
                    id<MTLIOFileHandle> h = nil;
                    {
                        std::lock_guard<std::mutex> lk(s.mu);
                        h = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, full.UTF8String));
                    }
                    if (h) shards.push_back({full.UTF8String, fsz, h});
                } else if (fsz > (2ULL * kQwen4ContigBytes) && fsz > fallbackSize) {
                    fallbackPath = full.UTF8String;
                    fallbackSize = fsz;
                }
            }
            if (shards.empty() && !fallbackPath.empty()) {
                id<MTLIOFileHandle> h = nil;
                {
                    std::lock_guard<std::mutex> lk(s.mu);
                    h = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, fallbackPath));
                }
                if (h) shards.push_back({fallbackPath, fallbackSize, h});
            }
            if (shards.empty()) {
                mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
                return -3;
            }

            std::vector<id<MTLBuffer>> ring;
            ring.reserve(effQD);
            for (uint32_t i = 0; i < effQD; ++i) {
                id<MTLBuffer> b = [dev newBufferWithLength:kQwen4ContigBytes options:MTLResourceStorageModeShared];
                if (!b) break;
                ring.push_back(b);
            }
            if (ring.empty()) {
                mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
                return -4;
            }

            uint64_t rng = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(effExperts);
            auto next_u64 = [&]() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                return rng;
            };

            size_t envAlign = 0;
            const uint64_t offAlign = (parse_env_size("MOCHI_MTLIO_BENCH_OFF_ALIGN", &envAlign) && envAlign == 16384)
                ? 16384ULL
                : static_cast<uint64_t>(kPageAlign);

            const auto tSplit0 = std::chrono::steady_clock::now();
            uint32_t splitDone = 0;
            while (splitDone < effExperts) {
                const uint32_t batch = std::min<uint32_t>(static_cast<uint32_t>(ring.size()), effExperts - splitDone);
                id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                if (!cb) break;
                for (uint32_t j = 0; j < batch; ++j) {
                    size_t dstOff = 0;
                    for (int p = 0; p < 3; ++p) {
                        const ShardInfo & sh = shards[next_u64() % shards.size()];
                        const size_t partBytes = kQwen4Parts[p];
                        const uint64_t maxOff = (sh.size - partBytes) & ~(offAlign - 1);
                        const uint64_t off = (next_u64() % std::max<uint64_t>(1, maxOff / offAlign)) * offAlign;
                        [cb loadBuffer:ring[j] offset:dstOff size:partBytes sourceHandle:sh.handle sourceHandleOffset:off];
                        dstOff += partBytes;
                    }
                }
                std::shared_ptr<CompletionFence> fence = attach_fence(cb);
                [cb commit];
                if (!fence->wait_ok()) break;
                splitDone += batch;
            }
            const auto tSplit1 = std::chrono::steady_clock::now();
            const uint64_t splitUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tSplit1 - tSplit0).count()
            );

            rng = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(effExperts);
            const auto tContig0 = std::chrono::steady_clock::now();
            uint32_t contigDone = 0;
            while (contigDone < effExperts) {
                const uint32_t batch = std::min<uint32_t>(static_cast<uint32_t>(ring.size()), effExperts - contigDone);
                id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                if (!cb) break;
                for (uint32_t j = 0; j < batch; ++j) {
                    const ShardInfo & sh = shards[next_u64() % shards.size()];
                    const uint64_t maxOff = (sh.size - kQwen4ContigBytes) & ~(offAlign - 1);
                    const uint64_t off = (next_u64() % std::max<uint64_t>(1, maxOff / offAlign)) * offAlign;
                    [cb loadBuffer:ring[j] offset:0 size:kQwen4ContigBytes sourceHandle:sh.handle sourceHandleOffset:off];
                }
                std::shared_ptr<CompletionFence> fence = attach_fence(cb);
                [cb commit];
                if (!fence->wait_ok()) break;
                contigDone += batch;
            }
            const auto tContig1 = std::chrono::steady_clock::now();
            const uint64_t contigUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tContig1 - tContig0).count()
            );

            const double splitMB = (static_cast<double>(splitDone) * static_cast<double>(kQwen4ContigBytes)) / 1e6;
            const double splitMbps = (splitUs > 0) ? (splitMB / (static_cast<double>(splitUs) / 1e6)) : 0.0;
            const double contigMB = (static_cast<double>(contigDone) * static_cast<double>(kQwen4ContigBytes)) / 1e6;
            const double contigMbps = (contigUs > 0) ? (contigMB / (static_cast<double>(contigUs) / 1e6)) : 0.0;

            out->experts_done = std::min(splitDone, contigDone);
            out->split_elapsed_us = static_cast<uint32_t>(std::min<uint64_t>(splitUs, UINT32_MAX));
            out->split_mbps_x10 = static_cast<uint32_t>(splitMbps * 10.0 + 0.5);
            out->contig_elapsed_us = static_cast<uint32_t>(std::min<uint64_t>(contigUs, UINT32_MAX));
            out->contig_mbps_x10 = static_cast<uint32_t>(contigMbps * 10.0 + 0.5);
            out->ok = (splitDone == effExperts && contigDone == effExperts) ? 1 : 0;
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return out->ok ? 0 : -5;
        }
    }
#endif
    (void)effExperts;
    (void)effQD;
    (void)model_dir;
    mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
    return -2;
}

int32_t mochi_mtlio_superpack_open(const char * superpack_path, uint8_t use_nocache_pread) {
    if (!superpack_path || superpack_path[0] == '\0') {
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return -2;
    }
    (void)mochi_mtlio_init();

    int fd = open(superpack_path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        return -3;
    }
    (void)fcntl(fd, F_NOCACHE, 1);
    (void)fcntl(fd, F_RDAHEAD, 0);

    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return -4;
    }
    Q4SPHeader hdr{};
    std::vector<uint32_t> table(kQ4SPTableEntries, 0);
    if (pread_all_fd(fd, 0, &hdr, sizeof(hdr)) != 0 ||
        pread_all_fd(fd, sizeof(hdr), table.data(), table.size() * sizeof(uint32_t)) != 0 ||
        !validate_q4sp_header_and_table(hdr, table.data(), static_cast<uint64_t>(st.st_size))) {
        close(fd);
        return -5;
    }

    bool busy = false;
    {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.spClosing || s.spOpen) {
            busy = true;
        } else {
            s.spFd = fd;
            s.spPath = superpack_path;
            s.spSlotTable = std::move(table);
            s.spUseNoCache = (use_nocache_pread != 0);
            s.spOpen = true;
        }
    }
    if (busy) {
        close(fd);
        return -6;
    }
    return 0;
}

int32_t mochi_mtlio_superpack_is_ready(void) {
    MTLIOState & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return (s.spOpen && !s.spClosing && s.spFd >= 0 && s.spSlotTable.size() == kQ4SPTableEntries) ? 1 : 0;
}

int32_t mochi_mtlio_superpack_read_experts(
    const int32_t * layers,
    const int32_t * experts,
    void * const * dsts,
    int32_t count
) {
    if (!layers || !experts || !dsts || count <= 0 || count > static_cast<int32_t>(kQ4SPTableEntries)) {
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return -2;
    }
    SuperpackCallGuard spGuard;
    if (!spGuard.entered) {
        return -3;
    }
    struct SPReq {
        uint64_t off;
        void * dst;
    };
    std::vector<SPReq> reqs;
    reqs.reserve(static_cast<size_t>(count));
    std::string spPath;
    int spFd = -1;
    bool useNoCache = false;
    {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.spOpen || s.spClosing || s.spFd < 0 || s.spSlotTable.size() != kQ4SPTableEntries) {
            return -3;
        }
        spPath = s.spPath;
        spFd = s.spFd;
        useNoCache = s.spUseNoCache;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t l = layers[i];
            const int32_t e = experts[i];
            if (l < 0 || static_cast<uint32_t>(l) >= kQ4SPLayers ||
                e < 0 || static_cast<uint32_t>(e) >= kQ4SPExperts ||
                !dsts[i]) {
                return -1;
            }
            const uint32_t sl = s.spSlotTable[static_cast<size_t>(l) * kQ4SPExperts + static_cast<size_t>(e)];
            const uint64_t off = static_cast<uint64_t>(kQ4SPHeaderBytes) +
                                 static_cast<uint64_t>(sl) * static_cast<uint64_t>(kQ4SPSlotStride);
            reqs.push_back({off, dsts[i]});
        }
    }
    std::sort(reqs.begin(), reqs.end(), [](const SPReq & a, const SPReq & b) {
        return a.off < b.off;
    });

    if (useNoCache || current_thermal_u8() >= 3) {
        const size_t n = reqs.size();
        const size_t workers = std::min<size_t>(n, 8);
        std::atomic<int32_t> firstErr{0};
        if (workers <= 1) {
            for (const auto & r : reqs) {
                const int32_t rc = pread_all_fd(spFd, r.off, r.dst, kQ4SPSlotStride);
                if (rc != 0) return rc;
            }
            return 0;
        }
        const SPReq * reqPtr = reqs.data();
        std::atomic<int32_t> * firstErrPtr = &firstErr;
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            for (size_t i = w; i < n; i += workers) {
                if (firstErrPtr->load(std::memory_order_acquire) != 0) break;
                const int32_t rc = pread_all_fd(spFd, reqPtr[i].off, reqPtr[i].dst, kQ4SPSlotStride);
                if (rc != 0) {
                    int32_t exp0 = 0;
                    (void)firstErrPtr->compare_exchange_strong(exp0, rc, std::memory_order_acq_rel);
                    break;
                }
            }
        });
        return firstErr.load(std::memory_order_acquire);
    }

    std::vector<const char *> paths(reqs.size(), spPath.c_str());
    std::vector<uint64_t> offs(reqs.size(), 0);
    std::vector<void *> outDsts(reqs.size(), nullptr);
    std::vector<size_t> lens(reqs.size(), kQ4SPSlotStride);
    for (size_t i = 0; i < reqs.size(); ++i) {
        offs[i] = reqs[i].off;
        outDsts[i] = reqs[i].dst;
    }
    return mochi_mtlio_read_batch(paths.data(), offs.data(), outDsts.data(), lens.data(), static_cast<int32_t>(reqs.size()));
}

int32_t mochi_mtlio_superpack_read_experts_scatter(
    const int32_t * layers,
    const int32_t * experts,
    void * const * dst_gates,
    void * const * dst_ups,
    void * const * dst_downs,
    int32_t count
) {
    if (!layers || !experts || !dst_gates || !dst_ups || !dst_downs || count <= 0 || count > static_cast<int32_t>(kQ4SPTableEntries)) {
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        return -2;
    }
    SuperpackCallGuard spGuard;
    if (!spGuard.entered) {
        return -3;
    }
    struct SPScatterReq {
        uint64_t off;
        void * dst_gate;
        void * dst_up;
        void * dst_down;
    };
    std::vector<SPScatterReq> reqs;
    reqs.reserve(static_cast<size_t>(count));
    std::string spPath;
    int spFd = -1;
    bool useNoCache = false;
    {
        MTLIOState & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.spOpen || s.spClosing || s.spFd < 0 || s.spSlotTable.size() != kQ4SPTableEntries) {
            return -3;
        }
        spPath = s.spPath;
        spFd = s.spFd;
        useNoCache = s.spUseNoCache;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t l = layers[i];
            const int32_t e = experts[i];
            if (l < 0 || static_cast<uint32_t>(l) >= kQ4SPLayers ||
                e < 0 || static_cast<uint32_t>(e) >= kQ4SPExperts ||
                !dst_gates[i] || !dst_ups[i] || !dst_downs[i]) {
                return -1;
            }
            const uint32_t sl = s.spSlotTable[static_cast<size_t>(l) * kQ4SPExperts + static_cast<size_t>(e)];
            const uint64_t off = static_cast<uint64_t>(kQ4SPHeaderBytes) +
                                 static_cast<uint64_t>(sl) * static_cast<uint64_t>(kQ4SPSlotStride);
            reqs.push_back({off, dst_gates[i], dst_ups[i], dst_downs[i]});
        }
    }
    std::sort(reqs.begin(), reqs.end(), [](const SPScatterReq & a, const SPScatterReq & b) {
        return a.off < b.off;
    });
    const uint64_t upOff = static_cast<uint64_t>(kQ4SPGateBytes);
    const uint64_t downOff = upOff + static_cast<uint64_t>(kQ4SPUpBytes);
    if (useNoCache || current_thermal_u8() >= 3) {
        const size_t n = reqs.size();
        const size_t workers = std::min<size_t>(n, 8);
        std::atomic<int32_t> firstErr{0};
        if (workers <= 1) {
            for (const auto & r : reqs) {
                int32_t rc = pread_all_fd(spFd, r.off, r.dst_gate, kQ4SPGateBytes);
                if (rc == 0) rc = pread_all_fd(spFd, r.off + upOff, r.dst_up, kQ4SPUpBytes);
                if (rc == 0) rc = pread_all_fd(spFd, r.off + downOff, r.dst_down, kQ4SPDownBytes);
                if (rc != 0) return rc;
            }
            return 0;
        }
        const SPScatterReq * reqPtr = reqs.data();
        std::atomic<int32_t> * firstErrPtr = &firstErr;
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            for (size_t i = w; i < n; i += workers) {
                if (firstErrPtr->load(std::memory_order_acquire) != 0) break;
                const SPScatterReq & r = reqPtr[i];
                int32_t rc = pread_all_fd(spFd, r.off, r.dst_gate, kQ4SPGateBytes);
                if (rc == 0) rc = pread_all_fd(spFd, r.off + upOff, r.dst_up, kQ4SPUpBytes);
                if (rc == 0) rc = pread_all_fd(spFd, r.off + downOff, r.dst_down, kQ4SPDownBytes);
                if (rc != 0) {
                    int32_t exp0 = 0;
                    (void)firstErrPtr->compare_exchange_strong(exp0, rc, std::memory_order_acq_rel);
                    break;
                }
            }
        });
        return firstErr.load(std::memory_order_acquire);
    }
    const size_t nParts = reqs.size() * 3u;
    std::vector<const char *> paths(nParts, spPath.c_str());
    std::vector<uint64_t> offs(nParts, 0);
    std::vector<void *> outDsts(nParts, nullptr);
    std::vector<size_t> lens(nParts, 0);
    for (size_t i = 0; i < reqs.size(); ++i) {
        const size_t j = i * 3u;
        offs[j] = reqs[i].off;                outDsts[j] = reqs[i].dst_gate;     lens[j] = kQ4SPGateBytes;
        offs[j + 1u] = reqs[i].off + upOff;   outDsts[j + 1u] = reqs[i].dst_up;  lens[j + 1u] = kQ4SPUpBytes;
        offs[j + 2u] = reqs[i].off + downOff; outDsts[j + 2u] = reqs[i].dst_down; lens[j + 2u] = kQ4SPDownBytes;
    }
    return mochi_mtlio_read_batch(paths.data(), offs.data(), outDsts.data(), lens.data(), static_cast<int32_t>(nParts));
}

void mochi_mtlio_superpack_close(void) {
    MTLIOState & s = state();
    int oldFd = -1;
    std::string oldPath;
    {
        std::unique_lock<std::mutex> lk(s.mu);
        if (s.spClosing || (!s.spOpen && s.spFd < 0 && s.spPath.empty())) {
            s.spCallsCV.wait(lk, [&]() { return !s.spClosing; });
            return;
        }
        s.spClosing = true;
        s.spOpen = false;
        s.spCallsCV.wait(lk, [&]() { return s.spActiveCalls == 0; });
        oldFd = s.spFd;
        oldPath = std::move(s.spPath);
        s.spFd = -1;
        s.spPath.clear();
        s.spSlotTable.clear();
        s.spUseNoCache = false;
        if (!oldPath.empty()) {
            s.handles.erase(oldPath);
            s.fileSizes.erase(oldPath);
            s.handleMeta.erase(oldPath);
        }
    }
    if (oldFd >= 0) {
        close(oldFd);
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.spClosing = false;
    }
    s.spCallsCV.notify_all();
}

int32_t mochi_mtlio_bench_qwen4_superpack_io(
    const char * model_dir,
    const char * superpack_path,
    uint32_t n_experts,
    uint32_t queue_depth,
    MochiMTLIOQwen4SuperpackBenchResult * out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!superpack_path || superpack_path[0] == '\0') {
        mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
        return -1;
    }
    ActiveCallGuard callGuard;
    if (!callGuard.entered) {
        mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
        return -2;
    }
    (void)mochi_mtlio_init();

    const uint32_t effExperts = std::clamp<uint32_t>(n_experts ? n_experts : 64, 4, 256);
    const uint32_t effQD = std::clamp<uint32_t>(queue_depth ? queue_depth : 8, 1, 16);

    if (model_dir && model_dir[0] != '\0') {
        MochiMTLIOQwen4BenchResult splitRes{};
        if (mochi_mtlio_bench_qwen4_io(model_dir, effExperts, effQD, &splitRes) == 0 && splitRes.ok) {
            out->split_elapsed_us = splitRes.split_elapsed_us;
            out->split_mbps_x10 = splitRes.split_mbps_x10;
        }
    }

#if !TARGET_OS_SIMULATOR
    if (@available(iOS 16.0, macOS 13.0, *)) {
        int fd = open(superpack_path, O_RDONLY | O_NOFOLLOW);
        if (fd < 0) {
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return -3;
        }
        (void)fcntl(fd, F_NOCACHE, 1);
        (void)fcntl(fd, F_RDAHEAD, 0);
        struct stat st{};
        Q4SPHeader hdr{};
        std::vector<uint32_t> table(kQ4SPTableEntries, 0);
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            pread_all_fd(fd, 0, &hdr, sizeof(hdr)) != 0 ||
            pread_all_fd(fd, sizeof(hdr), table.data(), table.size() * sizeof(uint32_t)) != 0 ||
            !validate_q4sp_header_and_table(hdr, table.data(), static_cast<uint64_t>(st.st_size))) {
            close(fd);
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return -4;
        }

#if TARGET_OS_IPHONE
        {
            uint32_t availMiB = 0, footMiB = 0;
            uint8_t therm = 0;
            mochi_mtlio_snapshot_telemetry(&availMiB, &footMiB, &therm);
            const uint32_t estMiB = static_cast<uint32_t>(
                (static_cast<uint64_t>(effQD) * static_cast<uint64_t>(kQ4SPSlotStride) + (1024ULL * 1024ULL - 1ULL)) /
                (1024ULL * 1024ULL)
            );
            if (availMiB < estMiB + 240u) {
                close(fd);
                out->avail_jetsam_mib = availMiB;
                out->phys_footprint_mib = footMiB;
                out->thermal_state = therm;
                return -6;
            }
        }
#endif
        MTLIOState & s = state();
        id<MTLDevice> dev = nil;
        id<MTLIOCommandQueue> queue = nil;
        id<MTLIOFileHandle> spHandle = nil;
        bool hadHandleBefore = false;
        {
            std::lock_guard<std::mutex> lk(s.mu);
            hadHandleBefore = (s.handles.find(superpack_path) != s.handles.end());
            dev = s.device;
            queue = static_cast<id<MTLIOCommandQueue>>(s.ioQueue);
            if (dev && queue) {
                spHandle = static_cast<id<MTLIOFileHandle>>(get_or_open_io_handle(s, superpack_path));
            }
        }
        struct BenchHandleCleanup {
            MTLIOState & st;
            std::string path;
            bool active;
            ~BenchHandleCleanup() {
                if (!active) return;
                std::lock_guard<std::mutex> lk(st.mu);
                if (!st.spOpen || st.spPath != path) {
                    st.handles.erase(path);
                    st.fileSizes.erase(path);
                    st.handleMeta.erase(path);
                }
            }
        } benchCleanup{s, superpack_path, !hadHandleBefore && spHandle != nil};
        if (!dev || !queue || !spHandle) {
            close(fd);
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return -2;
        }

        @autoreleasepool {
            std::vector<id<MTLBuffer>> ring;
            ring.reserve(effQD);
            for (uint32_t i = 0; i < effQD; ++i) {
                id<MTLBuffer> b = [dev newBufferWithLength:kQ4SPSlotStride options:MTLResourceStorageModeShared];
                if (!b) break;
                ring.push_back(b);
            }
            if (ring.empty()) {
                close(fd);
                mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
                return -5;
            }
            const uint32_t ringN = static_cast<uint32_t>(ring.size());

            uint64_t rng = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(effExperts);
            auto next_u64 = [&]() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                return rng;
            };
            std::vector<uint64_t> offs(effExperts, 0);
            for (uint32_t i = 0; i < effExperts; ++i) {
                const uint32_t idx = static_cast<uint32_t>(next_u64() % kQ4SPTableEntries);
                const uint32_t sl = table[idx];
                offs[i] = static_cast<uint64_t>(kQ4SPHeaderBytes) +
                          static_cast<uint64_t>(sl) * static_cast<uint64_t>(kQ4SPSlotStride);
            }

            // Arm A: 1x contiguous Q4SP load via MTLIOCommandQueue.
            const auto tM0 = std::chrono::steady_clock::now();
            uint32_t mtlioDone = 0;
            while (mtlioDone < effExperts) {
                const uint32_t batch = std::min<uint32_t>(ringN, effExperts - mtlioDone);
                id<MTLIOCommandBuffer> cb = [queue commandBuffer];
                if (!cb) break;
                for (uint32_t j = 0; j < batch; ++j) {
                    [cb loadBuffer:ring[j] offset:0 size:kQ4SPSlotStride sourceHandle:spHandle sourceHandleOffset:offs[mtlioDone + j]];
                }
                std::shared_ptr<CompletionFence> fence = attach_fence(cb);
                [cb commit];
                if (!fence->wait_ok()) break;
                mtlioDone += batch;
            }
            const auto tM1 = std::chrono::steady_clock::now();
            const uint64_t mtlioUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tM1 - tM0).count()
            );

            // Arm B: 1x contiguous Q4SP load via F_NOCACHE=1 + F_RDAHEAD=0 concurrent pread.
            std::vector<void *> ringPtrs(ringN, nullptr);
            for (uint32_t j = 0; j < ringN; ++j) {
                ringPtrs[j] = ring[j].contents;
            }
            std::atomic<uint32_t> ncDone{0};
            std::atomic<int32_t> ncErr{0};
            const uint64_t * offsData = offs.data();
            void * const * ringPtrData = ringPtrs.data();
            std::atomic<uint32_t> * ncDonePtr = &ncDone;
            std::atomic<int32_t> * ncErrPtr = &ncErr;
            const auto tN0 = std::chrono::steady_clock::now();
            dispatch_apply(std::min<uint32_t>(ringN, effExperts), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
                for (uint32_t i = static_cast<uint32_t>(w); i < effExperts; i += ringN) {
                    if (ncErrPtr->load(std::memory_order_acquire) != 0) break;
                    if (pread_all_fd(fd, offsData[i], ringPtrData[w], kQ4SPSlotStride) != 0) {
                        int32_t exp0 = 0;
                        (void)ncErrPtr->compare_exchange_strong(exp0, -1, std::memory_order_acq_rel);
                        break;
                    }
                    ncDonePtr->fetch_add(1, std::memory_order_relaxed);
                }
            });
            const auto tN1 = std::chrono::steady_clock::now();
            const uint64_t ncUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tN1 - tN0).count()
            );
            close(fd);

            const uint32_t ncDoneVal = ncDone.load(std::memory_order_relaxed);
            const double mMB = (static_cast<double>(mtlioDone) * static_cast<double>(kQ4SPSlotStride)) / 1e6;
            const double mMbps = (mtlioUs > 0) ? (mMB / (static_cast<double>(mtlioUs) / 1e6)) : 0.0;
            const double nMB = (static_cast<double>(ncDoneVal) * static_cast<double>(kQ4SPSlotStride)) / 1e6;
            const double nMbps = (ncUs > 0) ? (nMB / (static_cast<double>(ncUs) / 1e6)) : 0.0;

            out->experts_done = std::min(mtlioDone, ncDoneVal);
            out->sp_mtlio_elapsed_us = static_cast<uint32_t>(std::min<uint64_t>(mtlioUs, UINT32_MAX));
            out->sp_mtlio_mbps_x10 = static_cast<uint32_t>(mMbps * 10.0 + 0.5);
            out->sp_nocache_elapsed_us = static_cast<uint32_t>(std::min<uint64_t>(ncUs, UINT32_MAX));
            out->sp_nocache_mbps_x10 = static_cast<uint32_t>(nMbps * 10.0 + 0.5);
            out->ok = (mtlioDone == effExperts && ncDoneVal == effExperts && ncErr.load() == 0) ? 1 : 0;
            mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
            return out->ok ? 0 : -6;
        }
    }
#endif
    (void)effExperts;
    (void)effQD;
    mochi_mtlio_snapshot_telemetry(&out->avail_jetsam_mib, &out->phys_footprint_mib, &out->thermal_state);
    return -2;
}

void mochi_mtlio_shutdown(void) {
    llama_moe_set_apple_io_reader(nullptr);
    llama_moe_set_apple_io_batch_reader(nullptr);
    llama_moe_set_apple_io_prefetch(nullptr);
    llama_moe_set_apple_purgeable_ops(nullptr);
    MTLIOState & s = state();
    {
        std::unique_lock<std::mutex> lk(s.mu);
        s.shuttingDown = true;
        s.callsCV.wait(lk, [&]() { return s.activeCalls == 0; });
    }
    mochi_mtlio_drain_prefetch();
    std::vector<id> pendingCbs;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        for (int32_t i = 0; i < kMaxAsyncTickets; ++i) {
            if (s.tickets[i].active) {
                if (!s.tickets[i].bound.empty() && s.tickets[i].bound[0].cb) {
                    pendingCbs.push_back(s.tickets[i].bound[0].cb);
                }
                s.tickets[i] = AsyncTicket{};
            }
        }
    }
    @autoreleasepool {
#if !TARGET_OS_SIMULATOR
        if (@available(iOS 16.0, macOS 13.0, *)) {
            for (id rawCb : pendingCbs) {
                id<MTLIOCommandBuffer> cb = static_cast<id<MTLIOCommandBuffer>>(rawCb);
                // Explicit shutdown sync barrier.
                if (cb) [cb waitUntilCompleted];
            }
        }
#endif
        pendingCbs.clear();
    }
    mochi_mtlio_superpack_close();
    std::lock_guard<std::mutex> lk(s.mu);
    for (auto & kv : s.nocacheFds) {
        if (kv.second >= 0) close(kv.second);
    }
    s.nocacheFds.clear();
    s.nocacheMeta.clear();
    s.handles.clear();
    s.fileSizes.clear();
    s.handleMeta.clear();
    s.prefetchRing.clear();
    s.stagingPool.clear();
    s.slotBusy.clear();
    s.ioQueue = nil;
    s.prefetchQueue = nil;
    s.lowPrefetchQueue = nil;
    s.device = nil;
    s.initialized = false;
    s.shuttingDown = false;
}

}  // extern "C"
