#import "MochiWSGemm.h"
#include "ggml.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace {

constexpr int32_t kGGMLTypeQ4K = 12;
constexpr int32_t kGGMLTypeIQ4XS = 23;
// 128 x 256-byte-aligned bucket tables = ~1.16 MiB shared ring, avoiding in-flight overwrite across a 40-layer pass.
constexpr size_t kBucketSlotStride = (sizeof(MochiQ4WSBucketTable) + 255ULL) & ~255ULL;
constexpr size_t kBucketRingSlots = 128;
constexpr size_t kBucketRingBytes = kBucketSlotStride * kBucketRingSlots;
constexpr uint32_t kMaxWavesPerCB = static_cast<uint32_t>(kBucketRingSlots / 3); // 42 waves/CB guard matching 3 dispatches/wave.

struct WSGemmState {
    std::mutex mu;
    bool initialized = false;
    bool ready = false;
    bool ep2PostInitialized = false;
    bool ep2PostReady = false;
    bool ep2RawReady = false;
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> ep2PostLib = nil;
    id<MTLComputePipelineState> psoIQ4XS = nil;
    id<MTLComputePipelineState> psoQ4K = nil;
    id<MTLComputePipelineState> psoSwiGLU = nil;
    id<MTLComputePipelineState> psoReduce = nil;
    id<MTLComputePipelineState> psoSwiGLUInplace = nil;
    id<MTLComputePipelineState> psoReduceVec4 = nil;
    id<MTLComputePipelineState> psoDecodeAct = nil;
    id<MTLComputePipelineState> psoReduceQ8 = nil;
    id<MTLComputePipelineState> psoReduceF16 = nil;
    id<MTLComputePipelineState> psoPackQ8F32 = nil;
    id<MTLComputePipelineState> psoPackF16F32 = nil;
    id<MTLComputePipelineState> psoGuSwiGLU = nil;
    id<MTLBuffer> bucketRing = nil;
    std::atomic<uint32_t> ringCursor{0};
    std::atomic<uint64_t> dispatchCount{0};
};

struct EP2ExecCtx {
    std::mutex mu;
    id<MTLCommandQueue> cmdQ = nil;
    id resSet = nil; // id<MTLResidencySet> on iOS 18+ / macOS 15+
    std::vector<id<MTLBuffer>> resSlabs;
    bool resSetDirty = false;
    bool resSetAttached = false;
    id<MTLBuffer> ep2BucketRing = nil; // Private untracked ring isolating EP=2 from ggml-metal/s.bucketRing.
    uint32_t ep2RingCursor = 0U;
    id<MTLBuffer> xBuf = nil;
    id<MTLBuffer> gateBuf = nil;
    id<MTLBuffer> upBuf = nil;
    id<MTLBuffer> midBuf = nil;
    id<MTLBuffer> downBuf = nil;
    id<MTLBuffer> yBuf = nil;
    id<MTLBuffer> xRawBuf[2] = { nil, nil };
    id<MTLBuffer> txBuf[2] = { nil, nil };
    id<MTLBuffer> errFlagBuf = nil;
    size_t xCap = 0;
    size_t gateCap = 0;
    size_t upCap = 0;
    size_t midCap = 0;
    size_t downCap = 0;
    size_t yCap = 0;
    size_t xRawCap[2] = { 0, 0 };
    size_t txCap[2] = { 0, 0 };
    size_t errFlagCap = 0;
    uint32_t ioPing = 0U;
};

WSGemmState & ws_state() {
    static WSGemmState s;
    return s;
}

EP2ExecCtx & ep2_exec_ctx() {
    static EP2ExecCtx c;
    return c;
}

// Used exclusively for EP2ExecCtx private scratch buffers synchronized via explicit memory barriers.
bool ensure_shared_buf(
    id<MTLDevice> dev,
    id<MTLBuffer> __strong & buf,
    size_t & cap,
    size_t need,
    bool * out_reallocated = nullptr
) {
    if (need == 0) need = 16;
    if (buf && cap >= need) return true;
    const size_t allocBytes = (need + 4095ULL) & ~4095ULL;
    const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> next = [dev newBufferWithLength:allocBytes options:opts];
    if (!next) return false;
    buf = next;
    cap = allocBytes;
    if (out_reallocated) *out_reallocated = true;
    return true;
}

void detach_and_clear_residency_locked(EP2ExecCtx & c) {
    c.resSetDirty = false;
    if (c.resSet) {
        if (@available(iOS 18.0, macOS 15.0, *)) {
            id<MTLResidencySet> rs = static_cast<id<MTLResidencySet>>(c.resSet);
            if (c.cmdQ && c.resSetAttached) {
                [c.cmdQ removeResidencySet:rs];
            }
            [rs endResidency];
            [rs removeAllAllocations];
            [rs commit];
        }
        c.resSet = nil;
    }
    c.resSetAttached = false;
    c.resSlabs.clear();
}

void sync_residency_locked(id<MTLDevice> dev, EP2ExecCtx & c) {
    if (!dev || !c.cmdQ) return;
    if (@available(iOS 18.0, macOS 15.0, *)) {
        const bool hasAny = !c.resSlabs.empty() || c.xBuf || c.gateBuf || c.upBuf ||
                            c.midBuf || c.downBuf || c.yBuf || c.ep2BucketRing ||
                            c.xRawBuf[0] || c.xRawBuf[1] || c.txBuf[0] || c.txBuf[1] ||
                            c.errFlagBuf;
        if (!hasAny) {
            detach_and_clear_residency_locked(c);
            return;
        }
        if (!c.resSetDirty && c.resSet) return;
        if (!c.resSet) {
            MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
            desc.label = @"mochi.ep2.residency";
            desc.initialCapacity = static_cast<NSUInteger>(MOCHI_Q4_WS_MAX_SLABS + 16U);
            NSError * err = nil;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:desc error:&err];
            if (!rs || err != nil) {
                c.resSetDirty = false;
                return;
            }
            c.resSet = rs;
        }
        id<MTLResidencySet> rs = static_cast<id<MTLResidencySet>>(c.resSet);
        [rs removeAllAllocations];
        for (id<MTLBuffer> sb : c.resSlabs) {
            if (sb) [rs addAllocation:sb];
        }
        id<MTLBuffer> scratch[12] = {
            c.xBuf, c.gateBuf, c.upBuf, c.midBuf, c.downBuf, c.yBuf, c.ep2BucketRing,
            c.xRawBuf[0], c.xRawBuf[1], c.txBuf[0], c.txBuf[1], c.errFlagBuf
        };
        for (id<MTLBuffer> b : scratch) {
            if (b) [rs addAllocation:b];
        }
        [rs commit];
        [rs requestResidency];
        if (!c.resSetAttached) {
            [c.cmdQ addResidencySet:rs];
            c.resSetAttached = true;
        }
        c.resSetDirty = false;
    } else {
        c.resSetDirty = false;
    }
}

bool mul_add_u64_ok(uint64_t a, uint64_t b, uint64_t add, uint64_t * out) {
    if (b != 0ULL && a > (std::numeric_limits<uint64_t>::max() / b)) return false;
    const uint64_t p = a * b;
    if (add > (std::numeric_limits<uint64_t>::max() - p)) return false;
    *out = p + add;
    return true;
}

id<MTLBuffer> resolve_loc_buf(
    uint32_t buf_id,
    id<MTLBuffer> src0_fb,
    id<MTLBuffer> stg_buf,
    id<MTLBuffer> t2_buf,
    void * const * t1_bufs
) {
    if (buf_id == 0U) return src0_fb;
    if (buf_id == 1U) return stg_buf;
    if (buf_id == 2U) return t2_buf;
    if (buf_id >= 3U && buf_id < 3U + MOCHI_Q4_WS_T1_BUFS && t1_bufs) {
        return (__bridge id<MTLBuffer>)t1_bufs[buf_id - 3U];
    }
    return nil;
}

}  // namespace

extern "C" {

int32_t mochi_q4_ws_init(void * mtl_device_ptr) {
    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.initialized) {
        return s.ready ? 0 : -1;
    }
    id<MTLDevice> dev = mtl_device_ptr ? (__bridge id<MTLDevice>)mtl_device_ptr : MTLCreateSystemDefaultDevice();
    if (!dev) return -1;

    @autoreleasepool {
        NSError * err = nil;
        id<MTLLibrary> lib = nil;
        const char * envLibPath = std::getenv("MOCHI_WS_METALLIB_PATH");
        if (envLibPath && envLibPath[0] != '\0') {
            NSString * nsPath = [NSString stringWithUTF8String:envLibPath];
            if (nsPath) {
                NSURL * envURL = [NSURL fileURLWithPath:nsPath];
                lib = [dev newLibraryWithURL:envURL error:&err];
            }
        }
        if (!lib) {
            err = nil;
            NSURL * metallibURL = [[NSBundle mainBundle] URLForResource:@"ws_q4_gemm" withExtension:@"metallib"];
            if (metallibURL) {
                lib = [dev newLibraryWithURL:metallibURL error:&err];
            }
        }
        if (!lib) {
            err = nil;
            NSURL * srcURL = [[NSBundle mainBundle] URLForResource:@"ws_q4_gemm" withExtension:@"metal"];
            if (srcURL) {
                NSString * src = [NSString stringWithContentsOfURL:srcURL encoding:NSUTF8StringEncoding error:&err];
                if (src) {
                    MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
                    if (@available(iOS 18.0, macOS 15.0, *)) {
                        opts.mathMode = MTLMathModeFast;
                    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
                    }
                    lib = [dev newLibraryWithSource:src options:opts error:&err];
                }
            }
        }
        if (!lib) {
            s.initialized = true;
            s.ready = false;
            return -2;
        }

        id<MTLFunction> fnIQ4XS = [lib newFunctionWithName:@"kernel_mul_mm_id_iq4_xs_ws_f32"];
        id<MTLFunction> fnQ4K = [lib newFunctionWithName:@"kernel_mul_mm_id_q4_k_ws_f32"];
        if (!fnIQ4XS || !fnQ4K) {
            s.initialized = true;
            s.ready = false;
            return -3;
        }

        id<MTLComputePipelineState> psoIQ4XS = [dev newComputePipelineStateWithFunction:fnIQ4XS error:&err];
        err = nil;
        id<MTLComputePipelineState> psoQ4K = [dev newComputePipelineStateWithFunction:fnQ4K error:&err];
        id<MTLBuffer> ring = [dev newBufferWithLength:kBucketRingBytes options:MTLResourceStorageModeShared];
        if (!psoIQ4XS || !psoQ4K || !ring) {
            s.initialized = true;
            s.ready = false;
            return -4;
        }

        s.dev = dev;
        s.lib = lib;
        s.psoIQ4XS = psoIQ4XS;
        s.psoQ4K = psoQ4K;
        s.bucketRing = ring;
        s.initialized = true;
        s.ready = true;
    }
    return 0;
}

void mochi_q4_ws_shutdown(void) {
    {
        EP2ExecCtx & c = ep2_exec_ctx();
        std::lock_guard<std::mutex> lk(c.mu);
        detach_and_clear_residency_locked(c);
        c.ep2BucketRing = nil;
        c.ep2RingCursor = 0U;
        c.cmdQ = nil;
        c.xBuf = nil;
        c.gateBuf = nil;
        c.upBuf = nil;
        c.midBuf = nil;
        c.downBuf = nil;
        c.yBuf = nil;
        c.xRawBuf[0] = nil;
        c.xRawBuf[1] = nil;
        c.txBuf[0] = nil;
        c.txBuf[1] = nil;
        c.errFlagBuf = nil;
        c.xCap = 0;
        c.gateCap = 0;
        c.upCap = 0;
        c.midCap = 0;
        c.downCap = 0;
        c.yCap = 0;
        c.xRawCap[0] = 0;
        c.xRawCap[1] = 0;
        c.txCap[0] = 0;
        c.txCap[1] = 0;
        c.errFlagCap = 0;
        c.ioPing = 0U;
    }
    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.bucketRing = nil;
    s.psoIQ4XS = nil;
    s.psoQ4K = nil;
    s.psoSwiGLU = nil;
    s.psoReduce = nil;
    s.psoSwiGLUInplace = nil;
    s.psoReduceVec4 = nil;
    s.psoDecodeAct = nil;
    s.psoReduceQ8 = nil;
    s.psoReduceF16 = nil;
    s.psoPackQ8F32 = nil;
    s.psoPackF16F32 = nil;
    s.psoGuSwiGLU = nil;
    s.lib = nil;
    s.ep2PostLib = nil;
    s.dev = nil;
    s.initialized = false;
    s.ready = false;
    s.ep2PostInitialized = false;
    s.ep2PostReady = false;
    s.ep2RawReady = false;
}

int32_t mochi_q4_ws_is_ready(void) {
    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.ready ? 1 : 0;
}

uint64_t mochi_q4_ws_dispatch_count(void) {
    return ws_state().dispatchCount.load(std::memory_order_relaxed);
}

void mochi_q4_ws_reset_dispatch_count(void) {
    ws_state().dispatchCount.store(0ULL, std::memory_order_relaxed);
}

int32_t mochi_q4_ws_encode(
    void * mtl_encoder_ptr,
    int32_t src0_type,
    const MochiQ4WSKargs * args,
    void * src0_fb_buf, size_t src0_fb_off,
    void * src1_buf, size_t src1_off,
    const void * ids_host_ptr,
    void * dst_buf, size_t dst_off,
    const MochiQ4ExpLoc * locs,
    void * stg_buf,
    void * t2_buf,
    void * const * t1_bufs,
    int32_t has_src3
) {
    // Fail-closed: never drop fused op->src[3] scale/bias.
    if (has_src3 != 0) return 0;
    if (!mtl_encoder_ptr || !args || !src0_fb_buf || !src1_buf || !ids_host_ptr || !dst_buf) return 0;
    if (src0_type != kGGMLTypeIQ4XS && src0_type != kGGMLTypeQ4K) return 0;
    if (args->ne00 <= 0 || (args->ne00 % MOCHI_Q4_WS_QK_K) != 0 ||
        args->ne01 <= 0 || args->ne02 <= 0 ||
        args->ne11 <= 0 ||
        args->ne20 <= 0 || args->ne20 > MOCHI_Q4_WS_MAX_PAIRS ||
        args->ne21 <= 0 || args->ne21 > MOCHI_Q4_WS_MAX_TOK ||
        args->nb01 == 0 || args->nb02 == 0 || args->nb21 < (uint64_t)args->ne20 * 4ULL ||
        args->dst_nb1 < (uint64_t)args->ne01 * sizeof(float) ||
        args->dst_nb2 < (uint64_t)args->ne20 * args->dst_nb1) {
        return 0;
    }

    // Support contiguous cache banks (ne02 > 256, locs == nullptr) via compact active-slot remap into buf_id 0.
    MochiQ4WSKargs eff_args = *args;
    MochiQ4ExpLoc compact_locs[256]{};
    int32_t compact_ids[MOCHI_Q4_WS_MAX_TOK * MOCHI_Q4_WS_MAX_PAIRS]{};
    const MochiQ4ExpLoc * eff_locs = locs;
    const void * eff_ids_ptr = ids_host_ptr;
    if (!locs || args->ne02 > 256) {
        if (locs != nullptr) return 0; // explicit locs only valid when ne02 <= 256
        int32_t orig_slots[256];
        int32_t n_compact = 0;
        const uint8_t * raw_ids = static_cast<const uint8_t *>(ids_host_ptr);
        for (int32_t tok = 0; tok < args->ne21; ++tok) {
            const uint8_t * row = raw_ids + static_cast<uint64_t>(tok) * args->nb21;
            for (int32_t k = 0; k < args->ne20; ++k) {
                int32_t slot_id = -1;
                std::memcpy(&slot_id, row + static_cast<uint64_t>(k) * 4ULL, sizeof(slot_id));
                if (slot_id < 0 || slot_id >= args->ne02) return 0; // fail-closed on invalid slot
                int32_t cid = -1;
                for (int32_t j = 0; j < n_compact; ++j) {
                    if (orig_slots[j] == slot_id) { cid = j; break; }
                }
                if (cid < 0) {
                    if (n_compact >= 256) return 0;
                    const uint64_t off64 = static_cast<uint64_t>(slot_id) * args->nb02;
                    if (off64 > std::numeric_limits<uint32_t>::max()) return 0;
                    cid = n_compact++;
                    orig_slots[cid] = slot_id;
                    compact_locs[cid].byte_off = static_cast<uint32_t>(off64);
                    compact_locs[cid].buf_id = 0U;
                }
                compact_ids[tok * args->ne20 + k] = cid;
            }
        }
        if (n_compact == 0) return 0;
        eff_args.ne02 = n_compact;
        eff_args.nb21 = static_cast<uint64_t>(args->ne20) * 4ULL;
        eff_locs = compact_locs;
        eff_ids_ptr = compact_ids;
    }

    // ws_q4_gemm.metal requires 16-byte aligned activation/Q4_K rows and 4-byte aligned IQ4_XS/dst rows.
    const uint64_t src0_align_mask = (src0_type == kGGMLTypeQ4K) ? 15ULL : 3ULL;
    if ((src0_fb_off & src0_align_mask) != 0ULL || (args->nb01 & src0_align_mask) != 0ULL || (args->nb02 & src0_align_mask) != 0ULL ||
        (src1_off & 15ULL) != 0ULL || (args->nb11 & 15ULL) != 0ULL || (args->nb12 & 15ULL) != 0ULL ||
        (dst_off & 3ULL) != 0ULL || (args->dst_nb1 & 3ULL) != 0ULL || (args->dst_nb2 & 3ULL) != 0ULL) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_ptr;
    id<MTLBuffer> bSrc0FB = (__bridge id<MTLBuffer>)src0_fb_buf;
    id<MTLBuffer> bSrc1 = (__bridge id<MTLBuffer>)src1_buf;
    id<MTLBuffer> bDst = (__bridge id<MTLBuffer>)dst_buf;
    id<MTLBuffer> bStg = (__bridge id<MTLBuffer>)stg_buf;
    id<MTLBuffer> bT2 = (__bridge id<MTLBuffer>)t2_buf;

    // Validate src1 & dst buffer extents before encoding.
    const uint64_t src1_need = static_cast<uint64_t>(args->ne21 - 1) * args->nb12 +
                               static_cast<uint64_t>(args->ne11 - 1) * args->nb11 +
                               static_cast<uint64_t>(args->ne00) * sizeof(float);
    const uint64_t dst_need = static_cast<uint64_t>(args->ne21 - 1) * args->dst_nb2 +
                              static_cast<uint64_t>(args->ne20 - 1) * args->dst_nb1 +
                              static_cast<uint64_t>(args->ne01) * sizeof(float);
    if (src1_off > bSrc1.length || src1_need > bSrc1.length - src1_off) return 0;
    if (dst_off > bDst.length || dst_need > bDst.length - dst_off) return 0;

    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> ring = nil;
    {
        WSGemmState & s = ws_state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.ready || !s.bucketRing) return 0;
        pso = (src0_type == kGGMLTypeIQ4XS) ? s.psoIQ4XS : s.psoQ4K;
        ring = s.bucketRing;
    }

    const uint32_t slot = ws_state().ringCursor.fetch_add(1U, std::memory_order_relaxed) % kBucketRingSlots;
    const size_t tbl_off = static_cast<size_t>(slot) * kBucketSlotStride;
    MochiQ4WSBucketTable * tbl = reinterpret_cast<MochiQ4WSBucketTable *>(
        static_cast<uint8_t *>(ring.contents) + tbl_off
    );

    int32_t has_invalid = 0;
    if (!mochi_q4_ws_pack_buckets(
            static_cast<const uint8_t *>(eff_ids_ptr),
            eff_args.ne02, eff_args.ne20, eff_args.ne21, 4ULL, eff_args.nb21,
            tbl, &has_invalid)) {
        return 0;
    }
    // Fail-closed on invalid expert IDs so stock kernel cleanly zeroes invalid dst slots.
    if (has_invalid || tbl->overflow != 0 || tbl->n_unique == 0 || tbl->n_unique > MOCHI_Q4_WS_MAX_BUCKETS) {
        return 0;
    }

    // Strict per-expert bounds & backing-buffer check for every active bucket.
    const uint64_t exp_bytes = static_cast<uint64_t>(eff_args.ne01) * eff_args.nb01;
    for (uint32_t bi = 0; bi < tbl->n_unique; ++bi) {
        const int32_t eid = tbl->buckets[bi].expert_id;
        if (eid < 0 || eid >= eff_args.ne02) return 0;
        const MochiQ4ExpLoc & loc = eff_locs[eid];
        if (loc.buf_id >= 3U + MOCHI_Q4_WS_T1_BUFS) return 0;
        id<MTLBuffer> backing = resolve_loc_buf(loc.buf_id, bSrc0FB, bStg, bT2, t1_bufs);
        if (!backing) return 0;
        const uint64_t base_off = (loc.buf_id == 0U) ? static_cast<uint64_t>(src0_fb_off) : 0ULL;
        const uint64_t eff_off = base_off + static_cast<uint64_t>(loc.byte_off);
        if (eff_off > backing.length || exp_bytes > backing.length - eff_off) return 0;
    }

    // Bind all 24 slots per ws_q4_gemm.metal contract (#6).
    id<MTLBuffer> dummy = bSrc0FB;
    [enc setComputePipelineState:pso];
    [enc setBytes:&eff_args length:sizeof(eff_args) atIndex:0];
    [enc setBuffer:bSrc0FB offset:src0_fb_off atIndex:1];
    [enc setBuffer:bSrc1 offset:src1_off atIndex:2];
    [enc setBuffer:ring offset:tbl_off atIndex:3];
    [enc setBuffer:bDst offset:dst_off atIndex:4];
    [enc setBytes:eff_locs length:static_cast<size_t>(eff_args.ne02) * sizeof(MochiQ4ExpLoc) atIndex:5];
    [enc setBuffer:(bStg ? bStg : dummy) offset:0 atIndex:6];
    for (int i = 0; i < MOCHI_Q4_WS_T1_BUFS; ++i) {
        id<MTLBuffer> tb = (t1_bufs && t1_bufs[i]) ? (__bridge id<MTLBuffer>)t1_bufs[i] : dummy;
        [enc setBuffer:tb offset:0 atIndex:static_cast<NSUInteger>(7 + i)];
    }
    [enc setBuffer:(bT2 ? bT2 : dummy) offset:0 atIndex:23];

    const NSUInteger gx = static_cast<NSUInteger>((eff_args.ne01 + 7) / 8);
    const NSUInteger gy = static_cast<NSUInteger>(tbl->n_unique);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    ws_state().dispatchCount.fetch_add(1ULL, std::memory_order_relaxed);
    return 1;
}

int32_t mochi_q4_ws_encode_ggml(
    void * mtl_encoder_ptr,
    const struct ggml_tensor * op,
    void * src0_fb_buf, size_t src0_fb_off,
    void * src1_buf,    size_t src1_off,
    const void * ids_host_ptr,
    void * dst_buf,     size_t dst_off,
    int32_t has_src3
) {
    if (!op || !op->src[0] || !op->src[1] || !op->src[2]) return 0;
    if (op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || op->src[2]->type != GGML_TYPE_I32) {
        return 0;
    }
    if (op->src[0]->ne[3] != 1 || op->src[1]->ne[3] != 1) return 0;
    if (op->src[2]->nb[0] != sizeof(int32_t)) return 0;
    MochiQ4WSKargs args{};
    args.ne00 = static_cast<int32_t>(op->src[0]->ne[0]);
    args.ne01 = static_cast<int32_t>(op->src[0]->ne[1]);
    args.ne02 = static_cast<int32_t>(op->src[0]->ne[2]);
    args.nb01 = static_cast<uint64_t>(op->src[0]->nb[1]);
    args.nb02 = static_cast<uint64_t>(op->src[0]->nb[2]);
    args.ne11 = static_cast<int32_t>(op->src[1]->ne[1]);
    args.nb11 = static_cast<uint64_t>(op->src[1]->nb[1]);
    args.nb12 = static_cast<uint64_t>(op->src[1]->nb[2]);
    args.ne20 = static_cast<int32_t>(op->src[2]->ne[0]);
    args.ne21 = static_cast<int32_t>(op->src[2]->ne[1]);
    args.nb21 = static_cast<uint64_t>(op->src[2]->nb[1]);
    args.dst_nb1 = static_cast<uint64_t>(op->nb[1]);
    args.dst_nb2 = static_cast<uint64_t>(op->nb[2]);
    return mochi_q4_ws_encode(
        mtl_encoder_ptr,
        static_cast<int32_t>(op->src[0]->type),
        &args,
        src0_fb_buf, src0_fb_off,
        src1_buf, src1_off,
        ids_host_ptr,
        dst_buf, dst_off,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        has_src3
    );
}

int32_t mochi_q4_ep2_post_init(void * mtl_device_ptr) {
    id<MTLDevice> dev = nil;
    {
        WSGemmState & s = ws_state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.ep2PostInitialized) {
            return s.ep2PostReady ? 0 : -1;
        }
        dev = mtl_device_ptr ? (__bridge id<MTLDevice>)mtl_device_ptr : s.dev;
    }
    if (!dev) {
        dev = MTLCreateSystemDefaultDevice();
    }
    if (!dev) return -1;

    if (!mochi_q4_ws_is_ready()) {
        (void)mochi_q4_ws_init((__bridge void *)dev);
    }

    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.ep2PostInitialized) {
        return s.ep2PostReady ? 0 : -1;
    }

    @autoreleasepool {
        NSError * err = nil;
        id<MTLLibrary> lib = nil;
        const char * envLibPath = std::getenv("MOCHI_EP2_POST_METALLIB_PATH");
        if (envLibPath && envLibPath[0] != '\0') {
            NSString * nsPath = [NSString stringWithUTF8String:envLibPath];
            if (nsPath) {
                lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:nsPath] error:&err];
            }
        }
        if (!lib) {
            err = nil;
            NSURL * metallibURL = [[NSBundle mainBundle] URLForResource:@"ep2_q4_post" withExtension:@"metallib"];
            if (metallibURL) {
                lib = [dev newLibraryWithURL:metallibURL error:&err];
            }
        }
        if (!lib) {
            err = nil;
            NSURL * srcURL = [[NSBundle mainBundle] URLForResource:@"ep2_q4_post" withExtension:@"metal"];
            if (srcURL) {
                NSString * src = [NSString stringWithContentsOfURL:srcURL encoding:NSUTF8StringEncoding error:&err];
                if (src) {
                    MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
                    if (@available(iOS 18.0, macOS 15.0, *)) {
                        opts.mathMode = MTLMathModeSafe;
                    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
                    }
                    lib = [dev newLibraryWithSource:src options:opts error:&err];
                }
            }
        }
        if (!lib) {
            s.ep2PostInitialized = true;
            s.ep2PostReady = false;
            return -2;
        }

        id<MTLFunction> fnSwiGLU = [lib newFunctionWithName:@"kernel_q4_swiglu_clamp_f32"];
        id<MTLFunction> fnReduce = [lib newFunctionWithName:@"kernel_q4_weighted_reduce_f32"];
        if (!fnSwiGLU || !fnReduce) {
            s.ep2PostInitialized = true;
            s.ep2PostReady = false;
            return -3;
        }

        err = nil;
        id<MTLComputePipelineState> psoSwiGLU = [dev newComputePipelineStateWithFunction:fnSwiGLU error:&err];
        err = nil;
        id<MTLComputePipelineState> psoReduce = [dev newComputePipelineStateWithFunction:fnReduce error:&err];
        if (!psoSwiGLU || !psoReduce) {
            s.ep2PostInitialized = true;
            s.ep2PostReady = false;
            return -4;
        }

        auto try_make_pso = [&](NSString * fnName) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:fnName];
            if (!fn) return nil;
            NSError * perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            return pso;
        };
        s.psoSwiGLUInplace = try_make_pso(@"kernel_q4_swiglu_clamp_inplace_f32");
        s.psoReduceVec4 = try_make_pso(@"kernel_q4_weighted_reduce_vec4_f32");
        s.psoDecodeAct = try_make_pso(@"kernel_q4_ep2_decode_act");
        s.psoReduceQ8 = try_make_pso(@"kernel_q4_ep2_reduce_q8_0");
        s.psoReduceF16 = try_make_pso(@"kernel_q4_ep2_reduce_f16");
        s.psoPackQ8F32 = try_make_pso(@"kernel_q4_ep2_pack_q8_0_f32");
        s.psoPackF16F32 = try_make_pso(@"kernel_q4_ep2_pack_f16_f32");
        s.psoGuSwiGLU = try_make_pso(@"kernel_q4_ep2_gu_swiglu_f32");
        s.ep2RawReady = (s.psoReduceVec4 != nil && s.psoDecodeAct != nil &&
                         s.psoReduceQ8 != nil && s.psoReduceF16 != nil &&
                         s.psoPackQ8F32 != nil && s.psoPackF16F32 != nil &&
                         s.psoGuSwiGLU != nil);

        if (!s.dev) s.dev = dev;
        s.ep2PostLib = lib;
        s.psoSwiGLU = psoSwiGLU;
        s.psoReduce = psoReduce;
        s.ep2PostInitialized = true;
        s.ep2PostReady = true;
    }
    return 0;
}

int32_t mochi_q4_ep2_post_is_ready(void) {
    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.ep2PostReady ? 1 : 0;
}

int32_t mochi_q4_ep2_raw_is_ready(void) {
    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    return (s.ready && s.psoQ4K != nil && s.ep2RawReady) ? 1 : 0;
}

// Wave 6 additive ABI (add matching prototype to MochiWSGemm.h on integration).
int32_t mochi_q4_ep2_set_residency_slabs(void * const * slab_bufs, uint32_t n_slabs);

int32_t mochi_q4_ep2_set_residency_slabs(void * const * slab_bufs, uint32_t n_slabs) {
    if (n_slabs > MOCHI_Q4_WS_MAX_SLABS) return -1;
    if (n_slabs > 0U && !slab_bufs) return -1;
    for (uint32_t i = 0U; i < n_slabs; ++i) {
        if (!slab_bufs[i]) return -1;
    }

    // Lock order strictly matches mochi_q4_ep2_exec_layer_gpu (ws_state().mu -> release -> ctx.mu).
    id<MTLDevice> dev = nil;
    if (n_slabs > 0U) {
        WSGemmState & s = ws_state();
        std::lock_guard<std::mutex> lk(s.mu);
        dev = s.dev;
    }
    if (n_slabs > 0U && !dev) {
        dev = MTLCreateSystemDefaultDevice();
    }

    EP2ExecCtx & ctx = ep2_exec_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);
    @autoreleasepool {
        if (n_slabs == 0U) {
            detach_and_clear_residency_locked(ctx);
            return 0;
        }
        if (!dev) return -2;
        if (!ctx.cmdQ) {
            ctx.cmdQ = [dev newCommandQueue];
            if (!ctx.cmdQ) return -2;
        }
        ctx.resSlabs.clear();
        ctx.resSlabs.reserve(n_slabs);
        for (uint32_t i = 0U; i < n_slabs; ++i) {
            ctx.resSlabs.push_back((__bridge id<MTLBuffer>)slab_bufs[i]);
        }
        ctx.resSetDirty = true;
        sync_residency_locked(dev, ctx);
    }
    return 0;
}

static int32_t validate_and_encode_ws_table(
    void * mtl_encoder_ptr,
    int32_t src0_type,
    const MochiQ4WSKargs * args,
    void * src0_fb_buf, size_t src0_fb_off,
    void * src1_buf, size_t src1_off,
    const MochiQ4WSBucketTable * prebuilt_tbl,
    void * dst_buf, size_t dst_off,
    const MochiQ4ExpLoc * locs,
    void * stg_buf,
    void * t2_buf,
    void * const * t1_bufs,
    int32_t has_src3,
    id<MTLBuffer> ring_override,
    size_t tbl_off_override,
    bool copy_tbl,
    id<MTLComputePipelineState> pso_override = nil
) {
    if (has_src3 != 0) return 0;
    if (!mtl_encoder_ptr || !args || !prebuilt_tbl || !src0_fb_buf || !src1_buf || !dst_buf || !locs) {
        return 0;
    }
    if (src0_type != kGGMLTypeIQ4XS && src0_type != kGGMLTypeQ4K) return 0;
    if (args->ne00 <= 0 || (args->ne00 % MOCHI_Q4_WS_QK_K) != 0 ||
        args->ne01 <= 0 || args->ne02 <= 0 || args->ne02 > 256 ||
        args->ne11 <= 0 ||
        args->ne20 <= 0 || args->ne20 > MOCHI_Q4_WS_MAX_PAIRS ||
        args->ne21 <= 0 || args->ne21 > MOCHI_Q4_WS_MAX_TOK ||
        args->nb01 == 0 || args->nb02 == 0 ||
        args->dst_nb1 < static_cast<uint64_t>(args->ne01) * sizeof(float) ||
        args->dst_nb2 < static_cast<uint64_t>(args->ne20) * args->dst_nb1) {
        return 0;
    }
    if (prebuilt_tbl->overflow != 0 ||
        prebuilt_tbl->n_unique == 0 ||
        prebuilt_tbl->n_unique > MOCHI_Q4_WS_MAX_BUCKETS) {
        return 0;
    }

    const uint64_t src0_align_mask = (src0_type == kGGMLTypeQ4K) ? 15ULL : 3ULL;
    if ((src0_fb_off & src0_align_mask) != 0ULL || (args->nb01 & src0_align_mask) != 0ULL || (args->nb02 & src0_align_mask) != 0ULL ||
        (src1_off & 15ULL) != 0ULL || (args->nb11 & 15ULL) != 0ULL || (args->nb12 & 15ULL) != 0ULL ||
        (dst_off & 3ULL) != 0ULL || (args->dst_nb1 & 3ULL) != 0ULL || (args->dst_nb2 & 3ULL) != 0ULL) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_encoder_ptr;
    id<MTLBuffer> bSrc0FB = (__bridge id<MTLBuffer>)src0_fb_buf;
    id<MTLBuffer> bSrc1 = (__bridge id<MTLBuffer>)src1_buf;
    id<MTLBuffer> bDst = (__bridge id<MTLBuffer>)dst_buf;
    id<MTLBuffer> bStg = (__bridge id<MTLBuffer>)stg_buf;
    id<MTLBuffer> bT2 = (__bridge id<MTLBuffer>)t2_buf;

    uint64_t s1_a = 0, s1_b = 0, src1_need = 0;
    if (!mul_add_u64_ok(static_cast<uint64_t>(args->ne21 - 1), args->nb12, 0ULL, &s1_a) ||
        !mul_add_u64_ok(static_cast<uint64_t>(args->ne11 - 1), args->nb11, s1_a, &s1_b) ||
        !mul_add_u64_ok(static_cast<uint64_t>(args->ne00), sizeof(float), s1_b, &src1_need)) {
        return 0;
    }
    uint64_t d_a = 0, d_b = 0, dst_need = 0;
    if (!mul_add_u64_ok(static_cast<uint64_t>(args->ne21 - 1), args->dst_nb2, 0ULL, &d_a) ||
        !mul_add_u64_ok(static_cast<uint64_t>(args->ne20 - 1), args->dst_nb1, d_a, &d_b) ||
        !mul_add_u64_ok(static_cast<uint64_t>(args->ne01), sizeof(float), d_b, &dst_need)) {
        return 0;
    }
    if (src1_off > bSrc1.length || src1_need > bSrc1.length - src1_off) return 0;
    if (dst_off > bDst.length || dst_need > bDst.length - dst_off) return 0;

    uint64_t exp_bytes = 0;
    if (!mul_add_u64_ok(static_cast<uint64_t>(args->ne01), args->nb01, 0ULL, &exp_bytes)) return 0;
    for (uint32_t bi = 0; bi < prebuilt_tbl->n_unique; ++bi) {
        const MochiQ4WSBucket & bk = prebuilt_tbl->buckets[bi];
        if (bk.count == 0 || bk.count > MOCHI_Q4_WS_MAX_PAIRS) return 0;
        if (bk.expert_id < 0 || bk.expert_id >= args->ne02) return 0;
        for (uint32_t p = 0; p < bk.count; ++p) {
            const uint32_t tok = bk.pairs[p] >> 4;
            const uint32_t k = bk.pairs[p] & 0xFu;
            if (tok >= static_cast<uint32_t>(args->ne21) || k >= static_cast<uint32_t>(args->ne20)) {
                return 0;
            }
        }
        const MochiQ4ExpLoc & loc = locs[bk.expert_id];
        if (loc.buf_id >= MOCHI_Q4_WS_MAX_SLABS) return 0;
        id<MTLBuffer> backing = resolve_loc_buf(loc.buf_id, bSrc0FB, bStg, bT2, t1_bufs);
        if (!backing) return 0;
        const uint64_t base_off = (loc.buf_id == 0U) ? static_cast<uint64_t>(src0_fb_off) : 0ULL;
        const uint64_t eff_off = base_off + static_cast<uint64_t>(loc.byte_off);
        if ((eff_off & src0_align_mask) != 0ULL) return 0;
        if (eff_off > backing.length || exp_bytes > backing.length - eff_off) return 0;
    }

    id<MTLComputePipelineState> pso = pso_override;
    id<MTLBuffer> ring = ring_override;
    size_t tbl_off = tbl_off_override;
    if (!pso || !ring) {
        WSGemmState & s = ws_state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.ready || (!ring && !s.bucketRing)) return 0;
        if (!pso) pso = (src0_type == kGGMLTypeIQ4XS) ? s.psoIQ4XS : s.psoQ4K;
        if (!ring) ring = s.bucketRing;
    }

    if (ring_override) {
        if (tbl_off > ring.length || sizeof(MochiQ4WSBucketTable) > ring.length - tbl_off) return 0;
    } else {
        const uint32_t slot = ws_state().ringCursor.fetch_add(1U, std::memory_order_relaxed) % kBucketRingSlots;
        tbl_off = static_cast<size_t>(slot) * kBucketSlotStride;
    }
    if (copy_tbl) {
        std::memcpy(static_cast<uint8_t *>(ring.contents) + tbl_off, prebuilt_tbl, sizeof(MochiQ4WSBucketTable));
    }

    id<MTLBuffer> dummy = bSrc0FB;
    [enc setComputePipelineState:pso];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:bSrc0FB offset:src0_fb_off atIndex:1];
    [enc setBuffer:bSrc1 offset:src1_off atIndex:2];
    [enc setBuffer:ring offset:tbl_off atIndex:3];
    [enc setBuffer:bDst offset:dst_off atIndex:4];
    [enc setBytes:locs length:static_cast<size_t>(args->ne02) * sizeof(MochiQ4ExpLoc) atIndex:5];
    [enc setBuffer:(bStg ? bStg : dummy) offset:0 atIndex:6];
    for (int i = 0; i < MOCHI_Q4_WS_T1_BUFS; ++i) {
        id<MTLBuffer> tb = (t1_bufs && t1_bufs[i]) ? (__bridge id<MTLBuffer>)t1_bufs[i] : dummy;
        [enc setBuffer:tb offset:0 atIndex:static_cast<NSUInteger>(7 + i)];
    }
    [enc setBuffer:(bT2 ? bT2 : dummy) offset:0 atIndex:23];

    const NSUInteger gx = static_cast<NSUInteger>((args->ne01 + 7) / 8);
    const NSUInteger gy = static_cast<NSUInteger>(prebuilt_tbl->n_unique);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    ws_state().dispatchCount.fetch_add(1ULL, std::memory_order_relaxed);
    return 1;
}

int32_t mochi_q4_ws_encode_table(
    void * mtl_encoder_ptr,
    int32_t src0_type,
    const MochiQ4WSKargs * args,
    void * src0_fb_buf, size_t src0_fb_off,
    void * src1_buf, size_t src1_off,
    const MochiQ4WSBucketTable * prebuilt_tbl,
    void * dst_buf, size_t dst_off,
    const MochiQ4ExpLoc * locs,
    void * stg_buf,
    void * t2_buf,
    void * const * t1_bufs,
    int32_t has_src3
) {
    return validate_and_encode_ws_table(
        mtl_encoder_ptr, src0_type, args,
        src0_fb_buf, src0_fb_off, src1_buf, src1_off,
        prebuilt_tbl, dst_buf, dst_off, locs, stg_buf, t2_buf, t1_bufs, has_src3,
        nil, 0U, true
    );
}

int32_t mochi_q4_ep2_exec_layer_gpu(
    const MochiQ4EP2LayerDesc * ld,
    void * const * slab_bufs,
    uint32_t n_slabs,
    const MochiQ4ExpLoc * exp_base_locs,
    uint32_t n_tok,
    uint32_t n_pairs,
    const MochiQ4EP2Pair * pairs,
    const float * x_in,
    float * y_out,
    uint32_t * out_gpu_us
) {
    if (out_gpu_us) *out_gpu_us = 0U;
    if (!ld || !slab_bufs || n_slabs == 0U || n_slabs > MOCHI_Q4_WS_MAX_SLABS || !slab_bufs[0] ||
        !exp_base_locs || n_tok == 0U || n_tok > 512U || !x_in || !y_out) {
        return -1;
    }
    if (n_pairs > 0U && !pairs) return -1;
    if (ld->d_model == 0U || ld->d_model > 4096U || (ld->d_model & 255U) != 0U ||
        ld->d_ff == 0U || ld->d_ff > 2048U || (ld->d_ff & 255U) != 0U ||
        ld->n_experts == 0U || ld->n_experts > 256U ||
        !std::isfinite(ld->clamp_f32) || ld->clamp_f32 < 0.0f) {
        return -1;
    }
    const uint64_t min_gu = static_cast<uint64_t>(ld->d_ff) * static_cast<uint64_t>(ld->d_model / 256U) * 136ULL;
    const uint64_t min_dn = static_cast<uint64_t>(ld->d_model) * static_cast<uint64_t>(ld->d_ff / 256U) * 144ULL;
    if (ld->gate_bytes < min_gu || ld->up_bytes < min_gu || ld->down_bytes < min_dn) {
        return -1;
    }
    for (uint32_t i = 0; i < n_pairs; ++i) {
        if (pairs[i].tok_idx >= n_tok ||
            pairs[i].expert_id < 0 ||
            static_cast<uint32_t>(pairs[i].expert_id) >= ld->n_experts ||
            !std::isfinite(pairs[i].weight)) {
            return -1;
        }
        const MochiQ4ExpLoc & base = exp_base_locs[pairs[i].expert_id];
        if (base.buf_id >= n_slabs || !slab_bufs[base.buf_id]) {
            return -1;
        }
        const uint64_t go = static_cast<uint64_t>(base.byte_off) + static_cast<uint64_t>(ld->gate_off);
        const uint64_t uo = static_cast<uint64_t>(base.byte_off) + static_cast<uint64_t>(ld->up_off);
        const uint64_t doff = static_cast<uint64_t>(base.byte_off) + static_cast<uint64_t>(ld->down_off);
        if (go > std::numeric_limits<uint32_t>::max() ||
            uo > std::numeric_limits<uint32_t>::max() ||
            doff > std::numeric_limits<uint32_t>::max()) {
            return -1;
        }
    }

    if (n_pairs == 0U) {
        std::memset(y_out, 0, static_cast<size_t>(n_tok) * static_cast<size_t>(ld->d_model) * sizeof(float));
        return 0;
    }

    if (!mochi_q4_ws_is_ready()) {
        (void)mochi_q4_ws_init(nil);
    }
    if (!mochi_q4_ep2_post_is_ready()) {
        (void)mochi_q4_ep2_post_init(nil);
    }

    id<MTLDevice> dev = nil;
    // Retain all 4 PSOs strongly locally for commandBufferWithUnretainedReferences lifetime safety.
    id<MTLComputePipelineState> psoIQ4XS = nil;
    id<MTLComputePipelineState> psoQ4K = nil;
    id<MTLComputePipelineState> psoSwiGLU = nil;
    id<MTLComputePipelineState> psoReduce = nil;
    {
        WSGemmState & s = ws_state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.ready || !s.ep2PostReady || !s.dev || !s.psoIQ4XS || !s.psoQ4K || !s.psoSwiGLU || !s.psoReduce) {
            return -1;
        }
        dev = s.dev;
        psoIQ4XS = s.psoIQ4XS;
        psoQ4K = s.psoQ4K;
        psoSwiGLU = s.psoSwiGLU;
        psoReduce = s.psoReduce;
    }
    (void)psoIQ4XS;
    (void)psoQ4K;

    void * bSrc0FB = slab_bufs[0];
    void * bStg = (n_slabs > 1U) ? slab_bufs[1] : nullptr;
    void * bT2 = (n_slabs > 2U) ? slab_bufs[2] : nullptr;
    void * t1_ptrs[MOCHI_Q4_WS_T1_BUFS]{};
    for (uint32_t i = 0; i < MOCHI_Q4_WS_T1_BUFS; ++i) {
        t1_ptrs[i] = (n_slabs > 3U + i) ? slab_bufs[3U + i] : nullptr;
    }

    const uint32_t d_model = ld->d_model;
    const uint32_t d_ff = ld->d_ff;
    const uint64_t gate_nb01 = static_cast<uint64_t>(d_model / 256U) * 136ULL;
    const uint64_t down_nb01 = static_cast<uint64_t>(d_ff / 256U) * 144ULL;

    EP2ExecCtx & ctx = ep2_exec_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.cmdQ) {
        ctx.cmdQ = [dev newCommandQueue];
        if (!ctx.cmdQ) return -2;
    }

    double total_gpu_us = 0.0;
    std::vector<uint32_t> tile_pairs;
    std::vector<uint8_t> done;

    @autoreleasepool {
        for (uint32_t t0 = 0U; t0 < n_tok; t0 += MOCHI_Q4_WS_MAX_TOK) {
            const uint32_t tc = ((n_tok - t0) > MOCHI_Q4_WS_MAX_TOK) ? MOCHI_Q4_WS_MAX_TOK : (n_tok - t0);
            tile_pairs.clear();
            for (uint32_t i = 0; i < n_pairs; ++i) {
                if (pairs[i].tok_idx >= t0 && pairs[i].tok_idx < t0 + tc) {
                    tile_pairs.push_back(i);
                }
            }
            if (tile_pairs.empty()) {
                std::memset(
                    y_out + static_cast<size_t>(t0) * d_model,
                    0,
                    static_cast<size_t>(tc) * d_model * sizeof(float)
                );
                continue;
            }

            // Pre-size all EP=2 scratch buffers and commit MTLResidencySet OUTSIDE any open command buffer.
            uint32_t per_tok_cnt[MOCHI_Q4_WS_MAX_TOK]{};
            uint32_t tile_max_ne20 = 0U;
            for (uint32_t ti : tile_pairs) {
                const uint32_t lt = static_cast<uint32_t>(pairs[ti].tok_idx) - t0;
                if (lt < tc && ++per_tok_cnt[lt] > tile_max_ne20) {
                    tile_max_ne20 = per_tok_cnt[lt];
                }
            }
            if (tile_max_ne20 > MOCHI_Q4_WS_MAX_PAIRS) tile_max_ne20 = MOCHI_Q4_WS_MAX_PAIRS;
            if (tile_max_ne20 == 0U) return -3;

            const size_t xBytes = static_cast<size_t>(tc) * d_model * sizeof(float);
            const size_t yBytes = xBytes;
            const size_t maxMidBytes = static_cast<size_t>(tc) * tile_max_ne20 * d_ff * sizeof(float);
            const size_t maxDownBytes = static_cast<size_t>(tc) * tile_max_ne20 * d_model * sizeof(float);
            bool any_realloc = false;
            if (!ctx.ep2BucketRing) {
                const MTLResourceOptions rOpts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
                ctx.ep2BucketRing = [dev newBufferWithLength:kBucketRingBytes options:rOpts];
                if (!ctx.ep2BucketRing) return -2;
                ctx.ep2RingCursor = 0U;
                any_realloc = true;
            }
            if (!ensure_shared_buf(dev, ctx.xBuf, ctx.xCap, xBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.yBuf, ctx.yCap, yBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.gateBuf, ctx.gateCap, maxMidBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.upBuf, ctx.upCap, maxMidBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.midBuf, ctx.midCap, maxMidBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.downBuf, ctx.downCap, maxDownBytes, &any_realloc)) {
                return -2;
            }
            if (any_realloc) ctx.resSetDirty = true;
            sync_residency_locked(dev, ctx);

            std::memcpy(ctx.xBuf.contents, x_in + static_cast<size_t>(t0) * d_model, xBytes);

            done.assign(tile_pairs.size(), 0U);
            size_t remaining = tile_pairs.size();
            uint32_t wave_idx = 0U;
            uint32_t waves_in_cb = 0U;
            ctx.ep2RingCursor = 0U;
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;

            while (remaining > 0U) {
                MochiQ4WSBucketTable tbl{};
                MochiQ4EP2TokReduce tok_meta[MOCHI_Q4_WS_MAX_TOK]{};
                MochiQ4ExpLoc locs_gate[256]{};
                MochiQ4ExpLoc locs_up[256]{};
                MochiQ4ExpLoc locs_down[256]{};
                int32_t open_bkt[256];
                for (int32_t e = 0; e < 256; ++e) open_bkt[e] = -1;
                uint32_t ne20 = 0U;
                size_t placed = 0U;

                for (size_t ti = 0; ti < tile_pairs.size(); ++ti) {
                    if (done[ti]) continue;
                    const MochiQ4EP2Pair & pr = pairs[tile_pairs[ti]];
                    const uint32_t lt = static_cast<uint32_t>(pr.tok_idx) - t0;
                    if (tok_meta[lt].count >= MOCHI_Q4_WS_MAX_PAIRS) continue;

                    const int32_t eid = static_cast<int32_t>(pr.expert_id);
                    int32_t bi = open_bkt[eid];
                    if (bi < 0 || tbl.buckets[bi].count >= MOCHI_Q4_WS_MAX_PAIRS) {
                        if (tbl.n_unique >= MOCHI_Q4_WS_MAX_BUCKETS) continue;
                        bi = static_cast<int32_t>(tbl.n_unique++);
                        tbl.buckets[bi].expert_id = eid;
                        tbl.buckets[bi].count = 0U;
                        open_bkt[eid] = bi;
                        const MochiQ4ExpLoc & base = exp_base_locs[eid];
                        locs_gate[eid] = { base.byte_off + ld->gate_off, base.buf_id };
                        locs_up[eid]   = { base.byte_off + ld->up_off,   base.buf_id };
                        locs_down[eid] = { base.byte_off + ld->down_off, base.buf_id };
                    }
                    const uint32_t local_k = tok_meta[lt].count++;
                    tok_meta[lt].weights[local_k] = pr.weight;
                    if (local_k + 1U > ne20) ne20 = local_k + 1U;
                    MochiQ4WSBucket & bk = tbl.buckets[bi];
                    bk.pairs[bk.count++] = (lt << 4) | local_k;
                    done[ti] = 1U;
                    ++placed;
                }
                if (placed == 0U || ne20 == 0U || tbl.n_unique == 0U) {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    cb = nil;
                    return -3;
                }
                remaining -= placed;

                const size_t midElems = static_cast<size_t>(tc) * ne20 * d_ff;
                const size_t midBytes = midElems * sizeof(float);
                const size_t downBytes = static_cast<size_t>(tc) * ne20 * d_model * sizeof(float);
                // Read-only capacity check: never reallocate buffers or mutate resSet inside an open CB.
                if (!ctx.xBuf || ctx.xCap < xBytes ||
                    !ctx.yBuf || ctx.yCap < yBytes ||
                    !ctx.gateBuf || ctx.gateCap < midBytes ||
                    !ctx.upBuf || ctx.upCap < midBytes ||
                    !ctx.midBuf || ctx.midCap < midBytes ||
                    !ctx.downBuf || ctx.downCap < downBytes ||
                    !ctx.ep2BucketRing || ctx.ep2BucketRing.length < kBucketRingBytes ||
                    ctx.ep2RingCursor >= kBucketRingSlots) {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    cb = nil;
                    return -2;
                }

                MochiQ4WSKargs gu_args{};
                gu_args.ne00 = static_cast<int32_t>(d_model);
                gu_args.ne01 = static_cast<int32_t>(d_ff);
                gu_args.ne02 = static_cast<int32_t>(ld->n_experts);
                gu_args.nb01 = gate_nb01;
                gu_args.nb02 = ld->gate_bytes;
                gu_args.ne11 = 1;
                gu_args.nb11 = static_cast<uint64_t>(d_model) * sizeof(float);
                gu_args.nb12 = static_cast<uint64_t>(d_model) * sizeof(float);
                gu_args.ne20 = static_cast<int32_t>(ne20);
                gu_args.ne21 = static_cast<int32_t>(tc);
                gu_args.nb21 = static_cast<uint64_t>(ne20) * sizeof(int32_t);
                gu_args.dst_nb1 = static_cast<uint64_t>(d_ff) * sizeof(float);
                gu_args.dst_nb2 = static_cast<uint64_t>(ne20) * gu_args.dst_nb1;

                MochiQ4WSKargs dn_args{};
                dn_args.ne00 = static_cast<int32_t>(d_ff);
                dn_args.ne01 = static_cast<int32_t>(d_model);
                dn_args.ne02 = static_cast<int32_t>(ld->n_experts);
                dn_args.nb01 = down_nb01;
                dn_args.nb02 = ld->down_bytes;
                dn_args.ne11 = static_cast<int32_t>(ne20);
                dn_args.nb11 = static_cast<uint64_t>(d_ff) * sizeof(float);
                dn_args.nb12 = static_cast<uint64_t>(ne20) * dn_args.nb11;
                dn_args.ne20 = static_cast<int32_t>(ne20);
                dn_args.ne21 = static_cast<int32_t>(tc);
                dn_args.nb21 = static_cast<uint64_t>(ne20) * sizeof(int32_t);
                dn_args.dst_nb1 = static_cast<uint64_t>(d_model) * sizeof(float);
                dn_args.dst_nb2 = static_cast<uint64_t>(ne20) * dn_args.dst_nb1;

                if (!cb) {
                    cb = [ctx.cmdQ commandBufferWithUnretainedReferences];
                    enc = cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                    if (!cb || !enc) {
                        enc = nil;
                        cb = nil;
                        return -2;
                    }
                    waves_in_cb = 0U;
                    ctx.ep2RingCursor = 0U;
                }

                // Barrier 4: serialize wave w+1 scratch reuse and yBuf accum=1 read after wave w.
                if (waves_in_cb > 0U) {
                    id<MTLResource> r4[5] = { ctx.gateBuf, ctx.upBuf, ctx.midBuf, ctx.downBuf, ctx.yBuf };
                    [enc memoryBarrierWithResources:r4 count:5];
                }

                const size_t tbl_off = static_cast<size_t>(ctx.ep2RingCursor++) * kBucketSlotStride;
                const int32_t ok_g = validate_and_encode_ws_table(
                    (__bridge void *)enc, kGGMLTypeIQ4XS, &gu_args,
                    bSrc0FB, 0, (__bridge void *)ctx.xBuf, 0, &tbl,
                    (__bridge void *)ctx.gateBuf, 0, locs_gate, bStg, bT2, t1_ptrs, 0,
                    ctx.ep2BucketRing, tbl_off, true
                );
                // gate and up share read-only xBuf/tbl_off and write disjoint outputs: no barrier between them.
                const int32_t ok_u = ok_g ? validate_and_encode_ws_table(
                    (__bridge void *)enc, kGGMLTypeIQ4XS, &gu_args,
                    bSrc0FB, 0, (__bridge void *)ctx.xBuf, 0, &tbl,
                    (__bridge void *)ctx.upBuf, 0, locs_up, bStg, bT2, t1_ptrs, 0,
                    ctx.ep2BucketRing, tbl_off, false
                ) : 0;
                if (!ok_g || !ok_u) {
                    [enc endEncoding];
                    enc = nil;
                    cb = nil;
                    return -2;
                }

                // Barrier 1: make gateBuf and upBuf visible to psoSwiGLU.
                id<MTLResource> r1[2] = { ctx.gateBuf, ctx.upBuf };
                [enc memoryBarrierWithResources:r1 count:2];

                MochiQ4EP2SwiGLUArgs sw_args{};
                sw_args.n_elems = static_cast<uint32_t>(midElems);
                sw_args.clamp_f32 = ld->clamp_f32;
                [enc setComputePipelineState:psoSwiGLU];
                [enc setBytes:&sw_args length:sizeof(sw_args) atIndex:0];
                [enc setBuffer:ctx.gateBuf offset:0 atIndex:1];
                [enc setBuffer:ctx.upBuf offset:0 atIndex:2];
                [enc setBuffer:ctx.midBuf offset:0 atIndex:3];
                const NSUInteger sw_groups = static_cast<NSUInteger>((midElems + 255ULL) / 256ULL);
                [enc dispatchThreadgroups:MTLSizeMake(sw_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Barrier 2: make midBuf visible to down Q4_K dispatch.
                id<MTLResource> r2[1] = { ctx.midBuf };
                [enc memoryBarrierWithResources:r2 count:1];

                const int32_t ok_d = validate_and_encode_ws_table(
                    (__bridge void *)enc, kGGMLTypeQ4K, &dn_args,
                    bSrc0FB, 0, (__bridge void *)ctx.midBuf, 0, &tbl,
                    (__bridge void *)ctx.downBuf, 0, locs_down, bStg, bT2, t1_ptrs, 0,
                    ctx.ep2BucketRing, tbl_off, false
                );
                if (!ok_d) {
                    [enc endEncoding];
                    enc = nil;
                    cb = nil;
                    return -2;
                }

                // Barrier 3: make downBuf visible to weighted reduce dispatch.
                id<MTLResource> r3[1] = { ctx.downBuf };
                [enc memoryBarrierWithResources:r3 count:1];

                MochiQ4EP2ReduceArgs red_args{};
                red_args.n_tok = tc;
                red_args.ne20 = ne20;
                red_args.d_model = d_model;
                red_args.accum = (wave_idx > 0U) ? 1U : 0U;
                [enc setComputePipelineState:psoReduce];
                [enc setBytes:&red_args length:sizeof(red_args) atIndex:0];
                [enc setBuffer:ctx.downBuf offset:0 atIndex:1];
                [enc setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * tc atIndex:2];
                [enc setBuffer:ctx.yBuf offset:0 atIndex:3];
                const NSUInteger rgx = static_cast<NSUInteger>((d_model + 63U) / 64U);
                [enc dispatchThreadgroups:MTLSizeMake(rgx, tc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                ++wave_idx;
                ++waves_in_cb;

                if (remaining == 0U || waves_in_cb >= kMaxWavesPerCB) {
                    [enc endEncoding];
                    enc = nil;
                    const auto wt0 = std::chrono::steady_clock::now();
                    [cb commit];
                    [cb waitUntilCompleted];
                    const auto wt1 = std::chrono::steady_clock::now();
                    const MTLCommandBufferStatus st = cb.status;
                    const double g0 = cb.GPUStartTime;
                    const double g1 = cb.GPUEndTime;
                    cb = nil;
                    if (st != MTLCommandBufferStatusCompleted) {
                        return -2;
                    }
                    if (g1 > g0) {
                        total_gpu_us += (g1 - g0) * 1.0e6;
                    } else {
                        total_gpu_us += std::chrono::duration<double, std::micro>(wt1 - wt0).count();
                    }
                    waves_in_cb = 0U;
                    ctx.ep2RingCursor = 0U;
                }
            }

            std::memcpy(y_out + static_cast<size_t>(t0) * d_model, ctx.yBuf.contents, yBytes);
        }
    }

    if (out_gpu_us) {
        if (total_gpu_us <= 0.0) *out_gpu_us = 0U;
        else if (total_gpu_us >= static_cast<double>(std::numeric_limits<uint32_t>::max())) *out_gpu_us = std::numeric_limits<uint32_t>::max();
        else *out_gpu_us = static_cast<uint32_t>(total_gpu_us + 0.5);
    }
    return 0;
}


struct RawWavePlan {
    MochiQ4WSBucketTable tbl{};
    MochiQ4EP2TokReduce  tok_meta[MOCHI_Q4_WS_MAX_TOK]{};
    MochiQ4ExpLoc        locs_down[256]{};
    uint32_t             ne20 = 0U;
};

static int32_t validate_and_encode_gu_swiglu(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const MochiQ4EP2GuArgs * args,
    void * src0_fb_buf,
    void * src1_buf,
    const MochiQ4WSBucketTable * prebuilt_tbl,
    void * dst_buf,
    const MochiQ4ExpLoc * exp_base_locs,
    uint32_t gate_bytes,
    uint32_t up_bytes,
    void * stg_buf,
    void * t2_buf,
    void * const * t1_bufs,
    id<MTLBuffer> ring,
    size_t tbl_off,
    bool copy_tbl
) {
    if (!enc || !pso || !args || !prebuilt_tbl || !src0_fb_buf || !src1_buf || !dst_buf || !exp_base_locs || !ring) {
        return 0;
    }
    const MochiQ4WSKargs & ws = args->ws;
    if (ws.ne00 <= 0 || (ws.ne00 % MOCHI_Q4_WS_QK_K) != 0 ||
        ws.ne01 <= 0 || ws.ne02 <= 0 || ws.ne02 > 256 ||
        ws.ne11 <= 0 ||
        ws.ne20 <= 0 || ws.ne20 > MOCHI_Q4_WS_MAX_PAIRS ||
        ws.ne21 <= 0 || ws.ne21 > MOCHI_Q4_WS_MAX_TOK ||
        ws.nb01 == 0 ||
        (ws.nb01 & 3ULL) != 0ULL ||
        (ws.nb11 & 15ULL) != 0ULL ||
        (ws.nb12 & 15ULL) != 0ULL ||
        (ws.dst_nb1 & 3ULL) != 0ULL ||
        (ws.dst_nb2 & 3ULL) != 0ULL ||
        ws.dst_nb1 < static_cast<uint64_t>(ws.ne01) * sizeof(float) ||
        ws.dst_nb2 < static_cast<uint64_t>(ws.ne20) * ws.dst_nb1 ||
        ((args->gate_off | args->up_off) & 3U) != 0U ||
        !std::isfinite(args->clamp_f32) || args->clamp_f32 < 0.0f) {
        return 0;
    }
    if (prebuilt_tbl->overflow != 0 ||
        prebuilt_tbl->n_unique == 0 ||
        prebuilt_tbl->n_unique > MOCHI_Q4_WS_MAX_BUCKETS) {
        return 0;
    }
    if (tbl_off > ring.length || sizeof(MochiQ4WSBucketTable) > ring.length - tbl_off) {
        return 0;
    }

    id<MTLBuffer> bSrc0FB = (__bridge id<MTLBuffer>)src0_fb_buf;
    id<MTLBuffer> bSrc1 = (__bridge id<MTLBuffer>)src1_buf;
    id<MTLBuffer> bDst = (__bridge id<MTLBuffer>)dst_buf;
    id<MTLBuffer> bStg = (__bridge id<MTLBuffer>)stg_buf;
    id<MTLBuffer> bT2 = (__bridge id<MTLBuffer>)t2_buf;

    uint64_t s1_a = 0, s1_b = 0, src1_need = 0;
    if (!mul_add_u64_ok(static_cast<uint64_t>(ws.ne21 - 1), ws.nb12, 0ULL, &s1_a) ||
        !mul_add_u64_ok(static_cast<uint64_t>(ws.ne11 - 1), ws.nb11, s1_a, &s1_b) ||
        !mul_add_u64_ok(static_cast<uint64_t>(ws.ne00), sizeof(float), s1_b, &src1_need)) {
        return 0;
    }
    uint64_t d_a = 0, d_b = 0, dst_need = 0;
    if (!mul_add_u64_ok(static_cast<uint64_t>(ws.ne21 - 1), ws.dst_nb2, 0ULL, &d_a) ||
        !mul_add_u64_ok(static_cast<uint64_t>(ws.ne20 - 1), ws.dst_nb1, d_a, &d_b) ||
        !mul_add_u64_ok(static_cast<uint64_t>(ws.ne01), sizeof(float), d_b, &dst_need)) {
        return 0;
    }
    if (src1_need > bSrc1.length || dst_need > bDst.length) {
        return 0;
    }

    uint64_t min_gu = 0;
    if (!mul_add_u64_ok(static_cast<uint64_t>(ws.ne01), ws.nb01, 0ULL, &min_gu) ||
        static_cast<uint64_t>(gate_bytes) < min_gu ||
        static_cast<uint64_t>(up_bytes) < min_gu) {
        return 0;
    }
    for (uint32_t bi = 0; bi < prebuilt_tbl->n_unique; ++bi) {
        const MochiQ4WSBucket & bk = prebuilt_tbl->buckets[bi];
        if (bk.count == 0 || bk.count > MOCHI_Q4_WS_MAX_PAIRS) return 0;
        if (bk.expert_id < 0 || bk.expert_id >= ws.ne02) return 0;
        for (uint32_t p = 0; p < bk.count; ++p) {
            const uint32_t tok = bk.pairs[p] >> 4;
            const uint32_t k = bk.pairs[p] & 0xFu;
            if (tok >= static_cast<uint32_t>(ws.ne21) || k >= static_cast<uint32_t>(ws.ne20)) {
                return 0;
            }
        }
        const MochiQ4ExpLoc & loc = exp_base_locs[bk.expert_id];
        if (loc.buf_id >= MOCHI_Q4_WS_MAX_SLABS || (loc.byte_off & 3U) != 0U) return 0;
        id<MTLBuffer> backing = resolve_loc_buf(loc.buf_id, bSrc0FB, bStg, bT2, t1_bufs);
        if (!backing) return 0;
        const uint64_t go = static_cast<uint64_t>(loc.byte_off) + static_cast<uint64_t>(args->gate_off);
        const uint64_t uo = static_cast<uint64_t>(loc.byte_off) + static_cast<uint64_t>(args->up_off);
        if (go > backing.length || static_cast<uint64_t>(gate_bytes) > backing.length - go) return 0;
        if (uo > backing.length || static_cast<uint64_t>(up_bytes) > backing.length - uo) return 0;
    }

    if (copy_tbl) {
        std::memcpy(static_cast<uint8_t *>(ring.contents) + tbl_off, prebuilt_tbl, sizeof(MochiQ4WSBucketTable));
    }

    // Replicate exact buffer(0..23) bindings of ws_q4_gemm.metal using exp_base_locs at buffer(5).
    id<MTLBuffer> dummy = bSrc0FB;
    [enc setComputePipelineState:pso];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:bSrc0FB offset:0 atIndex:1];
    [enc setBuffer:bSrc1 offset:0 atIndex:2];
    [enc setBuffer:ring offset:tbl_off atIndex:3];
    [enc setBuffer:bDst offset:0 atIndex:4];
    [enc setBytes:exp_base_locs length:static_cast<size_t>(ws.ne02) * sizeof(MochiQ4ExpLoc) atIndex:5];
    [enc setBuffer:(bStg ? bStg : dummy) offset:0 atIndex:6];
    for (int i = 0; i < MOCHI_Q4_WS_T1_BUFS; ++i) {
        id<MTLBuffer> tb = (t1_bufs && t1_bufs[i]) ? (__bridge id<MTLBuffer>)t1_bufs[i] : dummy;
        [enc setBuffer:tb offset:0 atIndex:static_cast<NSUInteger>(7 + i)];
    }
    [enc setBuffer:(bT2 ? bT2 : dummy) offset:0 atIndex:23];

    const NSUInteger gx = static_cast<NSUInteger>((ws.ne01 + 7) / 8);
    const NSUInteger gy = static_cast<NSUInteger>(prebuilt_tbl->n_unique);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    ws_state().dispatchCount.fetch_add(1ULL, std::memory_order_relaxed);
    return 1;
}

int32_t mochi_q4_ep2_exec_layer_gpu_raw(
    const MochiQ4EP2LayerDesc * ld,
    void * const * slab_bufs,
    uint32_t n_slabs,
    const MochiQ4ExpLoc * exp_base_locs,
    uint32_t n_tok,
    uint32_t n_pairs,
    const MochiQ4EP2Pair * pairs,
    uint32_t act_fmt,
    uint32_t out_fmt,
    const void * x_raw,
    size_t x_raw_bytes,
    void * y_raw_out,
    size_t y_raw_cap,
    uint32_t * out_gpu_us
) {
    if (out_gpu_us) *out_gpu_us = 0U;
    if (!ld || !slab_bufs || n_slabs == 0U || n_slabs > MOCHI_Q4_WS_MAX_SLABS || !slab_bufs[0] ||
        !exp_base_locs || n_tok == 0U || n_tok > 512U || !x_raw || !y_raw_out) {
        return -EINVAL;
    }
    if (n_pairs > 0U && !pairs) return -EINVAL;
    if (act_fmt > MOCHI_Q4_EP2_FMT_Q8 || out_fmt > MOCHI_Q4_EP2_FMT_Q8) {
        return -EINVAL;
    }
    if (ld->d_model < 256U || ld->d_model > 4096U || (ld->d_model & 255U) != 0U ||
        ld->d_ff < 256U || ld->d_ff > 2048U || (ld->d_ff & 255U) != 0U ||
        ld->n_experts == 0U || ld->n_experts > 256U ||
        !std::isfinite(ld->clamp_f32) || ld->clamp_f32 < 0.0f) {
        return -EINVAL;
    }

    const uint32_t d_model = ld->d_model;
    const uint32_t d_ff = ld->d_ff;
    const uint64_t x_row_bytes = (act_fmt == MOCHI_Q4_EP2_FMT_FP16)
        ? (static_cast<uint64_t>(d_model) * 2ULL)
        : (static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d_model / 256U) * 4ULL);
    const uint64_t y_row_bytes = (out_fmt == MOCHI_Q4_EP2_FMT_FP16)
        ? (static_cast<uint64_t>(d_model) * 2ULL)
        : (static_cast<uint64_t>(d_model / 32U) * 34ULL);
    uint64_t total_x_bytes = 0ULL;
    uint64_t total_y_bytes = 0ULL;
    if (!mul_add_u64_ok(static_cast<uint64_t>(n_tok), x_row_bytes, 0ULL, &total_x_bytes) ||
        !mul_add_u64_ok(static_cast<uint64_t>(n_tok), y_row_bytes, 0ULL, &total_y_bytes)) {
        return -EINVAL;
    }
    if (x_raw_bytes != static_cast<size_t>(total_x_bytes) ||
        y_raw_cap < static_cast<size_t>(total_y_bytes)) {
        return -EINVAL;
    }

    if (((ld->gate_off | ld->up_off) & 3U) != 0U || (ld->down_off & 15U) != 0U) {
        return -EINVAL;
    }
    const uint64_t min_gu = static_cast<uint64_t>(d_ff) * static_cast<uint64_t>(d_model / 256U) * 136ULL;
    const uint64_t min_dn = static_cast<uint64_t>(d_model) * static_cast<uint64_t>(d_ff / 256U) * 144ULL;
    if (ld->gate_bytes < min_gu || ld->up_bytes < min_gu || ld->down_bytes < min_dn) {
        return -EINVAL;
    }

    @autoreleasepool {
        for (uint32_t i = 0U; i < n_pairs; ++i) {
            if (pairs[i].tok_idx >= n_tok ||
                pairs[i].expert_id < 0 ||
                static_cast<uint32_t>(pairs[i].expert_id) >= ld->n_experts ||
                !std::isfinite(pairs[i].weight)) {
                return -EINVAL;
            }
            const MochiQ4ExpLoc & base = exp_base_locs[pairs[i].expert_id];
            if (base.buf_id >= n_slabs || !slab_bufs[base.buf_id]) {
                return -EINVAL;
            }
            if ((base.byte_off & 3U) != 0U) {
                return -EINVAL;
            }
            const uint64_t go = static_cast<uint64_t>(base.byte_off) + static_cast<uint64_t>(ld->gate_off);
            const uint64_t uo = static_cast<uint64_t>(base.byte_off) + static_cast<uint64_t>(ld->up_off);
            const uint64_t doff = static_cast<uint64_t>(base.byte_off) + static_cast<uint64_t>(ld->down_off);
            if ((doff & 15ULL) != 0ULL ||
                go > std::numeric_limits<uint32_t>::max() ||
                uo > std::numeric_limits<uint32_t>::max() ||
                doff > std::numeric_limits<uint32_t>::max()) {
                return -EINVAL;
            }
            id<MTLBuffer> slabObj = (__bridge id<MTLBuffer>)slab_bufs[base.buf_id];
            const uint64_t slabLen = static_cast<uint64_t>(slabObj.length);
            if (go > slabLen || static_cast<uint64_t>(ld->gate_bytes) > slabLen - go ||
                uo > slabLen || static_cast<uint64_t>(ld->up_bytes) > slabLen - uo ||
                doff > slabLen || static_cast<uint64_t>(ld->down_bytes) > slabLen - doff) {
                return -EINVAL;
            }
        }
    }

    if (n_pairs == 0U) {
        std::memset(y_raw_out, 0, static_cast<size_t>(total_y_bytes));
        return 0;
    }

    if (!mochi_q4_ws_is_ready()) {
        (void)mochi_q4_ws_init(nil);
    }
    if (!mochi_q4_ep2_post_is_ready()) {
        (void)mochi_q4_ep2_post_init(nil);
    }

    id<MTLDevice> dev = nil;
    // Retain all 8 PSOs strongly locally for commandBufferWithUnretainedReferences safety.
    id<MTLComputePipelineState> psoGuSwiGLU = nil;
    id<MTLComputePipelineState> psoQ4K = nil;
    id<MTLComputePipelineState> psoDecodeAct = nil;
    id<MTLComputePipelineState> psoReduceQ8 = nil;
    id<MTLComputePipelineState> psoReduceF16 = nil;
    id<MTLComputePipelineState> psoReduceVec4 = nil;
    id<MTLComputePipelineState> psoPackQ8F32 = nil;
    id<MTLComputePipelineState> psoPackF16F32 = nil;
    {
        WSGemmState & s = ws_state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.ready || !s.ep2RawReady || !s.dev ||
            !s.psoGuSwiGLU || !s.psoQ4K || !s.psoDecodeAct ||
            !s.psoReduceQ8 || !s.psoReduceF16 || !s.psoReduceVec4 ||
            !s.psoPackQ8F32 || !s.psoPackF16F32) {
            return -ENOSYS;
        }
        dev = s.dev;
        psoGuSwiGLU = s.psoGuSwiGLU;
        psoQ4K = s.psoQ4K;
        psoDecodeAct = s.psoDecodeAct;
        psoReduceQ8 = s.psoReduceQ8;
        psoReduceF16 = s.psoReduceF16;
        psoReduceVec4 = s.psoReduceVec4;
        psoPackQ8F32 = s.psoPackQ8F32;
        psoPackF16F32 = s.psoPackF16F32;
    }

    void * bSrc0FB = slab_bufs[0];
    void * bStg = (n_slabs > 1U) ? slab_bufs[1] : nullptr;
    void * bT2 = (n_slabs > 2U) ? slab_bufs[2] : nullptr;
    void * t1_ptrs[MOCHI_Q4_WS_T1_BUFS]{};
    for (uint32_t i = 0U; i < MOCHI_Q4_WS_T1_BUFS; ++i) {
        t1_ptrs[i] = (n_slabs > 3U + i) ? slab_bufs[3U + i] : nullptr;
    }

    const uint64_t gate_nb01 = static_cast<uint64_t>(d_model / 256U) * 136ULL;
    const uint64_t down_nb01 = static_cast<uint64_t>(d_ff / 256U) * 144ULL;
    const uint8_t * x_raw_ptr = static_cast<const uint8_t *>(x_raw);
    uint8_t * y_raw_ptr = static_cast<uint8_t *>(y_raw_out);

    EP2ExecCtx & ctx = ep2_exec_ctx();
    std::lock_guard<std::mutex> lk(ctx.mu);
    if (!ctx.cmdQ) {
        ctx.cmdQ = [dev newCommandQueue];
        if (!ctx.cmdQ) return -EIO;
    }

    double total_gpu_us = 0.0;
    std::vector<uint32_t> tile_pairs;
    std::vector<uint8_t> done;
    std::vector<RawWavePlan> waves;

    @autoreleasepool {
        for (uint32_t t0 = 0U; t0 < n_tok; t0 += MOCHI_Q4_WS_MAX_TOK) {
            const uint32_t tc = ((n_tok - t0) > MOCHI_Q4_WS_MAX_TOK) ? MOCHI_Q4_WS_MAX_TOK : (n_tok - t0);
            tile_pairs.clear();
            for (uint32_t i = 0U; i < n_pairs; ++i) {
                if (pairs[i].tok_idx >= t0 && pairs[i].tok_idx < t0 + tc) {
                    tile_pairs.push_back(i);
                }
            }
            const size_t tile_x_raw_bytes = static_cast<size_t>(tc) * static_cast<size_t>(x_row_bytes);
            const size_t tile_y_raw_bytes = static_cast<size_t>(tc) * static_cast<size_t>(y_row_bytes);
            if (tile_pairs.empty()) {
                std::memset(
                    y_raw_ptr + static_cast<size_t>(t0) * static_cast<size_t>(y_row_bytes),
                    0,
                    tile_y_raw_bytes
                );
                continue;
            }

            // Pre-pack all waves before opening any command buffer so single-wave vs multi-wave is deterministic.
            done.assign(tile_pairs.size(), 0U);
            waves.clear();
            size_t remaining = tile_pairs.size();
            uint32_t max_ne20 = 0U;
            while (remaining > 0U) {
                RawWavePlan wp{};
                int32_t open_bkt[256];
                for (int32_t e = 0; e < 256; ++e) open_bkt[e] = -1;
                size_t placed = 0U;

                for (size_t ti = 0U; ti < tile_pairs.size(); ++ti) {
                    if (done[ti]) continue;
                    const MochiQ4EP2Pair & pr = pairs[tile_pairs[ti]];
                    const uint32_t lt = static_cast<uint32_t>(pr.tok_idx) - t0;
                    if (lt >= tc || wp.tok_meta[lt].count >= MOCHI_Q4_WS_MAX_PAIRS) continue;

                    const int32_t eid = static_cast<int32_t>(pr.expert_id);
                    int32_t bi = open_bkt[eid];
                    if (bi < 0 || wp.tbl.buckets[bi].count >= MOCHI_Q4_WS_MAX_PAIRS) {
                        if (wp.tbl.n_unique >= MOCHI_Q4_WS_MAX_BUCKETS) continue;
                        bi = static_cast<int32_t>(wp.tbl.n_unique++);
                        wp.tbl.buckets[bi].expert_id = eid;
                        wp.tbl.buckets[bi].count = 0U;
                        open_bkt[eid] = bi;
                        const MochiQ4ExpLoc & base = exp_base_locs[eid];
                        wp.locs_down[eid] = { base.byte_off + ld->down_off, base.buf_id };
                    }
                    const uint32_t local_k = wp.tok_meta[lt].count++;
                    wp.tok_meta[lt].weights[local_k] = pr.weight;
                    if (local_k + 1U > wp.ne20) wp.ne20 = local_k + 1U;
                    MochiQ4WSBucket & bk = wp.tbl.buckets[bi];
                    bk.pairs[bk.count++] = (lt << 4) | local_k;
                    done[ti] = 1U;
                    ++placed;
                }
                if (placed == 0U || wp.ne20 == 0U || wp.tbl.n_unique == 0U) {
                    return -EINVAL;
                }
                if (wp.ne20 > max_ne20) max_ne20 = wp.ne20;
                waves.push_back(wp);
                remaining -= placed;
            }

            const bool is_single_wave = (waves.size() == 1U);
            const uint32_t ping = ctx.ioPing & 1U;

            uint64_t xBytes64 = 0ULL;
            uint64_t midBytes64 = 0ULL;
            uint64_t downBytes64 = 0ULL;
            uint64_t tmp = 0ULL;
            if (!mul_add_u64_ok(static_cast<uint64_t>(tc), static_cast<uint64_t>(d_model) * sizeof(float), 0ULL, &xBytes64) ||
                !mul_add_u64_ok(static_cast<uint64_t>(tc), static_cast<uint64_t>(max_ne20), 0ULL, &tmp) ||
                !mul_add_u64_ok(tmp, static_cast<uint64_t>(d_ff) * sizeof(float), 0ULL, &midBytes64) ||
                !mul_add_u64_ok(tmp, static_cast<uint64_t>(d_model) * sizeof(float), 0ULL, &downBytes64)) {
                return -EINVAL;
            }
            const size_t xBytes = static_cast<size_t>(xBytes64);
            const size_t yBytes = xBytes;
            const size_t maxMidBytes = static_cast<size_t>(midBytes64);
            const size_t maxDownBytes = static_cast<size_t>(downBytes64);

            // Pre-allocate scratch and commit MTLResidencySet strictly outside any open command buffer.
            bool any_realloc = false;
            if (!ctx.ep2BucketRing) {
                const MTLResourceOptions rOpts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
                ctx.ep2BucketRing = [dev newBufferWithLength:kBucketRingBytes options:rOpts];
                if (!ctx.ep2BucketRing) return -EIO;
                ctx.ep2RingCursor = 0U;
                any_realloc = true;
            }
            if (!ensure_shared_buf(dev, ctx.xRawBuf[ping], ctx.xRawCap[ping], tile_x_raw_bytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.txBuf[ping], ctx.txCap[ping], tile_y_raw_bytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.errFlagBuf, ctx.errFlagCap, 4096ULL, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.xBuf, ctx.xCap, xBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.midBuf, ctx.midCap, maxMidBytes, &any_realloc) ||
                !ensure_shared_buf(dev, ctx.downBuf, ctx.downCap, maxDownBytes, &any_realloc) ||
                (!is_single_wave && !ensure_shared_buf(dev, ctx.yBuf, ctx.yCap, yBytes, &any_realloc))) {
                return -EIO;
            }
            if (any_realloc) ctx.resSetDirty = true;
            sync_residency_locked(dev, ctx);

            std::memcpy(
                ctx.xRawBuf[ping].contents,
                x_raw_ptr + static_cast<size_t>(t0) * static_cast<size_t>(x_row_bytes),
                tile_x_raw_bytes
            );
            __atomic_store_n(static_cast<uint32_t *>(ctx.errFlagBuf.contents), 0U, __ATOMIC_RELEASE);

            uint32_t waves_in_cb = 0U;
            ctx.ep2RingCursor = 0U;
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;

            for (size_t wi = 0U; wi < waves.size(); ++wi) {
                const RawWavePlan & wp = waves[wi];
                const size_t midBytes = static_cast<size_t>(tc) * static_cast<size_t>(wp.ne20) * static_cast<size_t>(d_ff) * sizeof(float);
                const size_t downBytes = static_cast<size_t>(tc) * static_cast<size_t>(wp.ne20) * static_cast<size_t>(d_model) * sizeof(float);
                // Read-only capacity check inside the wave loop.
                if (!ctx.xRawBuf[ping] || ctx.xRawCap[ping] < tile_x_raw_bytes ||
                    !ctx.txBuf[ping] || ctx.txCap[ping] < tile_y_raw_bytes ||
                    !ctx.errFlagBuf || ctx.errFlagCap < 4ULL ||
                    !ctx.xBuf || ctx.xCap < xBytes ||
                    !ctx.midBuf || ctx.midCap < midBytes ||
                    !ctx.downBuf || ctx.downCap < downBytes ||
                    (!is_single_wave && (!ctx.yBuf || ctx.yCap < yBytes)) ||
                    !ctx.ep2BucketRing || ctx.ep2BucketRing.length < kBucketRingBytes ||
                    ctx.ep2RingCursor >= kBucketRingSlots) {
                    if (enc) { [enc endEncoding]; enc = nil; }
                    cb = nil;
                    return -EIO;
                }

                if (!cb) {
                    cb = [ctx.cmdQ commandBufferWithUnretainedReferences];
                    enc = cb ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                    if (!cb || !enc) {
                        enc = nil;
                        cb = nil;
                        return -EIO;
                    }
                    waves_in_cb = 0U;
                    ctx.ep2RingCursor = 0U;

                    // Run decode_act + B0 once per tile before wave 0; xBuf stays intact across CB reopens under ctx.mu.
                    if (wi == 0U) {
                        MochiQ4EP2DecodeArgs dec_args{};
                        dec_args.n_tok = tc;
                        dec_args.d_model = d_model;
                        dec_args.act_fmt = act_fmt;
                        [enc setComputePipelineState:psoDecodeAct];
                        [enc setBytes:&dec_args length:sizeof(dec_args) atIndex:0];
                        [enc setBuffer:ctx.xRawBuf[ping] offset:0 atIndex:1];
                        [enc setBuffer:ctx.xBuf offset:0 atIndex:2];
                        [enc setBuffer:ctx.errFlagBuf offset:0 atIndex:3];
                        const NSUInteger dgx = static_cast<NSUInteger>((d_model + 255U) / 256U);
                        [enc dispatchThreadgroups:MTLSizeMake(dgx, tc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        // Barrier B0: make decoded xBuf visible to gu_swiglu_f32.
                        id<MTLResource> b0[1] = { ctx.xBuf };
                        [enc memoryBarrierWithResources:b0 count:1];
                    }
                }

                // Barrier B4: serialize wave w+1 scratch reuse and yBuf accum=1 read after wave w.
                if (waves_in_cb > 0U) {
                    id<MTLResource> b4[3] = { ctx.midBuf, ctx.downBuf, ctx.yBuf };
                    [enc memoryBarrierWithResources:b4 count:3];
                }

                MochiQ4EP2GuArgs gu_args{};
                gu_args.ws.ne00 = static_cast<int32_t>(d_model);
                gu_args.ws.ne01 = static_cast<int32_t>(d_ff);
                gu_args.ws.ne02 = static_cast<int32_t>(ld->n_experts);
                gu_args.ws.nb01 = gate_nb01;
                gu_args.ws.nb02 = ld->gate_bytes;
                gu_args.ws.ne11 = 1;
                gu_args.ws.nb11 = static_cast<uint64_t>(d_model) * sizeof(float);
                gu_args.ws.nb12 = static_cast<uint64_t>(d_model) * sizeof(float);
                gu_args.ws.ne20 = static_cast<int32_t>(wp.ne20);
                gu_args.ws.ne21 = static_cast<int32_t>(tc);
                gu_args.ws.nb21 = static_cast<uint64_t>(wp.ne20) * sizeof(int32_t);
                gu_args.ws.dst_nb1 = static_cast<uint64_t>(d_ff) * sizeof(float);
                gu_args.ws.dst_nb2 = static_cast<uint64_t>(wp.ne20) * gu_args.ws.dst_nb1;
                gu_args.gate_off = ld->gate_off;
                gu_args.up_off = ld->up_off;
                gu_args.clamp_f32 = ld->clamp_f32;

                MochiQ4WSKargs dn_args{};
                dn_args.ne00 = static_cast<int32_t>(d_ff);
                dn_args.ne01 = static_cast<int32_t>(d_model);
                dn_args.ne02 = static_cast<int32_t>(ld->n_experts);
                dn_args.nb01 = down_nb01;
                dn_args.nb02 = ld->down_bytes;
                dn_args.ne11 = static_cast<int32_t>(wp.ne20);
                dn_args.nb11 = static_cast<uint64_t>(d_ff) * sizeof(float);
                dn_args.nb12 = static_cast<uint64_t>(wp.ne20) * dn_args.nb11;
                dn_args.ne20 = static_cast<int32_t>(wp.ne20);
                dn_args.ne21 = static_cast<int32_t>(tc);
                dn_args.nb21 = static_cast<uint64_t>(wp.ne20) * sizeof(int32_t);
                dn_args.dst_nb1 = static_cast<uint64_t>(d_model) * sizeof(float);
                dn_args.dst_nb2 = static_cast<uint64_t>(wp.ne20) * dn_args.dst_nb1;

                const size_t tbl_off = static_cast<size_t>(ctx.ep2RingCursor++) * kBucketSlotStride;
                const int32_t ok_gu = validate_and_encode_gu_swiglu(
                    enc, psoGuSwiGLU, &gu_args,
                    bSrc0FB, (__bridge void *)ctx.xBuf, &wp.tbl,
                    (__bridge void *)ctx.midBuf, exp_base_locs,
                    ld->gate_bytes, ld->up_bytes,
                    bStg, bT2, t1_ptrs, ctx.ep2BucketRing, tbl_off, true
                );
                if (!ok_gu) {
                    [enc endEncoding];
                    enc = nil;
                    cb = nil;
                    return -EIO;
                }

                // Barrier B1: make midBuf visible to down Q4_K dispatch.
                id<MTLResource> b1[1] = { ctx.midBuf };
                [enc memoryBarrierWithResources:b1 count:1];

                const int32_t ok_d = validate_and_encode_ws_table(
                    (__bridge void *)enc, kGGMLTypeQ4K, &dn_args,
                    bSrc0FB, 0, (__bridge void *)ctx.midBuf, 0, &wp.tbl,
                    (__bridge void *)ctx.downBuf, 0, wp.locs_down, bStg, bT2, t1_ptrs, 0,
                    ctx.ep2BucketRing, tbl_off, false, psoQ4K
                );
                if (!ok_d) {
                    [enc endEncoding];
                    enc = nil;
                    cb = nil;
                    return -EIO;
                }

                // Barrier B2: make downBuf visible to fused reduce/pack or reduce_vec4 dispatch.
                id<MTLResource> b2[1] = { ctx.downBuf };
                [enc memoryBarrierWithResources:b2 count:1];

                const bool is_final_wave = (wi + 1U == waves.size());
                if (is_single_wave) {
                    MochiQ4EP2ReduceArgs red_args{};
                    red_args.n_tok = tc;
                    red_args.ne20 = wp.ne20;
                    red_args.d_model = d_model;
                    red_args.accum = 0U;
                    id<MTLComputePipelineState> psoRed = (out_fmt == MOCHI_Q4_EP2_FMT_Q8) ? psoReduceQ8 : psoReduceF16;
                    [enc setComputePipelineState:psoRed];
                    [enc setBytes:&red_args length:sizeof(red_args) atIndex:0];
                    [enc setBuffer:ctx.downBuf offset:0 atIndex:1];
                    [enc setBytes:wp.tok_meta length:sizeof(MochiQ4EP2TokReduce) * tc atIndex:2];
                    [enc setBuffer:ctx.txBuf[ping] offset:0 atIndex:3];
                    [enc setBuffer:ctx.errFlagBuf offset:0 atIndex:4];
                    const NSUInteger rgx = static_cast<NSUInteger>((d_model + 63U) / 64U);
                    [enc dispatchThreadgroups:MTLSizeMake(rgx, tc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    MochiQ4EP2ReduceArgs red_args{};
                    red_args.n_tok = tc;
                    red_args.ne20 = wp.ne20;
                    red_args.d_model = d_model;
                    red_args.accum = (wi > 0U) ? 1U : 0U;
                    [enc setComputePipelineState:psoReduceVec4];
                    [enc setBytes:&red_args length:sizeof(red_args) atIndex:0];
                    [enc setBuffer:ctx.downBuf offset:0 atIndex:1];
                    [enc setBytes:wp.tok_meta length:sizeof(MochiQ4EP2TokReduce) * tc atIndex:2];
                    [enc setBuffer:ctx.yBuf offset:0 atIndex:3];
                    const NSUInteger rgx4 = static_cast<NSUInteger>(((d_model / 4U) + 63U) / 64U);
                    [enc dispatchThreadgroups:MTLSizeMake(rgx4, tc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    if (is_final_wave) {
                        // Barrier B3: make accumulated yBuf visible to wire packer.
                        id<MTLResource> b3[1] = { ctx.yBuf };
                        [enc memoryBarrierWithResources:b3 count:1];

                        MochiQ4EP2PackArgs pk_args{};
                        pk_args.n_tok = tc;
                        pk_args.d_model = d_model;
                        id<MTLComputePipelineState> psoPk = (out_fmt == MOCHI_Q4_EP2_FMT_Q8) ? psoPackQ8F32 : psoPackF16F32;
                        [enc setComputePipelineState:psoPk];
                        [enc setBytes:&pk_args length:sizeof(pk_args) atIndex:0];
                        [enc setBuffer:ctx.yBuf offset:0 atIndex:1];
                        [enc setBuffer:ctx.txBuf[ping] offset:0 atIndex:2];
                        [enc setBuffer:ctx.errFlagBuf offset:0 atIndex:3];
                        const NSUInteger pgx = static_cast<NSUInteger>((d_model + 63U) / 64U);
                        [enc dispatchThreadgroups:MTLSizeMake(pgx, tc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                }

                ++waves_in_cb;
                if (is_final_wave || waves_in_cb >= kMaxWavesPerCB) {
                    [enc endEncoding];
                    enc = nil;
                    const auto wt0 = std::chrono::steady_clock::now();
                    [cb commit];
                    [cb waitUntilCompleted];
                    const auto wt1 = std::chrono::steady_clock::now();
                    const MTLCommandBufferStatus st = cb.status;
                    const double g0 = cb.GPUStartTime;
                    const double g1 = cb.GPUEndTime;
                    cb = nil;
                    if (st != MTLCommandBufferStatusCompleted) {
                        return -EIO;
                    }
                    if (g1 > g0) {
                        total_gpu_us += (g1 - g0) * 1.0e6;
                    } else {
                        total_gpu_us += std::chrono::duration<double, std::micro>(wt1 - wt0).count();
                    }
                    if (__atomic_load_n(static_cast<const uint32_t *>(ctx.errFlagBuf.contents), __ATOMIC_ACQUIRE) != 0U) {
                        return -EINVAL;
                    }
                    waves_in_cb = 0U;
                    ctx.ep2RingCursor = 0U;
                }
            }

            std::memcpy(
                y_raw_ptr + static_cast<size_t>(t0) * static_cast<size_t>(y_row_bytes),
                ctx.txBuf[ping].contents,
                tile_y_raw_bytes
            );
            ctx.ioPing ^= 1U;
        }
    }

    if (out_gpu_us) {
        if (total_gpu_us <= 0.0) *out_gpu_us = 0U;
        else if (total_gpu_us >= static_cast<double>(std::numeric_limits<uint32_t>::max())) *out_gpu_us = std::numeric_limits<uint32_t>::max();
        else *out_gpu_us = static_cast<uint32_t>(total_gpu_us + 0.5);
    }
    return 0;
}

}  // extern "C"
