#import "MochiWSGemm.h"
#include "ggml.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace {

constexpr int32_t kGGMLTypeQ4K = 12;
constexpr int32_t kGGMLTypeIQ4XS = 23;
// 128 x 256-byte-aligned bucket tables = ~1.16 MiB shared ring, avoiding in-flight overwrite across a 40-layer pass.
constexpr size_t kBucketSlotStride = (sizeof(MochiQ4WSBucketTable) + 255ULL) & ~255ULL;
constexpr size_t kBucketRingSlots = 128;
constexpr size_t kBucketRingBytes = kBucketSlotStride * kBucketRingSlots;

struct WSGemmState {
    std::mutex mu;
    bool initialized = false;
    bool ready = false;
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> psoIQ4XS = nil;
    id<MTLComputePipelineState> psoQ4K = nil;
    id<MTLBuffer> bucketRing = nil;
    std::atomic<uint32_t> ringCursor{0};
    std::atomic<uint64_t> dispatchCount{0};
};

WSGemmState & ws_state() {
    static WSGemmState s;
    return s;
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
    WSGemmState & s = ws_state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.bucketRing = nil;
    s.psoIQ4XS = nil;
    s.psoQ4K = nil;
    s.lib = nil;
    s.dev = nil;
    s.initialized = false;
    s.ready = false;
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

}  // extern "C"
