#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Must match ws_q4_gemm.metal ABI verbatim (arm64 / metal3.0).
#define MOCHI_Q4_WS_QK_K        256
#define MOCHI_Q4_WS_MAX_TOK     16
#define MOCHI_Q4_WS_MAX_BUCKETS 128
#define MOCHI_Q4_WS_MAX_PAIRS   16
#define MOCHI_Q4_WS_T1_BUFS     16
#define MOCHI_Q4_WS_MAX_SLABS   19 // buf_id 0..18: src0_fb, stg_buf, t2_buf, t1_0..t1_15
#define MOCHI_Q4_EP2_FMT_FP16   0u // 2 * d_model bytes/token
#define MOCHI_Q4_EP2_FMT_Q8     1u // act: Q8_256 = d_model + (d_model/256)*4; out: Q8_0 = (d_model/32)*34
// Format 2 (Q4_ACT / Q4_OUT) is intentionally excluded from the GPU raw path.

typedef struct MochiQ4ExpLoc {
    uint32_t byte_off;
    uint32_t buf_id; // 0: src0_fb, 1: stg_buf, 2: t2_buf, 3..18: t1_0..t1_15
} MochiQ4ExpLoc;

typedef struct MochiQ4WSBucket {
    int32_t  expert_id;
    uint32_t count;
    uint32_t pairs[MOCHI_Q4_WS_MAX_PAIRS]; // packed: (tok << 4) | k
} MochiQ4WSBucket;

typedef struct MochiQ4WSBucketTable {
    uint32_t        n_unique; // total bucket count including split buckets
    uint32_t        overflow; // 1 if > MOCHI_Q4_WS_MAX_BUCKETS needed
    MochiQ4WSBucket buckets[MOCHI_Q4_WS_MAX_BUCKETS];
} MochiQ4WSBucketTable;

typedef struct MochiQ4WSKargs {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    int32_t  ne11;
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne20;
    int32_t  ne21;
    uint64_t nb21;
    uint64_t dst_nb1;
    uint64_t dst_nb2;
} MochiQ4WSKargs;

typedef struct MochiQ4EP2GuArgs {
    MochiQ4WSKargs ws;        // 88 B, align 8
    uint32_t       gate_off;  // offset 88, must be 4 B aligned
    uint32_t       up_off;    // offset 92, must be 4 B aligned
    float          clamp_f32; // offset 96, finite and >= 0.0f
    uint32_t       pad0;      // offset 100
} MochiQ4EP2GuArgs;

typedef struct MochiQ4EP2DecodeArgs {
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t act_fmt; // 0 = FP16, 1 = Q8_256
    uint32_t pad0;
} MochiQ4EP2DecodeArgs;

typedef struct MochiQ4EP2PackArgs {
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t pad0;
    uint32_t pad1;
} MochiQ4EP2PackArgs;

typedef struct MochiQ4EP2SwiGLUArgs {
    uint32_t n_elems;
    float    clamp_f32;
    uint32_t pad0;
    uint32_t pad1;
} MochiQ4EP2SwiGLUArgs;

typedef struct MochiQ4EP2ReduceArgs {
    uint32_t n_tok;
    uint32_t ne20;
    uint32_t d_model;
    uint32_t accum;
} MochiQ4EP2ReduceArgs;

typedef struct MochiQ4EP2TokReduce {
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    float    weights[MOCHI_Q4_WS_MAX_PAIRS];
} MochiQ4EP2TokReduce;

typedef struct MochiQ4EP2Pair {
    uint16_t tok_idx;
    int16_t  expert_id;
    float    weight;
} MochiQ4EP2Pair;

typedef struct MochiQ4EP2LayerDesc {
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_experts;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    float    clamp_f32;
} MochiQ4EP2LayerDesc;

#ifdef __cplusplus
static_assert(sizeof(MochiQ4ExpLoc) == 8, "MochiQ4ExpLoc size mismatch");
static_assert(sizeof(MochiQ4WSBucket) == 72, "MochiQ4WSBucket size mismatch");
static_assert(sizeof(MochiQ4WSBucketTable) == 9224, "MochiQ4WSBucketTable size mismatch");
static_assert(sizeof(MochiQ4WSKargs) == 88, "MochiQ4WSKargs size mismatch");
static_assert(sizeof(MochiQ4EP2GuArgs) == 104, "MochiQ4EP2GuArgs size mismatch");
static_assert(offsetof(MochiQ4EP2GuArgs, gate_off) == 88, "gu.gate_off");
static_assert(offsetof(MochiQ4EP2GuArgs, up_off) == 92, "gu.up_off");
static_assert(offsetof(MochiQ4EP2GuArgs, clamp_f32) == 96, "gu.clamp_f32");
static_assert(offsetof(MochiQ4EP2GuArgs, pad0) == 100, "gu.pad0");
static_assert(sizeof(MochiQ4EP2DecodeArgs) == 16, "MochiQ4EP2DecodeArgs size mismatch");
static_assert(sizeof(MochiQ4EP2PackArgs) == 16, "MochiQ4EP2PackArgs size mismatch");
static_assert(sizeof(MochiQ4EP2SwiGLUArgs) == 16, "MochiQ4EP2SwiGLUArgs size mismatch");
static_assert(sizeof(MochiQ4EP2ReduceArgs) == 16, "MochiQ4EP2ReduceArgs size mismatch");
static_assert(sizeof(MochiQ4EP2TokReduce) == 80, "MochiQ4EP2TokReduce size mismatch");
static_assert(sizeof(MochiQ4EP2Pair) == 8, "MochiQ4EP2Pair size mismatch");
static_assert(sizeof(MochiQ4EP2LayerDesc) == 40, "MochiQ4EP2LayerDesc size mismatch");
static_assert(offsetof(MochiQ4WSKargs, ne00) == 0, "kargs.ne00");
static_assert(offsetof(MochiQ4WSKargs, ne01) == 4, "kargs.ne01");
static_assert(offsetof(MochiQ4WSKargs, ne02) == 8, "kargs.ne02");
static_assert(offsetof(MochiQ4WSKargs, nb01) == 16, "kargs.nb01");
static_assert(offsetof(MochiQ4WSKargs, nb02) == 24, "kargs.nb02");
static_assert(offsetof(MochiQ4WSKargs, ne11) == 32, "kargs.ne11");
static_assert(offsetof(MochiQ4WSKargs, nb11) == 40, "kargs.nb11");
static_assert(offsetof(MochiQ4WSKargs, nb12) == 48, "kargs.nb12");
static_assert(offsetof(MochiQ4WSKargs, ne20) == 56, "kargs.ne20");
static_assert(offsetof(MochiQ4WSKargs, ne21) == 60, "kargs.ne21");
static_assert(offsetof(MochiQ4WSKargs, nb21) == 64, "kargs.nb21");
static_assert(offsetof(MochiQ4WSKargs, dst_nb1) == 72, "kargs.dst_nb1");
static_assert(offsetof(MochiQ4WSKargs, dst_nb2) == 80, "kargs.dst_nb2");
#else
_Static_assert(sizeof(MochiQ4ExpLoc) == 8, "MochiQ4ExpLoc size mismatch");
_Static_assert(sizeof(MochiQ4WSBucket) == 72, "MochiQ4WSBucket size mismatch");
_Static_assert(sizeof(MochiQ4WSBucketTable) == 9224, "MochiQ4WSBucketTable size mismatch");
_Static_assert(sizeof(MochiQ4WSKargs) == 88, "MochiQ4WSKargs size mismatch");
_Static_assert(sizeof(MochiQ4EP2GuArgs) == 104, "MochiQ4EP2GuArgs size mismatch");
_Static_assert(offsetof(MochiQ4EP2GuArgs, gate_off) == 88, "gu.gate_off");
_Static_assert(offsetof(MochiQ4EP2GuArgs, up_off) == 92, "gu.up_off");
_Static_assert(offsetof(MochiQ4EP2GuArgs, clamp_f32) == 96, "gu.clamp_f32");
_Static_assert(offsetof(MochiQ4EP2GuArgs, pad0) == 100, "gu.pad0");
_Static_assert(sizeof(MochiQ4EP2DecodeArgs) == 16, "MochiQ4EP2DecodeArgs size mismatch");
_Static_assert(sizeof(MochiQ4EP2PackArgs) == 16, "MochiQ4EP2PackArgs size mismatch");
_Static_assert(sizeof(MochiQ4EP2SwiGLUArgs) == 16, "MochiQ4EP2SwiGLUArgs size mismatch");
_Static_assert(sizeof(MochiQ4EP2ReduceArgs) == 16, "MochiQ4EP2ReduceArgs size mismatch");
_Static_assert(sizeof(MochiQ4EP2TokReduce) == 80, "MochiQ4EP2TokReduce size mismatch");
_Static_assert(sizeof(MochiQ4EP2Pair) == 8, "MochiQ4EP2Pair size mismatch");
_Static_assert(sizeof(MochiQ4EP2LayerDesc) == 40, "MochiQ4EP2LayerDesc size mismatch");
#endif

// CPU-prepack routed (tok, k) -> expert_id assignments into split-safe WS-GEMM buckets.
// - Splits any expert with >16 pairs across multiple buckets so every (tok, k) appears <= 1 time.
// - Sets out_tbl->overflow = 1 and returns 0 if >128 buckets are needed.
// - Sets *out_has_invalid = 1 if any (tok, k) holds an expert_id outside [0, ne02).
// - Caller skips GPU dispatch if out_tbl->n_unique == 0.
static inline int32_t mochi_q4_ws_pack_buckets(
    const uint8_t * ids_base,
    int32_t ne02,
    int32_t ne20,
    int32_t ne21,
    uint64_t nb20,
    uint64_t nb21,
    MochiQ4WSBucketTable * out_tbl,
    int32_t * out_has_invalid
) {
    if (out_has_invalid) *out_has_invalid = 0;
    if (!out_tbl) return 0;
    out_tbl->n_unique = 0;
    out_tbl->overflow = 0;

    if (!ids_base || ne02 <= 0 || ne02 > 256 ||
        ne20 <= 0 || ne20 > MOCHI_Q4_WS_MAX_PAIRS ||
        ne21 <= 0 || ne21 > MOCHI_Q4_WS_MAX_TOK ||
        nb20 < 4ULL || nb21 < (uint64_t)ne20 * nb20) {
        out_tbl->overflow = 1;
        return 0;
    }

    int32_t open_bkt[256];
    for (int32_t e = 0; e < 256; ++e) open_bkt[e] = -1;

    int32_t has_invalid = 0;
    uint32_t n_bkt = 0;
    for (int32_t tok = 0; tok < ne21; ++tok) {
        const uint8_t * row = ids_base + (uint64_t)tok * nb21;
        for (int32_t k = 0; k < ne20; ++k) {
            int32_t eid = -1;
            memcpy(&eid, row + (uint64_t)k * nb20, sizeof(eid));
            if (eid < 0 || eid >= ne02) {
                has_invalid = 1;
                continue;
            }
            int32_t bi = open_bkt[eid];
            if (bi < 0 || out_tbl->buckets[bi].count >= MOCHI_Q4_WS_MAX_PAIRS) {
                if (n_bkt >= MOCHI_Q4_WS_MAX_BUCKETS) {
                    out_tbl->n_unique = 0;
                    out_tbl->overflow = 1;
                    if (out_has_invalid) *out_has_invalid = has_invalid;
                    return 0;
                }
                bi = (int32_t)n_bkt++;
                out_tbl->buckets[bi].expert_id = eid;
                out_tbl->buckets[bi].count = 0;
                open_bkt[eid] = bi;
            }
            MochiQ4WSBucket * b = &out_tbl->buckets[bi];
            b->pairs[b->count++] = (((uint32_t)tok) << 4) | (uint32_t)k;
        }
    }
    out_tbl->n_unique = n_bkt;
    if (out_has_invalid) *out_has_invalid = has_invalid;
    return 1;
}

#if defined(__OBJC__)
// Initialize compiled ws_q4_gemm.metallib pipelines (honors MOCHI_WS_METALLIB_PATH, then NSBundle metallib/source).
// Returns 0 on success, non-zero on failure.
int32_t mochi_q4_ws_init(void * mtl_device_ptr);

// Release pipeline states and bucket ring buffer.
void mochi_q4_ws_shutdown(void);

// Returns 1 if WS-GEMM pipelines and bucket ring are initialized and ready, 0 otherwise.
int32_t mochi_q4_ws_is_ready(void);

// Monotonic count of successful GPU threadgroup dispatches via mochi_q4_ws_encode().
uint64_t mochi_q4_ws_dispatch_count(void);

// Reset the WS-GEMM dispatch counter (for harness tests).
void mochi_q4_ws_reset_dispatch_count(void);

// Encode a Qwen4 weight-stationary IQ4_XS (type 23) or Q4_K (type 12) MUL_MAT_ID dispatch
// onto an active id<MTLComputeCommandEncoder>.
// Supports both native ne02 <= 256 tensors (using caller-supplied locs) and contiguous cache banks
// with ne02 > 256 (when locs == NULL, compactly remapping up to 256 active slot IDs into buf_id 0).
// Validates all bounds, alignment, buffer lengths, non-aliasing, and zero overflow before encoding.
// Returns 1 if dispatched, 0 if caller must fall back cleanly to stock Metal kernel.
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
    void * const * t1_bufs, // array of MOCHI_Q4_WS_T1_BUFS (16) id<MTLBuffer> pointers (nullable)
    int32_t has_src3
);

struct ggml_tensor;

// Callback matching tandem.cpp ggml_metal_q4_ws_gemm_fn signature (for contiguous cache banks / tensors).
int32_t mochi_q4_ws_encode_ggml(
    void * mtl_encoder_ptr,
    const struct ggml_tensor * op,
    void * src0_fb_buf, size_t src0_fb_off,
    void * src1_buf,    size_t src1_off,
    const void * ids_host_ptr,
    void * dst_buf,     size_t dst_off,
    int32_t has_src3
);

// Initialize standalone ep2_q4_post.metallib pipelines (honors MOCHI_EP2_POST_METALLIB_PATH, then NSBundle).
// Returns 0 on success, non-zero on failure.
int32_t mochi_q4_ep2_post_init(void * mtl_device_ptr);

// Returns 1 if EP=2 post-GEMM pipelines are initialized and ready, 0 otherwise.
int32_t mochi_q4_ep2_post_is_ready(void);

// Returns 1 if all Wave 6 fused/raw EP=2 PSOs and Q4_K down PSO loaded cleanly, 0 otherwise.
int32_t mochi_q4_ep2_raw_is_ready(void);

// Encode a Qwen4 WS-GEMM dispatch using a prebuilt ragged MochiQ4WSBucketTable (no dense ids grid required).
// Returns 1 if dispatched, 0 on fail-closed validation rejection.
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
);

// Pin/unpin EP=2 slab MTLBuffers in the private MTLResidencySet (iOS 18+ / macOS 15+; no-op on older OS).
// Call with (nullptr, 0) inside packMu before releasing slabs on unload. Returns 0 on success.
int32_t mochi_q4_ep2_set_residency_slabs(void * const * slab_bufs, uint32_t n_slabs);

// Execute one Qwen4 EP=2 MoE layer on Metal across multi-slab MTLBuffers (buf_id 0..18).
// Chains gate IQ4_XS + up IQ4_XS -> SwiGLU+clamp -> down Q4_K -> weighted reduce in one command buffer per wave.
// Returns 0 on success, non-zero on validation or GPU error.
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
);

// Execute one Qwen4 EP=2 MoE layer directly from/to raw wire buffers (FP16 or Q8).
// Returns:
//   0        on success (out_gpu_us populated if non-null)
//  -EINVAL   on invalid args, Q4_ACT/Q4_OUT rejection, slab bounds failure, or non-finite status_flag
//  -ENOSYS   if Wave 6 raw PSOs are unavailable
//  -EIO      on Metal allocation or command-buffer failure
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
);
#endif

#ifdef __cplusplus
}
#endif
