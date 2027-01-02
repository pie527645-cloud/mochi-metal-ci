// Standalone Metal 3.0 post-GEMM and fused EP=2 kernels for Qwen4-35B-A3B.
// Kept separate from ws_q4_gemm.metal so libllama_ds4.a CI cache keys stay warm.
//
// Compile with -fno-fast-math (matches MTLMathModeSafe). All NaN/Inf guards also
// use IEEE-754 bit-level masks so checks remain immune even under fast math.
//
// Kernels:
//   1. kernel_q4_swiglu_clamp_f32         - legacy baseline SwiGLU + clamp
//   2. kernel_q4_weighted_reduce_f32      - legacy baseline scalar weighted reduce
//   3. kernel_q4_swiglu_clamp_inplace_f32 - float4 in-place SwiGLU (drops midBuf)
//   4. kernel_q4_weighted_reduce_vec4_f32 - float4 weighted reduce (d_model % 4 == 0)
//   5. kernel_q4_ep2_decode_act           - FP16 / Q8_256 raw act decode + IEEE guard
//   6. kernel_q4_ep2_reduce_q8_0          - fused reduce + Q8_0 pack (accum==0 only)
//   7. kernel_q4_ep2_reduce_f16           - fused reduce + FP16 pack (accum==0 only)
//   8. kernel_q4_ep2_pack_q8_0_f32        - FP32 yBuf -> Q8_0 wire pack (multi-wave)
//   9. kernel_q4_ep2_pack_f16_f32         - FP32 yBuf -> FP16 wire pack (multi-wave)
//  10. kernel_q4_ep2_gu_swiglu_f32        - fused IQ4_XS gate+up+SwiGLU (24 slots)

#include <metal_stdlib>
using namespace metal;

#define Q4_EP2_QK_K        256u
#define Q4_EP2_MAX_TOK     16u
#define Q4_EP2_MAX_BUCKETS 128u
#define Q4_EP2_MAX_PAIRS   16u
#define Q4_EP2_NR0         2
#define Q4_EP2_NSG         4u

constant float kvalues_iq4nl_ep2[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
};

struct q4_ep2_block_iq4_xs {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[Q4_EP2_QK_K / 64u];
    uint8_t  qs[Q4_EP2_QK_K / 2u];
};

struct q4_ep2_exp_loc {
    uint32_t byte_off;
    uint32_t buf_id;
};

struct q4_ep2_ws_bucket {
    int32_t  expert_id;
    uint32_t count;
    uint32_t pairs[Q4_EP2_MAX_PAIRS]; // packed: (tok << 4) | k
};

struct q4_ep2_ws_bucket_table {
    uint32_t          n_unique;
    uint32_t          overflow;
    q4_ep2_ws_bucket  buckets[Q4_EP2_MAX_BUCKETS];
};

// Exact arm64 C layout matching MochiQ4WSKargs (88 bytes, align 8).
struct q4_ep2_ws_kargs {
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
};

// Extended fused gate+up+SwiGLU args (104 bytes, align 8).
struct q4_ep2_gu_args {
    q4_ep2_ws_kargs ws;
    uint32_t        gate_off;
    uint32_t        up_off;
    float           clamp_f32;
    uint32_t        pad0;
};

struct q4_ep2_swiglu_args {
    uint32_t n_elems;
    float    clamp_f32;
    uint32_t pad0;
    uint32_t pad1;
};

struct q4_ep2_reduce_args {
    uint32_t n_tok;
    uint32_t ne20;
    uint32_t d_model;
    uint32_t accum;
};

struct q4_ep2_tok_reduce {
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    float    weights[16];
};

struct q4_ep2_decode_args {
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t act_fmt; // 0 = FP16, 1 = Q8_ACT (Q8_256); Q4_ACT intentionally excluded
    uint32_t pad0;
};

struct q4_ep2_pack_args {
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t pad0;
    uint32_t pad1;
};

static_assert(sizeof(q4_ep2_block_iq4_xs) == 136, "q4_ep2_block_iq4_xs size mismatch");
static_assert(sizeof(q4_ep2_exp_loc) == 8, "q4_ep2_exp_loc size mismatch");
static_assert(sizeof(q4_ep2_ws_bucket) == 72, "q4_ep2_ws_bucket size mismatch");
static_assert(sizeof(q4_ep2_ws_bucket_table) == 9224, "q4_ep2_ws_bucket_table size mismatch");
static_assert(sizeof(q4_ep2_ws_kargs) == 88, "q4_ep2_ws_kargs size mismatch");
static_assert(sizeof(q4_ep2_gu_args) == 104, "q4_ep2_gu_args size mismatch");
static_assert(sizeof(q4_ep2_swiglu_args) == 16, "q4_ep2_swiglu_args size mismatch");
static_assert(sizeof(q4_ep2_reduce_args) == 16, "q4_ep2_reduce_args size mismatch");
static_assert(sizeof(q4_ep2_tok_reduce) == 80, "q4_ep2_tok_reduce size mismatch");
static_assert(sizeof(q4_ep2_decode_args) == 16, "q4_ep2_decode_args size mismatch");
static_assert(sizeof(q4_ep2_pack_args) == 16, "q4_ep2_pack_args size mismatch");

// Fast-math-immune IEEE-754 finite checks (exponent all-ones == Inf or NaN).
static inline bool q4_f32_is_finite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

static inline bool q4_f16_bits_is_finite(ushort bits) {
    return (bits & 0x7C00u) != 0x7C00u;
}

static inline bool q4_f16_is_finite(half h) {
    return q4_f16_bits_is_finite(as_type<ushort>(h));
}

static inline float q4_swiglu_scalar(float g, float u, float clamp_f32) {
    if (!q4_f32_is_finite(g) || !q4_f32_is_finite(u)) {
        return as_type<float>(0x7FC00000u);
    }
    if (clamp_f32 > 0.0f) {
        if (g > clamp_f32) {
            g = clamp_f32;
        }
        if (u > clamp_f32) {
            u = clamp_f32;
        } else if (u < -clamp_f32) {
            u = -clamp_f32;
        }
    }
    const float ng = clamp(-g, -80.0f, 80.0f);
    return precise::divide(g, 1.0f + precise::exp(ng)) * u;
}

static inline bool q4_ep2_gu_args_valid(constant q4_ep2_gu_args & args) {
    return args.ws.ne00 > 0 && ((uint32_t)args.ws.ne00 % Q4_EP2_QK_K) == 0u &&
           args.ws.ne01 > 0 &&
           args.ws.ne02 > 0 && args.ws.ne02 <= 256 &&
           args.ws.ne11 > 0 &&
           args.ws.ne20 > 0 && args.ws.ne20 <= (int32_t)Q4_EP2_MAX_PAIRS &&
           args.ws.ne21 > 0 && args.ws.ne21 <= (int32_t)Q4_EP2_MAX_TOK &&
           ((args.ws.nb01 & 3ULL) == 0ULL) &&
           ((args.ws.nb11 & 15ULL) == 0ULL) &&
           ((args.ws.nb12 & 15ULL) == 0ULL) &&
           ((args.ws.dst_nb1 & 3ULL) == 0ULL) &&
           ((args.ws.dst_nb2 & 3ULL) == 0ULL) &&
           args.ws.dst_nb1 >= (uint64_t)args.ws.ne01 * 4ULL &&
           args.ws.dst_nb2 >= (uint64_t)args.ws.ne20 * args.ws.dst_nb1 &&
           ((args.gate_off | args.up_off) & 3u) == 0u &&
           q4_f32_is_finite(args.clamp_f32) && args.clamp_f32 >= 0.0f;
}

// Fail-closed slab resolution: never falls back to src0_fb on invalid buf_id.
static inline device const char * q4_ep2_resolve_exp_ptr(
        q4_ep2_exp_loc loc,
        device const char * src0_fb,
        device const char * stg_buf,
        device const char * t1_0,  device const char * t1_1,
        device const char * t1_2,  device const char * t1_3,
        device const char * t1_4,  device const char * t1_5,
        device const char * t1_6,  device const char * t1_7,
        device const char * t1_8,  device const char * t1_9,
        device const char * t1_10, device const char * t1_11,
        device const char * t1_12, device const char * t1_13,
        device const char * t1_14, device const char * t1_15,
        device const char * t2_buf) {
    const uint64_t off = (uint64_t)loc.byte_off;
    switch (loc.buf_id) {
        case 0:  return src0_fb + off;
        case 1:  return stg_buf + off;
        case 2:  return t2_buf  + off;
        case 3:  return t1_0    + off;
        case 4:  return t1_1    + off;
        case 5:  return t1_2    + off;
        case 6:  return t1_3    + off;
        case 7:  return t1_4    + off;
        case 8:  return t1_5    + off;
        case 9:  return t1_6    + off;
        case 10: return t1_7    + off;
        case 11: return t1_8    + off;
        case 12: return t1_9    + off;
        case 13: return t1_10   + off;
        case 14: return t1_11   + off;
        case 15: return t1_12   + off;
        case 16: return t1_13   + off;
        case 17: return t1_14   + off;
        case 18: return t1_15   + off;
        default: return nullptr;
    }
}

// 1. Legacy baseline SwiGLU + clamp.
// Dispatch: ceil(n_elems / 256) threadgroups of 256.
kernel void kernel_q4_swiglu_clamp_f32(
        constant q4_ep2_swiglu_args & args [[buffer(0)]],
        device const float * gate          [[buffer(1)]],
        device const float * up            [[buffer(2)]],
        device float * mid                 [[buffer(3)]],
        uint tid                           [[thread_position_in_grid]]) {
    if (tid >= args.n_elems) {
        return;
    }
    mid[tid] = q4_swiglu_scalar(gate[tid], up[tid], args.clamp_f32);
}

// 2. Legacy baseline weighted reduce.
// Dispatch: grid = (ceil(d_model / 64), n_tok, 1) threadgroups of (64, 1, 1).
kernel void kernel_q4_weighted_reduce_f32(
        constant q4_ep2_reduce_args & args    [[buffer(0)]],
        device const float * down_out         [[buffer(1)]],
        constant q4_ep2_tok_reduce * tok_meta [[buffer(2)]],
        device float * y_out                  [[buffer(3)]],
        uint2 gid                             [[thread_position_in_grid]]) {
    if (gid.x >= args.d_model || gid.y >= args.n_tok) {
        return;
    }
    const uint32_t tok = gid.y;
    const uint32_t r = gid.x;
    const uint32_t max_k = min(args.ne20, 16u);
    const uint32_t cnt = min(tok_meta[tok].count, max_k);
    const uint64_t out_idx = (uint64_t)tok * (uint64_t)args.d_model + (uint64_t)r;
    float acc = (args.accum != 0u) ? y_out[out_idx] : 0.0f;
    const uint64_t base = (uint64_t)tok * (uint64_t)args.ne20 * (uint64_t)args.d_model + (uint64_t)r;
    for (uint32_t k = 0u; k < cnt; ++k) {
        const float w = tok_meta[tok].weights[k];
        const float v = down_out[base + (uint64_t)k * (uint64_t)args.d_model];
        acc = fma(w, v, acc);
    }
    y_out[out_idx] = acc;
}

// 3. Phase 6a in-place float4 SwiGLU (precondition: args.n_elems % 4 == 0, 16 B aligned buffers).
// Dispatch: ceil((n_elems / 4) / 256) threadgroups of 256.
kernel void kernel_q4_swiglu_clamp_inplace_f32(
        constant q4_ep2_swiglu_args & args [[buffer(0)]],
        device float4 * gate_mid           [[buffer(1)]],
        device const float4 * up           [[buffer(2)]],
        uint tid                           [[thread_position_in_grid]]) {
    if ((args.n_elems & 3u) != 0u) {
        return;
    }
    const uint32_t n_vec4 = args.n_elems >> 2;
    if (tid >= n_vec4) {
        return;
    }
    const float4 g = gate_mid[tid];
    const float4 u = up[tid];
    const float c = args.clamp_f32;
    gate_mid[tid] = float4(
        q4_swiglu_scalar(g.x, u.x, c),
        q4_swiglu_scalar(g.y, u.y, c),
        q4_swiglu_scalar(g.z, u.z, c),
        q4_swiglu_scalar(g.w, u.w, c));
}

// 4. Phase 6a float4 weighted reduce (precondition: args.d_model % 4 == 0, 16 B aligned buffers).
// Dispatch: grid = (ceil((d_model / 4) / 64), n_tok, 1) threadgroups of (64, 1, 1).
kernel void kernel_q4_weighted_reduce_vec4_f32(
        constant q4_ep2_reduce_args & args    [[buffer(0)]],
        device const float4 * down_out        [[buffer(1)]],
        constant q4_ep2_tok_reduce * tok_meta [[buffer(2)]],
        device float4 * y_out                 [[buffer(3)]],
        uint2 gid                             [[thread_position_in_grid]]) {
    if ((args.d_model & 3u) != 0u) {
        return;
    }
    const uint32_t d_model4 = args.d_model >> 2;
    if (gid.x >= d_model4 || gid.y >= args.n_tok) {
        return;
    }
    const uint32_t tok = gid.y;
    const uint32_t r4 = gid.x;
    const uint32_t max_k = min(args.ne20, 16u);
    const uint32_t cnt = min(tok_meta[tok].count, max_k);
    const uint64_t out_idx = (uint64_t)tok * (uint64_t)d_model4 + (uint64_t)r4;
    float4 acc = (args.accum != 0u) ? y_out[out_idx] : float4(0.0f);
    const uint64_t base = (uint64_t)tok * (uint64_t)args.ne20 * (uint64_t)d_model4 + (uint64_t)r4;
    for (uint32_t k = 0u; k < cnt; ++k) {
        const float w = tok_meta[tok].weights[k];
        const float4 v = down_out[base + (uint64_t)k * (uint64_t)d_model4];
        acc = fma(float4(w), v, acc);
    }
    y_out[out_idx] = acc;
}

// 5. Phase 6b GPU activation decode (FP16 or Q8_256 -> FP32 xBuf) with bit-level NaN/Inf guard.
// Dispatch: grid = (ceil(d_model / 256), n_tok, 1) threadgroups of (256, 1, 1).
kernel void kernel_q4_ep2_decode_act(
        constant q4_ep2_decode_args & args [[buffer(0)]],
        device const uchar * x_raw         [[buffer(1)]],
        device float * x_out               [[buffer(2)]],
        device atomic_uint * status_flag   [[buffer(3)]],
        uint2 gid                          [[thread_position_in_grid]]) {
    if (gid.y >= args.n_tok) {
        return;
    }
    const uint32_t tok = gid.y;
    const uint32_t idx = gid.x;
    if (args.d_model == 0u || args.d_model > 4096u || (args.d_model & 255u) != 0u || args.act_fmt > 1u) {
        if (idx == 0u && tok == 0u) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
        return;
    }
    if (idx >= args.d_model) {
        return;
    }
    const uint64_t out_idx = (uint64_t)tok * (uint64_t)args.d_model + (uint64_t)idx;

    if (args.act_fmt == 0u) {
        const uint64_t row_bytes = (uint64_t)args.d_model * 2ULL;
        device const uchar * p = x_raw + (uint64_t)tok * row_bytes + (uint64_t)idx * 2ULL;
        const ushort hb = ushort(p[0]) | (ushort(p[1]) << 8);
        if (!q4_f16_bits_is_finite(hb)) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
            x_out[out_idx] = 0.0f;
            return;
        }
        x_out[out_idx] = float(as_type<half>(hb));
        return;
    }

    // act_fmt == 1u: Q8_ACT (Q8_256: d_model int8 qs followed by d_model/256 FP32 scales).
    const uint32_t n_blk = args.d_model >> 8;
    const uint64_t row_bytes = (uint64_t)args.d_model + (uint64_t)n_blk * 4ULL;
    device const uchar * row = x_raw + (uint64_t)tok * row_bytes;
    const uint32_t b = idx >> 8;
    device const uchar * sp = row + args.d_model + (uint64_t)b * 4ULL;
    const uint32_t dbits = uint32_t(sp[0]) |
                           (uint32_t(sp[1]) << 8) |
                           (uint32_t(sp[2]) << 16) |
                           (uint32_t(sp[3]) << 24);
    const float d = as_type<float>(dbits);
    if (!q4_f32_is_finite(d)) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        x_out[out_idx] = 0.0f;
        return;
    }
    const char q = as_type<char>(row[idx]);
    const float val = d * float(q);
    if (!q4_f32_is_finite(val)) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        x_out[out_idx] = 0.0f;
        return;
    }
    x_out[out_idx] = val;
}

static inline void q4_ep2_emit_q8_0_block(
        float val,
        bool val_finite,
        uint32_t tok,
        uint32_t blk,
        uint32_t n_blk,
        ushort tiisg,
        device uchar * y_q8_out,
        device atomic_uint * status_flag) {
    const bool bad_any = simd_any(!val_finite);
    const float safe_val = val_finite ? val : 0.0f;
    const float amax = simd_max(fabs(safe_val));
    const bool ok_amax = q4_f32_is_finite(amax);
    const float raw_d = ok_amax ? precise::divide(amax, 127.0f) : 0.0f;
    const half dh = half(raw_d);
    const bool ok_dh = q4_f16_is_finite(dh);
    const float d_ex = ok_dh ? float(dh) : 0.0f;
    const bool ok_dex = q4_f32_is_finite(d_ex);
    const bool blk_ok = (!bad_any) && ok_amax && ok_dh && ok_dex;

    if (!blk_ok && tiisg == 0u) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
    }

    const float id = (blk_ok && d_ex > 0.0f) ? precise::divide(1.0f, d_ex) : 0.0f;
    const float scaled = safe_val * id;
    int32_t q = 0;
    if (blk_ok) {
        if (!q4_f32_is_finite(scaled)) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        } else {
            const float clamped = clamp(scaled, -127.0f, 127.0f);
            q = clamp(int32_t(rint(clamped)), -127, 127);
        }
    }

    // Q8_0 block stride is 34 bytes (2-byte aligned, NOT 4-byte aligned): byte stores only.
    device uchar * ob = y_q8_out + ((uint64_t)tok * (uint64_t)n_blk + (uint64_t)blk) * 34ULL;
    if (tiisg == 0u) {
        const ushort dh_bits = blk_ok ? as_type<ushort>(dh) : ushort(0u);
        ob[0] = uchar(dh_bits & 0xFFu);
        ob[1] = uchar((dh_bits >> 8) & 0xFFu);
    }
    ob[2u + tiisg] = as_type<uchar>(char(q));
}

// 6. Phase 6b fused weighted reduce + Q8_0 wire pack (strictly accum == 0 single-wave).
// Matches q4_pack_q8_0 in MochiEP2Server.mm.
// Dispatch: grid = (ceil(d_model / 64), n_tok, 1) threadgroups of (64, 1, 1) (2 blocks/TG).
kernel void kernel_q4_ep2_reduce_q8_0(
        constant q4_ep2_reduce_args & args    [[buffer(0)]],
        device const float * down_out         [[buffer(1)]],
        constant q4_ep2_tok_reduce * tok_meta [[buffer(2)]],
        device uchar * y_q8_out               [[buffer(3)]],
        device atomic_uint * status_flag      [[buffer(4)]],
        uint3 tgpig                           [[threadgroup_position_in_grid]],
        ushort tiisg                          [[thread_index_in_simdgroup]],
        ushort sgitg                          [[simdgroup_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t blk = tgpig.x * 2u + (uint32_t)sgitg;
    if (tok >= args.n_tok) {
        return;
    }
    if (args.accum != 0u || args.d_model == 0u || (args.d_model & 31u) != 0u) {
        if (tgpig.x == 0u && sgitg == 0u && tok == 0u && tiisg == 0u) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint32_t n_blk = args.d_model >> 5;
    if (blk >= n_blk) {
        return;
    }
    const uint32_t r = blk * 32u + (uint32_t)tiisg;
    const uint32_t max_k = min(args.ne20, 16u);
    const uint32_t cnt = min(tok_meta[tok].count, max_k);
    const uint64_t base = (uint64_t)tok * (uint64_t)args.ne20 * (uint64_t)args.d_model + (uint64_t)r;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < cnt; ++k) {
        const float w = tok_meta[tok].weights[k];
        const float v = down_out[base + (uint64_t)k * (uint64_t)args.d_model];
        acc = fma(w, v, acc);
    }
    q4_ep2_emit_q8_0_block(acc, q4_f32_is_finite(acc), tok, blk, n_blk, tiisg, y_q8_out, status_flag);
}

// 7. Phase 6b fused weighted reduce + FP16 wire pack (strictly accum == 0 single-wave).
// Matches q4_f32_to_f16_vec_checked in MochiEP2Server.mm.
// Dispatch: grid = (ceil(d_model / 64), n_tok, 1) threadgroups of (64, 1, 1).
kernel void kernel_q4_ep2_reduce_f16(
        constant q4_ep2_reduce_args & args    [[buffer(0)]],
        device const float * down_out         [[buffer(1)]],
        constant q4_ep2_tok_reduce * tok_meta [[buffer(2)]],
        device uchar * y_f16_out              [[buffer(3)]],
        device atomic_uint * status_flag      [[buffer(4)]],
        uint2 gid                             [[thread_position_in_grid]]) {
    if (gid.y >= args.n_tok) {
        return;
    }
    if (args.accum != 0u || args.d_model == 0u || (args.d_model & 1u) != 0u) {
        if (gid.x == 0u && gid.y == 0u) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
        return;
    }
    if (gid.x >= args.d_model) {
        return;
    }
    const uint32_t tok = gid.y;
    const uint32_t r = gid.x;
    const uint32_t max_k = min(args.ne20, 16u);
    const uint32_t cnt = min(tok_meta[tok].count, max_k);
    const uint64_t base = (uint64_t)tok * (uint64_t)args.ne20 * (uint64_t)args.d_model + (uint64_t)r;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < cnt; ++k) {
        const float w = tok_meta[tok].weights[k];
        const float v = down_out[base + (uint64_t)k * (uint64_t)args.d_model];
        acc = fma(w, v, acc);
    }
    const uint64_t out_off = ((uint64_t)tok * (uint64_t)args.d_model + (uint64_t)r) * 2ULL;
    ushort hb = 0u;
    if (!q4_f32_is_finite(acc)) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
    } else {
        const half h = half(acc);
        if (!q4_f16_is_finite(h)) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        } else {
            hb = as_type<ushort>(h);
        }
    }
    y_f16_out[out_off] = uchar(hb & 0xFFu);
    y_f16_out[out_off + 1u] = uchar((hb >> 8) & 0xFFu);
}

// 8. Multi-wave helper: pack FP32 yBuf -> Q8_0 wire bytes with IEEE finite guard.
// Dispatch: grid = (ceil(d_model / 64), n_tok, 1) threadgroups of (64, 1, 1).
kernel void kernel_q4_ep2_pack_q8_0_f32(
        constant q4_ep2_pack_args & args [[buffer(0)]],
        device const float * y_in        [[buffer(1)]],
        device uchar * y_q8_out          [[buffer(2)]],
        device atomic_uint * status_flag [[buffer(3)]],
        uint3 tgpig                      [[threadgroup_position_in_grid]],
        ushort tiisg                     [[thread_index_in_simdgroup]],
        ushort sgitg                     [[simdgroup_index_in_threadgroup]]) {
    const uint32_t tok = tgpig.y;
    const uint32_t blk = tgpig.x * 2u + (uint32_t)sgitg;
    if (tok >= args.n_tok) {
        return;
    }
    if (args.d_model == 0u || (args.d_model & 31u) != 0u) {
        if (tgpig.x == 0u && sgitg == 0u && tok == 0u && tiisg == 0u) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        }
        return;
    }
    const uint32_t n_blk = args.d_model >> 5;
    if (blk >= n_blk) {
        return;
    }
    const uint32_t r = blk * 32u + (uint32_t)tiisg;
    const float v = y_in[(uint64_t)tok * (uint64_t)args.d_model + (uint64_t)r];
    q4_ep2_emit_q8_0_block(v, q4_f32_is_finite(v), tok, blk, n_blk, tiisg, y_q8_out, status_flag);
}

// 9. Multi-wave helper: pack FP32 yBuf -> FP16 wire bytes with IEEE finite guard.
// Dispatch: grid = (ceil(d_model / 64), n_tok, 1) threadgroups of (64, 1, 1).
kernel void kernel_q4_ep2_pack_f16_f32(
        constant q4_ep2_pack_args & args [[buffer(0)]],
        device const float * y_in        [[buffer(1)]],
        device uchar * y_f16_out         [[buffer(2)]],
        device atomic_uint * status_flag [[buffer(3)]],
        uint2 gid                        [[thread_position_in_grid]]) {
    if (gid.y >= args.n_tok || gid.x >= args.d_model) {
        return;
    }
    const uint64_t idx = (uint64_t)gid.y * (uint64_t)args.d_model + (uint64_t)gid.x;
    const float v = y_in[idx];
    ushort hb = 0u;
    if (!q4_f32_is_finite(v)) {
        atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
    } else {
        const half h = half(v);
        if (!q4_f16_is_finite(h)) {
            atomic_fetch_or_explicit(status_flag, 1u, memory_order_relaxed);
        } else {
            hb = as_type<ushort>(h);
        }
    }
    const uint64_t out_off = idx * 2ULL;
    y_f16_out[out_off] = uchar(hb & 0xFFu);
    y_f16_out[out_off + 1u] = uchar((hb >> 8) & 0xFFu);
}

// 10. Phase 6b fused IQ4_XS gate + up + clamp SwiGLU writing mid[tok, k, row].
// 24 buffer slots matching ws_q4_gemm.metal ABI; processes r=0 then r=1 sequentially
// to preserve lean register pressure while loading x4 once per (sb, p).
// Dispatch: grid = (ceil(ne01 / 8), tbl->n_unique, 1), tg = (32, 4, 1).
kernel void kernel_q4_ep2_gu_swiglu_f32(
        constant q4_ep2_gu_args & args           [[buffer(0)]],
        device const char * src0_fb              [[buffer(1)]],
        device const char * src1                 [[buffer(2)]],
        device const q4_ep2_ws_bucket_table * tbl [[buffer(3)]],
        device char * dst                        [[buffer(4)]],
        constant q4_ep2_exp_loc * exp_base_locs  [[buffer(5)]],
        device const char * stg_buf              [[buffer(6)]],
        device const char * t1_0                 [[buffer(7)]],
        device const char * t1_1                 [[buffer(8)]],
        device const char * t1_2                 [[buffer(9)]],
        device const char * t1_3                 [[buffer(10)]],
        device const char * t1_4                 [[buffer(11)]],
        device const char * t1_5                 [[buffer(12)]],
        device const char * t1_6                 [[buffer(13)]],
        device const char * t1_7                 [[buffer(14)]],
        device const char * t1_8                 [[buffer(15)]],
        device const char * t1_9                 [[buffer(16)]],
        device const char * t1_10                [[buffer(17)]],
        device const char * t1_11                [[buffer(18)]],
        device const char * t1_12                [[buffer(19)]],
        device const char * t1_13                [[buffer(20)]],
        device const char * t1_14                [[buffer(21)]],
        device const char * t1_15                [[buffer(22)]],
        device const char * t2_buf               [[buffer(23)]],
        uint3 tgpig                              [[threadgroup_position_in_grid]],
        ushort tiisg                             [[thread_index_in_simdgroup]],
        ushort sgitg                             [[simdgroup_index_in_threadgroup]]) {
    if (!q4_ep2_gu_args_valid(args) || tbl->overflow != 0u) {
        return;
    }
    const uint32_t n_u = min(tbl->n_unique, Q4_EP2_MAX_BUCKETS);
    if (tgpig.y >= n_u) {
        return;
    }
    device const q4_ep2_ws_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, Q4_EP2_MAX_PAIRS);
    const int32_t expert_id = bk->expert_id;
    if (c_e == 0u || expert_id < 0 || expert_id >= args.ws.ne02) {
        return;
    }

    const q4_ep2_exp_loc loc = exp_base_locs[expert_id];
    if ((loc.byte_off & 3u) != 0u) {
        return;
    }
    device const char * w_exp = q4_ep2_resolve_exp_ptr(
        loc,
        src0_fb, stg_buf,
        t1_0, t1_1, t1_2, t1_3, t1_4, t1_5, t1_6, t1_7,
        t1_8, t1_9, t1_10, t1_11, t1_12, t1_13, t1_14, t1_15,
        t2_buf);
    if (!w_exp) {
        return;
    }

    device const char * w_gate_base = w_exp + (uint64_t)args.gate_off;
    device const char * w_up_base = w_exp + (uint64_t)args.up_off;
    const int32_t r0_base = (int32_t)((tgpig.x * Q4_EP2_NSG + (uint32_t)sgitg) * (uint32_t)Q4_EP2_NR0);
    const uint32_t n_sb = (uint32_t)(args.ws.ne00 / 32);

    for (int r = 0; r < Q4_EP2_NR0; ++r) {
        const int32_t row = r0_base + r;
        if (row >= args.ws.ne01) {
            break;
        }
        const uint64_t row_off = (uint64_t)row * args.ws.nb01;
        device const char * w_gate_row = w_gate_base + row_off;
        device const char * w_up_row = w_up_base + row_off;
        for (uint32_t p = 0u; p < c_e; ++p) {
            const uint32_t pair = bk->pairs[p];
            const uint32_t tok = pair >> 4;
            const uint32_t k = pair & 0xFu;
            if (tok >= (uint32_t)args.ws.ne21 || k >= (uint32_t)args.ws.ne20) {
                continue;
            }
            const uint32_t i11 = (args.ws.ne11 <= 1) ? 0u : min(k, (uint32_t)(args.ws.ne11 - 1));
            device const float * xp = (device const float *)(src1 + (uint64_t)tok * args.ws.nb12 + (uint64_t)i11 * args.ws.nb11);

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint32_t sb = (uint32_t)tiisg; sb < n_sb; sb += 32u) {
                const uint32_t ib = sb >> 3;
                const uint32_t ib32 = sb & 7u;
                device const q4_ep2_block_iq4_xs * bg = (device const q4_ep2_block_iq4_xs *)w_gate_row + ib;
                device const q4_ep2_block_iq4_xs * bu = (device const q4_ep2_block_iq4_xs *)w_up_row + ib;
                const uint32_t l_shift = 4u * (ib32 & 1u);
                const uint32_t h_shift = 2u * ib32;
                const int32_t ls_g = (int32_t)((((uint32_t)bg->scales_l[ib32 >> 1] >> l_shift) & 0xFu) |
                                               ((((uint32_t)bg->scales_h >> h_shift) & 0x3u) << 4));
                const int32_t ls_u = (int32_t)((((uint32_t)bu->scales_l[ib32 >> 1] >> l_shift) & 0xFu) |
                                               ((((uint32_t)bu->scales_h >> h_shift) & 0x3u) << 4));
                const float dl_g = float(bg->d) * float(ls_g - 32);
                const float dl_u = float(bu->d) * float(ls_u - 32);
                device const uint32_t * qpg = (device const uint32_t *)bg->qs + 4u * ib32;
                device const uint32_t * qpu = (device const uint32_t *)bu->qs + 4u * ib32;
                device const float4 * x4 = (device const float4 *)(xp + sb * 32u);

                float sg = 0.0f;
                float su = 0.0f;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 xv = x4[j];
                    const uint32_t ag = qpg[j] & 0x0F0F0F0Fu;
                    const uint32_t au = qpu[j] & 0x0F0F0F0Fu;
                    sg += dot(float4(kvalues_iq4nl_ep2[ ag        & 0xFu],
                                     kvalues_iq4nl_ep2[(ag >>  8) & 0xFu],
                                     kvalues_iq4nl_ep2[(ag >> 16) & 0xFu],
                                     kvalues_iq4nl_ep2[(ag >> 24) & 0xFu]), xv);
                    su += dot(float4(kvalues_iq4nl_ep2[ au        & 0xFu],
                                     kvalues_iq4nl_ep2[(au >>  8) & 0xFu],
                                     kvalues_iq4nl_ep2[(au >> 16) & 0xFu],
                                     kvalues_iq4nl_ep2[(au >> 24) & 0xFu]), xv);
                }
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float4 xv = x4[j + 4u];
                    const uint32_t ag = (qpg[j] >> 4u) & 0x0F0F0F0Fu;
                    const uint32_t au = (qpu[j] >> 4u) & 0x0F0F0F0Fu;
                    sg += dot(float4(kvalues_iq4nl_ep2[ ag        & 0xFu],
                                     kvalues_iq4nl_ep2[(ag >>  8) & 0xFu],
                                     kvalues_iq4nl_ep2[(ag >> 16) & 0xFu],
                                     kvalues_iq4nl_ep2[(ag >> 24) & 0xFu]), xv);
                    su += dot(float4(kvalues_iq4nl_ep2[ au        & 0xFu],
                                     kvalues_iq4nl_ep2[(au >>  8) & 0xFu],
                                     kvalues_iq4nl_ep2[(au >> 16) & 0xFu],
                                     kvalues_iq4nl_ep2[(au >> 24) & 0xFu]), xv);
                }
                acc_g += dl_g * sg;
                acc_u += dl_u * su;
            }
            const float g = simd_sum(acc_g);
            const float u = simd_sum(acc_u);
            if (tiisg == 0u) {
                const float mval = q4_swiglu_scalar(g, u, args.clamp_f32);
                ((device float *)(dst + (uint64_t)tok * args.ws.dst_nb2 + (uint64_t)k * args.ws.dst_nb1))[row] = mval;
            }
        }
    }
}
