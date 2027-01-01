// Weight-stationary zero-copy Metal MUL_MAT_ID kernels for Qwen4-35B-A3B
// IQ4_XS (gate/up, type 23, 136 B/blk, 557,056 B/expert, K=2048, N=512) and
// Q4_K   (down,    type 12, 144 B/blk, 589,824 B/expert, K=512,  N=2048).
//
// Contract (CPU-prepacked bucket table, zero GPU bucket-build dispatch):
//   - Caller builds q4_ws_bucket_table on CPU, splitting any expert with >16
//     routed (tok, k) pairs into multiple buckets so every (tok, k) pair
//     appears in at most one bucket. tbl->n_unique is the total bucket count
//     (including split buckets), <= Q4_MAX_BUCKETS (128).
//   - If the CPU packer cannot fit all pairs into Q4_MAX_BUCKETS, it sets
//     tbl->overflow = 1; kernels exit immediately without writing dst.
//   - Caller dispatches grid = (ceil(ne01 / 8), tbl->n_unique, 1), tg = (32, 4, 1)
//     (skip dispatch when tbl->n_unique == 0).
//   - Kernels only write dst slots listed in tbl->buckets[0..n_unique-1].
//     Caller must zero (or ignore) any tail output rows [eff_ne21, full_ne21)
//     and any slots corresponding to invalid expert IDs (e < 0 || e >= ne02).
//   - src1 activation rows must be 16-byte aligned (guaranteed when ne00 % 256 == 0
//     and src1 base/strides are 16-byte aligned).
//
// Buffer bindings (both kernels):
//   buffer(0)     : constant q4_ws_kargs & args           (88 B, arm64 C layout)
//   buffer(1)     : device const char * src0_fb           (buf_id == 0 / default)
//   buffer(2)     : device const char * src1              (f32 activations)
//   buffer(3)     : device const q4_ws_bucket_table * tbl (CPU-prepacked, 9,224 B)
//   buffer(4)     : device char * dst                     (f32 output)
//   buffer(5)     : constant q4_exp_loc * locs            (ne02 entries, 8 B each)
//   buffer(6)     : device const char * stg_buf           (buf_id == 1)
//   buffer(7..22) : device const char * t1_0 .. t1_15     (buf_id == 3..18)
//   buffer(23)    : device const char * t2_buf            (buf_id == 2)

#include <metal_stdlib>
using namespace metal;

#define QK_K               256
#define Q4_MAX_TOK         16
#define Q4_MAX_BUCKETS     128
#define Q4_MAX_PAIRS       16
#define Q4_WS_NR0          2
#define Q4_WS_NSG          4
#define Q4_P_TILE          8u
#define Q4_IQ4XS_TG_STRIDE 9u // padded from 8 to reduce shared-memory bank conflicts
#define Q4_Q4K_TG_STRIDE   5u // padded from 4 to reduce shared-memory bank conflicts

constant float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
};

struct block_iq4_xs {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};

struct block_q4_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
};

struct q4_exp_loc {
    uint32_t byte_off;
    uint32_t buf_id;
};

struct q4_ws_bucket {
    int32_t  expert_id;
    uint32_t count;
    uint32_t pairs[Q4_MAX_PAIRS]; // packed: (tok << 4) | k
};

struct q4_ws_bucket_table {
    uint32_t     n_unique; // total bucket count including split buckets
    uint32_t     overflow;
    q4_ws_bucket buckets[Q4_MAX_BUCKETS];
};

// Exact arm64 C layout (88 bytes, align 8):
//   0:ne00 4:ne01 8:ne02 16:nb01 24:nb02 32:ne11 40:nb11 48:nb12
//   56:ne20 60:ne21 64:nb21 72:dst_nb1 80:dst_nb2
struct q4_ws_kargs {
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

static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size mismatch");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");
static_assert(sizeof(q4_exp_loc) == 8, "q4_exp_loc size mismatch");
static_assert(sizeof(q4_ws_bucket) == 72, "q4_ws_bucket size mismatch");
static_assert(sizeof(q4_ws_bucket_table) == 9224, "q4_ws_bucket_table size mismatch");
static_assert(sizeof(q4_ws_kargs) == 88, "q4_ws_kargs size mismatch");

static inline bool q4_args_valid(constant q4_ws_kargs & args) {
    return args.ne00 > 0 && (args.ne00 % QK_K) == 0 &&
           args.ne01 > 0 && args.ne02 > 0 &&
           args.ne11 > 0 &&
           args.ne20 > 0 && args.ne20 <= 16 &&
           args.ne21 > 0 && args.ne21 <= Q4_MAX_TOK;
}

static inline device const float * q4_x_ptr(
        device const char * src1,
        constant q4_ws_kargs & args,
        uint32_t pair) {
    const uint32_t tok = pair >> 4;
    const uint32_t k   = pair & 0xFu;
    const uint32_t i11 = (args.ne11 <= 1) ? 0u : min(k, (uint32_t)(args.ne11 - 1));
    return (device const float *)(src1 + (uint64_t)tok * args.nb12 + (uint64_t)i11 * args.nb11);
}

static inline uchar2 q4_get_scale_min_k4(int j, int k, device const uchar * q) {
    return j < 4
        ? uchar2{ uchar(q[j + 0 + k] & 63u), uchar(q[j + 4 + k] & 63u) }
        : uchar2{ uchar((q[j + 4 + k] & 0xFu) | ((q[j - 4 + k] & 0xC0u) >> 2)),
                  uchar((q[j + 4 + k] >> 4)   | ((q[j + 0 + k] & 0xC0u) >> 2)) };
}

static inline float q4_iq4xs_scale(device const block_iq4_xs * xb, int32_t ib32) {
    const uint32_t sl = (uint32_t)xb->scales_l[ib32 >> 1];
    const uint32_t sh = (uint32_t)xb->scales_h;
    const int32_t ls = (int32_t)(((sl >> (4u * (uint32_t)(ib32 & 1))) & 0xFu) |
                                 (((sh >> (2u * (uint32_t)ib32)) & 0x3u) << 4));
    return float(xb->d) * float(ls - 32);
}

static inline device const char * q4_resolve_exp_ptr(
        q4_exp_loc loc,
        int32_t expert_id,
        uint64_t nb02,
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
        default: return src0_fb + (uint64_t)expert_id * nb02;
    }
}

static inline float q4_dot_iq4xs_4(uint32_t q, uint32_t shift, float4 x) {
    const uint32_t a = (q >> shift) & 0x0F0F0F0Fu;
    return dot(float4(kvalues_iq4nl_f[ a        & 0xFu],
                      kvalues_iq4nl_f[(a >>  8) & 0xFu],
                      kvalues_iq4nl_f[(a >> 16) & 0xFu],
                      kvalues_iq4nl_f[(a >> 24) & 0xFu]), x);
}

static inline float q4_dot_q4k_4(uint32_t q, uint32_t shift, float4 x) {
    const uint32_t a = (q >> shift) & 0x0F0F0F0Fu;
    return dot(float4(float( a        & 0xFu),
                      float((a >>  8) & 0xFu),
                      float((a >> 16) & 0xFu),
                      float((a >> 24) & 0xFu)), x);
}

static inline void q4_stage_x32(threadgroup float4 * tg_x,
                                device const float * xp,
                                uint32_t sb_base, uint32_t n_sb,
                                ushort tiisg, ushort sgitg) {
    const uint32_t sb = sb_base + tiisg;
    if (sb < n_sb) {
        device const float4 * src4 = (device const float4 *)(xp + sb * 32u);
        threadgroup float4 * dst4 = tg_x + (uint32_t)tiisg * Q4_IQ4XS_TG_STRIDE;
        dst4[(uint32_t)sgitg * 2u + 0u] = src4[(uint32_t)sgitg * 2u + 0u];
        dst4[(uint32_t)sgitg * 2u + 1u] = src4[(uint32_t)sgitg * 2u + 1u];
    }
}

static inline void q4_stage_x16(threadgroup float4 * tg_x,
                                device const float * xp,
                                uint32_t hsb_base, uint32_t n_hsb,
                                ushort tiisg, ushort sgitg) {
    const uint32_t hsb = hsb_base + tiisg;
    if (hsb < n_hsb) {
        device const float4 * src4 = (device const float4 *)(xp + hsb * 16u);
        tg_x[(uint32_t)tiisg * Q4_Q4K_TG_STRIDE + (uint32_t)sgitg] = src4[(uint32_t)sgitg];
    }
}

static inline void q4_iq4xs_pair_accum(
        threadgroup float4 * tg_x,
        device const float * xp,
        uint32_t sb_base, uint32_t n_sb,
        bool active,
        ushort tiisg, ushort sgitg,
        float d0, float d1,
        uint32_t q00, uint32_t q01, uint32_t q02, uint32_t q03,
        uint32_t q10, uint32_t q11, uint32_t q12, uint32_t q13,
        thread float & acc0, thread float & acc1) {
    q4_stage_x32(tg_x, xp, sb_base, n_sb, tiisg, sgitg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
        threadgroup const float4 * xr = tg_x + (uint32_t)tiisg * Q4_IQ4XS_TG_STRIDE;
        float s0 = 0.0f;
        float s1 = 0.0f;
        // Split lo (x0..x3) before loading hi (x4..x7); stream 1 float4 at a time.
        float4 xv = xr[0];
        s0 += q4_dot_iq4xs_4(q00, 0u, xv);
        s1 += q4_dot_iq4xs_4(q10, 0u, xv);
        xv = xr[1];
        s0 += q4_dot_iq4xs_4(q01, 0u, xv);
        s1 += q4_dot_iq4xs_4(q11, 0u, xv);
        xv = xr[2];
        s0 += q4_dot_iq4xs_4(q02, 0u, xv);
        s1 += q4_dot_iq4xs_4(q12, 0u, xv);
        xv = xr[3];
        s0 += q4_dot_iq4xs_4(q03, 0u, xv);
        s1 += q4_dot_iq4xs_4(q13, 0u, xv);

        xv = xr[4];
        s0 += q4_dot_iq4xs_4(q00, 4u, xv);
        s1 += q4_dot_iq4xs_4(q10, 4u, xv);
        xv = xr[5];
        s0 += q4_dot_iq4xs_4(q01, 4u, xv);
        s1 += q4_dot_iq4xs_4(q11, 4u, xv);
        xv = xr[6];
        s0 += q4_dot_iq4xs_4(q02, 4u, xv);
        s1 += q4_dot_iq4xs_4(q12, 4u, xv);
        xv = xr[7];
        s0 += q4_dot_iq4xs_4(q03, 4u, xv);
        s1 += q4_dot_iq4xs_4(q13, 4u, xv);

        acc0 += d0 * s0;
        acc1 += d1 * s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void q4_q4k_pair_accum(
        threadgroup float4 * tg_x,
        device const float * xp,
        uint32_t hsb_base, uint32_t n_hsb,
        bool active,
        ushort tiisg, ushort sgitg,
        uint32_t shift,
        float dl0, float ml0, float dl1, float ml1,
        uint32_t q00, uint32_t q01, uint32_t q02, uint32_t q03,
        uint32_t q10, uint32_t q11, uint32_t q12, uint32_t q13,
        thread float & acc0, thread float & acc1) {
    q4_stage_x16(tg_x, xp, hsb_base, n_hsb, tiisg, sgitg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
        threadgroup const float4 * xr = tg_x + (uint32_t)tiisg * Q4_Q4K_TG_STRIDE;
        float xsum = 0.0f;
        float dp0 = 0.0f;
        float dp1 = 0.0f;

        float4 xv = xr[0];
        xsum += (xv.x + xv.y) + (xv.z + xv.w);
        dp0 += q4_dot_q4k_4(q00, shift, xv);
        dp1 += q4_dot_q4k_4(q10, shift, xv);
        xv = xr[1];
        xsum += (xv.x + xv.y) + (xv.z + xv.w);
        dp0 += q4_dot_q4k_4(q01, shift, xv);
        dp1 += q4_dot_q4k_4(q11, shift, xv);
        xv = xr[2];
        xsum += (xv.x + xv.y) + (xv.z + xv.w);
        dp0 += q4_dot_q4k_4(q02, shift, xv);
        dp1 += q4_dot_q4k_4(q12, shift, xv);
        xv = xr[3];
        xsum += (xv.x + xv.y) + (xv.z + xv.w);
        dp0 += q4_dot_q4k_4(q03, shift, xv);
        dp1 += q4_dot_q4k_4(q13, shift, xv);

        acc0 += dl0 * dp0 - ml0 * xsum;
        acc1 += dl1 * dp1 - ml1 * xsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void q4_store_pair(
        device char * dst,
        constant q4_ws_kargs & args,
        uint32_t pair,
        int32_t r0_base,
        ushort tiisg,
        float acc0, float acc1) {
    const uint32_t tok = pair >> 4;
    const uint32_t k   = pair & 0xFu;
    if (tok >= (uint32_t)args.ne21 || k >= (uint32_t)args.ne20) return;
    const float sum0 = simd_sum(acc0);
    const float sum1 = simd_sum(acc1);
    if (tiisg == 0) {
        device float * d_ptr = (device float *)(dst + (uint64_t)tok * args.dst_nb2 + (uint64_t)k * args.dst_nb1);
        if (r0_base < args.ne01)     d_ptr[r0_base]     = sum0;
        if (r0_base + 1 < args.ne01) d_ptr[r0_base + 1] = sum1;
    }
}

// Dispatch:
//   grid = (ceil(ne01 / 8), tbl->n_unique, 1), tg = (32, 4, 1)
kernel void kernel_mul_mm_id_iq4_xs_ws_f32(
        constant q4_ws_kargs & args           [[buffer(0)]],
        device const char * src0_fb           [[buffer(1)]],
        device const char * src1              [[buffer(2)]],
        device const q4_ws_bucket_table * tbl [[buffer(3)]],
        device char * dst                     [[buffer(4)]],
        constant q4_exp_loc * locs            [[buffer(5)]],
        device const char * stg_buf           [[buffer(6)]],
        device const char * t1_0              [[buffer(7)]],
        device const char * t1_1              [[buffer(8)]],
        device const char * t1_2              [[buffer(9)]],
        device const char * t1_3              [[buffer(10)]],
        device const char * t1_4              [[buffer(11)]],
        device const char * t1_5              [[buffer(12)]],
        device const char * t1_6              [[buffer(13)]],
        device const char * t1_7              [[buffer(14)]],
        device const char * t1_8              [[buffer(15)]],
        device const char * t1_9              [[buffer(16)]],
        device const char * t1_10             [[buffer(17)]],
        device const char * t1_11             [[buffer(18)]],
        device const char * t1_12             [[buffer(19)]],
        device const char * t1_13             [[buffer(20)]],
        device const char * t1_14             [[buffer(21)]],
        device const char * t1_15             [[buffer(22)]],
        device const char * t2_buf            [[buffer(23)]],
        uint3 tgpig                           [[threadgroup_position_in_grid]],
        ushort tiisg                          [[thread_index_in_simdgroup]],
        ushort sgitg                          [[simdgroup_index_in_threadgroup]]) {
    if (!q4_args_valid(args) || tbl->overflow != 0u) return;
    const uint32_t n_u = min(tbl->n_unique, (uint32_t)Q4_MAX_BUCKETS);
    if (tgpig.y >= n_u) return;
    const q4_ws_bucket bk = tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk.count, (uint32_t)Q4_MAX_PAIRS);
    if (c_e == 0u || bk.expert_id < 0 || bk.expert_id >= args.ne02) return;

    device const char * w_exp = q4_resolve_exp_ptr(
        locs[bk.expert_id], bk.expert_id, args.nb02,
        src0_fb, stg_buf,
        t1_0, t1_1, t1_2, t1_3, t1_4, t1_5, t1_6, t1_7,
        t1_8, t1_9, t1_10, t1_11, t1_12, t1_13, t1_14, t1_15,
        t2_buf);

    const int32_t r0_base = (int32_t)((tgpig.x * Q4_WS_NSG + sgitg) * Q4_WS_NR0);
    const uint32_t n_sb = (uint32_t)(args.ne00 / 32);
    const bool has_r0 = (r0_base < args.ne01);
    const bool has_r1 = (r0_base + 1 < args.ne01);

    // Fast path: single routed pair skips tg_x staging and threadgroup barriers.
    if (c_e == 1u) {
        const uint32_t pair0 = bk.pairs[0];
        if ((pair0 >> 4) >= (uint32_t)args.ne21 || (pair0 & 0xFu) >= (uint32_t)args.ne20) return;
        device const float * xp = q4_x_ptr(src1, args, pair0);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
            const int32_t ib   = (int32_t)(sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);
            device const float4 * x4 = (device const float4 *)(xp + sb * 32u);
            if (has_r0) {
                device const block_iq4_xs * b0 =
                    (device const block_iq4_xs *)(w_exp + (uint64_t)r0_base * args.nb01) + ib;
                const float d0 = q4_iq4xs_scale(b0, ib32);
                device const uint32_t * qp0 = (device const uint32_t *)b0->qs + 4 * ib32;
                float s0 = 0.0f;
                for (uint32_t j = 0u; j < 4u; ++j) s0 += q4_dot_iq4xs_4(qp0[j], 0u, x4[j]);
                for (uint32_t j = 0u; j < 4u; ++j) s0 += q4_dot_iq4xs_4(qp0[j], 4u, x4[j + 4u]);
                acc0 += d0 * s0;
            }
            if (has_r1) {
                device const block_iq4_xs * b1 =
                    (device const block_iq4_xs *)(w_exp + (uint64_t)(r0_base + 1) * args.nb01) + ib;
                const float d1 = q4_iq4xs_scale(b1, ib32);
                device const uint32_t * qp1 = (device const uint32_t *)b1->qs + 4 * ib32;
                float s1 = 0.0f;
                for (uint32_t j = 0u; j < 4u; ++j) s1 += q4_dot_iq4xs_4(qp1[j], 0u, x4[j]);
                for (uint32_t j = 0u; j < 4u; ++j) s1 += q4_dot_iq4xs_4(qp1[j], 4u, x4[j + 4u]);
                acc1 += d1 * s1;
            }
        }
        q4_store_pair(dst, args, pair0, r0_base, tiisg, acc0, acc1);
        return;
    }

    // Padded [32][9] shared buffer (4,608 B) reduces bank conflicts vs [32][8].
    threadgroup float4 tg_x[32u * Q4_IQ4XS_TG_STRIDE];

    for (uint32_t p0 = 0u; p0 < c_e; p0 += Q4_P_TILE) {
        const uint32_t np = min(Q4_P_TILE, c_e - p0);
        float acc0[Q4_P_TILE];
        float acc1[Q4_P_TILE];
        #pragma unroll
        for (uint32_t lp = 0u; lp < Q4_P_TILE; ++lp) {
            acc0[lp] = 0.0f;
            acc1[lp] = 0.0f;
        }

        for (uint32_t sb_base = 0u; sb_base < n_sb; sb_base += 32u) {
            const uint32_t sb = sb_base + tiisg;
            const bool active = (sb < n_sb);
            const int32_t ib   = (int32_t)(sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);

            float d0 = 0.0f, d1 = 0.0f;
            uint32_t q00 = 0u, q01 = 0u, q02 = 0u, q03 = 0u;
            uint32_t q10 = 0u, q11 = 0u, q12 = 0u, q13 = 0u;

            if (active) {
                if (has_r0) {
                    device const block_iq4_xs * b0 =
                        (device const block_iq4_xs *)(w_exp + (uint64_t)r0_base * args.nb01) + ib;
                    d0 = q4_iq4xs_scale(b0, ib32);
                    device const uint32_t * qp0 = (device const uint32_t *)b0->qs + 4 * ib32;
                    q00 = qp0[0]; q01 = qp0[1]; q02 = qp0[2]; q03 = qp0[3];
                }
                if (has_r1) {
                    device const block_iq4_xs * b1 =
                        (device const block_iq4_xs *)(w_exp + (uint64_t)(r0_base + 1) * args.nb01) + ib;
                    d1 = q4_iq4xs_scale(b1, ib32);
                    device const uint32_t * qp1 = (device const uint32_t *)b1->qs + 4 * ib32;
                    q10 = qp1[0]; q11 = qp1[1]; q12 = qp1[2]; q13 = qp1[3];
                }
            }

            #pragma unroll
            for (uint32_t lp = 0u; lp < Q4_P_TILE; ++lp) {
                if (lp < np) {
                    const uint32_t pair = bk.pairs[p0 + lp];
                    if ((pair >> 4) < (uint32_t)args.ne21 && (pair & 0xFu) < (uint32_t)args.ne20) {
                        q4_iq4xs_pair_accum(
                            tg_x, q4_x_ptr(src1, args, pair), sb_base, n_sb,
                            active, tiisg, sgitg,
                            d0, d1, q00, q01, q02, q03, q10, q11, q12, q13,
                            acc0[lp], acc1[lp]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t lp = 0u; lp < Q4_P_TILE; ++lp) {
            if (lp < np) {
                q4_store_pair(dst, args, bk.pairs[p0 + lp], r0_base, tiisg, acc0[lp], acc1[lp]);
            }
        }
    }
}

// Dispatch:
//   grid = (ceil(ne01 / 8), tbl->n_unique, 1), tg = (32, 4, 1)
// 16 weights per lane -> K=512 fits in 1 pass of 32 lanes (100% SIMD util).
kernel void kernel_mul_mm_id_q4_k_ws_f32(
        constant q4_ws_kargs & args           [[buffer(0)]],
        device const char * src0_fb           [[buffer(1)]],
        device const char * src1              [[buffer(2)]],
        device const q4_ws_bucket_table * tbl [[buffer(3)]],
        device char * dst                     [[buffer(4)]],
        constant q4_exp_loc * locs            [[buffer(5)]],
        device const char * stg_buf           [[buffer(6)]],
        device const char * t1_0              [[buffer(7)]],
        device const char * t1_1              [[buffer(8)]],
        device const char * t1_2              [[buffer(9)]],
        device const char * t1_3              [[buffer(10)]],
        device const char * t1_4              [[buffer(11)]],
        device const char * t1_5              [[buffer(12)]],
        device const char * t1_6              [[buffer(13)]],
        device const char * t1_7              [[buffer(14)]],
        device const char * t1_8              [[buffer(15)]],
        device const char * t1_9              [[buffer(16)]],
        device const char * t1_10             [[buffer(17)]],
        device const char * t1_11             [[buffer(18)]],
        device const char * t1_12             [[buffer(19)]],
        device const char * t1_13             [[buffer(20)]],
        device const char * t1_14             [[buffer(21)]],
        device const char * t1_15             [[buffer(22)]],
        device const char * t2_buf            [[buffer(23)]],
        uint3 tgpig                           [[threadgroup_position_in_grid]],
        ushort tiisg                          [[thread_index_in_simdgroup]],
        ushort sgitg                          [[simdgroup_index_in_threadgroup]]) {
    if (!q4_args_valid(args) || tbl->overflow != 0u) return;
    const uint32_t n_u = min(tbl->n_unique, (uint32_t)Q4_MAX_BUCKETS);
    if (tgpig.y >= n_u) return;
    const q4_ws_bucket bk = tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk.count, (uint32_t)Q4_MAX_PAIRS);
    if (c_e == 0u || bk.expert_id < 0 || bk.expert_id >= args.ne02) return;

    device const char * w_exp = q4_resolve_exp_ptr(
        locs[bk.expert_id], bk.expert_id, args.nb02,
        src0_fb, stg_buf,
        t1_0, t1_1, t1_2, t1_3, t1_4, t1_5, t1_6, t1_7,
        t1_8, t1_9, t1_10, t1_11, t1_12, t1_13, t1_14, t1_15,
        t2_buf);

    const int32_t r0_base = (int32_t)((tgpig.x * Q4_WS_NSG + sgitg) * Q4_WS_NR0);
    const uint32_t n_hsb = (uint32_t)(args.ne00 / 16);
    const bool has_r0 = (r0_base < args.ne01);
    const bool has_r1 = (r0_base + 1 < args.ne01);

    // Fast path: single routed pair skips tg_x staging and threadgroup barriers.
    if (c_e == 1u) {
        const uint32_t pair0 = bk.pairs[0];
        if ((pair0 >> 4) >= (uint32_t)args.ne21 || (pair0 & 0xFu) >= (uint32_t)args.ne20) return;
        device const float * xp = q4_x_ptr(src1, args, pair0);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t hsb = tiisg; hsb < n_hsb; hsb += 32u) {
            const int32_t ib  = (int32_t)(hsb >> 4);
            const int32_t il  = (int32_t)(hsb & 15u);
            const int32_t is  = (il >> 2) * 2;
            const int32_t il2 = il & 3;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            const int32_t qs_off = (il >> 2) * 32 + 16 * (il & 1);
            device const float4 * x4 = (device const float4 *)(xp + hsb * 16u);

            float xsum = 0.0f;
            float dp0 = 0.0f, dp1 = 0.0f;
            float dl0 = 0.0f, ml0 = 0.0f, dl1 = 0.0f, ml1 = 0.0f;
            device const uint32_t * qp0 = nullptr;
            device const uint32_t * qp1 = nullptr;
            if (has_r0) {
                device const block_q4_K * b0 =
                    (device const block_q4_K *)(w_exp + (uint64_t)r0_base * args.nb01) + ib;
                const uchar2 sc0 = q4_get_scale_min_k4(is, il2 >> 1, b0->scales);
                dl0 = float(b0->d) * float(sc0[0]);
                ml0 = float(b0->dmin) * float(sc0[1]);
                qp0 = (device const uint32_t *)(b0->qs + qs_off);
            }
            if (has_r1) {
                device const block_q4_K * b1 =
                    (device const block_q4_K *)(w_exp + (uint64_t)(r0_base + 1) * args.nb01) + ib;
                const uchar2 sc1 = q4_get_scale_min_k4(is, il2 >> 1, b1->scales);
                dl1 = float(b1->d) * float(sc1[0]);
                ml1 = float(b1->dmin) * float(sc1[1]);
                qp1 = (device const uint32_t *)(b1->qs + qs_off);
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float4 xv = x4[j];
                xsum += (xv.x + xv.y) + (xv.z + xv.w);
                if (has_r0) dp0 += q4_dot_q4k_4(qp0[j], shift, xv);
                if (has_r1) dp1 += q4_dot_q4k_4(qp1[j], shift, xv);
            }
            if (has_r0) acc0 += dl0 * dp0 - ml0 * xsum;
            if (has_r1) acc1 += dl1 * dp1 - ml1 * xsum;
        }
        q4_store_pair(dst, args, pair0, r0_base, tiisg, acc0, acc1);
        return;
    }

    // Padded [32][5] shared buffer (2,560 B) reduces bank conflicts vs [32][4].
    threadgroup float4 tg_x[32u * Q4_Q4K_TG_STRIDE];

    for (uint32_t p0 = 0u; p0 < c_e; p0 += Q4_P_TILE) {
        const uint32_t np = min(Q4_P_TILE, c_e - p0);
        float acc0[Q4_P_TILE];
        float acc1[Q4_P_TILE];
        #pragma unroll
        for (uint32_t lp = 0u; lp < Q4_P_TILE; ++lp) {
            acc0[lp] = 0.0f;
            acc1[lp] = 0.0f;
        }

        for (uint32_t hsb_base = 0u; hsb_base < n_hsb; hsb_base += 32u) {
            const uint32_t hsb = hsb_base + tiisg;
            const bool active = (hsb < n_hsb);
            const int32_t ib  = (int32_t)(hsb >> 4);
            const int32_t il  = (int32_t)(hsb & 15u);
            const int32_t is  = (il >> 2) * 2;
            const int32_t il2 = il & 3;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            const int32_t qs_off = (il >> 2) * 32 + 16 * (il & 1);

            float dl0 = 0.0f, ml0 = 0.0f, dl1 = 0.0f, ml1 = 0.0f;
            uint32_t q00 = 0u, q01 = 0u, q02 = 0u, q03 = 0u;
            uint32_t q10 = 0u, q11 = 0u, q12 = 0u, q13 = 0u;

            if (active) {
                if (has_r0) {
                    device const block_q4_K * b0 =
                        (device const block_q4_K *)(w_exp + (uint64_t)r0_base * args.nb01) + ib;
                    const uchar2 sc0 = q4_get_scale_min_k4(is, il2 >> 1, b0->scales);
                    dl0 = float(b0->d) * float(sc0[0]);
                    ml0 = float(b0->dmin) * float(sc0[1]);
                    device const uint32_t * qp0 = (device const uint32_t *)(b0->qs + qs_off);
                    q00 = qp0[0]; q01 = qp0[1]; q02 = qp0[2]; q03 = qp0[3];
                }
                if (has_r1) {
                    device const block_q4_K * b1 =
                        (device const block_q4_K *)(w_exp + (uint64_t)(r0_base + 1) * args.nb01) + ib;
                    const uchar2 sc1 = q4_get_scale_min_k4(is, il2 >> 1, b1->scales);
                    dl1 = float(b1->d) * float(sc1[0]);
                    ml1 = float(b1->dmin) * float(sc1[1]);
                    device const uint32_t * qp1 = (device const uint32_t *)(b1->qs + qs_off);
                    q10 = qp1[0]; q11 = qp1[1]; q12 = qp1[2]; q13 = qp1[3];
                }
            }

            #pragma unroll
            for (uint32_t lp = 0u; lp < Q4_P_TILE; ++lp) {
                if (lp < np) {
                    const uint32_t pair = bk.pairs[p0 + lp];
                    if ((pair >> 4) < (uint32_t)args.ne21 && (pair & 0xFu) < (uint32_t)args.ne20) {
                        q4_q4k_pair_accum(
                            tg_x, q4_x_ptr(src1, args, pair), hsb_base, n_hsb,
                            active, tiisg, sgitg, shift,
                            dl0, ml0, dl1, ml1, q00, q01, q02, q03, q10, q11, q12, q13,
                            acc0[lp], acc1[lp]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t lp = 0u; lp < Q4_P_TILE; ++lp) {
            if (lp < np) {
                q4_store_pair(dst, args, bk.pairs[p0 + lp], r0_base, tiisg, acc0[lp], acc1[lp]);
            }
        }
    }
}
