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
//   - Alignment: src1 activation rows and Q4_K expert/row bases must be
//     16-byte aligned; IQ4_XS expert/row bases must be 8-byte aligned
//     (satisfied by all standard ggml tensors with ne00 % 256 == 0 and Metal buffers).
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
//
// v2 design (post Cloud Mac Job A profiling):
//   - Zero threadgroup shared memory & zero threadgroup_barrier stalls:
//     activations (64 KiB IQ4_XS / 128 KiB Q4_K at B=8) stay L1/L2-resident and
//     broadcast natively across simdgroups without cooperative staging.
//   - Pass bucket by device pointer (not 72 B value copy) and process the 2 rows
//     per simdgroup sequentially with Q4_P_TILE=4 scalar accumulators so register
//     pressure drops sharply (targeting maxTotalThreadsPerThreadgroup = 1024).
//   - Uses 64-bit uint2 loads for IQ4_XS qs (8 B aligned) and 128-bit uint4 loads
//     for Q4_K qs (16 B aligned).

#include <metal_stdlib>
using namespace metal;

#define QK_K           256
#define Q4_MAX_TOK     16
#define Q4_MAX_BUCKETS 128
#define Q4_MAX_PAIRS   16
#define Q4_WS_NR0      2
#define Q4_WS_NSG      4
#define Q4_P_TILE      4u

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

static inline bool q4_pair_valid(uint32_t pair, constant q4_ws_kargs & args) {
    return ((pair >> 4) < (uint32_t)args.ne21) && ((pair & 0xFu) < (uint32_t)args.ne20);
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

static inline float q4_dot_iq4xs_sub32(uint2 qlo, uint2 qhi, device const float4 * x4) {
    // Split lo (x0..x3) before hi (x4..x7) to keep live vector registers low.
    float s = q4_dot_iq4xs_4(qlo.x, 0u, x4[0]);
    s += q4_dot_iq4xs_4(qlo.y, 0u, x4[1]);
    s += q4_dot_iq4xs_4(qhi.x, 0u, x4[2]);
    s += q4_dot_iq4xs_4(qhi.y, 0u, x4[3]);
    s += q4_dot_iq4xs_4(qlo.x, 4u, x4[4]);
    s += q4_dot_iq4xs_4(qlo.y, 4u, x4[5]);
    s += q4_dot_iq4xs_4(qhi.x, 4u, x4[6]);
    s += q4_dot_iq4xs_4(qhi.y, 4u, x4[7]);
    return s;
}

static inline float q4_dot_q4k_4(uint32_t q, uint32_t shift, float4 x) {
    const uint32_t a = (q >> shift) & 0x0F0F0F0Fu;
    return dot(float4(float( a        & 0xFu),
                      float((a >>  8) & 0xFu),
                      float((a >> 16) & 0xFu),
                      float((a >> 24) & 0xFu)), x);
}

static inline float q4_dot_q4k_sub16(
        uint4 qv, uint32_t shift, float dl, float ml, device const float4 * x4) {
    float4 xv = x4[0];
    float xsum = (xv.x + xv.y) + (xv.z + xv.w);
    float dp = q4_dot_q4k_4(qv.x, shift, xv);
    xv = x4[1];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    dp += q4_dot_q4k_4(qv.y, shift, xv);
    xv = x4[2];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    dp += q4_dot_q4k_4(qv.z, shift, xv);
    xv = x4[3];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    dp += q4_dot_q4k_4(qv.w, shift, xv);
    return dl * dp - ml * xsum;
}

static inline void q4_store_one(
        device char * dst,
        constant q4_ws_kargs & args,
        uint32_t pair,
        int32_t row,
        ushort tiisg,
        float acc) {
    const float sum = simd_sum(acc);
    if (tiisg == 0) {
        const uint32_t tok = pair >> 4;
        const uint32_t k   = pair & 0xFu;
        ((device float *)(dst + (uint64_t)tok * args.dst_nb2 + (uint64_t)k * args.dst_nb1))[row] = sum;
    }
}

static inline void q4_run_iq4xs_row(
        device const char * w_row,
        device const char * src1,
        device const q4_ws_bucket * bk,
        device char * dst,
        constant q4_ws_kargs & args,
        uint32_t c_e,
        uint32_t n_sb,
        int32_t row,
        ushort tiisg) {
    if (c_e == 1u) {
        const uint32_t pair0 = bk->pairs[0];
        if (!q4_pair_valid(pair0, args)) return;
        device const float * xp = q4_x_ptr(src1, args, pair0);
        float acc = 0.0f;
        for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
            const int32_t ib   = (int32_t)(sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);
            device const block_iq4_xs * b = (device const block_iq4_xs *)w_row + ib;
            const float d0 = q4_iq4xs_scale(b, ib32);
            device const uint2 * qp = (device const uint2 *)(b->qs + 16 * ib32);
            device const float4 * x4 = (device const float4 *)(xp + sb * 32u);
            acc += d0 * q4_dot_iq4xs_sub32(qp[0], qp[1], x4);
        }
        q4_store_one(dst, args, pair0, row, tiisg, acc);
        return;
    }

    for (uint32_t p0 = 0u; p0 < c_e; p0 += Q4_P_TILE) {
        const uint32_t np = min(Q4_P_TILE, c_e - p0);
        const uint32_t pr0 = bk->pairs[p0 + 0u];
        const uint32_t pr1 = (np > 1u) ? bk->pairs[p0 + 1u] : 0u;
        const uint32_t pr2 = (np > 2u) ? bk->pairs[p0 + 2u] : 0u;
        const uint32_t pr3 = (np > 3u) ? bk->pairs[p0 + 3u] : 0u;
        const bool ok0 = q4_pair_valid(pr0, args);
        const bool ok1 = (np > 1u) && q4_pair_valid(pr1, args);
        const bool ok2 = (np > 2u) && q4_pair_valid(pr2, args);
        const bool ok3 = (np > 3u) && q4_pair_valid(pr3, args);
        device const float * xp0 = ok0 ? q4_x_ptr(src1, args, pr0) : nullptr;
        device const float * xp1 = ok1 ? q4_x_ptr(src1, args, pr1) : nullptr;
        device const float * xp2 = ok2 ? q4_x_ptr(src1, args, pr2) : nullptr;
        device const float * xp3 = ok3 ? q4_x_ptr(src1, args, pr3) : nullptr;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
            const int32_t ib   = (int32_t)(sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);
            device const block_iq4_xs * b = (device const block_iq4_xs *)w_row + ib;
            const float d0 = q4_iq4xs_scale(b, ib32);
            device const uint2 * qp = (device const uint2 *)(b->qs + 16 * ib32);
            const uint2 qlo = qp[0];
            const uint2 qhi = qp[1];
            const uint32_t xoff = sb * 32u;
            if (ok0) a0 += d0 * q4_dot_iq4xs_sub32(qlo, qhi, (device const float4 *)(xp0 + xoff));
            if (ok1) a1 += d0 * q4_dot_iq4xs_sub32(qlo, qhi, (device const float4 *)(xp1 + xoff));
            if (ok2) a2 += d0 * q4_dot_iq4xs_sub32(qlo, qhi, (device const float4 *)(xp2 + xoff));
            if (ok3) a3 += d0 * q4_dot_iq4xs_sub32(qlo, qhi, (device const float4 *)(xp3 + xoff));
        }
        if (ok0) q4_store_one(dst, args, pr0, row, tiisg, a0);
        if (ok1) q4_store_one(dst, args, pr1, row, tiisg, a1);
        if (ok2) q4_store_one(dst, args, pr2, row, tiisg, a2);
        if (ok3) q4_store_one(dst, args, pr3, row, tiisg, a3);
    }
}

static inline void q4_run_q4k_row(
        device const char * w_row,
        device const char * src1,
        device const q4_ws_bucket * bk,
        device char * dst,
        constant q4_ws_kargs & args,
        uint32_t c_e,
        uint32_t n_hsb,
        int32_t row,
        ushort tiisg) {
    if (c_e == 1u) {
        const uint32_t pair0 = bk->pairs[0];
        if (!q4_pair_valid(pair0, args)) return;
        device const float * xp = q4_x_ptr(src1, args, pair0);
        float acc = 0.0f;
        for (uint32_t hsb = tiisg; hsb < n_hsb; hsb += 32u) {
            const int32_t ib  = (int32_t)(hsb >> 4);
            const int32_t il  = (int32_t)(hsb & 15u);
            const int32_t is  = (il >> 2) * 2;
            const int32_t il2 = il & 3;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            const int32_t qs_off = (il >> 2) * 32 + 16 * (il & 1);
            device const block_q4_K * b = (device const block_q4_K *)w_row + ib;
            const uchar2 sc = q4_get_scale_min_k4(is, il2 >> 1, b->scales);
            const float dl = float(b->d) * float(sc[0]);
            const float ml = float(b->dmin) * float(sc[1]);
            const uint4 qv = *(device const uint4 *)(b->qs + qs_off);
            device const float4 * x4 = (device const float4 *)(xp + hsb * 16u);
            acc += q4_dot_q4k_sub16(qv, shift, dl, ml, x4);
        }
        q4_store_one(dst, args, pair0, row, tiisg, acc);
        return;
    }

    for (uint32_t p0 = 0u; p0 < c_e; p0 += Q4_P_TILE) {
        const uint32_t np = min(Q4_P_TILE, c_e - p0);
        const uint32_t pr0 = bk->pairs[p0 + 0u];
        const uint32_t pr1 = (np > 1u) ? bk->pairs[p0 + 1u] : 0u;
        const uint32_t pr2 = (np > 2u) ? bk->pairs[p0 + 2u] : 0u;
        const uint32_t pr3 = (np > 3u) ? bk->pairs[p0 + 3u] : 0u;
        const bool ok0 = q4_pair_valid(pr0, args);
        const bool ok1 = (np > 1u) && q4_pair_valid(pr1, args);
        const bool ok2 = (np > 2u) && q4_pair_valid(pr2, args);
        const bool ok3 = (np > 3u) && q4_pair_valid(pr3, args);
        device const float * xp0 = ok0 ? q4_x_ptr(src1, args, pr0) : nullptr;
        device const float * xp1 = ok1 ? q4_x_ptr(src1, args, pr1) : nullptr;
        device const float * xp2 = ok2 ? q4_x_ptr(src1, args, pr2) : nullptr;
        device const float * xp3 = ok3 ? q4_x_ptr(src1, args, pr3) : nullptr;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t hsb = tiisg; hsb < n_hsb; hsb += 32u) {
            const int32_t ib  = (int32_t)(hsb >> 4);
            const int32_t il  = (int32_t)(hsb & 15u);
            const int32_t is  = (il >> 2) * 2;
            const int32_t il2 = il & 3;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            const int32_t qs_off = (il >> 2) * 32 + 16 * (il & 1);
            device const block_q4_K * b = (device const block_q4_K *)w_row + ib;
            const uchar2 sc = q4_get_scale_min_k4(is, il2 >> 1, b->scales);
            const float dl = float(b->d) * float(sc[0]);
            const float ml = float(b->dmin) * float(sc[1]);
            const uint4 qv = *(device const uint4 *)(b->qs + qs_off);
            const uint32_t xoff = hsb * 16u;
            if (ok0) a0 += q4_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp0 + xoff));
            if (ok1) a1 += q4_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp1 + xoff));
            if (ok2) a2 += q4_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp2 + xoff));
            if (ok3) a3 += q4_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp3 + xoff));
        }
        if (ok0) q4_store_one(dst, args, pr0, row, tiisg, a0);
        if (ok1) q4_store_one(dst, args, pr1, row, tiisg, a1);
        if (ok2) q4_store_one(dst, args, pr2, row, tiisg, a2);
        if (ok3) q4_store_one(dst, args, pr3, row, tiisg, a3);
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
    device const q4_ws_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, (uint32_t)Q4_MAX_PAIRS);
    const int32_t expert_id = bk->expert_id;
    if (c_e == 0u || expert_id < 0 || expert_id >= args.ne02) return;

    device const char * w_exp = q4_resolve_exp_ptr(
        locs[expert_id], expert_id, args.nb02,
        src0_fb, stg_buf,
        t1_0, t1_1, t1_2, t1_3, t1_4, t1_5, t1_6, t1_7,
        t1_8, t1_9, t1_10, t1_11, t1_12, t1_13, t1_14, t1_15,
        t2_buf);

    const int32_t r0_base = (int32_t)((tgpig.x * Q4_WS_NSG + sgitg) * Q4_WS_NR0);
    const uint32_t n_sb = (uint32_t)(args.ne00 / 32);

    if (r0_base < args.ne01) {
        q4_run_iq4xs_row(w_exp + (uint64_t)r0_base * args.nb01, src1, bk, dst, args, c_e, n_sb, r0_base, tiisg);
    }
    if (r0_base + 1 < args.ne01) {
        q4_run_iq4xs_row(w_exp + (uint64_t)(r0_base + 1) * args.nb01, src1, bk, dst, args, c_e, n_sb, r0_base + 1, tiisg);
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
    device const q4_ws_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, (uint32_t)Q4_MAX_PAIRS);
    const int32_t expert_id = bk->expert_id;
    if (c_e == 0u || expert_id < 0 || expert_id >= args.ne02) return;

    device const char * w_exp = q4_resolve_exp_ptr(
        locs[expert_id], expert_id, args.nb02,
        src0_fb, stg_buf,
        t1_0, t1_1, t1_2, t1_3, t1_4, t1_5, t1_6, t1_7,
        t1_8, t1_9, t1_10, t1_11, t1_12, t1_13, t1_14, t1_15,
        t2_buf);

    const int32_t r0_base = (int32_t)((tgpig.x * Q4_WS_NSG + sgitg) * Q4_WS_NR0);
    const uint32_t n_hsb = (uint32_t)(args.ne00 / 16);

    if (r0_base < args.ne01) {
        q4_run_q4k_row(w_exp + (uint64_t)r0_base * args.nb01, src1, bk, dst, args, c_e, n_hsb, r0_base, tiisg);
    }
    if (r0_base + 1 < args.ne01) {
        q4_run_q4k_row(w_exp + (uint64_t)(r0_base + 1) * args.nb01, src1, bk, dst, args, c_e, n_hsb, r0_base + 1, tiisg);
    }
}
