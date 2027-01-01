// Cloud Mac Apple Silicon Metal validation and benchmark harness for ws_q4_gemm.metal.
// Covers:
//   (a) Loads compiled default.metallib and reports GPU + PSO occupancy telemetry.
//   (b) Exact ggml scalar double-precision parity for IQ4_XS and Q4_K across
//       M=1,4,6,8,16, ne11=1 and 8, buf_id 0..18, split buckets (>16 pairs/expert),
//       non-contiguous strides, odd ne01 tails, overflow guard, full Qwen4 shapes,
//       and a naive single-token mul_mv baseline shader.
//   (c) Latency/bandwidth benchmark (median + p90, >=50 timed iterations after warmup)
//       for WS-GEMM vs naive mul_mv at B=1,4,6,8 (8, 28, 39, 50 unique experts/layer).
//   (d) Live XNU Tier-2 purgeability probe (VM_FLAGS_PURGABLE vs setPurgeableState)
//       measuring task_vm_info.phys_footprint before/after and GPU read validity.
//   (e) Live MTLIOCommandQueue random 557,056 B / 589,824 B benchmark (QD=1,8,16,32,
//       uncoalesced vs coalesced) on a temporary 1 GiB file cleaned up immediately.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/task_info.h>
#include <mach/vm_map.h>
#include <mach/vm_purgable.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

// Host mirror matching ws_q4_gemm.metal and mochi_ws_gemm.h (arm64 C layout).
static constexpr int QK_K = 256;
static constexpr int Q4_MAX_TOK = 16;
static constexpr int Q4_MAX_BUCKETS = 128;
static constexpr int Q4_MAX_PAIRS = 16;
static constexpr int Q4_T1_BUFS = 16;

static constexpr int QWEN4_NE02 = 256;
static constexpr int QWEN4_TOP_K = 8;
static constexpr int QWEN4_IQ4XS_K = 2048;
static constexpr int QWEN4_IQ4XS_N = 512;
static constexpr int QWEN4_Q4K_K = 512;
static constexpr int QWEN4_Q4K_N = 2048;
static constexpr size_t QWEN4_IQ4XS_EXP_BYTES = 557056;
static constexpr size_t QWEN4_Q4K_EXP_BYTES = 589824;

static const float kIq4nlValues[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
};

struct block_iq4_xs {
    __fp16   d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};

struct block_q4_K {
    __fp16  d;
    __fp16  dmin;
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
    uint32_t pairs[Q4_MAX_PAIRS];
};

struct q4_ws_bucket_table {
    uint32_t     n_unique;
    uint32_t     overflow;
    q4_ws_bucket buckets[Q4_MAX_BUCKETS];
};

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
static_assert(offsetof(q4_ws_kargs, ne00) == 0, "ne00 offset");
static_assert(offsetof(q4_ws_kargs, ne01) == 4, "ne01 offset");
static_assert(offsetof(q4_ws_kargs, ne02) == 8, "ne02 offset");
static_assert(offsetof(q4_ws_kargs, nb01) == 16, "nb01 offset");
static_assert(offsetof(q4_ws_kargs, nb02) == 24, "nb02 offset");
static_assert(offsetof(q4_ws_kargs, ne11) == 32, "ne11 offset");
static_assert(offsetof(q4_ws_kargs, nb11) == 40, "nb11 offset");
static_assert(offsetof(q4_ws_kargs, nb12) == 48, "nb12 offset");
static_assert(offsetof(q4_ws_kargs, ne20) == 56, "ne20 offset");
static_assert(offsetof(q4_ws_kargs, ne21) == 60, "ne21 offset");
static_assert(offsetof(q4_ws_kargs, nb21) == 64, "nb21 offset");
static_assert(offsetof(q4_ws_kargs, dst_nb1) == 72, "dst_nb1 offset");
static_assert(offsetof(q4_ws_kargs, dst_nb2) == 80, "dst_nb2 offset");

static uint64_t rng_next(uint64_t & s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

static float rng_f32(uint64_t & s, float lo, float hi) {
    const float u = (float)((rng_next(s) >> 40) * (1.0 / 16777216.0));
    return lo + (hi - lo) * u;
}

static uint32_t rng_u32(uint64_t & s, uint32_t bound) {
    return (uint32_t)(rng_next(s) % bound);
}

// CPU prepacker matching ws_q4_gemm.metal contract.
// Splits experts with >16 routed (tok, k) pairs across multiple buckets.
static void q4_ws_pack_buckets(
        const uint8_t * ids_base,
        const q4_ws_kargs & args,
        q4_ws_bucket_table * out_tbl) {
    memset(out_tbl, 0, sizeof(*out_tbl));
    if (args.ne20 <= 0 || args.ne20 > 16 || args.ne21 <= 0 || args.ne21 > Q4_MAX_TOK) {
        out_tbl->overflow = 1u;
        return;
    }
    uint32_t n_u = 0u;
    uint32_t overflow = 0u;
    for (int32_t t = 0; t < args.ne21; ++t) {
        const int32_t * row = (const int32_t *)(ids_base + (uint64_t)t * args.nb21);
        for (int32_t k = 0; k < args.ne20; ++k) {
            const int32_t e = row[k];
            if (e < 0 || e >= args.ne02) continue;
            int32_t found = -1;
            for (uint32_t b = 0u; b < n_u; ++b) {
                if (out_tbl->buckets[b].expert_id == e &&
                    out_tbl->buckets[b].count < (uint32_t)Q4_MAX_PAIRS) {
                    found = (int32_t)b;
                    break;
                }
            }
            if (found < 0) {
                if (n_u >= (uint32_t)Q4_MAX_BUCKETS) {
                    overflow = 1u;
                    continue;
                }
                found = (int32_t)n_u++;
                out_tbl->buckets[found].expert_id = e;
                out_tbl->buckets[found].count = 0u;
            }
            const uint32_t c = out_tbl->buckets[found].count;
            out_tbl->buckets[found].pairs[c] = ((uint32_t)t << 4) | (uint32_t)k;
            out_tbl->buckets[found].count = c + 1u;
        }
    }
    out_tbl->n_unique = n_u;
    out_tbl->overflow = overflow;
}

static void ggml_get_scale_min_k4_ref(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j]     >> 6) << 4));
    }
}

static void dequant_row_iq4_xs_ref(const block_iq4_xs * x, double * y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const double d = (double)(float)x[i].d;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) |
                           (((x[i].scales_h >> (2 * ib)) & 3) << 4);
            const double dl = d * (double)(ls - 32);
            const uint8_t * qs = x[i].qs + 16 * ib;
            for (int j = 0; j < 16; ++j) {
                y[j]      = dl * (double)kIq4nlValues[qs[j] & 0xf];
                y[j + 16] = dl * (double)kIq4nlValues[qs[j] >> 4];
            }
            y += 32;
        }
    }
}

static void dequant_row_q4_k_ref(const block_q4_K * x, double * y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const double d = (double)(float)x[i].d;
        const double min = (double)(float)x[i].dmin;
        const uint8_t * q = x[i].qs;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc = 0, m = 0;
            ggml_get_scale_min_k4_ref(is + 0, x[i].scales, &sc, &m);
            const double d1 = d * (double)sc;
            const double m1 = min * (double)m;
            ggml_get_scale_min_k4_ref(is + 1, x[i].scales, &sc, &m);
            const double d2 = d * (double)sc;
            const double m2 = min * (double)m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (double)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (double)(q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

static void fill_iq4_xs_expert(uint8_t * dst, int ne00, int ne01, uint64_t nb01, uint64_t & seed) {
    const int nb = ne00 / QK_K;
    for (int r = 0; r < ne01; ++r) {
        block_iq4_xs * row = (block_iq4_xs *)(dst + (uint64_t)r * nb01);
        for (int b = 0; b < nb; ++b) {
            row[b].d = (__fp16)rng_f32(seed, 0.002f, 0.025f);
            row[b].scales_h = (uint16_t)(rng_next(seed) & 0xFFFFu);
            for (int s = 0; s < QK_K / 64; ++s) {
                row[b].scales_l[s] = (uint8_t)(rng_next(seed) & 0xFFu);
            }
            for (int q = 0; q < QK_K / 2; ++q) {
                row[b].qs[q] = (uint8_t)(rng_next(seed) & 0xFFu);
            }
        }
    }
}

static void fill_q4_k_expert(uint8_t * dst, int ne00, int ne01, uint64_t nb01, uint64_t & seed) {
    const int nb = ne00 / QK_K;
    for (int r = 0; r < ne01; ++r) {
        block_q4_K * row = (block_q4_K *)(dst + (uint64_t)r * nb01);
        for (int b = 0; b < nb; ++b) {
            row[b].d = (__fp16)rng_f32(seed, 0.002f, 0.03f);
            row[b].dmin = (__fp16)rng_f32(seed, 0.001f, 0.02f);
            for (int s = 0; s < 12; ++s) {
                row[b].scales[s] = (uint8_t)(rng_next(seed) & 0xFFu);
            }
            for (int q = 0; q < QK_K / 2; ++q) {
                row[b].qs[q] = (uint8_t)(rng_next(seed) & 0xFFu);
            }
        }
    }
}

// Runtime-compiled baseline shader (naive 1 pair per threadgroup, no weight sharing)
// and tiny checksum shader for the live XNU purgeability probes.
static const char * kAuxMetalSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

#define QK_K 256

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

static inline uchar2 naive_get_scale_min_k4(int j, int k, device const uchar * q) {
    return j < 4
        ? uchar2{ uchar(q[j + 0 + k] & 63u), uchar(q[j + 4 + k] & 63u) }
        : uchar2{ uchar((q[j + 4 + k] & 0xFu) | ((q[j - 4 + k] & 0xC0u) >> 2)),
                  uchar((q[j + 4 + k] >> 4)   | ((q[j + 0 + k] & 0xC0u) >> 2)) };
}

// Naive baseline: grid = (ceil(ne01 / 4), ne20, ne21), tg = (32, 4, 1)
kernel void kernel_naive_mul_mv_id_iq4_xs_f32(
        constant q4_ws_kargs & args [[buffer(0)]],
        device const char * src0    [[buffer(1)]],
        device const char * src1    [[buffer(2)]],
        device const char * ids     [[buffer(3)]],
        device char * dst           [[buffer(4)]],
        uint3 tgpig                 [[threadgroup_position_in_grid]],
        ushort tiisg                [[thread_index_in_simdgroup]],
        ushort sgitg                [[simdgroup_index_in_threadgroup]]) {
    const int32_t k = (int32_t)tgpig.y;
    const int32_t tok = (int32_t)tgpig.z;
    const int32_t row = (int32_t)(tgpig.x * 4u + sgitg);
    if (k >= args.ne20 || tok >= args.ne21 || row >= args.ne01) return;
    const int32_t e = ((device const int32_t *)(ids + (uint64_t)tok * args.nb21))[k];
    if (e < 0 || e >= args.ne02) return;
    const int32_t i11 = (args.ne11 <= 1) ? 0 : min(k, args.ne11 - 1);
    device const float * xp = (device const float *)(src1 + (uint64_t)tok * args.nb12 + (uint64_t)i11 * args.nb11);
    device const char * w_row = src0 + (uint64_t)e * args.nb02 + (uint64_t)row * args.nb01;
    const uint32_t n_sb = (uint32_t)(args.ne00 / 32);
    float acc = 0.0f;
    for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
        const int32_t ib = (int32_t)(sb >> 3);
        const int32_t ib32 = (int32_t)(sb & 7u);
        device const block_iq4_xs * b = (device const block_iq4_xs *)w_row + ib;
        const int32_t ls = (int32_t)((((uint32_t)b->scales_l[ib32 >> 1] >> (4u * (uint32_t)(ib32 & 1))) & 0xFu) |
                                     ((((uint32_t)b->scales_h >> (2u * (uint32_t)ib32)) & 0x3u) << 4));
        const float dl = float(b->d) * float(ls - 32);
        device const uint32_t * qp = (device const uint32_t *)b->qs + 4 * ib32;
        device const float4 * x4 = (device const float4 *)(xp + sb * 32u);
        float s = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t a = qp[j] & 0x0F0F0F0Fu;
            s += dot(float4(kvalues_iq4nl_f[a & 0xFu], kvalues_iq4nl_f[(a >> 8) & 0xFu],
                            kvalues_iq4nl_f[(a >> 16) & 0xFu], kvalues_iq4nl_f[(a >> 24) & 0xFu]), x4[j]);
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t a = (qp[j] >> 4u) & 0x0F0F0F0Fu;
            s += dot(float4(kvalues_iq4nl_f[a & 0xFu], kvalues_iq4nl_f[(a >> 8) & 0xFu],
                            kvalues_iq4nl_f[(a >> 16) & 0xFu], kvalues_iq4nl_f[(a >> 24) & 0xFu]), x4[j + 4u]);
        }
        acc += dl * s;
    }
    const float sum = simd_sum(acc);
    if (tiisg == 0) {
        ((device float *)(dst + (uint64_t)tok * args.dst_nb2 + (uint64_t)k * args.dst_nb1))[row] = sum;
    }
}

// Naive baseline: grid = (ceil(ne01 / 4), ne20, ne21), tg = (32, 4, 1)
kernel void kernel_naive_mul_mv_id_q4_k_f32(
        constant q4_ws_kargs & args [[buffer(0)]],
        device const char * src0    [[buffer(1)]],
        device const char * src1    [[buffer(2)]],
        device const char * ids     [[buffer(3)]],
        device char * dst           [[buffer(4)]],
        uint3 tgpig                 [[threadgroup_position_in_grid]],
        ushort tiisg                [[thread_index_in_simdgroup]],
        ushort sgitg                [[simdgroup_index_in_threadgroup]]) {
    const int32_t k = (int32_t)tgpig.y;
    const int32_t tok = (int32_t)tgpig.z;
    const int32_t row = (int32_t)(tgpig.x * 4u + sgitg);
    if (k >= args.ne20 || tok >= args.ne21 || row >= args.ne01) return;
    const int32_t e = ((device const int32_t *)(ids + (uint64_t)tok * args.nb21))[k];
    if (e < 0 || e >= args.ne02) return;
    const int32_t i11 = (args.ne11 <= 1) ? 0 : min(k, args.ne11 - 1);
    device const float * xp = (device const float *)(src1 + (uint64_t)tok * args.nb12 + (uint64_t)i11 * args.nb11);
    device const char * w_row = src0 + (uint64_t)e * args.nb02 + (uint64_t)row * args.nb01;
    const uint32_t n_hsb = (uint32_t)(args.ne00 / 16);
    float acc = 0.0f;
    for (uint32_t hsb = tiisg; hsb < n_hsb; hsb += 32u) {
        const int32_t ib = (int32_t)(hsb >> 4);
        const int32_t il = (int32_t)(hsb & 15u);
        const int32_t is = (il >> 2) * 2;
        const int32_t il2 = il & 3;
        const uint32_t shift = (il2 < 2) ? 0u : 4u;
        device const block_q4_K * b = (device const block_q4_K *)w_row + ib;
        const uchar2 sc = naive_get_scale_min_k4(is, il2 >> 1, b->scales);
        const float dl = float(b->d) * float(sc[0]);
        const float ml = float(b->dmin) * float(sc[1]);
        device const uint32_t * qp = (device const uint32_t *)(b->qs + (il >> 2) * 32 + 16 * (il & 1));
        device const float4 * x4 = (device const float4 *)(xp + hsb * 16u);
        float xsum = 0.0f, dp = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float4 xv = x4[j];
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            const uint32_t a = (qp[j] >> shift) & 0x0F0F0F0Fu;
            dp += dot(float4(float(a & 0xFu), float((a >> 8) & 0xFu),
                             float((a >> 16) & 0xFu), float((a >> 24) & 0xFu)), xv);
        }
        acc += dl * dp - ml * xsum;
    }
    const float sum = simd_sum(acc);
    if (tiisg == 0) {
        ((device float *)(dst + (uint64_t)tok * args.dst_nb2 + (uint64_t)k * args.dst_nb1))[row] = sum;
    }
}

// Reads one uint64 per 4 KiB page across the whole slab to test live GPU accessibility.
kernel void kernel_page_probe_xor(
        device const uint64_t * slab [[buffer(0)]],
        device atomic_uint * out_xor [[buffer(1)]],
        constant uint32_t & n_pages  [[buffer(2)]],
        uint gid                     [[thread_position_in_grid]]) {
    if (gid >= n_pages) return;
    const uint64_t v = slab[(uint64_t)gid * 512ULL];
    const uint32_t folded = (uint32_t)(v ^ (v >> 32));
    atomic_fetch_xor_explicit(out_xor, folded, memory_order_relaxed);
}

// --- Benchmark-only micro-ablation kernels (zero impact on ws_q4_gemm.metal) ---
struct ab_bucket {
    int32_t  expert_id;
    uint32_t count;
    uint32_t pairs[16];
};
struct ab_bucket_table {
    uint32_t  n_unique;
    uint32_t  overflow;
    ab_bucket buckets[128];
};

static inline float ab_lut_bit(uint32_t n) {
    const uint32_t w = (n & 8u) ? ((n & 4u) ? 0x71594535u : 0x26190D01u)
                                : ((n & 4u) ? 0xF6EADDCFu : 0xBFAD9881u);
    return float((int32_t)as_type<char>(uchar(w >> ((n & 3u) << 3))));
}

static inline float ab_dot_iq4xs_bit(uint32_t q, uint32_t shift, float4 x) {
    const uint32_t a = (q >> shift) & 0x0F0F0F0Fu;
    return dot(float4(ab_lut_bit(a & 0xFu), ab_lut_bit((a >> 8) & 0xFu),
                      ab_lut_bit((a >> 16) & 0xFu), ab_lut_bit((a >> 24) & 0xFu)), x);
}

static inline float ab_dot_iq4xs_shf(uint32_t q, uint32_t shift, float4 x, float lut_lane) {
    const uint32_t a = (q >> shift) & 0x0F0F0F0Fu;
    return dot(float4(simd_shuffle(lut_lane, ushort(a & 0xFu)),
                      simd_shuffle(lut_lane, ushort((a >> 8) & 0xFu)),
                      simd_shuffle(lut_lane, ushort((a >> 16) & 0xFu)),
                      simd_shuffle(lut_lane, ushort((a >> 24) & 0xFu))), x);
}

static inline float ab_dot_iq4xs_const(uint32_t q, uint32_t shift, float4 x) {
    const uint32_t a = (q >> shift) & 0x0F0F0F0Fu;
    return dot(float4(kvalues_iq4nl_f[a & 0xFu], kvalues_iq4nl_f[(a >> 8) & 0xFu],
                      kvalues_iq4nl_f[(a >> 16) & 0xFu], kvalues_iq4nl_f[(a >> 24) & 0xFu]), x);
}

static inline float ab_iq4xs_scale(device const block_iq4_xs * b, int32_t ib32) {
    const int32_t ls = (int32_t)((((uint32_t)b->scales_l[ib32 >> 1] >> (4u * (uint32_t)(ib32 & 1))) & 0xFu) |
                                 ((((uint32_t)b->scales_h >> (2u * (uint32_t)ib32)) & 0x3u) << 4));
    return float(b->d) * float(ls - 32);
}

static inline device const float * ab_x_ptr(device const char * src1, constant q4_ws_kargs & args, uint32_t pair) {
    const uint32_t tok = pair >> 4;
    const uint32_t k   = pair & 0xFu;
    const uint32_t i11 = (args.ne11 <= 1) ? 0u : min(k, (uint32_t)(args.ne11 - 1));
    return (device const float *)(src1 + (uint64_t)tok * args.nb12 + (uint64_t)i11 * args.nb11);
}

// NR0=1, tg=(32,8,1), constant LUT, uint2 qs loads
kernel void ab_iq4xs_nr1_tg8(
        constant q4_ws_kargs & args        [[buffer(0)]],
        device const char * src0           [[buffer(1)]],
        device const char * src1           [[buffer(2)]],
        device const ab_bucket_table * tbl [[buffer(3)]],
        device char * dst                  [[buffer(4)]],
        uint3 tgpig                        [[threadgroup_position_in_grid]],
        ushort tiisg                       [[thread_index_in_simdgroup]],
        ushort sgitg                       [[simdgroup_index_in_threadgroup]]) {
    const int32_t row = (int32_t)(tgpig.x * 8u + sgitg);
    if (tgpig.y >= tbl->n_unique || row >= args.ne01) return;
    device const ab_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, 16u);
    device const char * w_row = src0 + (uint64_t)bk->expert_id * args.nb02 + (uint64_t)row * args.nb01;
    const uint32_t n_sb = (uint32_t)(args.ne00 / 32);
    for (uint32_t p0 = 0u; p0 < c_e; p0 += 4u) {
        const uint32_t np = min(4u, c_e - p0);
        device const float * xp0 = ab_x_ptr(src1, args, bk->pairs[p0]);
        device const float * xp1 = (np > 1u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 1u]) : nullptr;
        device const float * xp2 = (np > 2u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 2u]) : nullptr;
        device const float * xp3 = (np > 3u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 3u]) : nullptr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
            device const block_iq4_xs * b = (device const block_iq4_xs *)w_row + (sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);
            const float d0 = ab_iq4xs_scale(b, ib32);
            device const uint2 * qp = (device const uint2 *)(b->qs + 16 * ib32);
            const uint2 qlo = qp[0], qhi = qp[1];
            const uint32_t xo = sb * 32u;
            if (np == 1u) {
                device const float4 * x4 = (device const float4 *)(xp0 + xo);
                a0 += d0 * (ab_dot_iq4xs_const(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_const(qlo.y, 0u, x4[1]) +
                            ab_dot_iq4xs_const(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_const(qhi.y, 0u, x4[3]) +
                            ab_dot_iq4xs_const(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_const(qlo.y, 4u, x4[5]) +
                            ab_dot_iq4xs_const(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_const(qhi.y, 4u, x4[7]));
            } else {
                device const float4 * x4 = (device const float4 *)(xp0 + xo);
                a0 += d0 * (ab_dot_iq4xs_const(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_const(qlo.y, 0u, x4[1]) +
                            ab_dot_iq4xs_const(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_const(qhi.y, 0u, x4[3]) +
                            ab_dot_iq4xs_const(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_const(qlo.y, 4u, x4[5]) +
                            ab_dot_iq4xs_const(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_const(qhi.y, 4u, x4[7]));
                if (np > 1u) { x4 = (device const float4 *)(xp1 + xo);
                    a1 += d0 * (ab_dot_iq4xs_const(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_const(qlo.y, 0u, x4[1]) +
                                ab_dot_iq4xs_const(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_const(qhi.y, 0u, x4[3]) +
                                ab_dot_iq4xs_const(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_const(qlo.y, 4u, x4[5]) +
                                ab_dot_iq4xs_const(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_const(qhi.y, 4u, x4[7])); }
                if (np > 2u) { x4 = (device const float4 *)(xp2 + xo);
                    a2 += d0 * (ab_dot_iq4xs_const(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_const(qlo.y, 0u, x4[1]) +
                                ab_dot_iq4xs_const(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_const(qhi.y, 0u, x4[3]) +
                                ab_dot_iq4xs_const(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_const(qlo.y, 4u, x4[5]) +
                                ab_dot_iq4xs_const(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_const(qhi.y, 4u, x4[7])); }
                if (np > 3u) { x4 = (device const float4 *)(xp3 + xo);
                    a3 += d0 * (ab_dot_iq4xs_const(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_const(qlo.y, 0u, x4[1]) +
                                ab_dot_iq4xs_const(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_const(qhi.y, 0u, x4[3]) +
                                ab_dot_iq4xs_const(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_const(qlo.y, 4u, x4[5]) +
                                ab_dot_iq4xs_const(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_const(qhi.y, 4u, x4[7])); }
            }
        }
        float s = simd_sum(a0); if (tiisg == 0) { uint32_t pr = bk->pairs[p0]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; }
        if (np > 1u) { s = simd_sum(a1); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 1u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 2u) { s = simd_sum(a2); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 2u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 3u) { s = simd_sum(a3); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 3u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
    }
}

// NR0=1, tg=(32,8,1), bit-packed register IQ4_NL LUT
kernel void ab_iq4xs_bitlut_nr1_tg8(
        constant q4_ws_kargs & args        [[buffer(0)]],
        device const char * src0           [[buffer(1)]],
        device const char * src1           [[buffer(2)]],
        device const ab_bucket_table * tbl [[buffer(3)]],
        device char * dst                  [[buffer(4)]],
        uint3 tgpig                        [[threadgroup_position_in_grid]],
        ushort tiisg                       [[thread_index_in_simdgroup]],
        ushort sgitg                       [[simdgroup_index_in_threadgroup]]) {
    const int32_t row = (int32_t)(tgpig.x * 8u + sgitg);
    if (tgpig.y >= tbl->n_unique || row >= args.ne01) return;
    device const ab_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, 16u);
    device const char * w_row = src0 + (uint64_t)bk->expert_id * args.nb02 + (uint64_t)row * args.nb01;
    const uint32_t n_sb = (uint32_t)(args.ne00 / 32);
    for (uint32_t p0 = 0u; p0 < c_e; p0 += 4u) {
        const uint32_t np = min(4u, c_e - p0);
        device const float * xp0 = ab_x_ptr(src1, args, bk->pairs[p0]);
        device const float * xp1 = (np > 1u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 1u]) : nullptr;
        device const float * xp2 = (np > 2u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 2u]) : nullptr;
        device const float * xp3 = (np > 3u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 3u]) : nullptr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
            device const block_iq4_xs * b = (device const block_iq4_xs *)w_row + (sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);
            const float d0 = ab_iq4xs_scale(b, ib32);
            device const uint2 * qp = (device const uint2 *)(b->qs + 16 * ib32);
            const uint2 qlo = qp[0], qhi = qp[1];
            const uint32_t xo = sb * 32u;
            device const float4 * x4 = (device const float4 *)(xp0 + xo);
            a0 += d0 * (ab_dot_iq4xs_bit(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_bit(qlo.y, 0u, x4[1]) +
                        ab_dot_iq4xs_bit(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_bit(qhi.y, 0u, x4[3]) +
                        ab_dot_iq4xs_bit(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_bit(qlo.y, 4u, x4[5]) +
                        ab_dot_iq4xs_bit(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_bit(qhi.y, 4u, x4[7]));
            if (np > 1u) { x4 = (device const float4 *)(xp1 + xo);
                a1 += d0 * (ab_dot_iq4xs_bit(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_bit(qlo.y, 0u, x4[1]) +
                            ab_dot_iq4xs_bit(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_bit(qhi.y, 0u, x4[3]) +
                            ab_dot_iq4xs_bit(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_bit(qlo.y, 4u, x4[5]) +
                            ab_dot_iq4xs_bit(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_bit(qhi.y, 4u, x4[7])); }
            if (np > 2u) { x4 = (device const float4 *)(xp2 + xo);
                a2 += d0 * (ab_dot_iq4xs_bit(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_bit(qlo.y, 0u, x4[1]) +
                            ab_dot_iq4xs_bit(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_bit(qhi.y, 0u, x4[3]) +
                            ab_dot_iq4xs_bit(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_bit(qlo.y, 4u, x4[5]) +
                            ab_dot_iq4xs_bit(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_bit(qhi.y, 4u, x4[7])); }
            if (np > 3u) { x4 = (device const float4 *)(xp3 + xo);
                a3 += d0 * (ab_dot_iq4xs_bit(qlo.x, 0u, x4[0]) + ab_dot_iq4xs_bit(qlo.y, 0u, x4[1]) +
                            ab_dot_iq4xs_bit(qhi.x, 0u, x4[2]) + ab_dot_iq4xs_bit(qhi.y, 0u, x4[3]) +
                            ab_dot_iq4xs_bit(qlo.x, 4u, x4[4]) + ab_dot_iq4xs_bit(qlo.y, 4u, x4[5]) +
                            ab_dot_iq4xs_bit(qhi.x, 4u, x4[6]) + ab_dot_iq4xs_bit(qhi.y, 4u, x4[7])); }
        }
        float s = simd_sum(a0); if (tiisg == 0) { uint32_t pr = bk->pairs[p0]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; }
        if (np > 1u) { s = simd_sum(a1); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 1u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 2u) { s = simd_sum(a2); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 2u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 3u) { s = simd_sum(a3); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 3u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
    }
}

// NR0=1, tg=(32,8,1), simd_shuffle IQ4_NL LUT (requires n_sb multiple of 32, e.g. K=2048)
kernel void ab_iq4xs_shflut_nr1_tg8(
        constant q4_ws_kargs & args        [[buffer(0)]],
        device const char * src0           [[buffer(1)]],
        device const char * src1           [[buffer(2)]],
        device const ab_bucket_table * tbl [[buffer(3)]],
        device char * dst                  [[buffer(4)]],
        uint3 tgpig                        [[threadgroup_position_in_grid]],
        ushort tiisg                       [[thread_index_in_simdgroup]],
        ushort sgitg                       [[simdgroup_index_in_threadgroup]]) {
    const int32_t row = (int32_t)(tgpig.x * 8u + sgitg);
    if (tgpig.y >= tbl->n_unique || row >= args.ne01) return;
    const float lut_lane = kvalues_iq4nl_f[tiisg & 15u];
    device const ab_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, 16u);
    device const char * w_row = src0 + (uint64_t)bk->expert_id * args.nb02 + (uint64_t)row * args.nb01;
    const uint32_t n_sb = (uint32_t)(args.ne00 / 32);
    for (uint32_t p0 = 0u; p0 < c_e; p0 += 4u) {
        const uint32_t np = min(4u, c_e - p0);
        device const float * xp0 = ab_x_ptr(src1, args, bk->pairs[p0]);
        device const float * xp1 = (np > 1u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 1u]) : nullptr;
        device const float * xp2 = (np > 2u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 2u]) : nullptr;
        device const float * xp3 = (np > 3u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 3u]) : nullptr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t sb = tiisg; sb < n_sb; sb += 32u) {
            device const block_iq4_xs * b = (device const block_iq4_xs *)w_row + (sb >> 3);
            const int32_t ib32 = (int32_t)(sb & 7u);
            const float d0 = ab_iq4xs_scale(b, ib32);
            device const uint2 * qp = (device const uint2 *)(b->qs + 16 * ib32);
            const uint2 qlo = qp[0], qhi = qp[1];
            const uint32_t xo = sb * 32u;
            device const float4 * x4 = (device const float4 *)(xp0 + xo);
            a0 += d0 * (ab_dot_iq4xs_shf(qlo.x, 0u, x4[0], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 0u, x4[1], lut_lane) +
                        ab_dot_iq4xs_shf(qhi.x, 0u, x4[2], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 0u, x4[3], lut_lane) +
                        ab_dot_iq4xs_shf(qlo.x, 4u, x4[4], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 4u, x4[5], lut_lane) +
                        ab_dot_iq4xs_shf(qhi.x, 4u, x4[6], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 4u, x4[7], lut_lane));
            if (np > 1u) { x4 = (device const float4 *)(xp1 + xo);
                a1 += d0 * (ab_dot_iq4xs_shf(qlo.x, 0u, x4[0], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 0u, x4[1], lut_lane) +
                            ab_dot_iq4xs_shf(qhi.x, 0u, x4[2], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 0u, x4[3], lut_lane) +
                            ab_dot_iq4xs_shf(qlo.x, 4u, x4[4], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 4u, x4[5], lut_lane) +
                            ab_dot_iq4xs_shf(qhi.x, 4u, x4[6], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 4u, x4[7], lut_lane)); }
            if (np > 2u) { x4 = (device const float4 *)(xp2 + xo);
                a2 += d0 * (ab_dot_iq4xs_shf(qlo.x, 0u, x4[0], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 0u, x4[1], lut_lane) +
                            ab_dot_iq4xs_shf(qhi.x, 0u, x4[2], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 0u, x4[3], lut_lane) +
                            ab_dot_iq4xs_shf(qlo.x, 4u, x4[4], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 4u, x4[5], lut_lane) +
                            ab_dot_iq4xs_shf(qhi.x, 4u, x4[6], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 4u, x4[7], lut_lane)); }
            if (np > 3u) { x4 = (device const float4 *)(xp3 + xo);
                a3 += d0 * (ab_dot_iq4xs_shf(qlo.x, 0u, x4[0], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 0u, x4[1], lut_lane) +
                            ab_dot_iq4xs_shf(qhi.x, 0u, x4[2], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 0u, x4[3], lut_lane) +
                            ab_dot_iq4xs_shf(qlo.x, 4u, x4[4], lut_lane) + ab_dot_iq4xs_shf(qlo.y, 4u, x4[5], lut_lane) +
                            ab_dot_iq4xs_shf(qhi.x, 4u, x4[6], lut_lane) + ab_dot_iq4xs_shf(qhi.y, 4u, x4[7], lut_lane)); }
        }
        float s = simd_sum(a0); if (tiisg == 0) { uint32_t pr = bk->pairs[p0]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; }
        if (np > 1u) { s = simd_sum(a1); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 1u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 2u) { s = simd_sum(a2); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 2u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 3u) { s = simd_sum(a3); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 3u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
    }
}

static inline float ab_dot_q4k_sub16(
        uint4 qv, uint32_t shift, float dl, float ml, device const float4 * x4) {
    float xsum = 0.0f, dp = 0.0f;
    float4 xv = x4[0];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    uint32_t a = (qv.x >> shift) & 0x0F0F0F0Fu;
    dp += dot(float4(float(a & 0xFu), float((a >> 8) & 0xFu), float((a >> 16) & 0xFu), float((a >> 24) & 0xFu)), xv);
    xv = x4[1];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    a = (qv.y >> shift) & 0x0F0F0F0Fu;
    dp += dot(float4(float(a & 0xFu), float((a >> 8) & 0xFu), float((a >> 16) & 0xFu), float((a >> 24) & 0xFu)), xv);
    xv = x4[2];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    a = (qv.z >> shift) & 0x0F0F0F0Fu;
    dp += dot(float4(float(a & 0xFu), float((a >> 8) & 0xFu), float((a >> 16) & 0xFu), float((a >> 24) & 0xFu)), xv);
    xv = x4[3];
    xsum += (xv.x + xv.y) + (xv.z + xv.w);
    a = (qv.w >> shift) & 0x0F0F0F0Fu;
    dp += dot(float4(float(a & 0xFu), float((a >> 8) & 0xFu), float((a >> 16) & 0xFu), float((a >> 24) & 0xFu)), xv);
    return dl * dp - ml * xsum;
}

// NR0=1, tg=(32,8,1), Q4_K uint4 qs load
kernel void ab_q4k_nr1_tg8(
        constant q4_ws_kargs & args        [[buffer(0)]],
        device const char * src0           [[buffer(1)]],
        device const char * src1           [[buffer(2)]],
        device const ab_bucket_table * tbl [[buffer(3)]],
        device char * dst                  [[buffer(4)]],
        uint3 tgpig                        [[threadgroup_position_in_grid]],
        ushort tiisg                       [[thread_index_in_simdgroup]],
        ushort sgitg                       [[simdgroup_index_in_threadgroup]]) {
    const int32_t row = (int32_t)(tgpig.x * 8u + sgitg);
    if (tgpig.y >= tbl->n_unique || row >= args.ne01) return;
    device const ab_bucket * bk = &tbl->buckets[tgpig.y];
    const uint32_t c_e = min(bk->count, 16u);
    device const char * w_row = src0 + (uint64_t)bk->expert_id * args.nb02 + (uint64_t)row * args.nb01;
    const uint32_t n_hsb = (uint32_t)(args.ne00 / 16);
    for (uint32_t p0 = 0u; p0 < c_e; p0 += 4u) {
        const uint32_t np = min(4u, c_e - p0);
        device const float * xp0 = ab_x_ptr(src1, args, bk->pairs[p0]);
        device const float * xp1 = (np > 1u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 1u]) : nullptr;
        device const float * xp2 = (np > 2u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 2u]) : nullptr;
        device const float * xp3 = (np > 3u) ? ab_x_ptr(src1, args, bk->pairs[p0 + 3u]) : nullptr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t hsb = tiisg; hsb < n_hsb; hsb += 32u) {
            const int32_t ib = (int32_t)(hsb >> 4), il = (int32_t)(hsb & 15u);
            const int32_t is = (il >> 2) * 2, il2 = il & 3;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            device const block_q4_K * b = (device const block_q4_K *)w_row + ib;
            const uchar2 sc = naive_get_scale_min_k4(is, il2 >> 1, b->scales);
            const float dl = float(b->d) * float(sc[0]);
            const float ml = float(b->dmin) * float(sc[1]);
            const uint4 qv = *(device const uint4 *)(b->qs + (il >> 2) * 32 + 16 * (il & 1));
            const uint32_t xo = hsb * 16u;
            a0 += ab_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp0 + xo));
            if (np > 1u) a1 += ab_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp1 + xo));
            if (np > 2u) a2 += ab_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp2 + xo));
            if (np > 3u) a3 += ab_dot_q4k_sub16(qv, shift, dl, ml, (device const float4 *)(xp3 + xo));
        }
        float s = simd_sum(a0); if (tiisg == 0) { uint32_t pr = bk->pairs[p0]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; }
        if (np > 1u) { s = simd_sum(a1); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 1u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 2u) { s = simd_sum(a2); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 2u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
        if (np > 3u) { s = simd_sum(a3); if (tiisg == 0) { uint32_t pr = bk->pairs[p0 + 3u]; ((device float *)(dst + (uint64_t)(pr >> 4) * args.dst_nb2 + (uint64_t)(pr & 0xFu) * args.dst_nb1))[row] = s; } }
    }
}
)MSL";

static double percentile_sorted(const std::vector<double> & sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * (double)(sorted.size() - 1);
    const size_t lo = (size_t)floor(idx);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double t = idx - (double)lo;
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

static bool query_vm_info(task_vm_info_data_t * out) {
    memset(out, 0, sizeof(*out));
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)out, &count) == KERN_SUCCESS;
}

static std::string sysctl_str(const char * name) {
    char buf[256] = {0};
    size_t sz = sizeof(buf) - 1;
    if (sysctlbyname(name, buf, &sz, nullptr, 0) != 0) return "unknown";
    return std::string(buf);
}

static uint64_t sysctl_u64(const char * name) {
    uint64_t val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname(name, &val, &sz, nullptr, 0) != 0) return 0;
    return val;
}

static double run_cb_gpu_ms(id<MTLCommandBuffer> cb, bool * used_wall = nullptr) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    const uint64_t t0 = mach_absolute_time();
    [cb commit];
    [cb waitUntilCompleted];
    const uint64_t t1 = mach_absolute_time();
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "ERROR: command buffer failed status=%ld err=%s\n",
                (long)cb.status, cb.error ? [[cb.error description] UTF8String] : "none");
        return -1.0;
    }
    const double dt = cb.GPUEndTime - cb.GPUStartTime;
    if (dt > 0.0) {
        if (used_wall) *used_wall = false;
        return dt * 1000.0;
    }
    if (used_wall) *used_wall = true;
    return (((double)(t1 - t0) * (double)tb.numer) / (double)tb.denom) / 1e6;
}

struct ParityResult {
    bool ok;
    double max_rel_l1;
    double vec_rel_l1;
    double max_abs;
    uint32_t n_buckets;
    uint32_t n_checked;
    const char * name;
    const char * kind;
};

static ParityResult run_ws_parity_case(
        id<MTLDevice> dev,
        id<MTLCommandQueue> queue,
        id<MTLComputePipelineState> pso_iq4xs,
        id<MTLComputePipelineState> pso_q4k,
        id<MTLComputePipelineState> pso_naive_iq4xs,
        id<MTLComputePipelineState> pso_naive_q4k,
        const char * name,
        bool is_q4k,
        int ne00,
        int ne01,
        int ne02,
        int ne11,
        int ne20,
        int ne21,
        bool test_all_buf_ids,
        bool test_duplicate_split,
        bool test_noncontig_strides,
        bool test_naive_baseline,
        bool test_overflow_guard,
        uint64_t seed) {
    ParityResult res = {false, 0.0, 0.0, 0.0, 0u, 0u, name, is_q4k ? "Q4_K" : "IQ4_XS"};

    const size_t blk_bytes = is_q4k ? sizeof(block_q4_K) : sizeof(block_iq4_xs);
    const uint64_t nb01 = (uint64_t)(ne00 / QK_K) * blk_bytes;
    const uint64_t nb02 = (uint64_t)ne01 * nb01;

    const uint64_t nb11 = test_noncontig_strides ? ((uint64_t)ne00 * sizeof(float) + 64ULL) : ((uint64_t)ne00 * sizeof(float));
    const uint64_t nb12 = (uint64_t)ne11 * nb11 + (test_noncontig_strides ? 128ULL : 0ULL);
    const uint64_t nb21 = test_noncontig_strides ? ((uint64_t)ne20 * sizeof(int32_t) + 32ULL) : ((uint64_t)ne20 * sizeof(int32_t));
    const uint64_t dst_nb1 = test_noncontig_strides ? ((uint64_t)ne01 * sizeof(float) + 64ULL) : ((uint64_t)ne01 * sizeof(float));
    const uint64_t dst_nb2 = (uint64_t)ne20 * dst_nb1 + (test_noncontig_strides ? 128ULL : 0ULL);

    q4_ws_kargs args = {};
    args.ne00 = ne00;
    args.ne01 = ne01;
    args.ne02 = ne02;
    args.nb01 = nb01;
    args.nb02 = nb02;
    args.ne11 = ne11;
    args.nb11 = nb11;
    args.nb12 = nb12;
    args.ne20 = ne20;
    args.ne21 = ne21;
    args.nb21 = nb21;
    args.dst_nb1 = dst_nb1;
    args.dst_nb2 = dst_nb2;

    // Allocate fallback buffer with all ne02 experts.
    id<MTLBuffer> src0_fb = [dev newBufferWithLength:(size_t)ne02 * (size_t)nb02 options:MTLResourceStorageModeShared];
    id<MTLBuffer> stg_buf = [dev newBufferWithLength:2 * (size_t)nb02 options:MTLResourceStorageModeShared];
    id<MTLBuffer> t2_buf  = [dev newBufferWithLength:2 * (size_t)nb02 options:MTLResourceStorageModeShared];
    id<MTLBuffer> t1_bufs[Q4_T1_BUFS];
    for (int i = 0; i < Q4_T1_BUFS; ++i) {
        t1_bufs[i] = [dev newBufferWithLength:2 * (size_t)nb02 options:MTLResourceStorageModeShared];
    }
    if (!src0_fb || !stg_buf || !t2_buf) return res;

    uint8_t * fb_ptr = (uint8_t *)src0_fb.contents;
    for (int e = 0; e < ne02; ++e) {
        if (is_q4k) fill_q4_k_expert(fb_ptr + (uint64_t)e * nb02, ne00, ne01, nb01, seed);
        else        fill_iq4_xs_expert(fb_ptr + (uint64_t)e * nb02, ne00, ne01, nb01, seed);
    }

    // Assign expert locations. In test_all_buf_ids, map experts 0..18 to buf_id 0..18
    // and poison src0_fb copies of experts 1..18 so fallback accidental reads fail loudly.
    std::vector<q4_exp_loc> locs((size_t)ne02);
    for (int e = 0; e < ne02; ++e) {
        locs[(size_t)e].byte_off = 0u;
        locs[(size_t)e].buf_id = 0u;
    }
    if (test_all_buf_ids) {
        for (int b = 1; b <= 18 && b < ne02; ++b) {
            id<MTLBuffer> target = nil;
            if (b == 1) target = stg_buf;
            else if (b == 2) target = t2_buf;
            else target = t1_bufs[b - 3];
            const size_t slot_idx = (size_t)(b & 1); // mix 0 and non-zero byte_off
            const uint32_t off = (uint32_t)(slot_idx * (size_t)nb02);
            memcpy((uint8_t *)target.contents + off, fb_ptr + (uint64_t)b * nb02, (size_t)nb02);
            // Corrupt src0_fb slot so any wrong switch arm fails parity check.
            memset(fb_ptr + (uint64_t)b * nb02, 0x5A, (size_t)nb02);
            locs[(size_t)b].byte_off = off;
            locs[(size_t)b].buf_id = (uint32_t)b;
        }
    }

    auto resolve_host_ptr = [&](int32_t e) -> const uint8_t * {
        const q4_exp_loc loc = locs[(size_t)e];
        if (loc.buf_id == 1u) return (const uint8_t *)stg_buf.contents + loc.byte_off;
        if (loc.buf_id == 2u) return (const uint8_t *)t2_buf.contents + loc.byte_off;
        if (loc.buf_id >= 3u && loc.buf_id <= 18u) {
            return (const uint8_t *)t1_bufs[loc.buf_id - 3u].contents + loc.byte_off;
        }
        return fb_ptr + (uint64_t)e * nb02;
    };

    const size_t src1_bytes = (size_t)ne21 * (size_t)nb12;
    const size_t ids_bytes = (size_t)ne21 * (size_t)nb21;
    const size_t dst_bytes = (size_t)ne21 * (size_t)dst_nb2;

    id<MTLBuffer> src1_buf = [dev newBufferWithLength:src1_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> ids_buf  = [dev newBufferWithLength:ids_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst_buf  = [dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> tbl_buf  = [dev newBufferWithLength:sizeof(q4_ws_bucket_table) options:MTLResourceStorageModeShared];
    id<MTLBuffer> loc_buf  = [dev newBufferWithLength:(size_t)ne02 * sizeof(q4_exp_loc) options:MTLResourceStorageModeShared];
    memcpy(loc_buf.contents, locs.data(), (size_t)ne02 * sizeof(q4_exp_loc));

    uint8_t * s1_ptr = (uint8_t *)src1_buf.contents;
    memset(s1_ptr, 0, src1_bytes);
    for (int t = 0; t < ne21; ++t) {
        for (int s = 0; s < ne11; ++s) {
            float * xp = (float *)(s1_ptr + (uint64_t)t * nb12 + (uint64_t)s * nb11);
            for (int i = 0; i < ne00; ++i) xp[i] = rng_f32(seed, -1.0f, 1.0f);
        }
    }

    uint8_t * ids_ptr = (uint8_t *)ids_buf.contents;
    memset(ids_ptr, 0, ids_bytes);
    for (int t = 0; t < ne21; ++t) {
        int32_t * row = (int32_t *)(ids_ptr + (uint64_t)t * nb21);
        for (int k = 0; k < ne20; ++k) {
            if (test_all_buf_ids) {
                row[k] = (t * ne20 + k) % 19;
            } else if (test_duplicate_split) {
                // Force 25 pairs onto expert 7 (split into 16 + 9, exercising partial second p0 tile)
                // and 17 pairs onto expert 3 when M=16 (split into 16 + 1).
                const int idx = t * ne20 + k;
                if (idx < 25) row[k] = 7;
                else if (ne21 >= 12 && idx >= 25 && idx < 42) row[k] = 3;
                else row[k] = (int32_t)rng_u32(seed, (uint32_t)ne02);
            } else {
                row[k] = (int32_t)rng_u32(seed, (uint32_t)ne02);
            }
        }
    }
    if (test_noncontig_strides && ne21 >= 1 && ne20 >= 2) {
        // Exercise invalid expert_id skip path on last slot only if not testing all buf_ids.
        if (!test_all_buf_ids && !test_duplicate_split) {
            ((int32_t *)(ids_ptr + (uint64_t)(ne21 - 1) * nb21))[ne20 - 1] = -1;
        }
    }

    q4_ws_bucket_table * tbl = (q4_ws_bucket_table *)tbl_buf.contents;
    q4_ws_pack_buckets(ids_ptr, args, tbl);
    if (test_overflow_guard) {
        tbl->overflow = 1u;
    }
    res.n_buckets = tbl->n_unique;

    // Fill dst with sentinel NaN/pattern so unwritten cells are verified untouched.
    const uint32_t sentinel_bits = 0xDEADBEEFu;
    uint32_t * dst_u32 = (uint32_t *)dst_buf.contents;
    for (size_t i = 0; i < dst_bytes / 4; ++i) dst_u32[i] = sentinel_bits;

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (test_naive_baseline) {
        [enc setComputePipelineState:(is_q4k ? pso_naive_q4k : pso_naive_iq4xs)];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:src0_fb offset:0 atIndex:1];
        [enc setBuffer:src1_buf offset:0 atIndex:2];
        [enc setBuffer:ids_buf offset:0 atIndex:3];
        [enc setBuffer:dst_buf offset:0 atIndex:4];
        const NSUInteger gx = (NSUInteger)((ne01 + 3) / 4);
        [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)ne20, (NSUInteger)ne21)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    } else {
        [enc setComputePipelineState:(is_q4k ? pso_q4k : pso_iq4xs)];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:src0_fb offset:0 atIndex:1];
        [enc setBuffer:src1_buf offset:0 atIndex:2];
        [enc setBuffer:tbl_buf offset:0 atIndex:3];
        [enc setBuffer:dst_buf offset:0 atIndex:4];
        [enc setBuffer:loc_buf offset:0 atIndex:5];
        [enc setBuffer:stg_buf offset:0 atIndex:6];
        for (int i = 0; i < Q4_T1_BUFS; ++i) {
            [enc setBuffer:t1_bufs[i] offset:0 atIndex:(NSUInteger)(7 + i)];
        }
        [enc setBuffer:t2_buf offset:0 atIndex:23];
        const NSUInteger gx = (NSUInteger)((ne01 + 7) / 8);
        const NSUInteger gy = std::max((NSUInteger)1, (NSUInteger)tbl->n_unique);
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    [enc endEncoding];
    if (run_cb_gpu_ms(cb) < 0.0) return res;

    if (test_overflow_guard) {
        bool untouched = true;
        for (size_t i = 0; i < dst_bytes / 4; ++i) {
            if (dst_u32[i] != sentinel_bits) { untouched = false; break; }
        }
        res.ok = untouched;
        res.n_checked = (uint32_t)(dst_bytes / 4);
        return res;
    }

    // Verify exact reference + untouched sentinel bytes.
    std::vector<double> w_row((size_t)ne00);
    std::vector<uint8_t> written(dst_bytes / 4, 0u);
    double sum_abs_err = 0.0;
    double sum_abs_ref = 0.0;
    double max_rel_l1 = 0.0;
    double max_abs = 0.0;
    uint32_t n_checked = 0u;

    for (int t = 0; t < ne21; ++t) {
        const int32_t * id_row = (const int32_t *)(ids_ptr + (uint64_t)t * nb21);
        for (int k = 0; k < ne20; ++k) {
            const int32_t e = id_row[k];
            if (e < 0 || e >= ne02) continue;
            const int32_t i11 = (ne11 <= 1) ? 0 : std::min(k, ne11 - 1);
            const float * xp = (const float *)(s1_ptr + (uint64_t)t * nb12 + (uint64_t)i11 * nb11);
            const uint8_t * exp_ptr = test_naive_baseline
                ? (fb_ptr + (uint64_t)e * nb02)
                : resolve_host_ptr(e);
            const float * got_row = (const float *)((const uint8_t *)dst_buf.contents + (uint64_t)t * dst_nb2 + (uint64_t)k * dst_nb1);
            const size_t base_u32 = ((size_t)t * (size_t)dst_nb2 + (size_t)k * (size_t)dst_nb1) / 4;

            for (int r = 0; r < ne01; ++r) {
                if (is_q4k) {
                    dequant_row_q4_k_ref((const block_q4_K *)(exp_ptr + (uint64_t)r * nb01), w_row.data(), ne00);
                } else {
                    dequant_row_iq4_xs_ref((const block_iq4_xs *)(exp_ptr + (uint64_t)r * nb01), w_row.data(), ne00);
                }
                double ref = 0.0;
                double l1_terms = 0.0;
                for (int i = 0; i < ne00; ++i) {
                    const double prod = w_row[(size_t)i] * (double)xp[i];
                    ref += prod;
                    l1_terms += fabs(prod);
                }
                const double got = (double)got_row[r];
                const double err = fabs(got - ref);
                const double rel = err / std::max(l1_terms, 1e-12);
                max_rel_l1 = std::max(max_rel_l1, rel);
                max_abs = std::max(max_abs, err);
                sum_abs_err += err;
                sum_abs_ref += fabs(ref);
                written[base_u32 + (size_t)r] = 1u;
                ++n_checked;
            }
        }
    }

    bool sentinel_ok = true;
    for (size_t i = 0; i < dst_bytes / 4; ++i) {
        if (!written[i] && dst_u32[i] != sentinel_bits) {
            sentinel_ok = false;
            break;
        }
    }

    res.max_rel_l1 = max_rel_l1;
    res.vec_rel_l1 = sum_abs_err / std::max(sum_abs_ref, 1e-12);
    res.max_abs = max_abs;
    res.n_checked = n_checked;
    bool split_ok = true;
    if (test_duplicate_split) {
        int seen7 = 0;
        for (uint32_t b = 0; b < tbl->n_unique; ++b) {
            if (tbl->buckets[b].expert_id == 7) ++seen7;
        }
        split_ok = (seen7 >= 2);
    }
    res.ok = sentinel_ok && split_ok && (max_rel_l1 < 1e-6) && (res.vec_rel_l1 < 1e-5);
    return res;
}

struct BenchRow {
    int batch;
    int unique_experts;
    double ws_gate_ms_med;
    double ws_down_ms_med;
    double ws_layer_ms_med;
    double ws_layer_ms_p90;
    double ws_eff_gbps;
    double naive_layer_ms_med;
    double naive_layer_ms_p90;
    double naive_eff_gbps;
    double speedup;
    double cpu_pack_us;
};

static std::vector<int32_t> make_routing_ids(int batch, int top_k, int target_unique, int n_experts, int layer_seed) {
    // Deterministic assignment hitting exact target_unique across batch * top_k pairs.
    std::vector<int32_t> ids((size_t)(batch * top_k));
    const int base_exp = (layer_seed * 37) % n_experts;
    int placed = 0;
    for (int t = 0; t < batch; ++t) {
        for (int k = 0; k < top_k; ++k) {
            if (placed < target_unique) {
                ids[(size_t)(t * top_k + k)] = (base_exp + placed * 5) % n_experts;
                ++placed;
            } else {
                // Reuse earlier unique experts while keeping distinct IDs within each token.
                const int reuse_idx = (k + t * 3) % std::min(target_unique, std::max(1, target_unique - k));
                int32_t cand = (base_exp + reuse_idx * 5) % n_experts;
                // Avoid duplicate within the same token row.
                bool dup = true;
                for (int tries = 0; tries < target_unique && dup; ++tries) {
                    dup = false;
                    for (int pk = 0; pk < k; ++pk) {
                        if (ids[(size_t)(t * top_k + pk)] == cand) { dup = true; break; }
                    }
                    if (dup) cand = (base_exp + ((reuse_idx + tries + 1) % target_unique) * 5) % n_experts;
                }
                ids[(size_t)(t * top_k + k)] = cand;
            }
        }
    }
    return ids;
}

static uint32_t count_unique(const std::vector<int32_t> & ids) {
    std::vector<int32_t> s = ids;
    std::sort(s.begin(), s.end());
    return (uint32_t)(std::unique(s.begin(), s.end()) - s.begin());
}

static double mach_time_us(uint64_t ticks, const mach_timebase_info_data_t & tb) {
    return ((double)ticks * (double)tb.numer / (double)tb.denom) / 1000.0;
}

static const char * vm_state_name(int s) {
    switch (s & VM_PURGABLE_STATE_MASK) {
        case VM_PURGABLE_NONVOLATILE: return "NONVOLATILE";
        case VM_PURGABLE_VOLATILE:    return "VOLATILE";
        case VM_PURGABLE_EMPTY:       return "EMPTY";
        case VM_PURGABLE_DENY:        return "DENY";
        default:                      return "OTHER";
    }
}

static const char * mtl_state_name(NSUInteger s) {
    switch ((MTLPurgeableState)s) {
        case MTLPurgeableStateKeepCurrent: return "KeepCurrent";
        case MTLPurgeableStateNonVolatile: return "NonVolatile";
        case MTLPurgeableStateVolatile:    return "Volatile";
        case MTLPurgeableStateEmpty:       return "Empty";
        default:                           return "Unknown";
    }
}

static void print_vm_snap(const char * tag, const task_vm_info_data_t & vm) {
    auto mib = [](uint64_t b) -> double { return (double)b / (1024.0 * 1024.0); };
    printf("  [%s] phys_fp=%.1f internal=%.1f comp=%.1f ext=%.1f reuse=%.1f res=%.1f p_pmap=%.1f p_res=%.1f p_virt=%.1f led_nv=%.1f led_vol=%.1f led_vol_c=%.1f\n",
           tag,
           mib(vm.phys_footprint), mib(vm.internal), mib(vm.compressed),
           mib(vm.external), mib(vm.reusable), mib(vm.resident_size),
           mib(vm.purgeable_volatile_pmap), mib(vm.purgeable_volatile_resident),
           mib(vm.purgeable_volatile_virtual),
           mib(vm.ledger_purgeable_nonvolatile), mib(vm.ledger_purgeable_volatile),
           mib(vm.ledger_purgeable_volatile_compressed));
}

static void run_tier2_probe(
        id<MTLDevice> dev,
        id<MTLCommandQueue> queue,
        id<MTLComputePipelineState> pso_xor) {
    const size_t slab_sz = 128ULL << 20;
    const uint32_t n_pages = (uint32_t)(slab_sz / 4096ULL);

    auto run_gpu_xor = [&](id<MTLBuffer> buf, uint32_t * out_xor) -> bool {
        id<MTLBuffer> res_buf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!res_buf) return false;
        *(uint32_t *)res_buf.contents = 0u;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_xor];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc setBuffer:res_buf offset:0 atIndex:1];
        [enc setBytes:&n_pages length:sizeof(n_pages) atIndex:2];
        const NSUInteger tpg = 256;
        const NSUInteger ng = (n_pages + tpg - 1) / tpg;
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        [enc endEncoding];
        if (run_cb_gpu_ms(cb) < 0.0) return false;
        *out_xor = *(uint32_t *)res_buf.contents;
        return true;
    };

    auto fill_pattern = [&](void * ptr) -> uint32_t {
        uint64_t * p = (uint64_t *)ptr;
        uint32_t expected = 0u;
        for (uint32_t pg = 0u; pg < n_pages; ++pg) {
            const uint64_t v = 0xA5A5000012340000ULL ^ ((uint64_t)pg * 0x9E3779B97F4A7C15ULL);
            p[(uint64_t)pg * 512ULL] = v;
            expected ^= (uint32_t)(v ^ (v >> 32));
        }
        return expected;
    };

    auto mib = [](uint64_t b) -> double { return (double)b / (1024.0 * 1024.0); };

    printf("\n=== XNU Tier-2 Purgeability Probe (128 MiB slab, full task_vm_info ledger) ===\n");
    printf("note: constants VM_PURGABLE_{NONVOLATILE=%d,VOLATILE=%d,EMPTY=%d} MTLPurgeableState{Keep=%lu,NV=%lu,Vol=%lu,Empty=%lu}\n",
           VM_PURGABLE_NONVOLATILE, VM_PURGABLE_VOLATILE, VM_PURGABLE_EMPTY,
           (unsigned long)MTLPurgeableStateKeepCurrent, (unsigned long)MTLPurgeableStateNonVolatile,
           (unsigned long)MTLPurgeableStateVolatile, (unsigned long)MTLPurgeableStateEmpty);

    // Probe 1: vm_allocate(VM_FLAGS_PURGABLE) + vm_purgable_control + newBufferWithBytesNoCopy.
    bool p1_ok = false, p1_gpu_before = false, p1_gpu_after = false, p1_purged = false;
    double p1_base = 0, p1_dirty = 0, p1_vol = 0, p1_vol_50ms = 0, p1_rest = 0, p1_drop = 0;
    int p1_get_state = -1, p1_prev_state = -1;
    task_vm_info_data_t p1_vm1 = {}, p1_vm2b = {};
    kern_return_t kr_alloc = KERN_FAILURE, kr_vol = KERN_FAILURE, kr_get = KERN_FAILURE, kr_rest = KERN_FAILURE;
    {
        task_vm_info_data_t vm0, vm2, vm3;
        query_vm_info(&vm0);
        p1_base = mib(vm0.phys_footprint);
        printf("Probe1 vm_allocate(VM_FLAGS_PURGABLE)+bytesNoCopy:\n");
        print_vm_snap("P1_base", vm0);

        vm_address_t addr = 0;
        kr_alloc = vm_allocate(mach_task_self(), &addr, slab_sz, VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE);
        if (kr_alloc == KERN_SUCCESS) {
            const uint32_t expected = fill_pattern((void *)addr);
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:(void *)addr
                                                       length:slab_sz
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
            uint32_t xor0 = 0u;
            p1_gpu_before = (buf != nil) && run_gpu_xor(buf, &xor0) && (xor0 == expected);
            query_vm_info(&p1_vm1);
            p1_dirty = mib(p1_vm1.phys_footprint);
            print_vm_snap("P1_dirty", p1_vm1);

            int state = VM_PURGABLE_VOLATILE | VM_PURGABLE_ORDERING_OBSOLETE;
            kr_vol = vm_purgable_control(mach_task_self(), addr, VM_PURGABLE_SET_STATE, &state);
            int gstate = 0;
            kr_get = vm_purgable_control(mach_task_self(), addr, VM_PURGABLE_GET_STATE, &gstate);
            p1_get_state = gstate;
            query_vm_info(&vm2);
            p1_vol = mib(vm2.phys_footprint);
            print_vm_snap("P1_vol_0ms", vm2);

            usleep(50000);
            query_vm_info(&p1_vm2b);
            p1_vol_50ms = mib(p1_vm2b.phys_footprint);
            p1_drop = p1_dirty - p1_vol_50ms;
            print_vm_snap("P1_vol_50ms", p1_vm2b);

            int rstate = VM_PURGABLE_NONVOLATILE;
            kr_rest = vm_purgable_control(mach_task_self(), addr, VM_PURGABLE_SET_STATE, &rstate);
            p1_prev_state = rstate;
            p1_purged = ((rstate & VM_PURGABLE_STATE_MASK) == VM_PURGABLE_EMPTY);
            query_vm_info(&vm3);
            p1_rest = mib(vm3.phys_footprint);
            print_vm_snap("P1_restored", vm3);

            if (buf != nil) {
                uint32_t xor1 = 0u;
                const bool gpu_ran = run_gpu_xor(buf, &xor1);
                p1_gpu_after = gpu_ran && (p1_purged || xor1 == expected);
            }
            buf = nil;
            vm_deallocate(mach_task_self(), addr, slab_sz);
            p1_ok = (kr_vol == KERN_SUCCESS && kr_rest == KERN_SUCCESS && p1_gpu_before && p1_gpu_after);
        }
        printf("  P1_summary: kr=(alloc=%d,vol=%d,get=%d,rest=%d) get_state=%d(%s) prev_state=%d(%s) purged=%d drop=%.1fMiB gpu=(%d->%d)\n",
               kr_alloc, kr_vol, kr_get, kr_rest,
               p1_get_state, vm_state_name(p1_get_state),
               p1_prev_state, vm_state_name(p1_prev_state),
               (int)p1_purged, p1_drop, (int)p1_gpu_before, (int)p1_gpu_after);
    }

    // Probe 2: newBufferWithLength(StorageModeShared) + setPurgeableState.
    bool p2_ok = false, p2_gpu_before = false, p2_gpu_after = false, p2_purged = false;
    double p2_base = 0, p2_dirty = 0, p2_vol = 0, p2_vol_50ms = 0, p2_rest = 0, p2_drop = 0;
    NSUInteger p2_prev_state = 0;
    task_vm_info_data_t p2_vm1 = {}, p2_vm2b = {};
    {
        task_vm_info_data_t vm0, vm2, vm3;
        query_vm_info(&vm0);
        p2_base = mib(vm0.phys_footprint);
        printf("Probe2 newBufferWithLength(StorageModeShared)+setPurgeableState:\n");
        print_vm_snap("P2_base", vm0);

        id<MTLBuffer> buf = [dev newBufferWithLength:slab_sz options:MTLResourceStorageModeShared];
        if (buf != nil) {
            const uint32_t expected = fill_pattern(buf.contents);
            uint32_t xor0 = 0u;
            p2_gpu_before = run_gpu_xor(buf, &xor0) && (xor0 == expected);
            query_vm_info(&p2_vm1);
            p2_dirty = mib(p2_vm1.phys_footprint);
            print_vm_snap("P2_dirty", p2_vm1);

            [buf setPurgeableState:MTLPurgeableStateVolatile];
            query_vm_info(&vm2);
            p2_vol = mib(vm2.phys_footprint);
            print_vm_snap("P2_vol_0ms", vm2);

            usleep(50000);
            query_vm_info(&p2_vm2b);
            p2_vol_50ms = mib(p2_vm2b.phys_footprint);
            p2_drop = p2_dirty - p2_vol_50ms;
            print_vm_snap("P2_vol_50ms", p2_vm2b);

            p2_prev_state = (NSUInteger)[buf setPurgeableState:MTLPurgeableStateNonVolatile];
            p2_purged = (p2_prev_state == (NSUInteger)MTLPurgeableStateEmpty);
            query_vm_info(&vm3);
            p2_rest = mib(vm3.phys_footprint);
            print_vm_snap("P2_restored", vm3);

            uint32_t xor1 = 0u;
            const bool gpu_ran = run_gpu_xor(buf, &xor1);
            p2_gpu_after = gpu_ran && (p2_purged || xor1 == expected);
            buf = nil;
            p2_ok = p2_gpu_before && p2_gpu_after;
        }
        printf("  P2_summary: prev_state=%lu(%s) purged=%d drop=%.1fMiB gpu=(%d->%d)\n",
               (unsigned long)p2_prev_state, mtl_state_name(p2_prev_state),
               (int)p2_purged, p2_drop, (int)p2_gpu_before, (int)p2_gpu_after);
    }

    const bool p1_drops = p1_ok && (p1_drop >= 96.0);
    const bool p2_drops = p2_ok && (p2_drop >= 96.0);
    const double p1_lvol_delta = mib(p1_vm2b.ledger_purgeable_volatile) - mib(p1_vm1.ledger_purgeable_volatile);
    const double p2_lvol_delta = mib(p2_vm2b.ledger_purgeable_volatile) - mib(p2_vm1.ledger_purgeable_volatile);
    const bool p1_ledger_tracks = p1_ok && (p1_lvol_delta >= 96.0 || mib(p1_vm2b.purgeable_volatile_pmap) >= 96.0);
    const bool p2_ledger_tracks = p2_ok && (p2_lvol_delta >= 96.0 || mib(p2_vm2b.purgeable_volatile_pmap) >= 96.0);

    const char * winner = "NEITHER_DROPPED_FOOTPRINT";
    if (p1_drops && !p2_drops) winner = "VM_FLAGS_PURGABLE_BYTES_NO_COPY";
    else if (p2_drops && !p1_drops) winner = "MTLBUFFER_SET_PURGEABLE_STATE";
    else if (p1_drops && p2_drops) winner = (p1_drop >= p2_drop) ? "VM_FLAGS_PURGABLE_BYTES_NO_COPY" : "MTLBUFFER_SET_PURGEABLE_STATE";
    else if (p1_ledger_tracks && !p2_ledger_tracks) winner = "VM_FLAGS_PURGABLE_LEDGER_TRACKED_ONLY";
    else if (p2_ledger_tracks && !p1_ledger_tracks) winner = "MTLBUFFER_PURGEABLE_LEDGER_TRACKED_ONLY";
    else if (p1_ledger_tracks && p2_ledger_tracks) winner = "BOTH_LEDGER_TRACKED_NO_FP_DROP";

    printf("TIER2_RECOMMENDATION=%s\n", winner);
    printf("JSON_TIER2={\"slab_mib\":128,\"probe1_vm_purgable\":{\"ok\":%s,\"kr_alloc\":%d,\"kr_vol\":%d,\"kr_get\":%d,\"kr_rest\":%d,\"base_mib\":%.2f,\"dirty_mib\":%.2f,\"vol_mib\":%.2f,\"vol_50ms_mib\":%.2f,\"footprint_drop_mib\":%.2f,\"restored_mib\":%.2f,\"internal_vol_mib\":%.2f,\"compressed_vol_mib\":%.2f,\"pmap_vol_mib\":%.2f,\"res_vol_mib\":%.2f,\"virt_vol_mib\":%.2f,\"ledger_nv_vol_mib\":%.2f,\"ledger_vol_dirty_mib\":%.2f,\"ledger_vol_mib\":%.2f,\"ledger_vol_comp_mib\":%.2f,\"get_state\":%d,\"get_state_name\":\"%s\",\"prev_state\":%d,\"prev_state_name\":\"%s\",\"purged\":%s,\"gpu_before_ok\":%s,\"gpu_after_ok\":%s},\"probe2_mtl_purgeable\":{\"ok\":%s,\"base_mib\":%.2f,\"dirty_mib\":%.2f,\"vol_mib\":%.2f,\"vol_50ms_mib\":%.2f,\"footprint_drop_mib\":%.2f,\"restored_mib\":%.2f,\"internal_vol_mib\":%.2f,\"compressed_vol_mib\":%.2f,\"pmap_vol_mib\":%.2f,\"res_vol_mib\":%.2f,\"virt_vol_mib\":%.2f,\"ledger_nv_vol_mib\":%.2f,\"ledger_vol_dirty_mib\":%.2f,\"ledger_vol_mib\":%.2f,\"ledger_vol_comp_mib\":%.2f,\"prev_state\":%lu,\"prev_state_name\":\"%s\",\"purged\":%s,\"gpu_before_ok\":%s,\"gpu_after_ok\":%s},\"winner\":\"%s\"}\n",
           p1_ok ? "true" : "false", kr_alloc, kr_vol, kr_get, kr_rest,
           p1_base, p1_dirty, p1_vol, p1_vol_50ms, p1_drop, p1_rest,
           mib(p1_vm2b.internal), mib(p1_vm2b.compressed), mib(p1_vm2b.purgeable_volatile_pmap),
           mib(p1_vm2b.purgeable_volatile_resident), mib(p1_vm2b.purgeable_volatile_virtual),
           mib(p1_vm2b.ledger_purgeable_nonvolatile), mib(p1_vm1.ledger_purgeable_volatile),
           mib(p1_vm2b.ledger_purgeable_volatile), mib(p1_vm2b.ledger_purgeable_volatile_compressed),
           p1_get_state, vm_state_name(p1_get_state),
           p1_prev_state, vm_state_name(p1_prev_state),
           p1_purged ? "true" : "false", p1_gpu_before ? "true" : "false", p1_gpu_after ? "true" : "false",
           p2_ok ? "true" : "false",
           p2_base, p2_dirty, p2_vol, p2_vol_50ms, p2_drop, p2_rest,
           mib(p2_vm2b.internal), mib(p2_vm2b.compressed), mib(p2_vm2b.purgeable_volatile_pmap),
           mib(p2_vm2b.purgeable_volatile_resident), mib(p2_vm2b.purgeable_volatile_virtual),
           mib(p2_vm2b.ledger_purgeable_nonvolatile), mib(p2_vm1.ledger_purgeable_volatile),
           mib(p2_vm2b.ledger_purgeable_volatile), mib(p2_vm2b.ledger_purgeable_volatile_compressed),
           (unsigned long)p2_prev_state, mtl_state_name(p2_prev_state),
           p2_purged ? "true" : "false", p2_gpu_before ? "true" : "false", p2_gpu_after ? "true" : "false",
           winner);
}

static void run_mtlio_bench(id<MTLDevice> dev) {
    printf("\n=== MTLIOCommandQueue Random Read Benchmark (1 GiB temp file) ===\n");
    if (@available(macOS 13.0, *)) {
        NSError * err = nil;
        MTLIOCommandQueueDescriptor * desc = [[MTLIOCommandQueueDescriptor alloc] init];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityHigh;
        desc.maxCommandBufferCount = 64;
        id<MTLIOCommandQueue> ioq = [dev newIOCommandQueueWithDescriptor:desc error:&err];
        if (!ioq) {
            printf("MTLIO_STATUS=UNAVAILABLE err=%s\n", err ? [[err description] UTF8String] : "nil");
            printf("JSON_MTLIO={\"available\":false}\n");
            return;
        }

        const uint64_t file_sz = 1ULL << 30; // 1 GiB
        NSString * tmpDir = NSTemporaryDirectory();
        std::string path = std::string([tmpDir UTF8String]) + "mochi_mtlio_bench_XXXXXX";
        int fd = mkstemp(&path[0]);
        if (fd < 0) {
            printf("MTLIO_STATUS=TMPFILE_FAILED\n");
            printf("JSON_MTLIO={\"available\":true,\"error\":\"mkstemp_failed\"}\n");
            return;
        }

        bool file_ok = true;
        {
            const size_t wchunk = 4ULL << 20;
            std::vector<uint8_t> buf(wchunk);
            uint64_t s = 0x123456789ABCDEFULL;
            for (size_t i = 0; i < wchunk; i += 8) {
                uint64_t v = rng_next(s);
                memcpy(buf.data() + i, &v, 8);
            }
            (void)fcntl(fd, F_NOCACHE, 1);
            uint64_t written = 0;
            while (written < file_sz) {
                // Perturb first 8 bytes per chunk so extents carry distinct content.
                memcpy(buf.data(), &written, 8);
                size_t to_write = (size_t)std::min<uint64_t>(wchunk, file_sz - written);
                size_t off = 0;
                while (off < to_write) {
                    ssize_t w = write(fd, buf.data() + off, to_write - off);
                    if (w <= 0) { file_ok = false; break; }
                    off += (size_t)w;
                }
                if (!file_ok) break;
                written += to_write;
            }
            if (file_ok) fsync(fd);
            close(fd);
        }

        if (!file_ok) {
            unlink(path.c_str());
            printf("MTLIO_STATUS=WRITE_FAILED\n");
            printf("JSON_MTLIO={\"available\":true,\"error\":\"write_failed\"}\n");
            return;
        }

        NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        id<MTLIOFileHandle> fh = [dev newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            unlink(path.c_str());
            printf("MTLIO_STATUS=HANDLE_FAILED err=%s\n", err ? [[err description] UTF8String] : "nil");
            printf("JSON_MTLIO={\"available\":true,\"error\":\"handle_failed\"}\n");
            return;
        }

        const size_t sizes[2] = { QWEN4_IQ4XS_EXP_BYTES, QWEN4_Q4K_EXP_BYTES };
        const char * labels[2] = { "IQ4_XS_557056", "Q4_K_589824" };
        const int qds[4] = { 1, 8, 16, 32 };
        const int n_warmup = 3;
        const int n_iters = 20;
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);

        printf("note: 1 GiB temp file written with F_NOCACHE; on 7 GiB macOS VM repeated reads may hit host/APFS page cache (pass0=first read before warmup).\n");
        printf("%-14s %4s %-12s %10s %10s %10s %10s\n", "chunk", "QD", "mode", "pass0_ms", "med_ms", "p90_ms", "GB/s");
        printf("JSON_MTLIO={\"available\":true,\"file_bytes\":1073741824,\"cache_note\":\"1 GiB temp file written with F_NOCACHE; pass0 is first pass, repeated passes may hit host/APFS page cache\",\"rows\":[");
        bool first_json = true;

        for (int si = 0; si < 2; ++si) {
            const size_t chunk = sizes[si];
            const uint64_t n_slots = file_sz / chunk;
            id<MTLBuffer> stage = [dev newBufferWithLength:chunk * 32 options:MTLResourceStorageModeShared];
            if (!stage) continue;

            for (int qi = 0; qi < 4; ++qi) {
                const int qd = qds[qi];
                for (int mode = 0; mode < 2; ++mode) {
                    const bool coalesced = (mode == 1);
                    std::vector<double> samples_ms;
                    samples_ms.reserve((size_t)n_iters);
                    double pass0_ms = -1.0;
                    uint64_t rng = 0xC0FFEE00ULL ^ (uint64_t)(si * 97 + qd * 13 + mode);
                    bool io_ok = true;

                    for (int it = -n_warmup; it < n_iters; ++it) {
                        id<MTLIOCommandBuffer> iocb = [ioq commandBuffer];
                        if (!coalesced) {
                            // Uncoalesced: qd random non-adjacent expert-sized DMA ops.
                            for (int q = 0; q < qd; ++q) {
                                const uint64_t slot = rng_u32(rng, (uint32_t)n_slots);
                                const uint64_t foff = slot * chunk;
                                [iocb loadBuffer:stage
                                          offset:(size_t)q * chunk
                                            size:chunk
                                    sourceHandle:fh
                              sourceHandleOffset:foff];
                            }
                        } else {
                            // Coalesced: pair adjacent reads in groups of up to 4 contiguous experts (<=4*chunk).
                            int done = 0;
                            while (done < qd) {
                                const int grp = std::min(4, qd - done);
                                const uint64_t max_start = n_slots - (uint64_t)grp;
                                const uint64_t slot = rng_u32(rng, (uint32_t)max_start);
                                [iocb loadBuffer:stage
                                          offset:(size_t)done * chunk
                                            size:(size_t)grp * chunk
                                    sourceHandle:fh
                              sourceHandleOffset:slot * chunk];
                                done += grp;
                            }
                        }
                        const uint64_t t0 = mach_absolute_time();
                        [iocb commit];
                        [iocb waitUntilCompleted];
                        const uint64_t t1 = mach_absolute_time();
                        if (iocb.status != MTLIOStatusComplete) {
                            io_ok = false;
                            break;
                        }
                        const double dt_ms = mach_time_us(t1 - t0, tb) / 1000.0;
                        if (it == -n_warmup) pass0_ms = dt_ms;
                        if (it >= 0) {
                            samples_ms.push_back(dt_ms);
                        }
                    }

                    if (!io_ok || samples_ms.empty()) {
                        printf("%-14s %4d %-12s %10s %10s %10s %10s\n",
                               labels[si], qd, coalesced ? "coalesced" : "uncoalesced", "ERR", "ERR", "ERR", "ERR");
                        continue;
                    }
                    std::sort(samples_ms.begin(), samples_ms.end());
                    const double med_ms = percentile_sorted(samples_ms, 0.50);
                    const double p90_ms = percentile_sorted(samples_ms, 0.90);
                    const double bytes = (double)qd * (double)chunk;
                    const double gbps = (med_ms > 0.0) ? (bytes / (med_ms * 1e6)) : 0.0;
                    printf("%-14s %4d %-12s %10.3f %10.3f %10.3f %10.2f\n",
                           labels[si], qd, coalesced ? "coalesced" : "uncoalesced", pass0_ms, med_ms, p90_ms, gbps);
                    if (!first_json) printf(",");
                    first_json = false;
                    printf("{\"chunk\":\"%s\",\"chunk_bytes\":%zu,\"qd\":%d,\"mode\":\"%s\",\"pass0_ms\":%.4f,\"med_ms\":%.4f,\"p90_ms\":%.4f,\"gbps\":%.3f}",
                           labels[si], chunk, qd, coalesced ? "coalesced" : "uncoalesced", pass0_ms, med_ms, p90_ms, gbps);
                }
            }
        }
        printf("]}\n");

        fh = nil;
        ioq = nil;
        unlink(path.c_str());
    } else {
        printf("MTLIO_STATUS=OS_TOO_OLD\n");
        printf("JSON_MTLIO={\"available\":false}\n");
    }
}

int main(int argc, const char ** argv) {
    @autoreleasepool {
        NSString * metallibPath = (argc > 1 && argv[1][0] != '\0')
            ? [NSString stringWithUTF8String:argv[1]]
            : @"default.metallib";

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "ERROR: MTLCreateSystemDefaultDevice() returned nil.\n");
            return 2;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "ERROR: newCommandQueue returned nil.\n");
            return 2;
        }

        const uint64_t hw_mem = sysctl_u64("hw.memsize");
        const uint64_t hw_cpu = sysctl_u64("hw.ncpu");
        printf("=== Device Info ===\n");
        printf("gpu_name=%s\n", [dev.name UTF8String]);
        printf("cpu_brand=%s\n", sysctl_str("machdep.cpu.brand_string").c_str());
        printf("hw_ncpu=%llu hw_mem_gib=%.2f\n", (unsigned long long)hw_cpu, (double)hw_mem / (1024.0 * 1024.0 * 1024.0));
        printf("unified_memory=%d rec_max_ws_mib=%.1f max_buf_gib=%.2f\n",
               (int)dev.hasUnifiedMemory,
               (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0),
               (double)dev.maxBufferLength / (1024.0 * 1024.0 * 1024.0));

        NSError * err = nil;
        NSURL * libURL = [NSURL fileURLWithPath:metallibPath];
        id<MTLLibrary> wsLib = [dev newLibraryWithURL:libURL error:&err];
        if (!wsLib) {
            fprintf(stderr, "ERROR: failed to load metallib %s: %s\n",
                    [metallibPath UTF8String], err ? [[err description] UTF8String] : "unknown");
            return 3;
        }
        MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> auxLib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kAuxMetalSrc] options:opts error:&err];
        if (!auxLib) {
            fprintf(stderr, "ERROR: failed to compile aux Metal library: %s\n",
                    err ? [[err description] UTF8String] : "unknown");
            return 3;
        }

        auto make_pso = [&](id<MTLLibrary> lib, NSString * fnName) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:fnName];
            if (!fn) {
                fprintf(stderr, "ERROR: missing Metal function %s\n", [fnName UTF8String]);
                return nil;
            }
            NSError * perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                fprintf(stderr, "ERROR: PSO failed for %s: %s\n",
                        [fnName UTF8String], perr ? [[perr description] UTF8String] : "unknown");
            }
            return pso;
        };

        id<MTLComputePipelineState> pso_iq4xs = make_pso(wsLib, @"kernel_mul_mm_id_iq4_xs_ws_f32");
        id<MTLComputePipelineState> pso_q4k   = make_pso(wsLib, @"kernel_mul_mm_id_q4_k_ws_f32");
        id<MTLComputePipelineState> pso_naive_iq4xs = make_pso(auxLib, @"kernel_naive_mul_mv_id_iq4_xs_f32");
        id<MTLComputePipelineState> pso_naive_q4k   = make_pso(auxLib, @"kernel_naive_mul_mv_id_q4_k_f32");
        id<MTLComputePipelineState> pso_xor   = make_pso(auxLib, @"kernel_page_probe_xor");
        id<MTLComputePipelineState> pso_ab_iq_nr1 = make_pso(auxLib, @"ab_iq4xs_nr1_tg8");
        id<MTLComputePipelineState> pso_ab_iq_bit = make_pso(auxLib, @"ab_iq4xs_bitlut_nr1_tg8");
        id<MTLComputePipelineState> pso_ab_iq_shf = make_pso(auxLib, @"ab_iq4xs_shflut_nr1_tg8");
        id<MTLComputePipelineState> pso_ab_q4_nr1 = make_pso(auxLib, @"ab_q4k_nr1_tg8");
        if (!pso_iq4xs || !pso_q4k || !pso_naive_iq4xs || !pso_naive_q4k || !pso_xor ||
            !pso_ab_iq_nr1 || !pso_ab_iq_bit || !pso_ab_iq_shf || !pso_ab_q4_nr1) {
            return 4;
        }

        printf("\n=== PSO Occupancy Telemetry ===\n");
        printf("iq4_xs_ws:   max_tptg=%lu simd_w=%lu static_tg_bytes=%lu\n",
               (unsigned long)pso_iq4xs.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_iq4xs.threadExecutionWidth,
               (unsigned long)pso_iq4xs.staticThreadgroupMemoryLength);
        printf("q4_k_ws:     max_tptg=%lu simd_w=%lu static_tg_bytes=%lu\n",
               (unsigned long)pso_q4k.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_q4k.threadExecutionWidth,
               (unsigned long)pso_q4k.staticThreadgroupMemoryLength);
        printf("naive_iq4xs: max_tptg=%lu | naive_q4k: max_tptg=%lu\n",
               (unsigned long)pso_naive_iq4xs.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_naive_q4k.maxTotalThreadsPerThreadgroup);
        printf("ab_iq_nr1:   max_tptg=%lu | ab_iq_bit: max_tptg=%lu | ab_iq_shf: max_tptg=%lu | ab_q4_nr1: max_tptg=%lu\n",
               (unsigned long)pso_ab_iq_nr1.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_ab_iq_bit.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_ab_iq_shf.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_ab_q4_nr1.maxTotalThreadsPerThreadgroup);

        // (b) Parity tests.
        printf("\n=== Metal GPU Parity Tests (exact ggml double reference, max_rel_l1 < 1e-6) ===\n");
        std::vector<ParityResult> results;
        uint64_t seed = 0x51A7C0DE2027ULL;

        // M=1,4,6,8,16 across ne11=1 and ne11=8 for both kernels.
        const int ms[5] = { 1, 4, 6, 8, 16 };
        const int ne11s[2] = { 1, 8 };
        for (int is_q4k = 0; is_q4k < 2; ++is_q4k) {
            const int K = 512;
            const int N = 64;
            for (int mi = 0; mi < 5; ++mi) {
                for (int n11i = 0; n11i < 2; ++n11i) {
                    @autoreleasepool {
                        char label[64];
                        snprintf(label, sizeof(label), "%s_M%d_ne11_%d", is_q4k ? "q4k" : "iq4xs", ms[mi], ne11s[n11i]);
                        ParityResult r = run_ws_parity_case(
                            dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                            label, is_q4k != 0, K, N, 32, ne11s[n11i], 8, ms[mi],
                            false, false, false, false, false, seed += 101ULL);
                        printf("%-28s %-6s ok=%d bkt=%3u max_rel_l1=%.3e vec_rel_l1=%.3e max_abs=%.3e n=%u\n",
                               label, r.kind, (int)r.ok, r.n_buckets, r.max_rel_l1, r.vec_rel_l1, r.max_abs, r.n_checked);
                        results.push_back(r);
                    }
                }
            }
            // All 19 buf_id switch arms (0..18).
            @autoreleasepool {
                const char * label = is_q4k ? "q4k_all_buf_id_0_18" : "iq4xs_all_buf_id_0_18";
                ParityResult r = run_ws_parity_case(
                    dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                    label, is_q4k != 0, 512, 64, 32, 8, 8, 4,
                    true, false, false, false, false, seed += 101ULL);
                printf("%-28s %-6s ok=%d bkt=%3u max_rel_l1=%.3e vec_rel_l1=%.3e max_abs=%.3e n=%u\n",
                       label, r.kind, (int)r.ok, r.n_buckets, r.max_rel_l1, r.vec_rel_l1, r.max_abs, r.n_checked);
                results.push_back(r);
            }
            // Duplicate expert IDs triggering split buckets (>16 pairs/expert).
            @autoreleasepool {
                const char * label = is_q4k ? "q4k_split_buckets_M16" : "iq4xs_split_buckets_M16";
                ParityResult r = run_ws_parity_case(
                    dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                    label, is_q4k != 0, 512, 64, 32, 8, 8, 16,
                    false, true, false, false, false, seed += 101ULL);
                printf("%-28s %-6s ok=%d bkt=%3u max_rel_l1=%.3e vec_rel_l1=%.3e max_abs=%.3e n=%u\n",
                       label, r.kind, (int)r.ok, r.n_buckets, r.max_rel_l1, r.vec_rel_l1, r.max_abs, r.n_checked);
                results.push_back(r);
            }
            // Non-contiguous strides + odd ne01 tail + invalid expert_id slot.
            @autoreleasepool {
                const char * label = is_q4k ? "q4k_noncontig_oddN" : "iq4xs_noncontig_oddN";
                ParityResult r = run_ws_parity_case(
                    dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                    label, is_q4k != 0, 256, 63, 32, 8, 8, 6,
                    false, false, true, false, false, seed += 101ULL);
                printf("%-28s %-6s ok=%d bkt=%3u max_rel_l1=%.3e vec_rel_l1=%.3e max_abs=%.3e n=%u\n",
                       label, r.kind, (int)r.ok, r.n_buckets, r.max_rel_l1, r.vec_rel_l1, r.max_abs, r.n_checked);
                results.push_back(r);
            }
            // Overflow guard (must not write dst).
            @autoreleasepool {
                const char * label = is_q4k ? "q4k_overflow_guard" : "iq4xs_overflow_guard";
                ParityResult r = run_ws_parity_case(
                    dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                    label, is_q4k != 0, 256, 32, 16, 1, 8, 4,
                    false, false, false, false, true, seed += 101ULL);
                printf("%-28s %-6s ok=%d bkt=%3u overflow_guard_untouched=%u\n",
                       label, r.kind, (int)r.ok, r.n_buckets, r.n_checked);
                results.push_back(r);
            }
            // Full Qwen4 shapes (K=2048,N=512 IQ4_XS; K=512,N=2048 Q4_K).
            @autoreleasepool {
                const int full_K = is_q4k ? QWEN4_Q4K_K : QWEN4_IQ4XS_K;
                const int full_N = is_q4k ? QWEN4_Q4K_N : QWEN4_IQ4XS_N;
                const int full_ne11 = is_q4k ? 8 : 1;
                const char * label = is_q4k ? "q4k_FULL_K512_N2048_M8" : "iq4xs_FULL_K2048_N512_M8";
                ParityResult r = run_ws_parity_case(
                    dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                    label, is_q4k != 0, full_K, full_N, 64, full_ne11, 8, 8,
                    false, false, false, false, false, seed += 101ULL);
                printf("%-28s %-6s ok=%d bkt=%3u max_rel_l1=%.3e vec_rel_l1=%.3e max_abs=%.3e n=%u\n",
                       label, r.kind, (int)r.ok, r.n_buckets, r.max_rel_l1, r.vec_rel_l1, r.max_abs, r.n_checked);
                results.push_back(r);
            }
            // Naive baseline parity check.
            @autoreleasepool {
                const int full_K = is_q4k ? QWEN4_Q4K_K : QWEN4_IQ4XS_K;
                const int full_N = is_q4k ? QWEN4_Q4K_N : QWEN4_IQ4XS_N;
                const int full_ne11 = is_q4k ? 8 : 1;
                const char * label = is_q4k ? "naive_q4k_FULL_M4" : "naive_iq4xs_FULL_M4";
                ParityResult r = run_ws_parity_case(
                    dev, queue, pso_iq4xs, pso_q4k, pso_naive_iq4xs, pso_naive_q4k,
                    label, is_q4k != 0, full_K, full_N, 32, full_ne11, 8, 4,
                    false, false, false, true, false, seed += 101ULL);
                printf("%-28s %-6s ok=%d bkt=%3u max_rel_l1=%.3e vec_rel_l1=%.3e max_abs=%.3e n=%u\n",
                       label, r.kind, (int)r.ok, r.n_buckets, r.max_rel_l1, r.vec_rel_l1, r.max_abs, r.n_checked);
                results.push_back(r);
            }
        }

        int n_pass = 0;
        for (const auto & r : results) if (r.ok) ++n_pass;
        printf("PARITY_SUMMARY=%d/%zu\n", n_pass, results.size());
        if (n_pass != (int)results.size()) {
            fprintf(stderr, "ERROR: one or more parity tests failed.\n");
            return 5;
        }

        // (c) Full Qwen4 shape latency & bandwidth benchmark (WS-GEMM vs naive mul_mv).
        @autoreleasepool {
        printf("\n=== GPU Latency & Bandwidth Benchmark (Qwen4 full shapes, 10 warmup + 60 timed iters, 10 layers/iter) ===\n");
        const size_t iq4xs_nb01 = (size_t)(QWEN4_IQ4XS_K / QK_K) * sizeof(block_iq4_xs);
        const size_t q4k_nb01   = (size_t)(QWEN4_Q4K_K / QK_K) * sizeof(block_q4_K);

        id<MTLBuffer> w_gate = [dev newBufferWithLength:QWEN4_NE02 * QWEN4_IQ4XS_EXP_BYTES options:MTLResourceStorageModeShared];
        id<MTLBuffer> w_up   = [dev newBufferWithLength:QWEN4_NE02 * QWEN4_IQ4XS_EXP_BYTES options:MTLResourceStorageModeShared];
        id<MTLBuffer> w_down = [dev newBufferWithLength:QWEN4_NE02 * QWEN4_Q4K_EXP_BYTES options:MTLResourceStorageModeShared];
        id<MTLBuffer> locs_buf = [dev newBufferWithLength:QWEN4_NE02 * sizeof(q4_exp_loc) options:MTLResourceStorageModeShared];
        if (!w_gate || !w_up || !w_down || !locs_buf) {
            fprintf(stderr, "ERROR: failed to allocate benchmark weight buffers.\n");
            return 6;
        }
        {
            uint64_t bseed = 0xB0071234ULL;
            // Populate deterministic repeating pattern quickly (4 experts per kind -> copied across 256).
            for (int e = 0; e < 4; ++e) {
                fill_iq4_xs_expert((uint8_t *)w_gate.contents + (size_t)e * QWEN4_IQ4XS_EXP_BYTES, QWEN4_IQ4XS_K, QWEN4_IQ4XS_N, iq4xs_nb01, bseed);
                fill_iq4_xs_expert((uint8_t *)w_up.contents   + (size_t)e * QWEN4_IQ4XS_EXP_BYTES, QWEN4_IQ4XS_K, QWEN4_IQ4XS_N, iq4xs_nb01, bseed);
                fill_q4_k_expert((uint8_t *)w_down.contents   + (size_t)e * QWEN4_Q4K_EXP_BYTES,   QWEN4_Q4K_K,   QWEN4_Q4K_N,   q4k_nb01,   bseed);
            }
            for (int e = 4; e < QWEN4_NE02; ++e) {
                memcpy((uint8_t *)w_gate.contents + (size_t)e * QWEN4_IQ4XS_EXP_BYTES, (uint8_t *)w_gate.contents + (size_t)(e & 3) * QWEN4_IQ4XS_EXP_BYTES, QWEN4_IQ4XS_EXP_BYTES);
                memcpy((uint8_t *)w_up.contents   + (size_t)e * QWEN4_IQ4XS_EXP_BYTES, (uint8_t *)w_up.contents   + (size_t)(e & 3) * QWEN4_IQ4XS_EXP_BYTES, QWEN4_IQ4XS_EXP_BYTES);
                memcpy((uint8_t *)w_down.contents + (size_t)e * QWEN4_Q4K_EXP_BYTES,   (uint8_t *)w_down.contents + (size_t)(e & 3) * QWEN4_Q4K_EXP_BYTES,   QWEN4_Q4K_EXP_BYTES);
            }
            // Assign buf_id = 0 (src0_fb) for clean steady-state resident bandwidth measurement.
            memset(locs_buf.contents, 0, QWEN4_NE02 * sizeof(q4_exp_loc));
        }

        const int bench_batches[4] = { 1, 4, 6, 8 };
        const int bench_uniques[4] = { 8, 28, 39, 50 };
        static constexpr int n_layers_per_iter = 10;
        const int n_warmup = 10;
        const int n_iters = 60;
        const double bytes_per_unique_layer = (double)(2 * QWEN4_IQ4XS_EXP_BYTES + QWEN4_Q4K_EXP_BYTES);

        id<MTLBuffer> x_gu = [dev newBufferWithLength:16ULL * QWEN4_IQ4XS_K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> x_dn = [dev newBufferWithLength:16ULL * QWEN4_TOP_K * QWEN4_Q4K_K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_gu = [dev newBufferWithLength:16ULL * QWEN4_TOP_K * QWEN4_IQ4XS_N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_dn = [dev newBufferWithLength:16ULL * QWEN4_TOP_K * QWEN4_Q4K_N * sizeof(float) options:MTLResourceStorageModeShared];
        {
            uint64_t xseed = 0xFEEDFACEULL;
            float * p = (float *)x_gu.contents;
            for (size_t i = 0; i < 16ULL * QWEN4_IQ4XS_K; ++i) p[i] = rng_f32(xseed, -1.0f, 1.0f);
            p = (float *)x_dn.contents;
            for (size_t i = 0; i < 16ULL * QWEN4_TOP_K * QWEN4_Q4K_K; ++i) p[i] = rng_f32(xseed, -1.0f, 1.0f);
        }

        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        std::vector<BenchRow> rows;

        bool any_wall = false;
        printf("%3s %6s %10s %10s %10s %10s %9s %10s %10s %9s %8s %8s\n",
               "B", "uniq", "ws_gu_ms", "ws_dn_ms", "ws_med_ms", "ws_p90_ms", "ws_GB/s",
               "nv_med_ms", "nv_p90_ms", "nv_GB/s", "speedup", "pack_us");

        for (int bi = 0; bi < 4; ++bi) {
            const int B = bench_batches[bi];
            const int target_u = bench_uniques[bi];

            q4_ws_kargs a_gu = {
                QWEN4_IQ4XS_K, QWEN4_IQ4XS_N, QWEN4_NE02,
                iq4xs_nb01, QWEN4_IQ4XS_EXP_BYTES,
                1, (uint64_t)QWEN4_IQ4XS_K * sizeof(float), (uint64_t)QWEN4_IQ4XS_K * sizeof(float),
                QWEN4_TOP_K, B, (uint64_t)QWEN4_TOP_K * sizeof(int32_t),
                (uint64_t)QWEN4_IQ4XS_N * sizeof(float), (uint64_t)QWEN4_TOP_K * QWEN4_IQ4XS_N * sizeof(float)
            };
            q4_ws_kargs a_dn = {
                QWEN4_Q4K_K, QWEN4_Q4K_N, QWEN4_NE02,
                q4k_nb01, QWEN4_Q4K_EXP_BYTES,
                QWEN4_TOP_K, (uint64_t)QWEN4_Q4K_K * sizeof(float), (uint64_t)QWEN4_TOP_K * QWEN4_Q4K_K * sizeof(float),
                QWEN4_TOP_K, B, (uint64_t)QWEN4_TOP_K * sizeof(int32_t),
                (uint64_t)QWEN4_Q4K_N * sizeof(float), (uint64_t)QWEN4_TOP_K * QWEN4_Q4K_N * sizeof(float)
            };

            id<MTLBuffer> id_bufs[10];
            id<MTLBuffer> tbl_bufs[10];
            uint32_t actual_u = 0;
            uint64_t pack_ticks = 0;

            for (int l = 0; l < n_layers_per_iter; ++l) {
                std::vector<int32_t> ids = make_routing_ids(B, QWEN4_TOP_K, target_u, QWEN4_NE02, l);
                if (l == 0) actual_u = count_unique(ids);
                id_bufs[l] = [dev newBufferWithLength:ids.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
                memcpy(id_bufs[l].contents, ids.data(), ids.size() * sizeof(int32_t));
                tbl_bufs[l] = [dev newBufferWithLength:sizeof(q4_ws_bucket_table) options:MTLResourceStorageModeShared];
                const uint64_t t0 = mach_absolute_time();
                q4_ws_pack_buckets((const uint8_t *)id_bufs[l].contents, a_gu, (q4_ws_bucket_table *)tbl_bufs[l].contents);
                const uint64_t t1 = mach_absolute_time();
                pack_ticks += (t1 - t0);
            }
            const double cpu_pack_us = mach_time_us(pack_ticks, tb) / (double)n_layers_per_iter;

            auto time_ws = [&](int which) -> std::vector<double> {
                // which: 0=full layer (gate+up+down), 1=gate+up only, 2=down only
                std::vector<double> s;
                s.reserve((size_t)n_iters);
                const NSUInteger gx_gu = (NSUInteger)((QWEN4_IQ4XS_N + 7) / 8);
                const NSUInteger gx_dn = (NSUInteger)((QWEN4_Q4K_N + 7) / 8);
                for (int it = -n_warmup; it < n_iters; ++it) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < n_layers_per_iter; ++l) {
                        const q4_ws_bucket_table * tb_ptr = (const q4_ws_bucket_table *)tbl_bufs[l].contents;
                        const NSUInteger gy = (NSUInteger)tb_ptr->n_unique;
                        if (which == 0 || which == 1) {
                            [enc setComputePipelineState:pso_iq4xs];
                            [enc setBytes:&a_gu length:sizeof(a_gu) atIndex:0];
                            [enc setBuffer:w_gate offset:0 atIndex:1];
                            [enc setBuffer:x_gu offset:0 atIndex:2];
                            [enc setBuffer:tbl_bufs[l] offset:0 atIndex:3];
                            [enc setBuffer:y_gu offset:0 atIndex:4];
                            [enc setBuffer:locs_buf offset:0 atIndex:5];
                            [enc setBuffer:w_gate offset:0 atIndex:6];
                            for (int i = 0; i < Q4_T1_BUFS; ++i) [enc setBuffer:w_gate offset:0 atIndex:(NSUInteger)(7 + i)];
                            [enc setBuffer:w_gate offset:0 atIndex:23];
                            [enc dispatchThreadgroups:MTLSizeMake(gx_gu, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                            [enc setBuffer:w_up offset:0 atIndex:1];
                            [enc dispatchThreadgroups:MTLSizeMake(gx_gu, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }
                        if (which == 0 || which == 2) {
                            [enc setComputePipelineState:pso_q4k];
                            [enc setBytes:&a_dn length:sizeof(a_dn) atIndex:0];
                            [enc setBuffer:w_down offset:0 atIndex:1];
                            [enc setBuffer:x_dn offset:0 atIndex:2];
                            [enc setBuffer:tbl_bufs[l] offset:0 atIndex:3];
                            [enc setBuffer:y_dn offset:0 atIndex:4];
                            [enc setBuffer:locs_buf offset:0 atIndex:5];
                            [enc setBuffer:w_down offset:0 atIndex:6];
                            for (int i = 0; i < Q4_T1_BUFS; ++i) [enc setBuffer:w_down offset:0 atIndex:(NSUInteger)(7 + i)];
                            [enc setBuffer:w_down offset:0 atIndex:23];
                            [enc dispatchThreadgroups:MTLSizeMake(gx_dn, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        }
                    }
                    [enc endEncoding];
                    bool uw = false;
                    const double ms = run_cb_gpu_ms(cb, &uw);
                    if (uw) any_wall = true;
                    if (ms >= 0.0 && it >= 0) s.push_back(ms / (double)n_layers_per_iter);
                }
                std::sort(s.begin(), s.end());
                return s;
            };

            auto time_naive = [&]() -> std::vector<double> {
                std::vector<double> s;
                s.reserve((size_t)n_iters);
                const NSUInteger gx_gu = (NSUInteger)((QWEN4_IQ4XS_N + 3) / 4);
                const NSUInteger gx_dn = (NSUInteger)((QWEN4_Q4K_N + 3) / 4);
                for (int it = -n_warmup; it < n_iters; ++it) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < n_layers_per_iter; ++l) {
                        [enc setComputePipelineState:pso_naive_iq4xs];
                        [enc setBytes:&a_gu length:sizeof(a_gu) atIndex:0];
                        [enc setBuffer:w_gate offset:0 atIndex:1];
                        [enc setBuffer:x_gu offset:0 atIndex:2];
                        [enc setBuffer:id_bufs[l] offset:0 atIndex:3];
                        [enc setBuffer:y_gu offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(gx_gu, (NSUInteger)QWEN4_TOP_K, (NSUInteger)B)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                        [enc setBuffer:w_up offset:0 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(gx_gu, (NSUInteger)QWEN4_TOP_K, (NSUInteger)B)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                        [enc setComputePipelineState:pso_naive_q4k];
                        [enc setBytes:&a_dn length:sizeof(a_dn) atIndex:0];
                        [enc setBuffer:w_down offset:0 atIndex:1];
                        [enc setBuffer:x_dn offset:0 atIndex:2];
                        [enc setBuffer:id_bufs[l] offset:0 atIndex:3];
                        [enc setBuffer:y_dn offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(gx_dn, (NSUInteger)QWEN4_TOP_K, (NSUInteger)B)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                    [enc endEncoding];
                    bool uw = false;
                    const double ms = run_cb_gpu_ms(cb, &uw);
                    if (uw) any_wall = true;
                    if (ms >= 0.0 && it >= 0) s.push_back(ms / (double)n_layers_per_iter);
                }
                std::sort(s.begin(), s.end());
                return s;
            };

            const std::vector<double> ws_all = time_ws(0);
            const std::vector<double> ws_gu  = time_ws(1);
            const std::vector<double> ws_dn  = time_ws(2);
            const std::vector<double> nv_all = time_naive();

            BenchRow row;
            row.batch = B;
            row.unique_experts = (int)actual_u;
            row.ws_gate_ms_med = percentile_sorted(ws_gu, 0.50);
            row.ws_down_ms_med = percentile_sorted(ws_dn, 0.50);
            row.ws_layer_ms_med = percentile_sorted(ws_all, 0.50);
            row.ws_layer_ms_p90 = percentile_sorted(ws_all, 0.90);
            row.ws_eff_gbps = (row.ws_layer_ms_med > 0.0) ? ((double)actual_u * bytes_per_unique_layer / (row.ws_layer_ms_med * 1e6)) : 0.0;
            row.naive_layer_ms_med = percentile_sorted(nv_all, 0.50);
            row.naive_layer_ms_p90 = percentile_sorted(nv_all, 0.90);
            row.naive_eff_gbps = (row.naive_layer_ms_med > 0.0) ? ((double)actual_u * bytes_per_unique_layer / (row.naive_layer_ms_med * 1e6)) : 0.0;
            row.speedup = (row.ws_layer_ms_med > 0.0) ? (row.naive_layer_ms_med / row.ws_layer_ms_med) : 0.0;
            row.cpu_pack_us = cpu_pack_us;
            rows.push_back(row);

            printf("%3d %6d %10.4f %10.4f %10.4f %10.4f %9.2f %10.4f %10.4f %9.2f %8.2fx %8.2f\n",
                   row.batch, row.unique_experts, row.ws_gate_ms_med, row.ws_down_ms_med,
                   row.ws_layer_ms_med, row.ws_layer_ms_p90, row.ws_eff_gbps,
                   row.naive_layer_ms_med, row.naive_layer_ms_p90, row.naive_eff_gbps,
                   row.speedup, row.cpu_pack_us);
        }

        printf("JSON_BENCH={\"timer_source\":\"%s\",\"layers_per_iter\":%d,\"warmup\":%d,\"iters\":%d,\"bytes_per_unique_layer\":%.0f,\"iq4xs_max_tptg\":%lu,\"q4k_max_tptg\":%lu,\"rows\":[",
               any_wall ? "wall_fallback" : "gpu_timestamps",
               n_layers_per_iter, n_warmup, n_iters, bytes_per_unique_layer,
               (unsigned long)pso_iq4xs.maxTotalThreadsPerThreadgroup,
               (unsigned long)pso_q4k.maxTotalThreadsPerThreadgroup);
        for (size_t i = 0; i < rows.size(); ++i) {
            const BenchRow & r = rows[i];
            if (i > 0) printf(",");
            printf("{\"B\":%d,\"unique_experts\":%d,\"ws_gate_up_ms_med\":%.5f,\"ws_down_ms_med\":%.5f,\"ws_layer_ms_med\":%.5f,\"ws_layer_ms_p90\":%.5f,\"ws_eff_gbps\":%.3f,\"naive_layer_ms_med\":%.5f,\"naive_layer_ms_p90\":%.5f,\"naive_eff_gbps\":%.3f,\"speedup\":%.3f,\"cpu_pack_us\":%.3f}",
                   r.batch, r.unique_experts, r.ws_gate_ms_med, r.ws_down_ms_med,
                   r.ws_layer_ms_med, r.ws_layer_ms_p90, r.ws_eff_gbps,
                   r.naive_layer_ms_med, r.naive_layer_ms_p90, r.naive_eff_gbps,
                   r.speedup, r.cpu_pack_us);
        }
        printf("]}\n");

        // Micro-ablation at B=1 and B=8: compare WS v2 vs NR0=1/tg8 and IQ4_NL LUT strategies.
        printf("\n=== Micro-Ablation (B=1 uniq=8 & B=8 uniq=50, 10 warmup + 40 iters, 10 layers/iter) ===\n");
        const int ab_B[2] = { 1, 8 };
        const int ab_U[2] = { 8, 50 };
        for (int ai = 0; ai < 2; ++ai) {
            const int B = ab_B[ai];
            const int target_u = ab_U[ai];
            q4_ws_kargs a_gu = {
                QWEN4_IQ4XS_K, QWEN4_IQ4XS_N, QWEN4_NE02,
                iq4xs_nb01, QWEN4_IQ4XS_EXP_BYTES,
                1, (uint64_t)QWEN4_IQ4XS_K * sizeof(float), (uint64_t)QWEN4_IQ4XS_K * sizeof(float),
                QWEN4_TOP_K, B, (uint64_t)QWEN4_TOP_K * sizeof(int32_t),
                (uint64_t)QWEN4_IQ4XS_N * sizeof(float), (uint64_t)QWEN4_TOP_K * QWEN4_IQ4XS_N * sizeof(float)
            };
            q4_ws_kargs a_dn = {
                QWEN4_Q4K_K, QWEN4_Q4K_N, QWEN4_NE02,
                q4k_nb01, QWEN4_Q4K_EXP_BYTES,
                QWEN4_TOP_K, (uint64_t)QWEN4_Q4K_K * sizeof(float), (uint64_t)QWEN4_TOP_K * QWEN4_Q4K_K * sizeof(float),
                QWEN4_TOP_K, B, (uint64_t)QWEN4_TOP_K * sizeof(int32_t),
                (uint64_t)QWEN4_Q4K_N * sizeof(float), (uint64_t)QWEN4_TOP_K * QWEN4_Q4K_N * sizeof(float)
            };
            id<MTLBuffer> id_b[10];
            id<MTLBuffer> tbl_b[10];
            for (int l = 0; l < 10; ++l) {
                std::vector<int32_t> ids = make_routing_ids(B, QWEN4_TOP_K, target_u, QWEN4_NE02, l);
                id_b[l] = [dev newBufferWithLength:ids.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
                memcpy(id_b[l].contents, ids.data(), ids.size() * sizeof(int32_t));
                tbl_b[l] = [dev newBufferWithLength:sizeof(q4_ws_bucket_table) options:MTLResourceStorageModeShared];
                q4_ws_pack_buckets((const uint8_t *)id_b[l].contents, a_gu, (q4_ws_bucket_table *)tbl_b[l].contents);
            }
            auto bench_ab = [&](id<MTLComputePipelineState> p_iq, id<MTLComputePipelineState> p_q4) -> double {
                std::vector<double> s;
                s.reserve(40);
                const NSUInteger gx_gu = (NSUInteger)((QWEN4_IQ4XS_N + 7) / 8);
                const NSUInteger gx_dn = (NSUInteger)((QWEN4_Q4K_N + 7) / 8);
                for (int it = -10; it < 40; ++it) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < 10; ++l) {
                        const NSUInteger gy = (NSUInteger)((const q4_ws_bucket_table *)tbl_b[l].contents)->n_unique;
                        if (p_iq) {
                            [enc setComputePipelineState:p_iq];
                            [enc setBytes:&a_gu length:sizeof(a_gu) atIndex:0];
                            [enc setBuffer:w_gate offset:0 atIndex:1];
                            [enc setBuffer:x_gu offset:0 atIndex:2];
                            [enc setBuffer:tbl_b[l] offset:0 atIndex:3];
                            [enc setBuffer:y_gu offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(gx_gu, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                            [enc setBuffer:w_up offset:0 atIndex:1];
                            [enc dispatchThreadgroups:MTLSizeMake(gx_gu, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                        if (p_q4) {
                            [enc setComputePipelineState:p_q4];
                            [enc setBytes:&a_dn length:sizeof(a_dn) atIndex:0];
                            [enc setBuffer:w_down offset:0 atIndex:1];
                            [enc setBuffer:x_dn offset:0 atIndex:2];
                            [enc setBuffer:tbl_b[l] offset:0 atIndex:3];
                            [enc setBuffer:y_dn offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(gx_dn, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                    }
                    [enc endEncoding];
                    const double ms = run_cb_gpu_ms(cb);
                    if (ms >= 0.0 && it >= 0) s.push_back(ms / 10.0);
                }
                std::sort(s.begin(), s.end());
                return percentile_sorted(s, 0.50);
            };
            const double t_nr1_const = bench_ab(pso_ab_iq_nr1, pso_ab_q4_nr1);
            const double t_iq_const  = bench_ab(pso_ab_iq_nr1, nil);
            const double t_iq_bit    = bench_ab(pso_ab_iq_bit, nil);
            const double t_iq_shf    = bench_ab(pso_ab_iq_shf, nil);
            const double t_q4_nr1    = bench_ab(nil, pso_ab_q4_nr1);
            printf("B=%d uniq=%2d: nr1_tg8_full=%.4fms (gu=%.4fms, dn=%.4fms) | iq_bitlut=%.4fms | iq_shflut=%.4fms | ref_ws_v2=%.4fms | ref_naive=%.4fms\n",
                   B, target_u, t_nr1_const, t_iq_const, t_q4_nr1, t_iq_bit, t_iq_shf,
                   rows[ai == 0 ? 0 : 3].ws_layer_ms_med, rows[ai == 0 ? 0 : 3].naive_layer_ms_med);
        }
        } // release 416 MiB benchmark buffers before XNU/MTLIO probes

        // (d) Live XNU Tier-2 purgeability probe.
        run_tier2_probe(dev, queue, pso_xor);

        // (e) Live MTLIOCommandQueue random read benchmark.
        run_mtlio_bench(dev);

        printf("\nALL_DONE=PASS\n");
    }
    return 0;
}
