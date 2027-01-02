#include "MochiDS4Bridge.h"
#include "MochiEP2Protocol.h"
#include "MochiEP2Server.h"
#include "MochiMetalIOBridge.h"
#include "MochiWSGemm.h"

#import <CommonCrypto/CommonDigest.h>
#import <CommonCrypto/CommonHMAC.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int32_t collect_piece(void * ctx, const char * bytes, size_t len) {
    auto * out = static_cast<std::string *>(ctx);
    if (bytes && len > 0) {
        out->append(bytes, len);
    }
    return 0;
}

static long long file_size(const std::string & p) {
    struct stat st{};
    if (stat(p.c_str(), &st) != 0) return -1;
    return static_cast<long long>(st.st_size);
}

static void require_or_fail(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "METAL_E2E_FAIL: %s\n", msg);
        std::exit(1);
    }
}

static double current_phys_footprint_mib() {
    task_vm_info_data_t vm{};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &cnt) != KERN_SUCCESS) {
        return -1.0;
    }
    return static_cast<double>(vm.phys_footprint) / (1024.0 * 1024.0);
}

static void reset_e2e_env() {
    unsetenv("MOCHI_Q4_NO_MTP");
    unsetenv("MOCHI_NO_SUFFIX");
    unsetenv("MOCHI_NO_SYSKV");
    unsetenv("MOCHI_NO_DSPARK");
    unsetenv("MOCHI_Q4_NO_DSPARK");
    unsetenv("MOCHI_FORCE_SYSKV_SPLIT");
    unsetenv("MOCHI_SEED");
    unsetenv("MOCHI_MTP_CHAIN_STOCHASTIC");
    unsetenv("MOCHI_UBATCH");
    unsetenv("MOCHI_Q4_KV_Q8");
    unsetenv("MOCHI_Q4_WS_GEMM");
    unsetenv("MOCHI_EP2_GPU_RAW");
    unsetenv("MOCHI_EP2_REJECT_Q4_AO");
    unsetenv("MOCHI_WS_METALLIB_PATH");
    unsetenv("LLAMA_MOE_MTLIO_DIRECT");
    unsetenv("LLAMA_MOE_KEEP_MMAP_CACHE");
    unsetenv("LLAMA_MOE_MMAP_WARM_MIB");
    unsetenv("LLAMA_MOE_ARENA_MIB");
    unsetenv("LLAMA_MOE_SPEC_VERIFY_COLD_CAP");
    unsetenv("LLAMA_MOE_SPEC_VERIFY_EDGE_COLD_CAP");
    unsetenv("LLAMA_MOE_COLD_TAIL_MAX_DROP");
    unsetenv("LLAMA_MOE_EXACT_EDGE");
    unsetenv("LLAMA_MOE_CROSS_LAYER_PF");
    unsetenv("LLAMA_MTP_CHAIN_SKIP_LOGITS");
    unsetenv("MOCHI_MTP_2SHAPE");
    unsetenv("MOCHI_MTLIO_RUN_BENCH");
    unsetenv("MOCHI_MTLIO_RING_DEPTH");
    unsetenv("MOCHI_MTLIO_SLOT_KIB");
    unsetenv("MOCHI_MTLIO_RESERVE_SLOTS");
}

static bool json_get_i64(const std::string & json, const char * key, long long & out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    const char * p = json.c_str() + pos + pat.size();
    char * end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (end == p) return false;
    out = v;
    return true;
}

static std::string read_telemetry(MochiDS4Session * s) {
    char buf[4096]{};
    const int32_t rc = ds4_get_telemetry_json(s, buf, sizeof(buf));
    require_or_fail(rc > 0 && static_cast<size_t>(rc) < sizeof(buf), "ds4_get_telemetry_json failed");
    return std::string(buf, static_cast<size_t>(rc));
}

struct TestBlockIQ4XS {
    __fp16 d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(TestBlockIQ4XS) == 136, "TestBlockIQ4XS size mismatch");

struct TestBlockQ4K {
    __fp16 d;
    __fp16 dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(TestBlockQ4K) == 144, "TestBlockQ4K size mismatch");

static void test_q4_ws_direct_gpu_parity() {
    static const float kIQ4NL[16] = {
        -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
           1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
    };
    const int32_t K = 256;
    const int32_t N = 8;
    const int32_t E = 2;
    const int32_t ne20 = 2;
    const int32_t ne21 = 2;
    const int32_t ids[4] = { 0, 1, 1, 0 };

    std::vector<float> src1(static_cast<size_t>(ne21 * K + 4), 0.0f);
    for (int32_t tok = 0; tok < ne21; ++tok) {
        for (int32_t i = 0; i < K; ++i) {
            src1[tok * K + i] = static_cast<float>(((tok * 37 + i * 13) % 29) - 14) * 0.03125f;
        }
    }

    std::vector<TestBlockIQ4XS> w_iq(static_cast<size_t>(E) * static_cast<size_t>(N));
    std::vector<TestBlockQ4K> w_q4(static_cast<size_t>(E) * static_cast<size_t>(N));
    for (int32_t e = 0; e < E; ++e) {
        for (int32_t r = 0; r < N; ++r) {
            TestBlockIQ4XS & bi = w_iq[e * N + r];
            bi.d = static_cast<__fp16>(0.015625f * static_cast<float>(1 + e));
            bi.scales_h = static_cast<uint16_t>((e * 0x1555u + r * 0x0249u) & 0xFFFFu);
            for (int i = 0; i < 4; ++i) bi.scales_l[i] = static_cast<uint8_t>((33 + e * 5 + r * 7 + i * 17) & 0xFF);
            for (int i = 0; i < 128; ++i) bi.qs[i] = static_cast<uint8_t>((e * 29 + r * 43 + i * 11) & 0xFF);

            TestBlockQ4K & bq = w_q4[e * N + r];
            bq.d = static_cast<__fp16>(0.03125f * static_cast<float>(1 + e));
            bq.dmin = static_cast<__fp16>(0.015625f * static_cast<float>(1 + (r & 1)));
            for (int i = 0; i < 12; ++i) bq.scales[i] = static_cast<uint8_t>((5 + e * 3 + r * 5 + i * 9) & 0xFF);
            for (int i = 0; i < 128; ++i) bq.qs[i] = static_cast<uint8_t>((e * 19 + r * 31 + i * 7) & 0xFF);
        }
    }

    auto ref_iq = [&](int32_t e, int32_t r, int32_t tok) -> float {
        const TestBlockIQ4XS & b = w_iq[e * N + r];
        const float * x = src1.data() + tok * K;
        float sum = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t sl = static_cast<uint32_t>(b.scales_l[ib32 >> 1]);
            const uint32_t sh = static_cast<uint32_t>(b.scales_h);
            const int32_t ls = static_cast<int32_t>(((sl >> (4u * (ib32 & 1))) & 0xFu) |
                                                    (((sh >> (2u * ib32)) & 0x3u) << 4));
            const float d0 = static_cast<float>(b.d) * static_cast<float>(ls - 32);
            const uint8_t * qp = b.qs + 16 * ib32;
            const float * xs = x + 32 * ib32;
            float sub = 0.0f;
            for (int j = 0; j < 16; ++j) {
                sub += kIQ4NL[qp[j] & 0xFu] * xs[j];
                sub += kIQ4NL[(qp[j] >> 4) & 0xFu] * xs[16 + j];
            }
            sum += d0 * sub;
        }
        return sum;
    };

    auto ref_q4 = [&](int32_t e, int32_t r, int32_t tok) -> float {
        const TestBlockQ4K & b = w_q4[e * N + r];
        const float * x = src1.data() + tok * K;
        float sum = 0.0f;
        for (int hsb = 0; hsb < 16; ++hsb) {
            const int il = hsb & 15;
            const int is = (il >> 2) * 2;
            const int il2 = il & 3;
            const int k = il2 >> 1;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            const int qs_off = (il >> 2) * 32 + 16 * (il & 1);
            const uint8_t sc0 = (is < 4)
                ? (b.scales[is + k] & 63u)
                : ((b.scales[is + 4 + k] & 0xFu) | ((b.scales[is - 4 + k] & 0xC0u) >> 2));
            const uint8_t sc1 = (is < 4)
                ? (b.scales[is + 4 + k] & 63u)
                : ((b.scales[is + 4 + k] >> 4) | ((b.scales[is + k] & 0xC0u) >> 2));
            const float dl = static_cast<float>(b.d) * static_cast<float>(sc0);
            const float ml = static_cast<float>(b.dmin) * static_cast<float>(sc1);
            const float * xs = x + hsb * 16;
            for (int t = 0; t < 16; ++t) {
                const float q = static_cast<float>((b.qs[qs_off + t] >> shift) & 0xFu);
                sum += dl * q * xs[t] - ml * xs[t];
            }
        }
        return sum;
    };

    mochi_q4_ws_reset_dispatch_count();
    float max_err_iq = 0.0f;
    float max_err_q4 = 0.0f;
    float max_err_iq_ni = 0.0f;
    float max_err_q4_ni = 0.0f;
    int ws_nonident_exact = 0;
    int fc_src3 = 0;
    int fc_align = 0;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        require_or_fail(dev != nil, "test6 MTLCreateSystemDefaultDevice returned nil");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        require_or_fail(q != nil, "test6 newCommandQueue returned nil");

        id<MTLBuffer> bWIQ = [dev newBufferWithBytes:w_iq.data()
                                              length:w_iq.size() * sizeof(TestBlockIQ4XS)
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWQ4 = [dev newBufferWithBytes:w_q4.data()
                                              length:w_q4.size() * sizeof(TestBlockQ4K)
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [dev newBufferWithBytes:src1.data()
                                            length:src1.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];
        const size_t dst_bytes = static_cast<size_t>(ne21 * ne20 * N) * sizeof(float);
        id<MTLBuffer> bDstIQ = [dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDstQ4 = [dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDstIQNI = [dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDstQ4NI = [dev newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
        std::memset(bDstIQ.contents, 0, dst_bytes);
        std::memset(bDstQ4.contents, 0, dst_bytes);
        std::memset(bDstIQNI.contents, 0, dst_bytes);
        std::memset(bDstQ4NI.contents, 0, dst_bytes);

        MochiQ4WSKargs args_iq{};
        args_iq.ne00 = K; args_iq.ne01 = N; args_iq.ne02 = E;
        args_iq.nb01 = sizeof(TestBlockIQ4XS);
        args_iq.nb02 = static_cast<uint64_t>(N) * sizeof(TestBlockIQ4XS);
        args_iq.ne11 = 1;
        args_iq.nb11 = static_cast<uint64_t>(K) * sizeof(float);
        args_iq.nb12 = static_cast<uint64_t>(K) * sizeof(float);
        args_iq.ne20 = ne20; args_iq.ne21 = ne21;
        args_iq.nb21 = static_cast<uint64_t>(ne20) * sizeof(int32_t);
        args_iq.dst_nb1 = static_cast<uint64_t>(N) * sizeof(float);
        args_iq.dst_nb2 = static_cast<uint64_t>(ne20 * N) * sizeof(float);

        MochiQ4WSKargs args_q4 = args_iq;
        args_q4.nb01 = sizeof(TestBlockQ4K);
        args_q4.nb02 = static_cast<uint64_t>(N) * sizeof(TestBlockQ4K);

        MochiQ4ExpLoc locs_iq[2] = {
            { 0U, 0U },
            { static_cast<uint32_t>(args_iq.nb02), 0U },
        };
        MochiQ4ExpLoc locs_q4[2] = {
            { 0U, 0U },
            { static_cast<uint32_t>(args_q4.nb02), 0U },
        };

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        const int32_t r_fc_src3 = mochi_q4_ws_encode(
            (__bridge void *)enc, 23, &args_iq,
            (__bridge void *)bWIQ, 0, (__bridge void *)bX, 0,
            ids, (__bridge void *)bDstIQ, 0, locs_iq, nil, nil, nil, 1
        );
        fc_src3 = (r_fc_src3 == 0) ? 1 : 0;

        const int32_t r_fc_align = mochi_q4_ws_encode(
            (__bridge void *)enc, 23, &args_iq,
            (__bridge void *)bWIQ, 0, (__bridge void *)bX, 4,
            ids, (__bridge void *)bDstIQ, 0, locs_iq, nil, nil, nil, 0
        );
        fc_align = (r_fc_align == 0) ? 1 : 0;

        const int32_t ok_iq = mochi_q4_ws_encode(
            (__bridge void *)enc, 23, &args_iq,
            (__bridge void *)bWIQ, 0, (__bridge void *)bX, 0,
            ids, (__bridge void *)bDstIQ, 0, locs_iq, nil, nil, nil, 0
        );
        const int32_t ok_q4 = mochi_q4_ws_encode(
            (__bridge void *)enc, 12, &args_q4,
            (__bridge void *)bWQ4, 0, (__bridge void *)bX, 0,
            ids, (__bridge void *)bDstQ4, 0, locs_q4, nil, nil, nil, 0
        );
        const int32_t ids_ni[4] = { 1, 0, 1, 1 };
        const int32_t ok_iq_ni = mochi_q4_ws_encode(
            (__bridge void *)enc, 23, &args_iq,
            (__bridge void *)bWIQ, 0, (__bridge void *)bX, 0,
            ids_ni, (__bridge void *)bDstIQNI, 0, nullptr, nil, nil, nil, 0
        );
        const int32_t ok_q4_ni = mochi_q4_ws_encode(
            (__bridge void *)enc, 12, &args_q4,
            (__bridge void *)bWQ4, 0, (__bridge void *)bX, 0,
            ids_ni, (__bridge void *)bDstQ4NI, 0, nullptr, nil, nil, nil, 0
        );
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        require_or_fail(cb.status == MTLCommandBufferStatusCompleted, "test6 Metal WS-GEMM command buffer failed");
        require_or_fail(fc_src3 == 1, "test6 has_src3=1 did not fail closed");
        require_or_fail(fc_align == 1, "test6 src1_off=4 did not fail closed");
        require_or_fail(ok_iq == 1 && ok_q4 == 1 && ok_iq_ni == 1 && ok_q4_ni == 1, "test6 mochi_q4_ws_encode returned 0 on valid IQ4_XS/Q4_K inputs");

        const float * got_iq = static_cast<const float *>(bDstIQ.contents);
        const float * got_q4 = static_cast<const float *>(bDstQ4.contents);
        const float * got_iq_ni = static_cast<const float *>(bDstIQNI.contents);
        const float * got_q4_ni = static_cast<const float *>(bDstQ4NI.contents);
        for (int32_t tok = 0; tok < ne21; ++tok) {
            for (int32_t k = 0; k < ne20; ++k) {
                const int32_t e = ids[tok * ne20 + k];
                const int32_t e_ni = ids_ni[tok * ne20 + k];
                for (int32_t r = 0; r < N; ++r) {
                    const size_t idx = static_cast<size_t>((tok * ne20 + k) * N + r);
                    const float ei = std::fabs(got_iq[idx] - ref_iq(e, r, tok));
                    const float eq = std::fabs(got_q4[idx] - ref_q4(e, r, tok));
                    const float eini = std::fabs(got_iq_ni[idx] - ref_iq(e_ni, r, tok));
                    const float eqni = std::fabs(got_q4_ni[idx] - ref_q4(e_ni, r, tok));
                    if (!std::isfinite(got_iq[idx]) || ei > max_err_iq) max_err_iq = ei;
                    if (!std::isfinite(got_q4[idx]) || eq > max_err_q4) max_err_q4 = eq;
                    if (!std::isfinite(got_iq_ni[idx]) || eini > max_err_iq_ni) max_err_iq_ni = eini;
                    if (!std::isfinite(got_q4_ni[idx]) || eqni > max_err_q4_ni) max_err_q4_ni = eqni;
                }
            }
        }
        ws_nonident_exact = (max_err_iq_ni < 1e-4f && max_err_q4_ni < 1e-4f) ? 1 : 0;
    }
    const unsigned long long dispatches = static_cast<unsigned long long>(mochi_q4_ws_dispatch_count());
    std::fprintf(stderr,
                 "test6 ws_dispatches=%llu ws_iq4_max_err=%.6f ws_q4k_max_err=%.6f ws_iq4_ni_max_err=%.6f ws_q4k_ni_max_err=%.6f ws_nonident_exact=%d fail_closed_src3=%d fail_closed_align=%d\n",
                 dispatches, max_err_iq, max_err_q4, max_err_iq_ni, max_err_q4_ni, ws_nonident_exact, fc_src3, fc_align);
    require_or_fail(dispatches >= 2ULL, "test6 expected ws_dispatches >= 2");
    require_or_fail(max_err_iq < 1e-2f, "test6 IQ4_XS GPU output diverged from CPU reference");
    require_or_fail(max_err_q4 < 1e-2f, "test6 Q4_K GPU output diverged from CPU reference");
    require_or_fail(ws_nonident_exact == 1, "test6 non-identity locs==nullptr GPU output diverged from CPU reference");
}

static uint16_t e2e_f32_to_f16(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, 4u);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    const int32_t exp16 = static_cast<int32_t>(exp) - 127 + 15;
    if (exp16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp16 <= 0) {
        if (exp16 < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp16);
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) half += 1u;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(exp16) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
        half += 1u;
        if (half >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | half);
}

static float e2e_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4u);
    return f;
}

static bool e2e_write_all_fd(int fd, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = write(fd, p + off, n - off);
        if (w > 0) off += static_cast<size_t>(w);
        else if (w < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

static bool e2e_send_exact(int fd, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = send(fd, p + sent, n - sent, 0);
        if (w > 0) sent += static_cast<size_t>(w);
        else if (w < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

static bool e2e_recv_exact(int fd, void * dst, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = recv(fd, p + got, n - got, 0);
        if (r > 0) got += static_cast<size_t>(r);
        else if (r < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

static bool e2e_send_frame(int fd, uint16_t op, uint32_t seq, const void * pay, uint32_t len) {
    MochiEP2Header h = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, op, seq, len };
    if (!e2e_send_exact(fd, &h, sizeof(h))) return false;
    return (len == 0u || !pay) ? true : e2e_send_exact(fd, pay, len);
}

static bool e2e_recv_frame(int fd, MochiEP2Header & h, std::vector<uint8_t> & pay) {
    if (!e2e_recv_exact(fd, &h, sizeof(h))) return false;
    pay.resize(h.payload_len);
    if (h.payload_len == 0u) return true;
    return e2e_recv_exact(fd, pay.data(), h.payload_len);
}

static int e2e_tcp_connect_lo(uint16_t port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    timeval tv = { 3, 0 };
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void e2e_pack_q8_256(const float * src, uint32_t h, uint8_t * dst) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < h; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    const float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t i = 0; i < h; ++i) {
        const int32_t q = std::max(-127, std::min(127, static_cast<int32_t>(std::nearbyint(src[i] * isc))));
        reinterpret_cast<int8_t *>(dst)[i] = static_cast<int8_t>(q);
    }
    std::memcpy(dst + h, &d, 4u);
}

static void e2e_unpack_q8_0(const uint8_t * src, uint32_t h, float * dst) {
    for (uint32_t b = 0; b < h / 32u; ++b) {
        uint16_t dh = 0u;
        std::memcpy(&dh, src + b * 34u, 2u);
        const float d = e2e_f16_to_f32(dh);
        const int8_t * qs = reinterpret_cast<const int8_t *>(src + b * 34u + 2u);
        for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = d * static_cast<float>(qs[j]);
    }
}

static void e2e_pack_q4_asym32(const float * src, uint32_t h, uint8_t * dst) {
    double sum_abs = 0.0;
    for (uint32_t i = 0; i < h; ++i) sum_abs += std::fabs(src[i]);
    const float thr = static_cast<float>(2.2 * sum_abs / static_cast<double>(h));
    float top_abs[32]{};
    uint16_t top_idx[32]{};
    uint32_t cnt = 0, min_pos = 0;
    float min_val = 0.0f;
    for (uint32_t i = 0; i < h; ++i) {
        const float a = std::fabs(src[i]);
        if (a <= thr) continue;
        if (cnt < 32u) {
            top_abs[cnt] = a; top_idx[cnt] = static_cast<uint16_t>(i);
            if (cnt == 0u || a < min_val) { min_val = a; min_pos = cnt; }
            ++cnt;
        } else if (a > min_val) {
            top_abs[min_pos] = a; top_idx[min_pos] = static_cast<uint16_t>(i);
            min_val = top_abs[0]; min_pos = 0u;
            for (uint32_t k = 1u; k < 32u; ++k) {
                if (top_abs[k] < min_val) { min_val = top_abs[k]; min_pos = k; }
            }
        }
    }
    const uint32_t n_blk = h / 32u;
    uint32_t mask[128]{};
    uint8_t * ot = dst + n_blk * 20u;
    for (uint32_t k = 0; k < 32u; ++k) {
        uint16_t idx_k = 0xFFFFu, vh = 0u;
        if (k < cnt) {
            idx_k = top_idx[k];
            vh = e2e_f32_to_f16(src[idx_k]);
            mask[idx_k >> 5] |= (1u << (idx_k & 31u));
        }
        std::memcpy(ot + k * 4u, &idx_k, 2u);
        std::memcpy(ot + k * 4u + 2u, &vh, 2u);
    }
    for (uint32_t b = 0; b < n_blk; ++b) {
        float vp[32];
        const uint32_t m = mask[b];
        float sum = 0.0f; uint32_t n_in = 0u;
        for (uint32_t j = 0; j < 32u; ++j) if (!(m & (1u << j))) { sum += src[b * 32u + j]; ++n_in; }
        const float rep = (n_in > 0u) ? (sum / static_cast<float>(n_in)) : 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) vp[j] = (m & (1u << j)) ? rep : src[b * 32u + j];
        float fmin = vp[0], fmax = vp[0];
        for (uint32_t j = 1; j < 32u; ++j) { fmin = std::min(fmin, vp[j]); fmax = std::max(fmax, vp[j]); }
        const uint16_t mn_h = e2e_f32_to_f16(fmin);
        const float mn_ex = e2e_f16_to_f32(mn_h);
        const float span = std::max(0.0f, fmax - mn_ex);
        const uint16_t d_h = e2e_f32_to_f16(span / 15.0f);
        const float d_ex = e2e_f16_to_f32(d_h);
        const float id = (d_ex > 0.0f) ? (1.0f / d_ex) : 0.0f;
        uint8_t * ob = dst + b * 20u;
        std::memcpy(ob, &mn_h, 2u);
        std::memcpy(ob + 2u, &d_h, 2u);
        for (uint32_t j = 0; j < 16u; ++j) {
            const int32_t q0 = std::max(0, std::min(15, static_cast<int32_t>(std::nearbyint((vp[2u * j] - mn_ex) * id))));
            const int32_t q1 = std::max(0, std::min(15, static_cast<int32_t>(std::nearbyint((vp[2u * j + 1u] - mn_ex) * id))));
            ob[4u + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

static void test_q4_ep2_gpu_and_wire_smoke(const std::string & fix_dir) {
    static const float kIQ4NL[16] = {
        -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
           1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
    };
    const uint32_t D = 256u, F = 256u, L = 2u, E = 8u;
    const uint32_t gateBytes = F * sizeof(TestBlockIQ4XS);
    const uint32_t upBytes = gateBytes;
    const uint32_t downBytes = D * sizeof(TestBlockQ4K);
    const uint32_t gateOff = 0u;
    const uint32_t upOff = (gateBytes + 4095u) & ~4095u;
    const uint32_t downOff = (upOff + upBytes + 4095u) & ~4095u;
    const uint32_t dataBytes = downOff + downBytes;
    const uint32_t fileStride = (dataBytes + 4095u) & ~4095u;
    const uint32_t slabStride = fileStride + 4096u;
    const float clamps[2] = { 0.0f, 7.0f };

    auto fill_expert = [&](uint32_t l, uint32_t e, std::vector<uint8_t> & buf) {
        buf.assign(fileStride, 0u);
        auto * gp = reinterpret_cast<TestBlockIQ4XS *>(buf.data() + gateOff);
        auto * up = reinterpret_cast<TestBlockIQ4XS *>(buf.data() + upOff);
        auto * dp = reinterpret_cast<TestBlockQ4K *>(buf.data() + downOff);
        for (uint32_t r = 0; r < F; ++r) {
            gp[r].d = static_cast<__fp16>(0.0078125f * static_cast<float>(1 + ((l + e + r) % 3)));
            gp[r].scales_h = static_cast<uint16_t>((l * 0x0924u + e * 0x1555u + r * 0x0249u) & 0xFFFFu);
            for (int i = 0; i < 4; ++i) gp[r].scales_l[i] = static_cast<uint8_t>((40 + l * 3 + e * 5 + r * 7 + i * 11) & 0xFF);
            for (int i = 0; i < 128; ++i) gp[r].qs[i] = static_cast<uint8_t>((l * 13 + e * 29 + r * 17 + i * 7) & 0xFF);
            up[r].d = static_cast<__fp16>(0.0078125f * static_cast<float>(1 + ((l * 2 + e + r) % 3)));
            up[r].scales_h = static_cast<uint16_t>((l * 0x1249u + e * 0x0B6Du + r * 0x0492u) & 0xFFFFu);
            for (int i = 0; i < 4; ++i) up[r].scales_l[i] = static_cast<uint8_t>((48 + l * 7 + e * 3 + r * 11 + i * 5) & 0xFF);
            for (int i = 0; i < 128; ++i) up[r].qs[i] = static_cast<uint8_t>((l * 31 + e * 19 + r * 23 + i * 13) & 0xFF);
        }
        for (uint32_t r = 0; r < D; ++r) {
            dp[r].d = static_cast<__fp16>(0.00390625f * static_cast<float>(1 + ((l + e + r) % 3)));
            dp[r].dmin = static_cast<__fp16>(0.001953125f * static_cast<float>(1 + ((l + r) & 1)));
            for (int i = 0; i < 12; ++i) dp[r].scales[i] = static_cast<uint8_t>((3 + l * 2 + e * 5 + r * 3 + i * 7) & 0x3F);
            for (int i = 0; i < 128; ++i) dp[r].qs[i] = static_cast<uint8_t>((l * 7 + e * 17 + r * 29 + i * 11) & 0xFF);
        }
    };

    auto ref_dot_iq = [&](const uint8_t * exp_buf, uint32_t off, uint32_t r, const float * x) -> float {
        const auto & b = reinterpret_cast<const TestBlockIQ4XS *>(exp_buf + off)[r];
        float sum = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t sl = b.scales_l[ib32 >> 1], sh = b.scales_h;
            const int32_t ls = static_cast<int32_t>(((sl >> (4u * (ib32 & 1))) & 0xFu) | (((sh >> (2u * ib32)) & 0x3u) << 4));
            const float d0 = static_cast<float>(b.d) * static_cast<float>(ls - 32);
            const uint8_t * qp = b.qs + 16 * ib32;
            const float * xs = x + 32 * ib32;
            float sub = 0.0f;
            for (int j = 0; j < 16; ++j) {
                sub += kIQ4NL[qp[j] & 0xFu] * xs[j];
                sub += kIQ4NL[(qp[j] >> 4) & 0xFu] * xs[16 + j];
            }
            sum += d0 * sub;
        }
        return sum;
    };

    auto ref_dot_q4 = [&](const uint8_t * exp_buf, uint32_t off, uint32_t r, const float * x) -> float {
        const auto & b = reinterpret_cast<const TestBlockQ4K *>(exp_buf + off)[r];
        float sum = 0.0f;
        for (int hsb = 0; hsb < 16; ++hsb) {
            const int il = hsb & 15, is = (il >> 2) * 2, il2 = il & 3, k = il2 >> 1;
            const uint32_t shift = (il2 < 2) ? 0u : 4u;
            const int qs_off = (il >> 2) * 32 + 16 * (il & 1);
            const uint8_t sc0 = (is < 4) ? (b.scales[is + k] & 63u) : ((b.scales[is + 4 + k] & 0xFu) | ((b.scales[is - 4 + k] & 0xC0u) >> 2));
            const uint8_t sc1 = (is < 4) ? (b.scales[is + 4 + k] & 63u) : ((b.scales[is + 4 + k] >> 4) | ((b.scales[is + k] & 0xC0u) >> 2));
            const float dl = static_cast<float>(b.d) * static_cast<float>(sc0);
            const float ml = static_cast<float>(b.dmin) * static_cast<float>(sc1);
            const float * xs = x + hsb * 16;
            for (int t = 0; t < 16; ++t) {
                const float q = static_cast<float>((b.qs[qs_off + t] >> shift) & 0xFu);
                sum += dl * q * xs[t] - ml * xs[t];
            }
        }
        return sum;
    };

    // 7a: Build 2-slab Q4EP v1 test pack (layer 0 omits expert 7 -> CSYNC mask 0x7F, layer 1 0xFF).
    const std::string pack_dir = "/tmp/q4_ep2_test_pack";
    (void)mkdir(pack_dir.c_str(), 0755);
    std::vector<std::vector<uint8_t>> exp_raw(static_cast<size_t>(L) * E);
    std::vector<MochiQ4EPPinRec> recs;
    std::vector<uint8_t> pack_bytes[2];
    CC_SHA256_CTX pctx[2];
    CC_SHA256_Init(&pctx[0]);
    CC_SHA256_Init(&pctx[1]);
    uint32_t layer_local[2] = { 0u, 0u };
    for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t e = 0; e < E; ++e) {
            if (l == 0u && e == 7u) continue;
            fill_expert(l, e, exp_raw[static_cast<size_t>(l) * E + e]);
            const uint16_t pid = static_cast<uint16_t>(e & 1u);
            const uint64_t foff = pack_bytes[pid].size();
            const auto & eb = exp_raw[static_cast<size_t>(l) * E + e];
            pack_bytes[pid].insert(pack_bytes[pid].end(), eb.begin(), eb.end());
            CC_SHA256_Update(&pctx[pid], eb.data(), static_cast<CC_LONG>(eb.size()));
            recs.push_back({ static_cast<uint16_t>(l), static_cast<uint16_t>(e), pid, 0u, foff });
            ++layer_local[l];
        }
    }
    MochiQ4EPPackDesc pdescs[2]{};
    for (int p = 0; p < 2; ++p) {
        pdescs[p].file_size = pack_bytes[p].size();
        pdescs[p].n_records = pack_bytes[p].size() / fileStride;
        CC_SHA256_Final(pdescs[p].sha256, &pctx[p]);
        const std::string ppath = pack_dir + "/q4ep_pack_" + std::to_string(p) + ".bin";
        const int fd = open(ppath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        require_or_fail(fd >= 0 && e2e_write_all_fd(fd, pack_bytes[p].data(), pack_bytes[p].size()), "test7 write pack failed");
        close(fd);
    }
    MochiQ4EPLayerDesc ldescs[2]{};
    for (uint32_t l = 0; l < L; ++l) {
        ldescs[l].gate_type = MOCHI_Q4EP_GGML_IQ4_XS;
        ldescs[l].up_type = MOCHI_Q4EP_GGML_IQ4_XS;
        ldescs[l].down_type = MOCHI_Q4EP_GGML_Q4_K;
        ldescs[l].n_local = static_cast<uint16_t>(layer_local[l]);
        ldescs[l].gate_bytes = gateBytes;
        ldescs[l].up_bytes = upBytes;
        ldescs[l].down_bytes = downBytes;
        ldescs[l].gate_off = gateOff;
        ldescs[l].up_off = upOff;
        ldescs[l].down_off = downOff;
        ldescs[l].data_bytes = dataBytes;
        ldescs[l].file_stride = fileStride;
        ldescs[l].slab_stride = slabStride;
        ldescs[l].clamp_f32 = clamps[l];
        ldescs[l].first_rec_idx = (l == 0u) ? 0u : layer_local[0];
        ldescs[l].act_kind = (clamps[l] > 0.0f) ? 1u : 0u;
    }
    std::vector<uint8_t> table_buf;
    const auto append_bytes = [&](const void * p, size_t n) {
        const auto * b = static_cast<const uint8_t *>(p);
        table_buf.insert(table_buf.end(), b, b + n);
    };
    append_bytes(ldescs, sizeof(ldescs));
    append_bytes(recs.data(), recs.size() * sizeof(MochiQ4EPPinRec));
    append_bytes(pdescs, sizeof(pdescs));
    MochiQ4EPManifestHdr mh{};
    std::memcpy(mh.magic, "Q4EP", 4u);
    mh.ver = 1u;
    mh.n_layers = L;
    mh.n_experts = E;
    mh.d_model = D;
    mh.d_ff = F;
    mh.top_k = 8u;
    mh.vocab_size = MOCHI_EP2_QWEN4_VOCAB;
    mh.n_packs = 2u;
    mh.n_pinned_total = static_cast<uint32_t>(recs.size());
    mh.file_align = 4096u;
    mh.slab_guard_bytes = 64u;
    mh.desc_off = sizeof(MochiQ4EPManifestHdr);
    mh.rec_off = static_cast<uint32_t>(mh.desc_off + sizeof(ldescs));
    mh.pack_tbl_off = static_cast<uint32_t>(mh.rec_off + recs.size() * sizeof(MochiQ4EPPinRec));
    CC_SHA256(table_buf.data(), static_cast<CC_LONG>(table_buf.size()), mh.hdr_table_sha256);

    const std::string mpath = pack_dir + "/q4ep_manifest.bin";
    {
        MochiQ4EPManifestHdr bad_mh = mh;
        bad_mh.hdr_table_sha256[0] ^= 0xFFu;
        const int fd = open(mpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        require_or_fail(fd >= 0 && e2e_write_all_fd(fd, &bad_mh, sizeof(bad_mh)) && e2e_write_all_fd(fd, table_buf.data(), table_buf.size()), "test7 write bad manifest failed");
        close(fd);
        require_or_fail(mochi_ep2_load_q4_pack(pack_dir.c_str(), 1) != 0, "test7 tampered manifest did not fail closed");
    }
    {
        const int fd = open(mpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        require_or_fail(fd >= 0 && e2e_write_all_fd(fd, &mh, sizeof(mh)) && e2e_write_all_fd(fd, table_buf.data(), table_buf.size()), "test7 write valid manifest failed");
        close(fd);
    }

    // 7b: Direct multi-slab GPU parity (clamp=0.0 and clamp=7.0, ragged tokens incl. 0-pair tok 1).
    const uint32_t nTok = 4u;
    const std::vector<MochiQ4EP2Pair> pairs = {
        { 0u, 0, 0.40f }, { 0u, 1, 0.35f }, { 0u, 2, 0.25f },
        { 2u, 0, 0.60f }, { 2u, 3, 0.40f },
        { 3u, 5, 1.00f },
    };
    std::vector<float> x_in(static_cast<size_t>(nTok) * D, 0.0f);
    for (uint32_t t = 0; t < nTok; ++t) {
        for (uint32_t i = 0; i < D; ++i) {
            x_in[t * D + i] = static_cast<float>(((static_cast<int>(t * 17u + i * 29u) % 25) - 12)) * 0.002f;
        }
    }
    auto run_cpu_ref = [&](uint32_t l, const std::vector<float> & xin, std::vector<float> & yout) {
        yout.assign(static_cast<size_t>(nTok) * D, 0.0f);
        std::vector<float> mid(F, 0.0f);
        for (const auto & pr : pairs) {
            const auto & eraw = exp_raw[static_cast<size_t>(l) * E + static_cast<uint32_t>(pr.expert_id)];
            const float * xt = xin.data() + static_cast<size_t>(pr.tok_idx) * D;
            for (uint32_t r = 0; r < F; ++r) {
                float g = ref_dot_iq(eraw.data(), gateOff, r, xt);
                float u = ref_dot_iq(eraw.data(), upOff, r, xt);
                if (clamps[l] > 0.0f) {
                    if (g > clamps[l]) g = clamps[l];
                    if (u > clamps[l]) u = clamps[l];
                    else if (u < -clamps[l]) u = -clamps[l];
                }
                const float ng = std::max(-80.0f, std::min(80.0f, -g));
                mid[r] = (g / (1.0f + std::exp(ng))) * u;
            }
            for (uint32_t r = 0; r < D; ++r) {
                yout[static_cast<size_t>(pr.tok_idx) * D + r] += pr.weight * ref_dot_q4(eraw.data(), downOff, r, mid.data());
            }
        }
    };

    float max_err_c0 = 0.0f, max_err_c7 = 0.0f, max_ref_c0 = 1.0f, max_ref_c7 = 1.0f;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        require_or_fail(dev != nil, "test7 MTLDevice nil");
        require_or_fail(mochi_q4_ep2_post_init((__bridge void *)dev) == 0 && mochi_q4_ep2_post_is_ready() == 1,
                        "test7 mochi_q4_ep2_post_init failed");
        id<MTLBuffer> s0 = [dev newBufferWithLength:static_cast<size_t>(8u) * slabStride options:MTLResourceStorageModeShared];
        id<MTLBuffer> s1 = [dev newBufferWithLength:static_cast<size_t>(8u) * slabStride options:MTLResourceStorageModeShared];
        require_or_fail(s0 != nil && s1 != nil, "test7 slab alloc failed");
        uint32_t cur[2] = { 0u, 0u };
        std::vector<MochiQ4ExpLoc> elocs(static_cast<size_t>(L) * E, MochiQ4ExpLoc{ 0u, 0u });
        for (const auto & r : recs) {
            const uint32_t pid = r.pack_id;
            const uint32_t off = cur[pid];
            cur[pid] += slabStride;
            uint8_t * dst = static_cast<uint8_t *>((pid == 0u ? s0 : s1).contents) + off;
            const auto & eb = exp_raw[static_cast<size_t>(r.layer) * E + r.expert_id];
            std::memcpy(dst, eb.data(), eb.size());
            std::memset(dst + eb.size(), 0, slabStride - eb.size());
            elocs[static_cast<size_t>(r.layer) * E + r.expert_id] = { off, pid };
        }
        void * slabs[2] = { (__bridge void *)s0, (__bridge void *)s1 };
        for (uint32_t l = 0; l < L; ++l) {
            MochiQ4EP2LayerDesc gld = { D, F, E, gateOff, upOff, downOff, gateBytes, upBytes, downBytes, clamps[l] };
            std::vector<float> ygpu(static_cast<size_t>(nTok) * D, 123.0f), yref;
            uint32_t gus = 0u;
            require_or_fail(mochi_q4_ep2_exec_layer_gpu(&gld, slabs, 2u, elocs.data() + static_cast<size_t>(l) * E,
                                                        nTok, static_cast<uint32_t>(pairs.size()), pairs.data(),
                                                        x_in.data(), ygpu.data(), &gus) == 0,
                            "test7 mochi_q4_ep2_exec_layer_gpu failed");
            run_cpu_ref(l, x_in, yref);
            float merr = 0.0f, mref = 1.0f;
            for (size_t i = 0; i < yref.size(); ++i) {
                require_or_fail(std::isfinite(ygpu[i]), "test7 non-finite GPU output");
                mref = std::max(mref, std::fabs(yref[i]));
                merr = std::max(merr, std::fabs(ygpu[i] - yref[i]));
            }
            for (uint32_t i = 0; i < D; ++i) {
                require_or_fail(ygpu[static_cast<size_t>(D) + i] == 0.0f, "test7 zero-pair tok 1 not zero");
            }
            if (l == 0u) {
                max_err_c0 = merr;
                max_ref_c0 = mref;
            } else {
                max_err_c7 = merr;
                max_ref_c7 = mref;
            }
        }
    }
    std::fprintf(stderr, "ep2_gpu_parity_diag clamp0_err=%.6f clamp0_ref=%.3f clamp7_err=%.6f clamp7_ref=%.3f\n",
                 max_err_c0, max_ref_c0, max_err_c7, max_ref_c7);
    require_or_fail(max_err_c0 <= 1e-4f * max_ref_c0 + 1e-2f &&
                    max_err_c7 <= 1e-4f * max_ref_c7 + 1e-2f,
                    "test7 GPU parity diverged");
    std::fprintf(stderr, "ep2_gpu_parity_ok=1 ep2_clamp0_err=%.6f ep2_clamp7_err=%.6f\n", max_err_c0, max_err_c7);

    // 7c: Live loopback wire smoke (TCP 49732 + UDP 49733).
    unsetenv("MOCHI_EP2_GPU_RAW");
    require_or_fail(mochi_ep2_load_q4_pack(pack_dir.c_str(), 1) == 0 && mochi_ep2_has_loaded_pack() == 1,
                    "test7 mochi_ep2_load_q4_pack failed");
    require_or_fail(mochi_q4_ep2_raw_is_ready() == 1,
                    "test7 mochi_q4_ep2_raw_is_ready != 1");
    require_or_fail(mochi_ep2_set_model_dir(fix_dir.c_str()) == 0, "test7 set_model_dir failed");
    require_or_fail(mochi_ep2_set_bind_mode(0) == 0, "test7 set_bind_mode failed");
    mochi_ep2_clear_secret();
    const uint16_t tcp_p = 49732u, udp_p = 49733u;
    require_or_fail(mochi_ep2_server_start_ex(tcp_p, udp_p) == 0, "test7 server_start_ex failed");

    const std::string secret_str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    auto make_hello = [&](uint8_t nonce_seed, MochiEP2HelloReq & hr) {
        std::memset(&hr, 0, sizeof(hr));
        for (int i = 0; i < 32; ++i) hr.nonce[i] = static_cast<uint8_t>(nonce_seed + i);
        hr.vocab_size = MOCHI_EP2_QWEN4_VOCAB;
        hr.n_layers = static_cast<uint16_t>(L);
        hr.n_experts = static_cast<uint16_t>(E);
        hr.hidden_dim = static_cast<uint16_t>(D);
        uint8_t mac_in[5 + 32 + 4 + 2];
        std::memcpy(mac_in, "MEP2|", 5);
        std::memcpy(mac_in + 5, hr.nonce, 32);
        std::memcpy(mac_in + 37, &hr.vocab_size, 4);
        std::memcpy(mac_in + 41, &hr.n_layers, 2);
        CCHmac(kCCHmacAlgSHA256, secret_str.data(), secret_str.size(), mac_in, sizeof(mac_in), hr.hmac_sha256);
    };

    // Empty secret must reject HELLO.
    {
        const int c0 = e2e_tcp_connect_lo(tcp_p);
        require_or_fail(c0 >= 0, "test7 connect empty-secret failed");
        MochiEP2HelloReq hr{};
        make_hello(1u, hr);
        require_or_fail(e2e_send_frame(c0, EP2_OP_HELLO_REQ, 1u, &hr, sizeof(hr)), "test7 send empty-secret hello failed");
        MochiEP2Header ah{}; std::vector<uint8_t> ap;
        require_or_fail(e2e_recv_frame(c0, ah, ap) && ah.opcode == EP2_OP_ERROR, "test7 empty secret did not return ERROR");
        close(c0);
    }

    require_or_fail(mochi_ep2_set_secret(reinterpret_cast<const uint8_t *>(secret_str.data()), secret_str.size()) == 0,
                    "test7 set_secret failed");
    const int cfd = e2e_tcp_connect_lo(tcp_p);
    require_or_fail(cfd >= 0, "test7 connect tcp failed");
    MochiEP2HelloReq hr1{};
    make_hello(0x20u, hr1);
    require_or_fail(e2e_send_frame(cfd, EP2_OP_HELLO_REQ, 1u, &hr1, sizeof(hr1)), "test7 send hello failed");
    MochiEP2Header ah{}; std::vector<uint8_t> ap;
    require_or_fail(e2e_recv_frame(cfd, ah, ap) && ah.opcode == EP2_OP_HELLO_ACK && ap.size() == sizeof(MochiEP2HelloAck),
                    "test7 hello ack invalid");
    MochiEP2HelloAck hack{};
    std::memcpy(&hack, ap.data(), sizeof(hack));
    require_or_fail(hack.hot_cache_slots == recs.size() && hack.reserved[0] == 0xCFu &&
                    hack.reserved[0] == MOCHI_EP2_CORE_CAPS &&
                    (hack.reserved[0] & (MOCHI_EP2_CAP_Q4_OUT | MOCHI_EP2_CAP_Q4_ACT)) == 0u &&
                    hack.reserved[1] == (MOCHI_EP2_CAP2_RSP_FRAG | MOCHI_EP2_CAP2_SEQ_DEDUP),
                    "test7 hello ack caps/slots mismatch");
    uint8_t ack_in[9 + 32], exp_ack[32];
    std::memcpy(ack_in, "MEP2_ACK|", 9);
    std::memcpy(ack_in + 9, hr1.nonce, 32);
    CCHmac(kCCHmacAlgSHA256, secret_str.data(), secret_str.size(), ack_in, sizeof(ack_in), exp_ack);
    require_or_fail(std::memcmp(exp_ack, hack.hmac_sha256, 32) == 0, "test7 hello ack HMAC mismatch");

    // Replayed nonce must be rejected without dropping active session.
    {
        const int cr = e2e_tcp_connect_lo(tcp_p);
        require_or_fail(cr >= 0, "test7 connect replay failed");
        require_or_fail(e2e_send_frame(cr, EP2_OP_HELLO_REQ, 1u, &hr1, sizeof(hr1)), "test7 send replay hello failed");
        MochiEP2Header rh{}; std::vector<uint8_t> rp;
        require_or_fail(e2e_recv_frame(cr, rh, rp) && rh.opcode == EP2_OP_ERROR, "test7 replayed nonce did not return ERROR");
        close(cr);
        require_or_fail(mochi_ep2_is_connected() == 1, "test7 active session dropped by failed replay");
    }

    // CSYNC echo on TCP.
    const uint8_t cs_req[2] = { 0u, 0u };
    require_or_fail(e2e_send_frame(cfd, EP2_OP_CACHE_SYNC, 2u, cs_req, 2u), "test7 tcp csync send failed");
    MochiEP2Header ch{}; std::vector<uint8_t> cp;
    require_or_fail(e2e_recv_frame(cfd, ch, cp) && ch.opcode == EP2_OP_CACHE_SYNC && cp.size() == 2u &&
                    cp[0] == 0x7Fu && cp[1] == 0xFFu, "test7 tcp csync mismatch");

    // TCP 0x0022 codecs check (FP16, Q8_ACT|Q8_OUT, Q4_ACT|Q4_OUT) on layer 1 (clamp=7.0).
    auto build_batch_pay = [&](uint16_t flags, std::vector<uint8_t> & pay) {
        MochiEP2BatchReqHdr bh = { 1u, static_cast<uint16_t>(nTok), static_cast<uint16_t>(pairs.size()), flags };
        pay.clear();
        const auto * bhp = reinterpret_cast<const uint8_t *>(&bh);
        pay.insert(pay.end(), bhp, bhp + sizeof(bh));
        for (const auto & pr : pairs) {
            MochiEP2BatchPair bp = { pr.tok_idx, pr.expert_id, pr.weight };
            const auto * bpp = reinterpret_cast<const uint8_t *>(&bp);
            pay.insert(pay.end(), bpp, bpp + sizeof(bp));
        }
        for (uint32_t t = 0; t < nTok; ++t) {
            const float * xt = x_in.data() + static_cast<size_t>(t) * D;
            if (flags & MOCHI_EP2_FLAG_Q4_ACT) {
                uint8_t tmp[D / 32u * 20u + 128u];
                e2e_pack_q4_asym32(xt, D, tmp);
                pay.insert(pay.end(), tmp, tmp + sizeof(tmp));
            } else if (flags & MOCHI_EP2_FLAG_Q8_ACT) {
                uint8_t tmp[D + 4u];
                e2e_pack_q8_256(xt, D, tmp);
                pay.insert(pay.end(), tmp, tmp + sizeof(tmp));
            } else {
                for (uint32_t i = 0; i < D; ++i) {
                    const uint16_t h = e2e_f32_to_f16(xt[i]);
                    pay.push_back(static_cast<uint8_t>(h & 0xFFu));
                    pay.push_back(static_cast<uint8_t>(h >> 8));
                }
            }
        }
    };
    std::vector<float> yref_l1;
    run_cpu_ref(1u, x_in, yref_l1);
    float max_ref = 1.0f;
    for (float v : yref_l1) max_ref = std::max(max_ref, std::fabs(v));
    std::vector<uint8_t> fp16_pay, fp16_tcp_rsp_frame, q8_tcp_rsp_frame;
    const uint16_t base_flags = MOCHI_EP2_FLAG_HITMASK64 | MOCHI_EP2_FLAG_RSP_CPU_US | MOCHI_EP2_FLAG_RSP_FRAG;
    float codec_errs[2] = { 0.0f, 0.0f };
    for (int mode = 0; mode < 3; ++mode) {
        const uint16_t fl = (mode == 0) ? base_flags
                          : (mode == 1) ? static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q8_ACT | MOCHI_EP2_FLAG_Q8_OUT)
                          : static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q4_ACT | MOCHI_EP2_FLAG_Q4_OUT);
        std::vector<uint8_t> pay;
        build_batch_pay(fl, pay);
        if (mode == 0) fp16_pay = pay;
        mochi_q4_ws_reset_dispatch_count();
        require_or_fail(e2e_send_frame(cfd, EP2_OP_EXPERT_BATCH_REQ, static_cast<uint32_t>(10 + mode), pay.data(), static_cast<uint32_t>(pay.size())),
                        "test7 tcp batch send failed");
        MochiEP2Header rh{}; std::vector<uint8_t> rp;
        require_or_fail(e2e_recv_frame(cfd, rh, rp) && rh.opcode == EP2_OP_EXPERT_BATCH_RSP, "test7 tcp batch rsp opcode mismatch");
        if (mode == 2) {
            require_or_fail(mochi_q4_ws_dispatch_count() == 0ULL,
                            "test7 default rejectQ4AO dispatched Q4_ACT/Q4_OUT");
            MochiEP2ExpertRsp er{};
            require_or_fail(rp.size() == sizeof(er) + sizeof(MochiEP2ExecRspExt16),
                            "test7 rejected Q4_ACT/Q4_OUT rsp len mismatch");
            std::memcpy(&er, rp.data(), sizeof(er));
            require_or_fail(er.status == 1u,
                            "test7 default rejectQ4AO did not return status=1");
            continue;
        }
        require_or_fail(mochi_q4_ws_dispatch_count() == 3ULL,
                        "test7 baseline MOCHI_EP2_GPU_RAW=0 expected 3 dispatches");
        if (mode == 0) {
            fp16_tcp_rsp_frame.resize(sizeof(rh) + rp.size());
            std::memcpy(fp16_tcp_rsp_frame.data(), &rh, sizeof(rh));
            std::memcpy(fp16_tcp_rsp_frame.data() + sizeof(rh), rp.data(), rp.size());
        } else if (mode == 1) {
            q8_tcp_rsp_frame.resize(sizeof(rh) + rp.size());
            std::memcpy(q8_tcp_rsp_frame.data(), &rh, sizeof(rh));
            std::memcpy(q8_tcp_rsp_frame.data() + sizeof(rh), rp.data(), rp.size());
        }
        MochiEP2ExpertRsp er{};
        MochiEP2ExecRspExt16 e16{};
        std::memcpy(&er, rp.data(), sizeof(er));
        std::memcpy(&e16, rp.data() + sizeof(er), sizeof(e16));
        require_or_fail(er.status == 0u && e16.ext8.n_hits_total == 5u && e16.ext8.n_gpu_hits == 5u,
                        "test7 tcp batch status/hits mismatch");
        const uint8_t * yd = rp.data() + sizeof(er) + sizeof(e16);
        const size_t ys = (mode == 0) ? (D * 2u) : ((D / 32u) * 34u);
        float merr = 0.0f;
        for (uint32_t t = 0; t < nTok; ++t) {
            std::vector<float> dec(D, 0.0f);
            if (mode == 0) {
                for (uint32_t i = 0; i < D; ++i) {
                    uint16_t h = 0u;
                    std::memcpy(&h, yd + t * ys + i * 2u, 2u);
                    dec[i] = e2e_f16_to_f32(h);
                }
            } else {
                e2e_unpack_q8_0(yd + t * ys, D, dec.data());
            }
            for (uint32_t i = 0; i < D; ++i) {
                merr = std::max(merr, std::fabs(dec[i] - yref_l1[t * D + i]));
            }
        }
        codec_errs[mode] = merr;
        const float max_rel = (mode == 0) ? 0.02f : 0.10f;
        require_or_fail(merr <= max_rel * max_ref + 0.05f, "test7 codec output diverged from ref");
    }
    std::fprintf(stderr, "ep2_fp16_err=%.6f ep2_q8_err=%.6f ep2_q4_rejected=1 max_ref=%.6f\n",
                 codec_errs[0], codec_errs[1], max_ref);

    // UDP 0x0026 out-of-order 3-frag RX (2, 0, 1 sharing seq=777) + TX frag + SEQ_DEDUP retry + UDP CSYNC.
    const int ufd = socket(AF_INET, SOCK_DGRAM, 0);
    require_or_fail(ufd >= 0, "test7 udp socket failed");
    timeval utv = { 3, 0 };
    (void)setsockopt(ufd, SOL_SOCKET, SO_RCVTIMEO, &utv, sizeof(utv));
    sockaddr_in usa{};
    usa.sin_family = AF_INET;
    usa.sin_port = htons(udp_p);
    usa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    {
        uint8_t csp[sizeof(MochiEP2Header) + 2u];
        MochiEP2Header csh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, EP2_OP_CACHE_SYNC, 700u, 2u };
        std::memcpy(csp, &csh, sizeof(csh));
        std::memcpy(csp + sizeof(csh), cs_req, 2u);
        require_or_fail(sendto(ufd, csp, sizeof(csp), 0, reinterpret_cast<sockaddr *>(&usa), sizeof(usa)) == static_cast<ssize_t>(sizeof(csp)),
                        "test7 udp csync send failed");
        uint8_t crsp[64];
        const ssize_t rn = recvfrom(ufd, crsp, sizeof(crsp), 0, nullptr, nullptr);
        require_or_fail(rn == static_cast<ssize_t>(sizeof(csp)) && crsp[sizeof(csh)] == 0x7Fu && crsp[sizeof(csh) + 1u] == 0xFFu,
                        "test7 udp csync mismatch");
    }

    auto send_udp_3frag_and_recv = [&](uint32_t seq, std::vector<uint8_t> & reasm_pay) {
        const uint32_t full = static_cast<uint32_t>(fp16_pay.size());
        const uint32_t c0 = full / 3u, c1 = full / 3u, c2 = full - c0 - c1;
        const uint32_t offs[3] = { 0u, c0, c0 + c1 };
        const uint32_t lens[3] = { c0, c1, c2 };
        const uint16_t order[3] = { 2u, 0u, 1u };
        for (int oi = 0; oi < 3; ++oi) {
            const uint16_t fi = order[oi];
            std::vector<uint8_t> pkt(sizeof(MochiEP2Header) + sizeof(MochiEP2FragHdr) + lens[fi]);
            MochiEP2Header fh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, EP2_OP_EXEC_FRAG, seq,
                                  static_cast<uint32_t>(sizeof(MochiEP2FragHdr) + lens[fi]) };
            MochiEP2FragHdr fm = { full, offs[fi], fi, 3u, EP2_OP_EXPERT_BATCH_REQ, 0u };
            std::memcpy(pkt.data(), &fh, sizeof(fh));
            std::memcpy(pkt.data() + sizeof(fh), &fm, sizeof(fm));
            std::memcpy(pkt.data() + sizeof(fh) + sizeof(fm), fp16_pay.data() + offs[fi], lens[fi]);
            require_or_fail(sendto(ufd, pkt.data(), pkt.size(), 0, reinterpret_cast<sockaddr *>(&usa), sizeof(usa)) == static_cast<ssize_t>(pkt.size()),
                            "test7 udp frag send failed");
        }
        uint16_t nf = 0u, got = 0u;
        uint32_t got_mask = 0u;
        uint8_t rxp[2048];
        for (;;) {
            const ssize_t rn = recvfrom(ufd, rxp, sizeof(rxp), 0, nullptr, nullptr);
            require_or_fail(rn >= static_cast<ssize_t>(sizeof(MochiEP2Header) + sizeof(MochiEP2FragHdr)),
                            "test7 udp frag recv failed");
            MochiEP2Header rh{}; MochiEP2FragHdr rm{};
            std::memcpy(&rh, rxp, sizeof(rh));
            std::memcpy(&rm, rxp + sizeof(rh), sizeof(rm));
            require_or_fail(rh.opcode == EP2_OP_EXEC_FRAG && rh.seq == seq && rm.orig_opcode == EP2_OP_EXPERT_BATCH_RSP,
                            "test7 udp frag rsp header mismatch");
            if (nf == 0u) {
                nf = rm.n_frags;
                reasm_pay.assign(rm.full_payload_len, 0u);
            }
            const uint32_t flen = rh.payload_len - static_cast<uint32_t>(sizeof(MochiEP2FragHdr));
            std::memcpy(reasm_pay.data() + rm.frag_offset, rxp + sizeof(rh) + sizeof(rm), flen);
            if (!(got_mask & (1u << rm.frag_idx))) {
                got_mask |= (1u << rm.frag_idx);
                ++got;
            }
            if (got == nf) break;
        }
    };
    std::vector<uint8_t> udp_rsp1, udp_rsp2;
    send_udp_3frag_and_recv(777u, udp_rsp1);
    send_udp_3frag_and_recv(777u, udp_rsp2); // SEQ_DEDUP cached retry on same seq.
    require_or_fail(udp_rsp1.size() == fp16_tcp_rsp_frame.size() - sizeof(MochiEP2Header), "test7 udp rsp len mismatch");
    const size_t y_off = sizeof(MochiEP2ExpertRsp) + sizeof(MochiEP2ExecRspExt16);
    require_or_fail(std::memcmp(udp_rsp1.data() + y_off, fp16_tcp_rsp_frame.data() + sizeof(MochiEP2Header) + y_off,
                                udp_rsp1.size() - y_off) == 0, "test7 udp vs tcp fp16 output mismatch");
    require_or_fail(udp_rsp1 == udp_rsp2, "test7 SEQ_DEDUP cached reply mismatch");
    require_or_fail(mochi_ep2_is_connected() == 1, "test7 TCP dropped after UDP frag/dedup");
    close(ufd);

    // TCP 0x0020 single-token request (cross-slab experts 0 & 1) + error-path ext16 check (absent l=0,e=7).
    {
        MochiEP2ExpertReq er0{};
        er0.layer_id = 0u;
        er0.n_tokens = 1u;
        er0.n_assigned = 2u;
        er0.flags = static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q8_ACT | MOCHI_EP2_FLAG_Q8_OUT);
        er0.expert_ids[0] = 0; er0.expert_ids[1] = 1;
        er0.expert_weights[0] = 0.6f; er0.expert_weights[1] = 0.4f;
        uint8_t q8x[D + 4u];
        e2e_pack_q8_256(x_in.data(), D, q8x);
        std::vector<uint8_t> p0(sizeof(er0) + sizeof(q8x));
        std::memcpy(p0.data(), &er0, sizeof(er0));
        std::memcpy(p0.data() + sizeof(er0), q8x, sizeof(q8x));
        require_or_fail(e2e_send_frame(cfd, EP2_OP_EXPERT_EXEC_REQ, 20u, p0.data(), static_cast<uint32_t>(p0.size())),
                        "test7 0x0020 send failed");
        MochiEP2Header r0h{}; std::vector<uint8_t> r0p;
        require_or_fail(e2e_recv_frame(cfd, r0h, r0p) && r0h.opcode == EP2_OP_EXPERT_EXEC_RSP &&
                        r0p.size() == sizeof(MochiEP2ExpertRsp) + sizeof(MochiEP2ExecRspExt16) + ((D / 32u) * 34u),
                        "test7 0x0020 rsp frame invalid");
        MochiEP2ExpertRsp rs0{}; std::memcpy(&rs0, r0p.data(), sizeof(rs0));
        require_or_fail(rs0.status == 0u, "test7 0x0020 status != 0");

        er0.expert_ids[1] = 7; // absent on layer 0 -> expect status == 3 with full zeroed ext16
        std::memcpy(p0.data(), &er0, sizeof(er0));
        require_or_fail(e2e_send_frame(cfd, EP2_OP_EXPERT_EXEC_REQ, 21u, p0.data(), static_cast<uint32_t>(p0.size())),
                        "test7 0x0020 miss send failed");
        MochiEP2Header meh{}; std::vector<uint8_t> mep;
        require_or_fail(e2e_recv_frame(cfd, meh, mep) && meh.opcode == EP2_OP_EXPERT_EXEC_RSP &&
                        mep.size() == sizeof(MochiEP2ExpertRsp) + sizeof(MochiEP2ExecRspExt16),
                        "test7 error-path ext16 length mismatch");
        MochiEP2ExpertRsp mers{}; std::memcpy(&mers, mep.data(), sizeof(mers));
        require_or_fail(mers.status == 3u, "test7 missing expert did not return status=3");
    }

    // PING_BENCH invoking mochi_mtlio_bench_qwen4_io + echo verification.
    {
        MochiEP2BenchReq breq = { 1024u, 4u, 2u, 0u };
        std::vector<uint8_t> bpay(sizeof(breq) + 1024u, 0u);
        std::memcpy(bpay.data(), &breq, sizeof(breq));
        for (size_t i = 0; i < 1024u; ++i) bpay[sizeof(breq) + i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        require_or_fail(e2e_send_frame(cfd, EP2_OP_PING_BENCH, 900u, bpay.data(), static_cast<uint32_t>(bpay.size())),
                        "test7 ping_bench send failed");
        MochiEP2Header ph{}; std::vector<uint8_t> pp;
        require_or_fail(e2e_recv_frame(cfd, ph, pp) && ph.opcode == EP2_OP_PONG_BENCH &&
                        pp.size() == sizeof(MochiEP2BenchRsp) + 1024u, "test7 pong_bench frame invalid");
        MochiEP2BenchRsp brsp{};
        std::memcpy(&brsp, pp.data(), sizeof(brsp));
        require_or_fail(brsp.mtlio_reads_done == 4u &&
                        std::memcmp(pp.data() + sizeof(brsp), bpay.data() + sizeof(breq), 1024u) == 0,
                        "test7 pong_bench reads/echo mismatch");
    }

    close(cfd);
    mochi_ep2_server_stop();
    mochi_ep2_clear_secret();
    require_or_fail(mochi_ep2_is_connected() == 0 && mochi_ep2_has_loaded_pack() == 0,
                    "test7 stop did not clean state");

    // 7c-raw: Loopback verification under MOCHI_EP2_GPU_RAW=1 (FP16/Q8 raw, Q4 fallback, NaN -> status=1).
    {
        setenv("MOCHI_EP2_GPU_RAW", "1", 1);
        require_or_fail(mochi_ep2_load_q4_pack(pack_dir.c_str(), 1) == 0 && mochi_ep2_has_loaded_pack() == 1,
                        "test7c-raw load_q4_pack failed");
        require_or_fail(mochi_ep2_set_model_dir(fix_dir.c_str()) == 0, "test7c-raw set_model_dir failed");
        require_or_fail(mochi_ep2_set_bind_mode(0) == 0, "test7c-raw set_bind_mode failed");
        require_or_fail(mochi_ep2_set_secret(reinterpret_cast<const uint8_t *>(secret_str.data()), secret_str.size()) == 0,
                        "test7c-raw set_secret failed");
        const uint16_t tcp_raw = static_cast<uint16_t>(tcp_p + 2u);
        const uint16_t udp_raw = static_cast<uint16_t>(udp_p + 2u);
        require_or_fail(mochi_ep2_server_start_ex(tcp_raw, udp_raw) == 0, "test7c-raw server_start_ex failed");

        const int rfd = e2e_tcp_connect_lo(tcp_raw);
        require_or_fail(rfd >= 0, "test7c-raw connect tcp failed");
        MochiEP2HelloReq hr_raw{};
        make_hello(91u, hr_raw);
        require_or_fail(e2e_send_frame(rfd, EP2_OP_HELLO_REQ, 1u, &hr_raw, sizeof(hr_raw)), "test7c-raw send hello failed");
        MochiEP2Header ha_raw{}; std::vector<uint8_t> hap_raw;
        require_or_fail(e2e_recv_frame(rfd, ha_raw, hap_raw) && ha_raw.opcode == EP2_OP_HELLO_ACK,
                        "test7c-raw hello ack invalid");

        auto decode_raw_rows = [&](const uint8_t * yd, size_t ys, bool is_q8, std::vector<float> & out) {
            out.assign(static_cast<size_t>(nTok) * D, 0.0f);
            for (uint32_t t = 0u; t < nTok; ++t) {
                if (is_q8) {
                    e2e_unpack_q8_0(yd + static_cast<size_t>(t) * ys, D, out.data() + static_cast<size_t>(t) * D);
                } else {
                    for (uint32_t i = 0u; i < D; ++i) {
                        uint16_t h = 0u;
                        std::memcpy(&h, yd + static_cast<size_t>(t) * ys + static_cast<size_t>(i) * 2u, 2u);
                        out[static_cast<size_t>(t) * D + i] = e2e_f16_to_f32(h);
                    }
                }
            }
        };

        const uint8_t * base_f16_y = fp16_tcp_rsp_frame.data() + sizeof(MochiEP2Header) + y_off;
        const uint8_t * base_q8_y = q8_tcp_rsp_frame.data() + sizeof(MochiEP2Header) + y_off;
        std::vector<float> base_f16_dec, base_q8_dec;
        decode_raw_rows(base_f16_y, D * 2u, false, base_f16_dec);
        decode_raw_rows(base_q8_y, (D / 32u) * 34u, true, base_q8_dec);

        const uint16_t raw_modes[4] = {
            base_flags,
            static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q8_ACT | MOCHI_EP2_FLAG_Q8_OUT),
            static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q8_OUT),
            static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q8_ACT),
        };
        for (int mi = 0; mi < 4; ++mi) {
            const uint16_t fl = raw_modes[mi];
            const bool out_q8 = (fl & MOCHI_EP2_FLAG_Q8_OUT) != 0u;
            std::vector<uint8_t> pay;
            build_batch_pay(fl, pay);
            mochi_q4_ws_reset_dispatch_count();
            require_or_fail(e2e_send_frame(rfd, EP2_OP_EXPERT_BATCH_REQ, static_cast<uint32_t>(50 + mi),
                                           pay.data(), static_cast<uint32_t>(pay.size())),
                            "test7c-raw batch send failed");
            MochiEP2Header rh{}; std::vector<uint8_t> rp;
            require_or_fail(e2e_recv_frame(rfd, rh, rp) && rh.opcode == EP2_OP_EXPERT_BATCH_RSP,
                            "test7c-raw batch rsp opcode mismatch");
            require_or_fail(mochi_q4_ws_dispatch_count() == 2ULL,
                            "test7c-raw expected 2 fused dispatches (gu_swiglu + down)");
            MochiEP2ExpertRsp er{};
            MochiEP2ExecRspExt16 e16{};
            std::memcpy(&er, rp.data(), sizeof(er));
            std::memcpy(&e16, rp.data() + sizeof(er), sizeof(e16));
            require_or_fail(er.status == 0u && e16.ext8.n_hits_total == 5u && e16.ext8.n_gpu_hits == 5u,
                            "test7c-raw status/hits mismatch");
            const size_t ys = out_q8 ? ((D / 32u) * 34u) : (D * 2u);
            require_or_fail(rp.size() == y_off + static_cast<size_t>(nTok) * ys, "test7c-raw rsp size mismatch");
            const uint8_t * yd = rp.data() + y_off;
            for (size_t i = 0u; i < ys; ++i) {
                require_or_fail(yd[ys + i] == 0u, "test7c-raw zero-pair tok 1 non-zero");
            }
            std::vector<float> dec;
            decode_raw_rows(yd, ys, out_q8, dec);
            float merr = 0.0f;
            for (size_t i = 0u; i < dec.size(); ++i) {
                merr = std::max(merr, std::fabs(dec[i] - yref_l1[i]));
            }
            const float max_rel = out_q8 ? 0.10f : 0.02f;
            require_or_fail(merr <= max_rel * max_ref + 0.05f, "test7c-raw output diverged from ref");
            if (mi == 0 || mi == 1) {
                const std::vector<float> & bdec = (mi == 0) ? base_f16_dec : base_q8_dec;
                float bdiff = 0.0f;
                for (size_t i = 0u; i < dec.size(); ++i) {
                    bdiff = std::max(bdiff, std::fabs(dec[i] - bdec[i]));
                }
                const float btol = (mi == 0) ? (1e-3f * max_ref + 1e-2f) : (0.02f * max_ref + 1e-2f);
                require_or_fail(bdiff <= btol, "test7c-raw diverged from baseline MOCHI_EP2_GPU_RAW=0");
            }
        }

        // Q4_ACT | Q4_OUT must fail closed with status=1 under default rejectQ4AO=true (D01).
        {
            const uint16_t q4_fl = static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q4_ACT | MOCHI_EP2_FLAG_Q4_OUT);
            std::vector<uint8_t> pay;
            build_batch_pay(q4_fl, pay);
            mochi_q4_ws_reset_dispatch_count();
            require_or_fail(e2e_send_frame(rfd, EP2_OP_EXPERT_BATCH_REQ, 60u, pay.data(), static_cast<uint32_t>(pay.size())),
                            "test7c-raw q4 send failed");
            MochiEP2Header rh{}; std::vector<uint8_t> rp;
            require_or_fail(e2e_recv_frame(rfd, rh, rp) && rh.opcode == EP2_OP_EXPERT_BATCH_RSP &&
                            rp.size() == y_off,
                            "test7c-raw q4 rsp mismatch");
            require_or_fail(mochi_q4_ws_dispatch_count() == 0ULL,
                            "test7c-raw default rejectQ4AO dispatched Q4_ACT/Q4_OUT");
            MochiEP2ExpertRsp er{};
            std::memcpy(&er, rp.data(), sizeof(er));
            require_or_fail(er.status == 1u, "test7c-raw default rejectQ4AO did not return status=1");
        }

        // Injected FP16 +Inf / qNaN and Q8_ACT qNaN scale must return status=1 without CPU fallback.
        const size_t x_pay_off = sizeof(MochiEP2BatchReqHdr) + pairs.size() * sizeof(MochiEP2BatchPair);
        const uint16_t bad_f16[2] = { 0x7C00u, 0x7E00u };
        for (int bi = 0; bi < 2; ++bi) {
            std::vector<uint8_t> pay;
            build_batch_pay(base_flags, pay);
            std::memcpy(pay.data() + x_pay_off + 14u, &bad_f16[bi], 2u);
            require_or_fail(e2e_send_frame(rfd, EP2_OP_EXPERT_BATCH_REQ, static_cast<uint32_t>(70 + bi),
                                           pay.data(), static_cast<uint32_t>(pay.size())),
                            "test7c-raw bad f16 send failed");
            MochiEP2Header rh{}; std::vector<uint8_t> rp;
            require_or_fail(e2e_recv_frame(rfd, rh, rp) && rh.opcode == EP2_OP_EXPERT_BATCH_RSP &&
                            rp.size() == y_off, "test7c-raw bad f16 rsp len mismatch");
            MochiEP2ExpertRsp er{};
            std::memcpy(&er, rp.data(), sizeof(er));
            require_or_fail(er.status == 1u, "test7c-raw injected FP16 NaN/Inf did not return status=1");
        }
        {
            std::vector<uint8_t> pay;
            build_batch_pay(static_cast<uint16_t>(base_flags | MOCHI_EP2_FLAG_Q8_ACT | MOCHI_EP2_FLAG_Q8_OUT), pay);
            const uint32_t qnan = 0x7FC00000u;
            std::memcpy(pay.data() + x_pay_off + D, &qnan, 4u);
            require_or_fail(e2e_send_frame(rfd, EP2_OP_EXPERT_BATCH_REQ, 72u, pay.data(), static_cast<uint32_t>(pay.size())),
                            "test7c-raw bad q8 send failed");
            MochiEP2Header rh{}; std::vector<uint8_t> rp;
            require_or_fail(e2e_recv_frame(rfd, rh, rp) && rh.opcode == EP2_OP_EXPERT_BATCH_RSP &&
                            rp.size() == y_off, "test7c-raw bad q8 rsp len mismatch");
            MochiEP2ExpertRsp er{};
            std::memcpy(&er, rp.data(), sizeof(er));
            require_or_fail(er.status == 1u, "test7c-raw injected Q8 NaN scale did not return status=1");
        }

        close(rfd);
        mochi_ep2_server_stop();
        mochi_ep2_clear_secret();
        unsetenv("MOCHI_EP2_GPU_RAW");
        require_or_fail(mochi_ep2_is_connected() == 0 && mochi_ep2_has_loaded_pack() == 0,
                        "test7c-raw stop did not clean state");
    }

    // 7d: Heat-sorted (non-(layer,expert_id) file_off) pack positive, -EBUSY guard, and negative SHA/gap checks.
    const std::string heat_dir = "/tmp/q4_ep2_heat_pack";
    (void)mkdir(heat_dir.c_str(), 0755);
    std::vector<MochiQ4EPPinRec> hrecs = recs; // strictly sorted by (layer, expert_id)
    std::vector<uint8_t> hpack_bytes[2];
    MochiQ4EPPackDesc hpdescs[2]{};
    std::vector<size_t> pidx_all[2];
    for (int p = 0; p < 2; ++p) {
        auto & pidx = pidx_all[p];
        for (size_t i = 0; i < hrecs.size(); ++i) {
            if (hrecs[i].pack_id == static_cast<uint16_t>(p)) pidx.push_back(i);
        }
        require_or_fail(pidx.size() >= 2u, "test7d heat pack needs >=2 records");
        std::reverse(pidx.begin(), pidx.end()); // file_off order opposite to (layer, expert_id)
        CC_SHA256_CTX hctx;
        CC_SHA256_Init(&hctx);
        for (size_t i : pidx) {
            const uint64_t foff = static_cast<uint64_t>(hpack_bytes[p].size());
            const auto & eb = exp_raw[static_cast<size_t>(hrecs[i].layer) * E + hrecs[i].expert_id];
            hrecs[i].file_off = foff;
            hpack_bytes[p].insert(hpack_bytes[p].end(), eb.begin(), eb.end());
            CC_SHA256_Update(&hctx, eb.data(), static_cast<CC_LONG>(eb.size()));
        }
        hpdescs[p].file_size = static_cast<uint64_t>(hpack_bytes[p].size());
        hpdescs[p].n_records = static_cast<uint64_t>(pidx.size());
        CC_SHA256_Final(hpdescs[p].sha256, &hctx);
        const std::string ppath = heat_dir + "/q4ep_pack_" + std::to_string(p) + ".bin";
        const int fd = open(ppath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        require_or_fail(fd >= 0 && e2e_write_all_fd(fd, hpack_bytes[p].data(), hpack_bytes[p].size()), "test7d write heat pack failed");
        close(fd);
    }
    const std::string hmpath = heat_dir + "/q4ep_manifest.bin";
    auto write_hmanifest = [&](const std::vector<MochiQ4EPPinRec> & mr, const MochiQ4EPPackDesc * mp) {
        std::vector<uint8_t> htbl;
        htbl.insert(htbl.end(), reinterpret_cast<const uint8_t *>(ldescs),
                    reinterpret_cast<const uint8_t *>(ldescs) + sizeof(ldescs));
        htbl.insert(htbl.end(), reinterpret_cast<const uint8_t *>(mr.data()),
                    reinterpret_cast<const uint8_t *>(mr.data()) + mr.size() * sizeof(MochiQ4EPPinRec));
        htbl.insert(htbl.end(), reinterpret_cast<const uint8_t *>(mp),
                    reinterpret_cast<const uint8_t *>(mp) + sizeof(MochiQ4EPPackDesc) * 2u);
        MochiQ4EPManifestHdr hmh = mh;
        CC_SHA256(htbl.data(), static_cast<CC_LONG>(htbl.size()), hmh.hdr_table_sha256);
        const int fd = open(hmpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        require_or_fail(fd >= 0 && e2e_write_all_fd(fd, &hmh, sizeof(hmh)) &&
                        e2e_write_all_fd(fd, htbl.data(), htbl.size()), "test7d write heat manifest failed");
        close(fd);
    };
    write_hmanifest(hrecs, hpdescs);
    require_or_fail(mochi_ep2_load_q4_pack(heat_dir.c_str(), 1) == 0 && mochi_ep2_has_loaded_pack() == 1,
                    "test7d heat-sorted pack failed verify_sha=1");
    require_or_fail(mochi_ep2_load_q4_pack(heat_dir.c_str(), 1) == -EBUSY && mochi_ep2_has_loaded_pack() == 1,
                    "test7d double load did not return -EBUSY");
    mochi_ep2_unload_q4_pack();
    // Negative 1: 1-byte flip in packs[0].sha256 must fail closed with -EINVAL.
    MochiQ4EPPackDesc bad_pd[2] = { hpdescs[0], hpdescs[1] };
    bad_pd[0].sha256[0] ^= 0x01u;
    write_hmanifest(hrecs, bad_pd);
    require_or_fail(mochi_ep2_load_q4_pack(heat_dir.c_str(), 1) == -EINVAL && mochi_ep2_has_loaded_pack() == 0,
                    "test7d tampered pack sha did not return -EINVAL");
    // Negative 2: 1-record file_off gap (passes validate_q4ep_buffer) must fail closed with -EINVAL.
    std::vector<MochiQ4EPPinRec> gap_recs = hrecs;
    MochiQ4EPPackDesc gap_pd[2] = { hpdescs[0], hpdescs[1] };
    gap_recs[pidx_all[0].back()].file_off += static_cast<uint64_t>(fileStride);
    gap_pd[0].file_size += static_cast<uint64_t>(fileStride);
    {
        std::vector<uint8_t> pad(fileStride, 0u);
        hpack_bytes[0].insert(hpack_bytes[0].end(), pad.begin(), pad.end());
        const int fd = open((heat_dir + "/q4ep_pack_0.bin").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        require_or_fail(fd >= 0 && e2e_write_all_fd(fd, hpack_bytes[0].data(), hpack_bytes[0].size()), "test7d write gap pack failed");
        close(fd);
    }
    write_hmanifest(gap_recs, gap_pd);
    require_or_fail(mochi_ep2_load_q4_pack(heat_dir.c_str(), 1) == -EINVAL && mochi_ep2_has_loaded_pack() == 0,
                    "test7d gapped pack did not return -EINVAL");
    (void)unlink(hmpath.c_str());
    (void)unlink((heat_dir + "/q4ep_pack_0.bin").c_str());
    (void)unlink((heat_dir + "/q4ep_pack_1.bin").c_str());
    (void)rmdir(heat_dir.c_str());

    (void)unlink((pack_dir + "/q4ep_manifest.bin").c_str());
    (void)unlink((pack_dir + "/q4ep_pack_0.bin").c_str());
    (void)unlink((pack_dir + "/q4ep_pack_1.bin").c_str());
    (void)rmdir(pack_dir.c_str());
    std::fprintf(stderr, "test7 ep2_gpu_parity_ok=1 ep2_wire_smoke_ok=1 ep2_frag_dedup_ok=1 ep2_codecs_ok=1 ep2_heat_sha_ok=1 ep2_raw_wire_ok=1\n");
}

static uint32_t e2e_xorshift32(uint32_t & state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static void e2e_pack_q8_0_ref(const float * src, uint32_t h, uint8_t * dst) {
    const uint32_t n_blk = h / 32u;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float * xb = src + static_cast<size_t>(b) * 32u;
        uint8_t * ob = dst + static_cast<size_t>(b) * 34u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            amax = std::max(amax, std::fabs(xb[j]));
        }
        const uint16_t dh = e2e_f32_to_f16(amax / 127.0f);
        const float d_ex = e2e_f16_to_f32(dh);
        const float id = (d_ex > 0.0f) ? (1.0f / d_ex) : 0.0f;
        std::memcpy(ob, &dh, 2u);
        int8_t * qb = reinterpret_cast<int8_t *>(ob + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float s = std::max(-127.0f, std::min(127.0f, xb[j] * id));
            const int32_t q = std::max(-127, std::min(127, static_cast<int32_t>(std::nearbyint(s))));
            qb[j] = static_cast<int8_t>(q);
        }
    }
}

static void e2e_unpack_q8_256_ref(const uint8_t * src, uint32_t h, float * dst) {
    const uint32_t n_blk = h / 256u;
    const int8_t * qs = reinterpret_cast<const int8_t *>(src);
    const uint8_t * ds = src + h;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        float d = 0.0f;
        std::memcpy(&d, ds + static_cast<size_t>(b) * 4u, 4u);
        for (uint32_t j = 0u; j < 256u; ++j) {
            dst[static_cast<size_t>(b) * 256u + j] = d * static_cast<float>(qs[static_cast<size_t>(b) * 256u + j]);
        }
    }
}

static std::string e2e_hw_machine() {
    char buf[128]{};
    size_t sz = sizeof(buf) - 1u;
    if (sysctlbyname("hw.machine", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
        return std::string(buf);
    }
    return "unknown";
}

struct TestEP2GuArgs {
    MochiQ4WSKargs ws;
    uint32_t gate_off;
    uint32_t up_off;
    float    clamp_f32;
    uint32_t pad0;
};
struct TestEP2DecodeArgs {
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t act_fmt;
    uint32_t pad0;
};
struct TestEP2PackArgs {
    uint32_t n_tok;
    uint32_t d_model;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(TestEP2GuArgs) == 104, "TestEP2GuArgs size mismatch");
static_assert(sizeof(TestEP2DecodeArgs) == 16, "TestEP2DecodeArgs size mismatch");
static_assert(sizeof(TestEP2PackArgs) == 16, "TestEP2PackArgs size mismatch");

// 7e: Real-scale D=2048, F=512, E=256 stress & Wave 6 fused/IEEE-guard kernel parity.
static void test_q4_ep2_real_scale_7e() {
    static const float kIQ4NL[16] = {
        -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
           1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
    };
    const uint32_t D = 2048u;
    const uint32_t F = 512u;
    const uint32_t E = 256u;
    const uint32_t K = 8u;
    const uint32_t E_POOL = 32u;
    const uint32_t n_ib_iq = D / 256u; // 8
    const uint32_t n_ib_q4 = F / 256u; // 2
    const uint32_t gateBytes = F * n_ib_iq * sizeof(TestBlockIQ4XS); // 557,056 B
    const uint32_t upBytes = gateBytes;
    const uint32_t downBytes = D * n_ib_q4 * sizeof(TestBlockQ4K);   // 589,824 B
    const uint32_t gateOff = 0u;
    const uint32_t upOff = gateOff + gateBytes;
    const uint32_t downOff = upOff + upBytes;
    const uint32_t dataBytes = downOff + downBytes;                  // 1,703,936 B
    const uint32_t slabStride = dataBytes + 4096u;                   // 1,708,032 B

    // Heavy-tailed deterministic weight pool (32 unique experts mapped across E=256 and 3 slabs).
    // Scales follow measured Qwen4-35B-A3B UD-IQ4_XS gate/up vs down ratios (10x stress factor)
    // so clamp=7.0 clips heavy tails while clamp=0.0 stays well below FP16 max (65504.0f).
    uint32_t rng = 0x9E3779B9u;
    auto rand_u = [&]() -> uint32_t { return e2e_xorshift32(rng); };
    auto rand_signed = [&]() -> float {
        return (static_cast<float>(rand_u() & 0xFFFFu) / 32767.5f) - 1.0f;
    };
    auto fill_ht_expert = [&](uint8_t * dst, uint32_t p_idx) {
        auto * gp = reinterpret_cast<TestBlockIQ4XS *>(dst + gateOff);
        auto * up = reinterpret_cast<TestBlockIQ4XS *>(dst + upOff);
        auto * dp = reinterpret_cast<TestBlockQ4K *>(dst + downOff);
        for (uint32_t r = 0u; r < F; ++r) {
            for (uint32_t ib = 0u; ib < n_ib_iq; ++ib) {
                auto fill_iq = [&](TestBlockIQ4XS & b) {
                    const uint32_t tail = rand_u() % 20u;
                    const float d = (tail == 0u) ? (0.000500f + 0.001000f * std::fabs(rand_signed()))
                                  : (tail <= 3u) ? (0.000280f + 0.000240f * std::fabs(rand_signed()))
                                  : (0.000150f + 0.000120f * std::fabs(rand_signed()));
                    b.d = static_cast<__fp16>(d);
                    b.scales_h = static_cast<uint16_t>(rand_u() & 0xFFFFu);
                    for (int i = 0; i < 4; ++i) b.scales_l[i] = static_cast<uint8_t>(rand_u() & 0xFFu);
                    for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>((rand_u() + p_idx * 17u) & 0xFFu);
                };
                fill_iq(gp[r * n_ib_iq + ib]);
                fill_iq(up[r * n_ib_iq + ib]);
            }
        }
        for (uint32_t r = 0u; r < D; ++r) {
            for (uint32_t ib = 0u; ib < n_ib_q4; ++ib) {
                TestBlockQ4K & b = dp[r * n_ib_q4 + ib];
                const uint32_t tail = rand_u() % 20u;
                const float d = (tail == 0u) ? (0.002600f + 0.003800f * std::fabs(rand_signed()))
                              : (tail <= 3u) ? (0.001750f + 0.000850f * std::fabs(rand_signed()))
                              : (0.001100f + 0.000650f * std::fabs(rand_signed()));
                const float dm = d * (0.25f + 0.50f * std::fabs(rand_signed()));
                b.d = static_cast<__fp16>(d);
                b.dmin = static_cast<__fp16>(dm);
                for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(rand_u() & 0x3Fu);
                for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(rand_u() & 0xFFu);
            }
        }
    };

    auto ref_dot_iq = [&](const uint8_t * exp_buf, uint32_t off, uint32_t r, const float * x) -> float {
        const auto * row = reinterpret_cast<const TestBlockIQ4XS *>(exp_buf + off) + static_cast<size_t>(r) * n_ib_iq;
        float sum = 0.0f;
        for (uint32_t ib = 0u; ib < n_ib_iq; ++ib) {
            const TestBlockIQ4XS & b = row[ib];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t sl = b.scales_l[ib32 >> 1];
                const uint32_t sh = b.scales_h;
                const int32_t ls = static_cast<int32_t>(((sl >> (4u * (ib32 & 1))) & 0xFu) |
                                                        (((sh >> (2u * ib32)) & 0x3u) << 4));
                const float d0 = static_cast<float>(b.d) * static_cast<float>(ls - 32);
                const uint8_t * qp = b.qs + 16 * ib32;
                const float * xs = x + static_cast<size_t>(ib) * 256u + static_cast<size_t>(ib32) * 32u;
                float sub = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    sub += kIQ4NL[qp[j] & 0xFu] * xs[j];
                    sub += kIQ4NL[(qp[j] >> 4) & 0xFu] * xs[16 + j];
                }
                sum += d0 * sub;
            }
        }
        return sum;
    };

    auto ref_dot_q4 = [&](const uint8_t * exp_buf, uint32_t off, uint32_t r, const float * x) -> float {
        const auto * row = reinterpret_cast<const TestBlockQ4K *>(exp_buf + off) + static_cast<size_t>(r) * n_ib_q4;
        float sum = 0.0f;
        for (uint32_t ib = 0u; ib < n_ib_q4; ++ib) {
            const TestBlockQ4K & b = row[ib];
            for (int hsb = 0; hsb < 16; ++hsb) {
                const int il = hsb & 15, is = (il >> 2) * 2, il2 = il & 3, k = il2 >> 1;
                const uint32_t shift = (il2 < 2) ? 0u : 4u;
                const int qs_off = (il >> 2) * 32 + 16 * (il & 1);
                const uint8_t sc0 = (is < 4) ? (b.scales[is + k] & 63u)
                                             : ((b.scales[is + 4 + k] & 0xFu) | ((b.scales[is - 4 + k] & 0xC0u) >> 2));
                const uint8_t sc1 = (is < 4) ? (b.scales[is + 4 + k] & 63u)
                                             : ((b.scales[is + 4 + k] >> 4) | ((b.scales[is + k] & 0xC0u) >> 2));
                const float dl = static_cast<float>(b.d) * static_cast<float>(sc0);
                const float ml = static_cast<float>(b.dmin) * static_cast<float>(sc1);
                const float * xs = x + static_cast<size_t>(ib) * 256u + static_cast<size_t>(hsb) * 16u;
                for (int t = 0; t < 16; ++t) {
                    const float q = static_cast<float>((b.qs[qs_off + t] >> shift) & 0xFu);
                    sum += dl * q * xs[t] - ml * xs[t];
                }
            }
        }
        return sum;
    };

    const char * post_lib_path = std::getenv("MOCHI_EP2_POST_METALLIB_PATH");
    require_or_fail(post_lib_path != nullptr && post_lib_path[0] != '\0',
                    "test7e requires MOCHI_EP2_POST_METALLIB_PATH");

    uint32_t bench_gpu_us = 0u;
    uint32_t bench_raw_f16_gpu_us = 0u;
    uint32_t bench_raw_q8_gpu_us = 0u;
    double bench_raw_q8_wall_us = 0.0;
    double bench_fused_gpu_us = 0.0;
    double bench_wall_us = 0.0;
    float worst_abs_err = 0.0f;
    float worst_fused_err = 0.0f;
    const uint32_t wrap_calls = 48u; // 48 * 3 = 144 > 128 kBucketRingSlots dispatches

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        require_or_fail(dev != nil, "test7e MTLDevice nil");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        require_or_fail(q != nil, "test7e newCommandQueue nil");
        NSError * err = nil;
        NSString * nsPath = [NSString stringWithUTF8String:post_lib_path];
        id<MTLLibrary> postLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:nsPath] error:&err];
        require_or_fail(postLib != nil, "test7e failed to load ep2_q4_post.metallib");

        auto make_pso = [&](const char * name) -> id<MTLComputePipelineState> {
            NSString * fnName = [NSString stringWithUTF8String:name];
            id<MTLFunction> fn = [postLib newFunctionWithName:fnName];
            require_or_fail(fn != nil, name);
            NSError * perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            require_or_fail(pso != nil, name);
            return pso;
        };

        id<MTLComputePipelineState> psoSwBase = make_pso("kernel_q4_swiglu_clamp_f32");
        id<MTLComputePipelineState> psoSwInplace = make_pso("kernel_q4_swiglu_clamp_inplace_f32");
        id<MTLComputePipelineState> psoRedBase = make_pso("kernel_q4_weighted_reduce_f32");
        id<MTLComputePipelineState> psoRedVec4 = make_pso("kernel_q4_weighted_reduce_vec4_f32");
        id<MTLComputePipelineState> psoDecode = make_pso("kernel_q4_ep2_decode_act");
        id<MTLComputePipelineState> psoRedQ8 = make_pso("kernel_q4_ep2_reduce_q8_0");
        id<MTLComputePipelineState> psoRedF16 = make_pso("kernel_q4_ep2_reduce_f16");
        id<MTLComputePipelineState> psoPackQ8 = make_pso("kernel_q4_ep2_pack_q8_0_f32");
        id<MTLComputePipelineState> psoPackF16 = make_pso("kernel_q4_ep2_pack_f16_f32");
        id<MTLComputePipelineState> psoGuSw = make_pso("kernel_q4_ep2_gu_swiglu_f32");
        require_or_fail(mochi_q4_ws_is_ready() == 1 || mochi_q4_ws_init((__bridge void *)dev) == 0,
                        "test7e mochi_q4_ws_init failed");
        require_or_fail(mochi_q4_ep2_post_is_ready() == 1 || mochi_q4_ep2_post_init((__bridge void *)dev) == 0,
                        "test7e mochi_q4_ep2_post_init failed");
        require_or_fail(mochi_q4_ep2_raw_is_ready() == 1,
                        "test7e mochi_q4_ep2_raw_is_ready != 1");

        // Allocate 3 slabs (buf_id 0, 1, 2): 11 + 11 + 10 = 32 unique experts (~54.7 MiB).
        const uint32_t slabCounts[3] = { 11u, 11u, 10u };
        id<MTLBuffer> slabBufs[3];
        void * slabPtrs[3]{};
        std::vector<MochiQ4ExpLoc> poolLocs(E_POOL);
        uint32_t pcur = 0u;
        for (uint32_t si = 0u; si < 3u; ++si) {
            const size_t len = static_cast<size_t>(slabCounts[si]) * slabStride;
            slabBufs[si] = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            require_or_fail(slabBufs[si] != nil, "test7e slab alloc failed");
            slabPtrs[si] = (__bridge void *)slabBufs[si];
            uint8_t * base = static_cast<uint8_t *>(slabBufs[si].contents);
            for (uint32_t j = 0u; j < slabCounts[si]; ++j) {
                const uint32_t off = j * slabStride;
                fill_ht_expert(base + off, pcur);
                std::memset(base + off + dataBytes, 0, slabStride - dataBytes);
                poolLocs[pcur] = { off, si };
                ++pcur;
            }
        }
        std::vector<MochiQ4ExpLoc> elocs(E);
        for (uint32_t e = 0u; e < E; ++e) {
            elocs[e] = poolLocs[(e == E - 1u) ? (E_POOL - 1u) : (e % E_POOL)];
        }
        auto get_exp_ptr = [&](uint32_t e) -> const uint8_t * {
            const MochiQ4ExpLoc & loc = elocs[e];
            return static_cast<const uint8_t *>(slabBufs[loc.buf_id].contents) + loc.byte_off;
        };

        // Scratch buffers sized for max n_tok=16, ne20=8.
        const uint32_t maxTok = 16u;
        const size_t xMaxBytes = static_cast<size_t>(maxTok) * D * sizeof(float);
        const size_t midMaxBytes = static_cast<size_t>(maxTok) * K * F * sizeof(float);
        const size_t downMaxBytes = static_cast<size_t>(maxTok) * K * D * sizeof(float);
        const size_t q8RowBytes = (D / 32u) * 34u;
        const size_t f16RowBytes = D * 2u;
        const size_t q8ActRowBytes = D + (D / 256u) * 4u;

        id<MTLBuffer> bX = [dev newBufferWithLength:xMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXRawF16 = [dev newBufferWithLength:static_cast<size_t>(maxTok) * f16RowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXRawQ8 = [dev newBufferWithLength:static_cast<size_t>(maxTok) * q8ActRowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXDecF16 = [dev newBufferWithLength:xMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXDecQ8 = [dev newBufferWithLength:xMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMid = [dev newBufferWithLength:midMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMidAlt = [dev newBufferWithLength:midMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bUpTmp = [dev newBufferWithLength:midMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDown = [dev newBufferWithLength:downMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYBase = [dev newBufferWithLength:xMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYVec4 = [dev newBufferWithLength:xMaxBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYQ8 = [dev newBufferWithLength:static_cast<size_t>(maxTok) * q8RowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYF16 = [dev newBufferWithLength:static_cast<size_t>(maxTok) * f16RowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYQ8Pack = [dev newBufferWithLength:static_cast<size_t>(maxTok) * q8RowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYF16Pack = [dev newBufferWithLength:static_cast<size_t>(maxTok) * f16RowBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTbl = [dev newBufferWithLength:sizeof(MochiQ4WSBucketTable) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStatus = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        require_or_fail(bX && bXRawF16 && bXRawQ8 && bXDecF16 && bXDecQ8 && bMid && bMidAlt &&
                        bUpTmp && bDown && bYBase && bYVec4 && bYQ8 && bYF16 && bYQ8Pack &&
                        bYF16Pack && bTbl && bStatus, "test7e scratch alloc failed");

        const uint32_t tokSet[5] = { 1u, 4u, 8u, 9u, 16u };
        const float clampVals[2] = { 0.0f, 7.0f };
        for (size_t ti = 0u; ti < 5u; ++ti) {
            const uint32_t nTok = tokSet[ti];
            const float clampF = clampVals[ti & 1u];
            std::vector<float> x_in(static_cast<size_t>(nTok) * D, 0.0f);
            for (uint32_t t = 0u; t < nTok; ++t) {
                for (uint32_t i = 0u; i < D; ++i) {
                    const uint32_t o = rand_u() % 100u;
                    const float v = (o == 0u) ? (rand_signed() * 2.5f) : (rand_signed() * 0.06f);
                    x_in[static_cast<size_t>(t) * D + i] = v;
                }
            }
            // Build raw FP16 and Q8_ACT payloads and decoded CPU reference.
            std::vector<float> x_f16_cpu(static_cast<size_t>(nTok) * D, 0.0f);
            std::vector<float> x_q8_cpu(static_cast<size_t>(nTok) * D, 0.0f);
            uint8_t * xf16p = static_cast<uint8_t *>(bXRawF16.contents);
            uint8_t * xq8p = static_cast<uint8_t *>(bXRawQ8.contents);
            for (uint32_t t = 0u; t < nTok; ++t) {
                const float * row = x_in.data() + static_cast<size_t>(t) * D;
                for (uint32_t i = 0u; i < D; ++i) {
                    const uint16_t h = e2e_f32_to_f16(row[i]);
                    std::memcpy(xf16p + static_cast<size_t>(t) * f16RowBytes + static_cast<size_t>(i) * 2u, &h, 2u);
                    x_f16_cpu[static_cast<size_t>(t) * D + i] = e2e_f16_to_f32(h);
                }
                e2e_pack_q8_256(row, D, xq8p + static_cast<size_t>(t) * q8ActRowBytes);
                e2e_unpack_q8_256_ref(xq8p + static_cast<size_t>(t) * q8ActRowBytes, D,
                                      x_q8_cpu.data() + static_cast<size_t>(t) * D);
            }
            std::memcpy(bX.contents, x_in.data(), static_cast<size_t>(nTok) * D * sizeof(float));

            // Ragged routing: skip tok 1 when nTok >= 4; always include expert 255 cross-slab.
            std::vector<MochiQ4EP2Pair> pairs;
            MochiQ4WSBucketTable tbl{};
            MochiQ4EP2TokReduce tok_meta[MOCHI_Q4_WS_MAX_TOK]{};
            int32_t open_bkt[256];
            for (int32_t e = 0; e < 256; ++e) open_bkt[e] = -1;
            uint32_t ne20 = 0u;
            for (uint32_t t = 0u; t < nTok; ++t) {
                if (nTok >= 4u && t == 1u) continue;
                float wsum = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    const int32_t eid = (t == 0u && k == K - 1u)
                        ? static_cast<int32_t>(E - 1u)
                        : static_cast<int32_t>((t * 11u + k * 7u + ti * 3u) % E_POOL);
                    const float w = 0.1f + 0.05f * static_cast<float>(k + 1u);
                    wsum += w;
                    pairs.push_back({ static_cast<uint16_t>(t), static_cast<int16_t>(eid), w });
                    const uint32_t lk = tok_meta[t].count++;
                    tok_meta[t].weights[lk] = w;
                    if (lk + 1u > ne20) ne20 = lk + 1u;
                    int32_t bi = open_bkt[eid];
                    if (bi < 0 || tbl.buckets[bi].count >= MOCHI_Q4_WS_MAX_PAIRS) {
                        require_or_fail(tbl.n_unique < MOCHI_Q4_WS_MAX_BUCKETS, "test7e bucket overflow");
                        bi = static_cast<int32_t>(tbl.n_unique++);
                        tbl.buckets[bi].expert_id = eid;
                        tbl.buckets[bi].count = 0u;
                        open_bkt[eid] = bi;
                    }
                    tbl.buckets[bi].pairs[tbl.buckets[bi].count++] = (t << 4) | lk;
                }
                for (uint32_t k = 0u; k < tok_meta[t].count; ++k) {
                    const float nw = tok_meta[t].weights[k] / wsum;
                    tok_meta[t].weights[k] = nw;
                    pairs[pairs.size() - K + k].weight = nw;
                }
            }
            std::memcpy(bTbl.contents, &tbl, sizeof(tbl));

            // 1) Baseline mochi_q4_ep2_exec_layer_gpu.
            MochiQ4EP2LayerDesc gld = { D, F, E, gateOff, upOff, downOff, gateBytes, upBytes, downBytes, clampF };
            std::vector<float> y_unfused(static_cast<size_t>(nTok) * D, 123.0f);
            uint32_t g_us = 0u;
            const auto wt0 = std::chrono::steady_clock::now();
            require_or_fail(mochi_q4_ep2_exec_layer_gpu(&gld, slabPtrs, 3u, elocs.data(),
                                                        nTok, static_cast<uint32_t>(pairs.size()), pairs.data(),
                                                        x_in.data(), y_unfused.data(), &g_us) == 0,
                            "test7e exec_layer_gpu failed");
            const auto wt1 = std::chrono::steady_clock::now();

            // 2) Concurrent Wave 6 pipeline: decode_act + gu_swiglu_f32 + Q4_K down + reduce_vec4/q8_0/f16 + pack.
            std::memset(bMid.contents, 0, midMaxBytes);
            std::memset(bDown.contents, 0, downMaxBytes);
            std::memset(bYBase.contents, 0, xMaxBytes);
            std::memset(bYVec4.contents, 0, xMaxBytes);
            std::memset(bYQ8.contents, 0, static_cast<size_t>(nTok) * q8RowBytes);
            std::memset(bYF16.contents, 0, static_cast<size_t>(nTok) * f16RowBytes);
            *static_cast<uint32_t *>(bStatus.contents) = 0u;

            TestEP2GuArgs gu_args{};
            gu_args.ws.ne00 = static_cast<int32_t>(D);
            gu_args.ws.ne01 = static_cast<int32_t>(F);
            gu_args.ws.ne02 = static_cast<int32_t>(E);
            gu_args.ws.nb01 = static_cast<uint64_t>(n_ib_iq) * sizeof(TestBlockIQ4XS);
            gu_args.ws.nb02 = gateBytes;
            gu_args.ws.ne11 = 1;
            gu_args.ws.nb11 = static_cast<uint64_t>(D) * sizeof(float);
            gu_args.ws.nb12 = static_cast<uint64_t>(D) * sizeof(float);
            gu_args.ws.ne20 = static_cast<int32_t>(ne20);
            gu_args.ws.ne21 = static_cast<int32_t>(nTok);
            gu_args.ws.nb21 = static_cast<uint64_t>(ne20) * sizeof(int32_t);
            gu_args.ws.dst_nb1 = static_cast<uint64_t>(F) * sizeof(float);
            gu_args.ws.dst_nb2 = static_cast<uint64_t>(ne20) * gu_args.ws.dst_nb1;
            gu_args.gate_off = gateOff;
            gu_args.up_off = upOff;
            gu_args.clamp_f32 = clampF;

            MochiQ4WSKargs dn_args{};
            dn_args.ne00 = static_cast<int32_t>(F);
            dn_args.ne01 = static_cast<int32_t>(D);
            dn_args.ne02 = static_cast<int32_t>(E);
            dn_args.nb01 = static_cast<uint64_t>(n_ib_q4) * sizeof(TestBlockQ4K);
            dn_args.nb02 = downBytes;
            dn_args.ne11 = static_cast<int32_t>(ne20);
            dn_args.nb11 = static_cast<uint64_t>(F) * sizeof(float);
            dn_args.nb12 = static_cast<uint64_t>(ne20) * dn_args.nb11;
            dn_args.ne20 = static_cast<int32_t>(ne20);
            dn_args.ne21 = static_cast<int32_t>(nTok);
            dn_args.nb21 = static_cast<uint64_t>(ne20) * sizeof(int32_t);
            dn_args.dst_nb1 = static_cast<uint64_t>(D) * sizeof(float);
            dn_args.dst_nb2 = static_cast<uint64_t>(ne20) * dn_args.dst_nb1;

            std::vector<MochiQ4ExpLoc> locs_down(E);
            for (uint32_t e = 0u; e < E; ++e) {
                locs_down[e] = { elocs[e].byte_off + downOff, elocs[e].buf_id };
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            // Decode FP16 and Q8_ACT raw buffers.
            TestEP2DecodeArgs decF16 = { nTok, D, 0u, 0u };
            TestEP2DecodeArgs decQ8 = { nTok, D, 1u, 0u };
            [enc setComputePipelineState:psoDecode];
            [enc setBytes:&decF16 length:sizeof(decF16) atIndex:0];
            [enc setBuffer:bXRawF16 offset:0 atIndex:1];
            [enc setBuffer:bXDecF16 offset:0 atIndex:2];
            [enc setBuffer:bStatus offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setBytes:&decQ8 length:sizeof(decQ8) atIndex:0];
            [enc setBuffer:bXRawQ8 offset:0 atIndex:1];
            [enc setBuffer:bXDecQ8 offset:0 atIndex:2];
            [enc setBuffer:bStatus offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Fused IQ4_XS gate + up + SwiGLU (24 slots).
            [enc setComputePipelineState:psoGuSw];
            [enc setBytes:&gu_args length:sizeof(gu_args) atIndex:0];
            [enc setBuffer:slabBufs[0] offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBuffer:bTbl offset:0 atIndex:3];
            [enc setBuffer:bMid offset:0 atIndex:4];
            [enc setBytes:elocs.data() length:sizeof(MochiQ4ExpLoc) * E atIndex:5];
            [enc setBuffer:slabBufs[1] offset:0 atIndex:6];
            for (int si = 0; si < MOCHI_Q4_WS_T1_BUFS; ++si) {
                [enc setBuffer:slabBufs[0] offset:0 atIndex:static_cast<NSUInteger>(7 + si)];
            }
            [enc setBuffer:slabBufs[2] offset:0 atIndex:23];
            [enc dispatchThreadgroups:MTLSizeMake((F + 7u) / 8u, tbl.n_unique, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            id<MTLResource> rMid[1] = { bMid };
            [enc memoryBarrierWithResources:rMid count:1];

            // Down Q4_K GEMM via ws_q4_gemm.metal.
            void * t1_null[MOCHI_Q4_WS_T1_BUFS]{};
            require_or_fail(mochi_q4_ws_encode_table(
                (__bridge void *)enc, 12, &dn_args,
                slabPtrs[0], 0, (__bridge void *)bMid, 0, &tbl,
                (__bridge void *)bDown, 0, locs_down.data(), slabPtrs[1], slabPtrs[2], t1_null, 0) == 1,
                "test7e down ws_encode_table failed");

            id<MTLResource> rDown[1] = { bDown };
            [enc memoryBarrierWithResources:rDown count:1];

            MochiQ4EP2ReduceArgs rargs = { nTok, ne20, D, 0u };
            [enc setComputePipelineState:psoRedBase];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * nTok atIndex:2];
            [enc setBuffer:bYBase offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:psoRedVec4];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * nTok atIndex:2];
            [enc setBuffer:bYVec4 offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((D / 4u) + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:psoRedQ8];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * nTok atIndex:2];
            [enc setBuffer:bYQ8 offset:0 atIndex:3];
            [enc setBuffer:bStatus offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:psoRedF16];
            [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * nTok atIndex:2];
            [enc setBuffer:bYF16 offset:0 atIndex:3];
            [enc setBuffer:bStatus offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            id<MTLResource> rY[1] = { bYVec4 };
            [enc memoryBarrierWithResources:rY count:1];

            TestEP2PackArgs pargs = { nTok, D, 0u, 0u };
            [enc setComputePipelineState:psoPackQ8];
            [enc setBytes:&pargs length:sizeof(pargs) atIndex:0];
            [enc setBuffer:bYVec4 offset:0 atIndex:1];
            [enc setBuffer:bYQ8Pack offset:0 atIndex:2];
            [enc setBuffer:bStatus offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:psoPackF16];
            [enc setBytes:&pargs length:sizeof(pargs) atIndex:0];
            [enc setBuffer:bYVec4 offset:0 atIndex:1];
            [enc setBuffer:bYF16Pack offset:0 atIndex:2];
            [enc setBuffer:bStatus offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require_or_fail(cb.status == MTLCommandBufferStatusCompleted, "test7e fused CB failed");
            require_or_fail(*static_cast<const uint32_t *>(bStatus.contents) == 0u,
                            "test7e status_flag unexpected non-zero on finite inputs");

            if (nTok == 9u) {
                bench_gpu_us = g_us;
                bench_fused_gpu_us = (cb.GPUEndTime > cb.GPUStartTime)
                    ? (cb.GPUEndTime - cb.GPUStartTime) * 1.0e6 : 0.0;
                bench_wall_us = std::chrono::duration<double, std::micro>(wt1 - wt0).count();
            }

            // Verify decode_act parity.
            const float * decF16Ptr = static_cast<const float *>(bXDecF16.contents);
            const float * decQ8Ptr = static_cast<const float *>(bXDecQ8.contents);
            for (size_t i = 0u; i < static_cast<size_t>(nTok) * D; ++i) {
                require_or_fail(std::fabs(decF16Ptr[i] - x_f16_cpu[i]) <= 1e-6f, "test7e decode_act FP16 mismatch");
                require_or_fail(std::fabs(decQ8Ptr[i] - x_q8_cpu[i]) <= 1e-6f, "test7e decode_act Q8_256 mismatch");
            }

            // Verify fused vs unfused, vec4 vs scalar, zero-pair exact 0.0f, and CPU refs.
            const float * yb = static_cast<const float *>(bYBase.contents);
            const float * yv4 = static_cast<const float *>(bYVec4.contents);
            float max_ref = 1.0f;
            float max_fu = 0.0f;
            for (size_t i = 0u; i < static_cast<size_t>(nTok) * D; ++i) {
                require_or_fail(std::isfinite(y_unfused[i]) && std::isfinite(yb[i]) && std::isfinite(yv4[i]),
                                "test7e non-finite output");
                require_or_fail(yb[i] == yv4[i], "test7e reduce_vec4 != reduce_base");
                max_ref = std::max(max_ref, std::fabs(y_unfused[i]));
                max_fu = std::max(max_fu, std::fabs(yb[i] - y_unfused[i]));
            }
            if (nTok >= 4u) {
                for (uint32_t i = 0u; i < D; ++i) {
                    require_or_fail(y_unfused[D + i] == 0.0f && yb[D + i] == 0.0f,
                                    "test7e zero-pair tok 1 not exact 0.0f");
                }
            }
            worst_fused_err = std::max(worst_fused_err, max_fu);
            require_or_fail(max_fu <= 1e-4f * max_ref + 1e-2f, "test7e fused gu_swiglu diverged from unfused");

            // Verify Q8_0 and FP16 packed wire bytes vs CPU reference (both reduce_* and pack_*_f32).
            std::vector<uint8_t> ref_q8(static_cast<size_t>(nTok) * q8RowBytes, 0u);
            const uint8_t * gq8 = static_cast<const uint8_t *>(bYQ8.contents);
            const uint8_t * gq8p = static_cast<const uint8_t *>(bYQ8Pack.contents);
            const uint8_t * gf16 = static_cast<const uint8_t *>(bYF16.contents);
            const uint8_t * gf16p = static_cast<const uint8_t *>(bYF16Pack.contents);
            require_or_fail(std::memcmp(gq8, gq8p, ref_q8.size()) == 0, "test7e reduce_q8_0 != pack_q8_0_f32");
            require_or_fail(std::memcmp(gf16, gf16p, static_cast<size_t>(nTok) * f16RowBytes) == 0,
                            "test7e reduce_f16 != pack_f16_f32");
            for (uint32_t t = 0u; t < nTok; ++t) {
                e2e_pack_q8_0_ref(yb + static_cast<size_t>(t) * D, D, ref_q8.data() + static_cast<size_t>(t) * q8RowBytes);
                for (uint32_t b = 0u; b < D / 32u; ++b) {
                    const size_t off = static_cast<size_t>(t) * q8RowBytes + static_cast<size_t>(b) * 34u;
                    uint16_t dh_g = 0u, dh_r = 0u;
                    std::memcpy(&dh_g, gq8 + off, 2u);
                    std::memcpy(&dh_r, ref_q8.data() + off, 2u);
                    require_or_fail(dh_g == dh_r, "test7e Q8_0 dh scale mismatch");
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const int qg = static_cast<int>(static_cast<int8_t>(gq8[off + 2u + j]));
                        const int qr = static_cast<int>(static_cast<int8_t>(ref_q8[off + 2u + j]));
                        require_or_fail(std::abs(qg - qr) <= 1, "test7e Q8_0 quant mismatch");
                    }
                }
                for (uint32_t i = 0u; i < D; ++i) {
                    uint16_t hg = 0u;
                    std::memcpy(&hg, gf16 + static_cast<size_t>(t) * f16RowBytes + static_cast<size_t>(i) * 2u, 2u);
                    const uint16_t hr = e2e_f32_to_f16(yb[static_cast<size_t>(t) * D + i]);
                    require_or_fail(hg == hr, "test7e reduce_f16 wire mismatch");
                }
            }
            if (nTok >= 4u) {
                for (size_t i = 0u; i < q8RowBytes; ++i) {
                    require_or_fail(gq8[q8RowBytes + i] == 0u, "test7e Q8_0 zero-pair row non-zero");
                }
                for (size_t i = 0u; i < f16RowBytes; ++i) {
                    require_or_fail(gf16[f16RowBytes + i] == 0u, "test7e FP16 zero-pair row non-zero");
                }
            }

            // CPU scalar reference check (full for nTok <= 9, boundary tokens {0, 1, nTok-1} for 16).
            std::vector<float> mid_cpu(F, 0.0f);
            float max_cpu_ref = 1.0f;
            float max_cpu_err = 0.0f;
            for (uint32_t t = 0u; t < nTok; ++t) {
                if (nTok > 9u && t != 0u && t != 1u && t != nTok - 1u) continue;
                std::vector<float> yref_t(D, 0.0f);
                for (const auto & pr : pairs) {
                    if (pr.tok_idx != t) continue;
                    const uint8_t * eraw = get_exp_ptr(static_cast<uint32_t>(pr.expert_id));
                    const float * xt = x_in.data() + static_cast<size_t>(t) * D;
                    for (uint32_t r = 0u; r < F; ++r) {
                        float g = ref_dot_iq(eraw, gateOff, r, xt);
                        float u = ref_dot_iq(eraw, upOff, r, xt);
                        if (clampF > 0.0f) {
                            if (g > clampF) g = clampF;
                            if (u > clampF) u = clampF;
                            else if (u < -clampF) u = -clampF;
                        }
                        const float ng = std::max(-80.0f, std::min(80.0f, -g));
                        mid_cpu[r] = (g / (1.0f + std::exp(ng))) * u;
                    }
                    for (uint32_t r = 0u; r < D; ++r) {
                        yref_t[r] += pr.weight * ref_dot_q4(eraw, downOff, r, mid_cpu.data());
                    }
                }
                for (uint32_t r = 0u; r < D; ++r) {
                    max_cpu_ref = std::max(max_cpu_ref, std::fabs(yref_t[r]));
                    max_cpu_err = std::max(max_cpu_err, std::fabs(yb[static_cast<size_t>(t) * D + r] - yref_t[r]));
                }
            }
            worst_abs_err = std::max(worst_abs_err, max_cpu_err);
            require_or_fail(max_cpu_err <= 1e-4f * max_cpu_ref + 1e-2f, "test7e CPU scalar parity diverged");

            // In-place SwiGLU parity check on nTok == 4.
            if (nTok == 4u) {
                const uint32_t n_el = nTok * K * F;
                std::memcpy(bMidAlt.contents, bMid.contents, static_cast<size_t>(n_el) * sizeof(float));
                float * up_p = static_cast<float *>(bUpTmp.contents);
                for (uint32_t i = 0u; i < n_el; ++i) up_p[i] = rand_signed() * 3.0f;
                MochiQ4EP2SwiGLUArgs swa = { n_el, 7.0f, 0u, 0u };
                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:psoSwBase];
                [e2 setBytes:&swa length:sizeof(swa) atIndex:0];
                [e2 setBuffer:bMid offset:0 atIndex:1];
                [e2 setBuffer:bUpTmp offset:0 atIndex:2];
                [e2 setBuffer:bDown offset:0 atIndex:3];
                [e2 dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e2 setComputePipelineState:psoSwInplace];
                [e2 setBytes:&swa length:sizeof(swa) atIndex:0];
                [e2 setBuffer:bMidAlt offset:0 atIndex:1];
                [e2 setBuffer:bUpTmp offset:0 atIndex:2];
                [e2 dispatchThreadgroups:MTLSizeMake(((n_el / 4u) + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e2 endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];
                require_or_fail(cb2.status == MTLCommandBufferStatusCompleted, "test7e swiglu_inplace CB failed");
                const float * s_base = static_cast<const float *>(bDown.contents);
                const float * s_inp = static_cast<const float *>(bMidAlt.contents);
                for (uint32_t i = 0u; i < n_el; ++i) {
                    require_or_fail(s_base[i] == s_inp[i], "test7e swiglu_inplace != swiglu_base");
                }
            }

            // >= 42-wave bucketRing wraparound check on nTok == 9.
            if (nTok == 9u) {
                std::vector<float> y_wrap(static_cast<size_t>(nTok) * D, 0.0f);
                for (uint32_t w = 0u; w < wrap_calls; ++w) {
                    uint32_t wus = 0u;
                    require_or_fail(mochi_q4_ep2_exec_layer_gpu(&gld, slabPtrs, 3u, elocs.data(),
                                                                nTok, static_cast<uint32_t>(pairs.size()), pairs.data(),
                                                                x_in.data(), y_wrap.data(), &wus) == 0,
                                    "test7e wraparound exec_layer_gpu failed");
                    require_or_fail(std::memcmp(y_wrap.data(), y_unfused.data(), y_wrap.size() * sizeof(float)) == 0,
                                    "test7e bucketRing wraparound mismatch");
                }
            }

            // 3) Phase 6b mochi_q4_ep2_exec_layer_gpu_raw across all 4 wire combinations.
            {
                auto run_direct_decoded_ref = [&](id<MTLBuffer> bx_dec, id<MTLBuffer> out_q8_buf, id<MTLBuffer> out_f16_buf) {
                    *static_cast<uint32_t *>(bStatus.contents) = 0u;
                    id<MTLCommandBuffer> cbr = [q commandBuffer];
                    id<MTLComputeCommandEncoder> encr = [cbr computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    [encr setComputePipelineState:psoGuSw];
                    [encr setBytes:&gu_args length:sizeof(gu_args) atIndex:0];
                    [encr setBuffer:slabBufs[0] offset:0 atIndex:1];
                    [encr setBuffer:bx_dec offset:0 atIndex:2];
                    [encr setBuffer:bTbl offset:0 atIndex:3];
                    [encr setBuffer:bMid offset:0 atIndex:4];
                    [encr setBytes:elocs.data() length:sizeof(MochiQ4ExpLoc) * E atIndex:5];
                    [encr setBuffer:slabBufs[1] offset:0 atIndex:6];
                    for (int si = 0; si < MOCHI_Q4_WS_T1_BUFS; ++si) {
                        [encr setBuffer:slabBufs[0] offset:0 atIndex:static_cast<NSUInteger>(7 + si)];
                    }
                    [encr setBuffer:slabBufs[2] offset:0 atIndex:23];
                    [encr dispatchThreadgroups:MTLSizeMake((F + 7u) / 8u, tbl.n_unique, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    id<MTLResource> rm[1] = { bMid };
                    [encr memoryBarrierWithResources:rm count:1];
                    void * t1_null_r[MOCHI_Q4_WS_T1_BUFS]{};
                    require_or_fail(mochi_q4_ws_encode_table(
                        (__bridge void *)encr, 12, &dn_args,
                        slabPtrs[0], 0, (__bridge void *)bMid, 0, &tbl,
                        (__bridge void *)bDown, 0, locs_down.data(), slabPtrs[1], slabPtrs[2], t1_null_r, 0) == 1,
                        "test7e raw ref down encode failed");
                    id<MTLResource> rd[1] = { bDown };
                    [encr memoryBarrierWithResources:rd count:1];
                    [encr setComputePipelineState:psoRedQ8];
                    [encr setBytes:&rargs length:sizeof(rargs) atIndex:0];
                    [encr setBuffer:bDown offset:0 atIndex:1];
                    [encr setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * nTok atIndex:2];
                    [encr setBuffer:out_q8_buf offset:0 atIndex:3];
                    [encr setBuffer:bStatus offset:0 atIndex:4];
                    [encr dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [encr setComputePipelineState:psoRedF16];
                    [encr setBytes:&rargs length:sizeof(rargs) atIndex:0];
                    [encr setBuffer:bDown offset:0 atIndex:1];
                    [encr setBytes:tok_meta length:sizeof(MochiQ4EP2TokReduce) * nTok atIndex:2];
                    [encr setBuffer:out_f16_buf offset:0 atIndex:3];
                    [encr setBuffer:bStatus offset:0 atIndex:4];
                    [encr dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, nTok, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [encr endEncoding];
                    [cbr commit];
                    [cbr waitUntilCompleted];
                    require_or_fail(cbr.status == MTLCommandBufferStatusCompleted &&
                                    *static_cast<const uint32_t *>(bStatus.contents) == 0u,
                                    "test7e raw ref CB failed");
                };

                run_direct_decoded_ref(bXDecF16, bYQ8, bYF16);
                run_direct_decoded_ref(bXDecQ8, bYQ8Pack, bYF16Pack);

                std::vector<float> y_unfused_f16in(static_cast<size_t>(nTok) * D, 0.0f);
                std::vector<float> y_unfused_q8in(static_cast<size_t>(nTok) * D, 0.0f);
                uint32_t tmp_us = 0u;
                require_or_fail(mochi_q4_ep2_exec_layer_gpu(&gld, slabPtrs, 3u, elocs.data(),
                                                            nTok, static_cast<uint32_t>(pairs.size()), pairs.data(),
                                                            x_f16_cpu.data(), y_unfused_f16in.data(), &tmp_us) == 0,
                                "test7e unfused f16in ref failed");
                require_or_fail(mochi_q4_ep2_exec_layer_gpu(&gld, slabPtrs, 3u, elocs.data(),
                                                            nTok, static_cast<uint32_t>(pairs.size()), pairs.data(),
                                                            x_q8_cpu.data(), y_unfused_q8in.data(), &tmp_us) == 0,
                                "test7e unfused q8in ref failed");

                const uint32_t combos[4][2] = {
                    { MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16 },
                    { MOCHI_Q4_EP2_FMT_Q8,   MOCHI_Q4_EP2_FMT_Q8   },
                    { MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_Q8   },
                    { MOCHI_Q4_EP2_FMT_Q8,   MOCHI_Q4_EP2_FMT_FP16 },
                };
                for (int ci = 0; ci < 4; ++ci) {
                    const uint32_t af = combos[ci][0];
                    const uint32_t of = combos[ci][1];
                    const size_t xrow = (af == MOCHI_Q4_EP2_FMT_FP16) ? f16RowBytes : q8ActRowBytes;
                    const size_t yrow = (of == MOCHI_Q4_EP2_FMT_FP16) ? f16RowBytes : q8RowBytes;
                    const void * xp = (af == MOCHI_Q4_EP2_FMT_FP16) ? bXRawF16.contents : bXRawQ8.contents;
                    std::vector<uint8_t> yout(static_cast<size_t>(nTok) * yrow, 0xAAu);
                    uint32_t rus = 0u;
                    const auto rt0 = std::chrono::steady_clock::now();
                    const int32_t rrc = mochi_q4_ep2_exec_layer_gpu_raw(
                        &gld, slabPtrs, 3u, elocs.data(),
                        nTok, static_cast<uint32_t>(pairs.size()), pairs.data(),
                        af, of, xp, static_cast<size_t>(nTok) * xrow,
                        yout.data(), yout.size(), &rus);
                    const auto rt1 = std::chrono::steady_clock::now();
                    require_or_fail(rrc == 0, "test7e exec_layer_gpu_raw failed");
                    if (nTok == 9u && ci == 0) bench_raw_f16_gpu_us = rus;
                    if (nTok == 9u && ci == 1) {
                        bench_raw_q8_gpu_us = rus;
                        bench_raw_q8_wall_us = std::chrono::duration<double, std::micro>(rt1 - rt0).count();
                    }

                    const uint8_t * exp_bytes = (af == MOCHI_Q4_EP2_FMT_FP16)
                        ? static_cast<const uint8_t *>((of == MOCHI_Q4_EP2_FMT_FP16) ? bYF16.contents : bYQ8.contents)
                        : static_cast<const uint8_t *>((of == MOCHI_Q4_EP2_FMT_FP16) ? bYF16Pack.contents : bYQ8Pack.contents);
                    require_or_fail(std::memcmp(yout.data(), exp_bytes, yout.size()) == 0,
                                    "test7e exec_layer_gpu_raw != direct test7e pipeline");
                    if (nTok >= 4u) {
                        for (size_t i = 0u; i < yrow; ++i) {
                            require_or_fail(yout[yrow + i] == 0u, "test7e raw zero-pair tok 1 non-zero");
                        }
                    }

                    const std::vector<float> & yref = (af == MOCHI_Q4_EP2_FMT_FP16) ? y_unfused_f16in : y_unfused_q8in;
                    float mr = 1.0f, me = 0.0f;
                    for (uint32_t t = 0u; t < nTok; ++t) {
                        std::vector<float> dec(D, 0.0f);
                        if (of == MOCHI_Q4_EP2_FMT_Q8) {
                            e2e_unpack_q8_0(yout.data() + static_cast<size_t>(t) * yrow, D, dec.data());
                        } else {
                            for (uint32_t i = 0u; i < D; ++i) {
                                uint16_t h = 0u;
                                std::memcpy(&h, yout.data() + static_cast<size_t>(t) * yrow + static_cast<size_t>(i) * 2u, 2u);
                                dec[i] = e2e_f16_to_f32(h);
                            }
                        }
                        for (uint32_t i = 0u; i < D; ++i) {
                            const float rv = yref[static_cast<size_t>(t) * D + i];
                            mr = std::max(mr, std::fabs(rv));
                            me = std::max(me, std::fabs(dec[i] - rv));
                        }
                    }
                    const float tol = (of == MOCHI_Q4_EP2_FMT_Q8) ? (0.02f * mr + 1e-2f) : (2e-3f * mr + 1e-2f);
                    require_or_fail(me <= tol, "test7e exec_layer_gpu_raw diverged from unfused baseline");
                }
            }
        }

        // Fail-closed IEEE NaN/Inf/overflow/invalid-arg checks (immune to fast math).
        auto run_flag_check = [&](void (^encode_fn)(id<MTLComputeCommandEncoder> enc), const char * msg) {
            *static_cast<uint32_t *>(bStatus.contents) = 0u;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require_or_fail(cb.status == MTLCommandBufferStatusCompleted &&
                            *static_cast<const uint32_t *>(bStatus.contents) == 1u, msg);
        };

        // 1) decode_act FP16 +Inf / NaN.
        const uint16_t bad_f16[2] = { 0x7C00u, 0x7E00u };
        for (int bi = 0; bi < 2; ++bi) {
            std::memset(bXRawF16.contents, 0, f16RowBytes);
            std::memcpy(static_cast<uint8_t *>(bXRawF16.contents) + 14u, &bad_f16[bi], 2u);
            TestEP2DecodeArgs da = { 1u, D, 0u, 0u };
            run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoDecode];
                [enc setBytes:&da length:sizeof(da) atIndex:0];
                [enc setBuffer:bXRawF16 offset:0 atIndex:1];
                [enc setBuffer:bXDecF16 offset:0 atIndex:2];
                [enc setBuffer:bStatus offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(D / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }, "test7e decode_act FP16 NaN/Inf did not set status_flag");
        }
        // 2) decode_act Q8_ACT NaN scale.
        {
            std::memset(bXRawQ8.contents, 0, q8ActRowBytes);
            const uint32_t qnan = 0x7FC00000u;
            std::memcpy(static_cast<uint8_t *>(bXRawQ8.contents) + D, &qnan, 4u);
            TestEP2DecodeArgs da = { 1u, D, 1u, 0u };
            run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:psoDecode];
                [enc setBytes:&da length:sizeof(da) atIndex:0];
                [enc setBuffer:bXRawQ8 offset:0 atIndex:1];
                [enc setBuffer:bXDecQ8 offset:0 atIndex:2];
                [enc setBuffer:bStatus offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(D / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }, "test7e decode_act Q8 NaN scale did not set status_flag");
        }
        // 3) reduce_q8_0 / reduce_f16 / pack_q8_0_f32 / pack_f16_f32 NaN + FP16 overflow + accum=1.
        std::memset(bDown.contents, 0, static_cast<size_t>(D) * sizeof(float));
        static_cast<float *>(bDown.contents)[7] = std::numeric_limits<float>::quiet_NaN();
        MochiQ4EP2TokReduce tm1{};
        tm1.count = 1u;
        tm1.weights[0] = 1.0f;
        MochiQ4EP2ReduceArgs ra_bad = { 1u, 1u, D, 0u };
        run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoRedQ8];
            [enc setBytes:&ra_bad length:sizeof(ra_bad) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:&tm1 length:sizeof(tm1) atIndex:2];
            [enc setBuffer:bYQ8 offset:0 atIndex:3];
            [enc setBuffer:bStatus offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }, "test7e reduce_q8_0 NaN did not set status_flag");
        run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoRedF16];
            [enc setBytes:&ra_bad length:sizeof(ra_bad) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:&tm1 length:sizeof(tm1) atIndex:2];
            [enc setBuffer:bYF16 offset:0 atIndex:3];
            [enc setBuffer:bStatus offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }, "test7e reduce_f16 NaN did not set status_flag");
        static_cast<float *>(bDown.contents)[7] = 70000.0f;
        run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoRedF16];
            [enc setBytes:&ra_bad length:sizeof(ra_bad) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:&tm1 length:sizeof(tm1) atIndex:2];
            [enc setBuffer:bYF16 offset:0 atIndex:3];
            [enc setBuffer:bStatus offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }, "test7e reduce_f16 overflow did not set status_flag");
        MochiQ4EP2ReduceArgs ra_acc1 = { 1u, 1u, D, 1u };
        run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoRedQ8];
            [enc setBytes:&ra_acc1 length:sizeof(ra_acc1) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBytes:&tm1 length:sizeof(tm1) atIndex:2];
            [enc setBuffer:bYQ8 offset:0 atIndex:3];
            [enc setBuffer:bStatus offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }, "test7e reduce_q8_0 accum=1 did not fail closed");
        static_cast<float *>(bDown.contents)[7] = std::numeric_limits<float>::quiet_NaN();
        TestEP2PackArgs pa1 = { 1u, D, 0u, 0u };
        run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoPackQ8];
            [enc setBytes:&pa1 length:sizeof(pa1) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBuffer:bYQ8Pack offset:0 atIndex:2];
            [enc setBuffer:bStatus offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }, "test7e pack_q8_0_f32 NaN did not set status_flag");
        static_cast<float *>(bDown.contents)[7] = 70000.0f;
        run_flag_check(^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoPackF16];
            [enc setBytes:&pa1 length:sizeof(pa1) atIndex:0];
            [enc setBuffer:bDown offset:0 atIndex:1];
            [enc setBuffer:bYF16Pack offset:0 atIndex:2];
            [enc setBuffer:bStatus offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(D / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }, "test7e pack_f16_f32 overflow did not set status_flag");

        // 4) gu_swiglu_f32 invalid buf_id=99 must leave sentinel untouched (no default: fallback).
        {
            float * mp = static_cast<float *>(bMid.contents);
            for (uint32_t i = 0u; i < F; ++i) mp[i] = 12345.0f;
            MochiQ4WSBucketTable badTbl{};
            badTbl.n_unique = 1u;
            badTbl.buckets[0].expert_id = 0;
            badTbl.buckets[0].count = 1u;
            badTbl.buckets[0].pairs[0] = 0u;
            std::memcpy(bTbl.contents, &badTbl, sizeof(badTbl));
            MochiQ4ExpLoc badLoc = { 0u, 99u };
            TestEP2GuArgs ga{};
            ga.ws.ne00 = static_cast<int32_t>(D);
            ga.ws.ne01 = static_cast<int32_t>(F);
            ga.ws.ne02 = 1;
            ga.ws.nb01 = static_cast<uint64_t>(n_ib_iq) * sizeof(TestBlockIQ4XS);
            ga.ws.nb02 = gateBytes;
            ga.ws.ne11 = 1;
            ga.ws.nb11 = static_cast<uint64_t>(D) * sizeof(float);
            ga.ws.nb12 = static_cast<uint64_t>(D) * sizeof(float);
            ga.ws.ne20 = 1;
            ga.ws.ne21 = 1;
            ga.ws.nb21 = 4u;
            ga.ws.dst_nb1 = static_cast<uint64_t>(F) * sizeof(float);
            ga.ws.dst_nb2 = ga.ws.dst_nb1;
            ga.gate_off = gateOff;
            ga.up_off = upOff;
            ga.clamp_f32 = 0.0f;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoGuSw];
            [enc setBytes:&ga length:sizeof(ga) atIndex:0];
            [enc setBuffer:slabBufs[0] offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBuffer:bTbl offset:0 atIndex:3];
            [enc setBuffer:bMid offset:0 atIndex:4];
            [enc setBytes:&badLoc length:sizeof(badLoc) atIndex:5];
            [enc setBuffer:slabBufs[1] offset:0 atIndex:6];
            for (int si = 0; si < MOCHI_Q4_WS_T1_BUFS; ++si) {
                [enc setBuffer:slabBufs[0] offset:0 atIndex:static_cast<NSUInteger>(7 + si)];
            }
            [enc setBuffer:slabBufs[2] offset:0 atIndex:23];
            [enc dispatchThreadgroups:MTLSizeMake((F + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require_or_fail(cb.status == MTLCommandBufferStatusCompleted, "test7e bad buf_id CB failed");
            for (uint32_t i = 0u; i < F; ++i) {
                require_or_fail(mp[i] == 12345.0f, "test7e gu_swiglu invalid buf_id wrote dst");
            }
        }

        // 5) Multi-wave tile path (n_tok=2, n_pairs=20 on tok 0 -> 2 waves 16+4, B4, reduce_vec4 accum=1, pack_*_f32).
        {
            const uint32_t mwTok = 2u;
            std::vector<MochiQ4EP2Pair> mwPairs;
            float mwWsum = 0.0f;
            for (uint32_t p = 0u; p < 20u; ++p) {
                const int32_t eid = (p == 19u) ? static_cast<int32_t>(E - 1u) : static_cast<int32_t>((p * 3u) % E_POOL);
                const float w = 0.02f + 0.003f * static_cast<float>(p);
                mwWsum += w;
                mwPairs.push_back({ 0u, static_cast<int16_t>(eid), w });
            }
            for (auto & pr : mwPairs) pr.weight /= mwWsum;

            std::vector<float> x_mw(static_cast<size_t>(mwTok) * D, 0.0f);
            for (size_t i = 0u; i < x_mw.size(); ++i) x_mw[i] = rand_signed() * 0.05f;
            std::vector<uint8_t> x_mw_f16(static_cast<size_t>(mwTok) * f16RowBytes, 0u);
            std::vector<uint8_t> x_mw_q8(static_cast<size_t>(mwTok) * q8ActRowBytes, 0u);
            std::vector<float> x_mw_f16_cpu(static_cast<size_t>(mwTok) * D, 0.0f);
            std::vector<float> x_mw_q8_cpu(static_cast<size_t>(mwTok) * D, 0.0f);
            for (uint32_t t = 0u; t < mwTok; ++t) {
                const float * row = x_mw.data() + static_cast<size_t>(t) * D;
                for (uint32_t i = 0u; i < D; ++i) {
                    const uint16_t h = e2e_f32_to_f16(row[i]);
                    std::memcpy(x_mw_f16.data() + static_cast<size_t>(t) * f16RowBytes + static_cast<size_t>(i) * 2u, &h, 2u);
                    x_mw_f16_cpu[static_cast<size_t>(t) * D + i] = e2e_f16_to_f32(h);
                }
                e2e_pack_q8_256(row, D, x_mw_q8.data() + static_cast<size_t>(t) * q8ActRowBytes);
                e2e_unpack_q8_256_ref(x_mw_q8.data() + static_cast<size_t>(t) * q8ActRowBytes, D,
                                      x_mw_q8_cpu.data() + static_cast<size_t>(t) * D);
            }

            MochiQ4EP2LayerDesc mwLd = { D, F, E, gateOff, upOff, downOff, gateBytes, upBytes, downBytes, 7.0f };
            std::vector<float> y_mw_ref_f16(static_cast<size_t>(mwTok) * D, 0.0f);
            std::vector<float> y_mw_ref_q8(static_cast<size_t>(mwTok) * D, 0.0f);
            uint32_t mw_us = 0u;
            require_or_fail(mochi_q4_ep2_exec_layer_gpu(&mwLd, slabPtrs, 3u, elocs.data(),
                                                        mwTok, static_cast<uint32_t>(mwPairs.size()), mwPairs.data(),
                                                        x_mw_f16_cpu.data(), y_mw_ref_f16.data(), &mw_us) == 0,
                            "test7e multi-wave unfused f16 ref failed");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu(&mwLd, slabPtrs, 3u, elocs.data(),
                                                        mwTok, static_cast<uint32_t>(mwPairs.size()), mwPairs.data(),
                                                        x_mw_q8_cpu.data(), y_mw_ref_q8.data(), &mw_us) == 0,
                            "test7e multi-wave unfused q8 ref failed");

            const uint32_t mwCombos[4][2] = {
                { MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16 },
                { MOCHI_Q4_EP2_FMT_Q8,   MOCHI_Q4_EP2_FMT_Q8   },
                { MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_Q8   },
                { MOCHI_Q4_EP2_FMT_Q8,   MOCHI_Q4_EP2_FMT_FP16 },
            };
            for (int ci = 0; ci < 4; ++ci) {
                const uint32_t af = mwCombos[ci][0];
                const uint32_t of = mwCombos[ci][1];
                const auto & xin = (af == MOCHI_Q4_EP2_FMT_FP16) ? x_mw_f16 : x_mw_q8;
                const auto & yref = (af == MOCHI_Q4_EP2_FMT_FP16) ? y_mw_ref_f16 : y_mw_ref_q8;
                const size_t yrow = (of == MOCHI_Q4_EP2_FMT_FP16) ? f16RowBytes : q8RowBytes;
                std::vector<uint8_t> yout(static_cast<size_t>(mwTok) * yrow, 0xAAu);
                require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(
                    &mwLd, slabPtrs, 3u, elocs.data(),
                    mwTok, static_cast<uint32_t>(mwPairs.size()), mwPairs.data(),
                    af, of, xin.data(), xin.size(), yout.data(), yout.size(), &mw_us) == 0,
                    "test7e multi-wave exec_layer_gpu_raw failed");
                for (size_t i = 0u; i < yrow; ++i) {
                    require_or_fail(yout[yrow + i] == 0u, "test7e multi-wave zero-pair tok 1 non-zero");
                }
                float mr = 1.0f, me = 0.0f;
                for (uint32_t t = 0u; t < mwTok; ++t) {
                    std::vector<float> dec(D, 0.0f);
                    if (of == MOCHI_Q4_EP2_FMT_Q8) {
                        e2e_unpack_q8_0(yout.data() + static_cast<size_t>(t) * yrow, D, dec.data());
                    } else {
                        for (uint32_t i = 0u; i < D; ++i) {
                            uint16_t h = 0u;
                            std::memcpy(&h, yout.data() + static_cast<size_t>(t) * yrow + static_cast<size_t>(i) * 2u, 2u);
                            dec[i] = e2e_f16_to_f32(h);
                        }
                    }
                    for (uint32_t i = 0u; i < D; ++i) {
                        const float rv = yref[static_cast<size_t>(t) * D + i];
                        mr = std::max(mr, std::fabs(rv));
                        me = std::max(me, std::fabs(dec[i] - rv));
                    }
                }
                const float tol = (of == MOCHI_Q4_EP2_FMT_Q8) ? (0.02f * mr + 1e-2f) : (2e-3f * mr + 1e-2f);
                require_or_fail(me <= tol, "test7e multi-wave raw diverged from unfused ref");
            }
        }

        // 6) Cross-tile path (n_tok=17: tile 0=16, tile 1=1 with zero-pair interior rows 1..14).
        {
            const uint32_t ctTok = 17u;
            std::vector<MochiQ4EP2Pair> ctPairs = {
                { 0u, 0, 0.6f }, { 0u, 1, 0.4f },
                { 15u, 2, 0.5f }, { 15u, 3, 0.5f },
                { 16u, 4, 0.3f }, { 16u, 5, 0.3f }, { 16u, static_cast<int16_t>(E - 1u), 0.4f },
            };
            std::vector<float> x_ct(static_cast<size_t>(ctTok) * D, 0.0f);
            for (size_t i = 0u; i < x_ct.size(); ++i) x_ct[i] = rand_signed() * 0.05f;
            std::vector<uint8_t> x_ct_f16(static_cast<size_t>(ctTok) * f16RowBytes, 0u);
            std::vector<uint8_t> x_ct_q8(static_cast<size_t>(ctTok) * q8ActRowBytes, 0u);
            std::vector<float> x_ct_f16_cpu(static_cast<size_t>(ctTok) * D, 0.0f);
            std::vector<float> x_ct_q8_cpu(static_cast<size_t>(ctTok) * D, 0.0f);
            for (uint32_t t = 0u; t < ctTok; ++t) {
                const float * row = x_ct.data() + static_cast<size_t>(t) * D;
                for (uint32_t i = 0u; i < D; ++i) {
                    const uint16_t h = e2e_f32_to_f16(row[i]);
                    std::memcpy(x_ct_f16.data() + static_cast<size_t>(t) * f16RowBytes + static_cast<size_t>(i) * 2u, &h, 2u);
                    x_ct_f16_cpu[static_cast<size_t>(t) * D + i] = e2e_f16_to_f32(h);
                }
                e2e_pack_q8_256(row, D, x_ct_q8.data() + static_cast<size_t>(t) * q8ActRowBytes);
                e2e_unpack_q8_256_ref(x_ct_q8.data() + static_cast<size_t>(t) * q8ActRowBytes, D,
                                      x_ct_q8_cpu.data() + static_cast<size_t>(t) * D);
            }
            MochiQ4EP2LayerDesc ctLd = { D, F, E, gateOff, upOff, downOff, gateBytes, upBytes, downBytes, 0.0f };
            for (int mode = 0; mode < 2; ++mode) {
                const uint32_t af = (mode == 0) ? MOCHI_Q4_EP2_FMT_FP16 : MOCHI_Q4_EP2_FMT_Q8;
                const uint32_t of = af;
                const auto & xin = (mode == 0) ? x_ct_f16 : x_ct_q8;
                const auto & xcpu = (mode == 0) ? x_ct_f16_cpu : x_ct_q8_cpu;
                const size_t yrow = (mode == 0) ? f16RowBytes : q8RowBytes;
                std::vector<float> yref(static_cast<size_t>(ctTok) * D, 0.0f);
                std::vector<uint8_t> yout(static_cast<size_t>(ctTok) * yrow, 0xAAu);
                uint32_t ct_us = 0u;
                require_or_fail(mochi_q4_ep2_exec_layer_gpu(&ctLd, slabPtrs, 3u, elocs.data(),
                                                            ctTok, static_cast<uint32_t>(ctPairs.size()), ctPairs.data(),
                                                            xcpu.data(), yref.data(), &ct_us) == 0,
                                "test7e cross-tile unfused ref failed");
                require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(
                    &ctLd, slabPtrs, 3u, elocs.data(),
                    ctTok, static_cast<uint32_t>(ctPairs.size()), ctPairs.data(),
                    af, of, xin.data(), xin.size(), yout.data(), yout.size(), &ct_us) == 0,
                    "test7e cross-tile raw failed");
                for (uint32_t t = 1u; t <= 14u; ++t) {
                    for (size_t i = 0u; i < yrow; ++i) {
                        require_or_fail(yout[static_cast<size_t>(t) * yrow + i] == 0u,
                                        "test7e cross-tile zero-pair row non-zero");
                    }
                }
                float mr = 1.0f, me = 0.0f;
                for (uint32_t t = 0u; t < ctTok; ++t) {
                    std::vector<float> dec(D, 0.0f);
                    if (mode == 1) {
                        e2e_unpack_q8_0(yout.data() + static_cast<size_t>(t) * yrow, D, dec.data());
                    } else {
                        for (uint32_t i = 0u; i < D; ++i) {
                            uint16_t h = 0u;
                            std::memcpy(&h, yout.data() + static_cast<size_t>(t) * yrow + static_cast<size_t>(i) * 2u, 2u);
                            dec[i] = e2e_f16_to_f32(h);
                        }
                    }
                    for (uint32_t i = 0u; i < D; ++i) {
                        const float rv = yref[static_cast<size_t>(t) * D + i];
                        mr = std::max(mr, std::fabs(rv));
                        me = std::max(me, std::fabs(dec[i] - rv));
                    }
                }
                const float tol = (mode == 1) ? (0.02f * mr + 1e-2f) : (2e-3f * mr + 1e-2f);
                require_or_fail(me <= tol, "test7e cross-tile raw diverged from unfused ref");
            }
        }

        // 7) Fail-closed rejections and n_pairs == 0 check for mochi_q4_ep2_exec_layer_gpu_raw.
        {
            MochiQ4EP2LayerDesc okLd = { D, F, E, gateOff, upOff, downOff, gateBytes, upBytes, downBytes, 0.0f };
            MochiQ4EP2Pair onePr = { 0u, 0, 1.0f };
            std::vector<uint8_t> xf16_1(f16RowBytes, 0u);
            std::vector<uint8_t> xq8_1(q8ActRowBytes, 0u);
            std::vector<uint8_t> yf16_1(f16RowBytes, 0xAAu);
            std::vector<uint8_t> yq8_1(q8RowBytes, 0xAAu);
            uint32_t dummy_us = 0u;

            // Q4_ACT / Q4_OUT must return -EINVAL.
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            2u, MOCHI_Q4_EP2_FMT_FP16, xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject act_fmt=2");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, 2u, xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject out_fmt=2");
            // Truncated / oversized x_raw_bytes and truncated y_raw_cap.
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size() - 1u,
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject truncated x_raw_bytes");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size() + 1u,
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject oversized x_raw_bytes");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size() - 1u, &dummy_us) == -EINVAL,
                            "test7e raw did not reject truncated y_raw_cap");
            // Injected FP16 +Inf / qNaN and Q8_ACT qNaN scale must return -EINVAL without overwriting output.
            for (int bi = 0; bi < 2; ++bi) {
                std::fill(xf16_1.begin(), xf16_1.end(), 0u);
                std::fill(yf16_1.begin(), yf16_1.end(), 0xAAu);
                std::memcpy(xf16_1.data() + 14u, &bad_f16[bi], 2u);
                require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                                MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                                xf16_1.data(), xf16_1.size(),
                                                                yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                                "test7e raw did not reject FP16 NaN/Inf");
                for (uint8_t bv : yf16_1) {
                    require_or_fail(bv == 0xAAu, "test7e raw wrote y_raw_out on FP16 NaN/Inf");
                }
            }
            {
                std::fill(xq8_1.begin(), xq8_1.end(), 0u);
                std::fill(yq8_1.begin(), yq8_1.end(), 0xAAu);
                const uint32_t qnan = 0x7FC00000u;
                std::memcpy(xq8_1.data() + D, &qnan, 4u);
                require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                                MOCHI_Q4_EP2_FMT_Q8, MOCHI_Q4_EP2_FMT_Q8,
                                                                xq8_1.data(), xq8_1.size(),
                                                                yq8_1.data(), yq8_1.size(), &dummy_us) == -EINVAL,
                                "test7e raw did not reject Q8_ACT NaN scale");
                for (uint8_t bv : yq8_1) {
                    require_or_fail(bv == 0xAAu, "test7e raw wrote y_raw_out on Q8_ACT NaN scale");
                }
            }
            // Misaligned gate_off / up_off / down_off / base.byte_off and out-of-bounds slab extent.
            std::fill(xf16_1.begin(), xf16_1.end(), 0u);
            MochiQ4EP2LayerDesc badGate = okLd; badGate.gate_off += 2u;
            MochiQ4EP2LayerDesc badUp = okLd; badUp.up_off += 2u;
            MochiQ4EP2LayerDesc badDown = okLd; badDown.down_off += 4u;
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&badGate, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject misaligned gate_off");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&badUp, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject misaligned up_off");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&badDown, slabPtrs, 3u, elocs.data(), 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject misaligned down_off");
            MochiQ4ExpLoc badAlignLoc = { 2u, 0u };
            MochiQ4ExpLoc badOobLoc = { static_cast<uint32_t>(slabBufs[0].length - 16u), 0u };
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, &badAlignLoc, 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject misaligned base.byte_off");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, &badOobLoc, 1u, 1u, &onePr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == -EINVAL,
                            "test7e raw did not reject out-of-bounds slab extent");
            // n_pairs == 0 must return 0 and zero y_raw_out.
            std::fill(yf16_1.begin(), yf16_1.end(), 0xAAu);
            std::fill(yq8_1.begin(), yq8_1.end(), 0xAAu);
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 0u, nullptr,
                                                            MOCHI_Q4_EP2_FMT_FP16, MOCHI_Q4_EP2_FMT_FP16,
                                                            xf16_1.data(), xf16_1.size(),
                                                            yf16_1.data(), yf16_1.size(), &dummy_us) == 0,
                            "test7e raw n_pairs=0 FP16 failed");
            require_or_fail(mochi_q4_ep2_exec_layer_gpu_raw(&okLd, slabPtrs, 3u, elocs.data(), 1u, 0u, nullptr,
                                                            MOCHI_Q4_EP2_FMT_Q8, MOCHI_Q4_EP2_FMT_Q8,
                                                            xq8_1.data(), xq8_1.size(),
                                                            yq8_1.data(), yq8_1.size(), &dummy_us) == 0,
                            "test7e raw n_pairs=0 Q8 failed");
            for (uint8_t bv : yf16_1) require_or_fail(bv == 0u, "test7e raw n_pairs=0 FP16 not zero");
            for (uint8_t bv : yq8_1) require_or_fail(bv == 0u, "test7e raw n_pairs=0 Q8 not zero");
        }
    }

    const std::string hw = e2e_hw_machine();
    std::fprintf(stderr,
                 "TEST7E_BENCH_JSON={\"d_model\":2048,\"d_ff\":512,\"n_tok\":9,\"gpu_us\":%u,\"raw_f16_gpu_us\":%u,\"raw_q8_gpu_us\":%u,\"raw_q8_wall_us\":%.1f,\"fused_gpu_us\":%.1f,\"wall_us\":%.1f,\"wrap_calls\":%u,\"max_cpu_err\":%.6f,\"max_fused_err\":%.6f,\"hw_machine\":\"%s\"}\n",
                 bench_gpu_us, bench_raw_f16_gpu_us, bench_raw_q8_gpu_us, bench_raw_q8_wall_us, bench_fused_gpu_us, bench_wall_us, wrap_calls, worst_abs_err, worst_fused_err, hw.c_str());
    std::fprintf(stderr,
                 "test7e ep2_7e_scale_ok=1 ep2_7e_fused_ok=1 ep2_7e_nan_guard_ok=1 ep2_7e_wrap_ok=1 ep2_7e_raw_ok=1\n");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4exp-fixture.gguf> [ws_q4_gemm.metallib]\n", argv[0]);
        return 2;
    }
    const char * gguf_path = argv[1];
    const char * ws_metallib_path = (argc >= 3 && argv[2] && argv[2][0] != '\0') ? argv[2] : nullptr;
    const char * prompt = "hello world test code math Mochi";
    const std::string sys_prompt =
        "You are Mochi running locally on Apple Silicon Metal with native block 40 MTP speculative decoding. "
        "Keep every output exact, deterministic when temperature is zero, and verify multi-turn KV state persistence "
        "across turns and across disk reloads cleanly without drift or corruption.";

    // Test 1: Exact non-speculative reference (MTLIO_DIRECT=0, NO_MTP=1).
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "1", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "0", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    std::fprintf(stderr, "\n=== TEST 1: Reference exact non-speculative ===\n");
    MochiDS4Stats st1{};
    MochiDS4Session * s1 = ds4_open(gguf_path, 512, 8, &st1);
    require_or_fail(s1 != nullptr, "test1 ds4_open failed");
    require_or_fail(ds4_set_thinking(s1, 0) == 0, "test1 set_thinking failed");
    require_or_fail(ds4_set_sampling(s1, 0.95f, 0.0f) == 0, "test1 set_sampling failed");
    std::string out_base;
    int32_t rc1 = ds4_chat_role(s1, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_base, &st1);
    std::fprintf(stderr, "test1 rc=%d gen=%d err=%s bytes=%zu\n", rc1, st1.generated, st1.error_name, out_base.size());
    require_or_fail(rc1 == 0 && st1.generated >= 4, "test1 expected rc=0 generated>=4");
    ds4_close(s1);

    // Test 1b: Exact non-speculative with MTLIO_DIRECT=1 (bit-exact staged mod4096=1120 batch reads + >= 0.01 GiB).
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "1", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    std::fprintf(stderr, "\n=== TEST 1b: Non-speculative MTLIO_DIRECT=1 bit-exact parity ===\n");
    MochiDS4Stats st1b{};
    MochiDS4Session * s1b = ds4_open(gguf_path, 512, 8, &st1b);
    require_or_fail(s1b != nullptr, "test1b ds4_open failed");
    require_or_fail(ds4_set_thinking(s1b, 0) == 0, "test1b set_thinking failed");
    require_or_fail(ds4_set_sampling(s1b, 0.95f, 0.0f) == 0, "test1b set_sampling failed");
    std::string out_mtlio;
    int32_t rc1b = ds4_chat_role(s1b, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_mtlio, &st1b);
    std::fprintf(stderr, "test1b rc=%d gen=%d err=%s bytes=%zu exact=%d\n",
                 rc1b, st1b.generated, st1b.error_name, out_mtlio.size(), (out_mtlio == out_base) ? 1 : 0);
    require_or_fail(rc1b == 0 && st1b.generated == st1.generated, "test1b expected rc=0 generated matching test1");
    require_or_fail(out_mtlio == out_base, "test1b MTLIO_DIRECT=1 output diverged from reference");
    ds4_close(s1b);

    // Test 1c: Tier-1.5 bounded clean mmap warm band (cache_mb=4 -> ~38 Tier-1, ~58 Tier-1.5, 32 cold MTLIO).
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "1", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_MMAP_WARM_MIB", "16", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    std::fprintf(stderr, "\n=== TEST 1c: Tier-1.5 bounded clean mmap warm band parity ===\n");
    MochiDS4Stats st1c{};
    MochiDS4Session * s1c = ds4_open(gguf_path, 512, 4, &st1c);
    require_or_fail(s1c != nullptr, "test1c ds4_open failed");
    require_or_fail(ds4_set_thinking(s1c, 0) == 0, "test1c set_thinking failed");
    require_or_fail(ds4_set_sampling(s1c, 0.95f, 0.0f) == 0, "test1c set_sampling failed");
    std::string out_t15;
    int32_t rc1c = ds4_chat_role(s1c, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_t15, &st1c);
    std::fprintf(stderr, "test1c rc=%d gen=%d err=%s bytes=%zu exact=%d phys_footprint_mib=%.2f\n",
                 rc1c, st1c.generated, st1c.error_name, out_t15.size(),
                 (out_t15 == out_base) ? 1 : 0, current_phys_footprint_mib());
    require_or_fail(rc1c == 0 && st1c.generated == st1.generated, "test1c expected rc=0 generated matching test1");
    require_or_fail(out_t15 == out_base, "test1c Tier-1.5 warm-band output diverged from reference");
    ds4_close(s1c);

    // Test 2: Native MTP Q4_K + dv64k Q4_K + LLAMA_MTP_CHAIN=1 + MTLIO_DIRECT=1 + MWL1.
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    std::fprintf(stderr, "\n=== TEST 2: Native MTP + MTLIO_DIRECT bit-exact greedy parity ===\n");
    MochiDS4Stats st2{};
    MochiDS4Session * s2 = ds4_open(gguf_path, 512, 8, &st2);
    require_or_fail(s2 != nullptr, "test2 ds4_open failed");
    require_or_fail(ds4_set_thinking(s2, 0) == 0, "test2 set_thinking failed");
    require_or_fail(ds4_set_sampling(s2, 0.95f, 0.0f) == 0, "test2 set_sampling failed");
    std::string out_mtp;
    int32_t rc2 = ds4_chat_role(s2, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_mtp, &st2);
    std::fprintf(stderr, "test2 rc=%d gen=%d err=%s bytes=%zu exact=%d\n",
                 rc2, st2.generated, st2.error_name, out_mtp.size(), (out_mtp == out_base) ? 1 : 0);
    require_or_fail(rc2 == 0 && st2.generated == st1.generated, "test2 expected rc=0 generated matching test1");
    require_or_fail(out_mtp == out_base, "test2 greedy output diverged from non-speculative reference");
    ds4_close(s2);

    // Test 3: Multi-turn + MKV1 / _mtp / _mtph disk save & reload.
    reset_e2e_env();
    const std::string fake_home = "/tmp/mochi_e2e_home";
    const std::string cache_dir = fake_home + "/Library/Caches";
    mkdir(fake_home.c_str(), 0700);
    mkdir((fake_home + "/Library").c_str(), 0700);
    mkdir(cache_dir.c_str(), 0700);
    const std::string kv_main = cache_dir + "/mochi_syskv_native.bin";
    const std::string kv_mtp = cache_dir + "/mochi_syskv_native_mtp.bin";
    const std::string kv_mtph = cache_dir + "/mochi_syskv_native_mtph.bin";
    unlink(kv_main.c_str());
    unlink(kv_mtp.c_str());
    unlink(kv_mtph.c_str());
    setenv("HOME", fake_home.c_str(), 1);
    setenv("MOCHI_FORCE_SYSKV_SPLIT", "1", 1);
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    std::fprintf(stderr, "\n=== TEST 3: Multi-turn + MKV1/_mtp/_mtph save & reload ===\n");
    MochiDS4Stats st3a{}, st3b{}, st3r{};
    MochiDS4Session * s3 = ds4_open(gguf_path, 512, 8, &st3a);
    require_or_fail(s3 != nullptr, "test3 ds4_open failed");
    require_or_fail(ds4_set_system(s3, sys_prompt.c_str(), sys_prompt.size()) == 0, "test3 set_system failed");
    require_or_fail(ds4_set_thinking(s3, 1) == 0, "test3 set_thinking(1) failed");
    require_or_fail(ds4_set_sampling(s3, 0.95f, 0.0f) == 0, "test3 set_sampling failed");
    std::string out_t1, out_t2, out_reload, out_reload0;
    int32_t rc3a = ds4_chat_role(s3, "user", 4, prompt, std::strlen(prompt), 6, 0.0f, collect_piece, &out_t1, &st3a);
    std::fprintf(stderr, "test3 t1 rc=%d gen=%d err=%s prompt_new=%d ctx=%d\n",
                 rc3a, st3a.generated, st3a.error_name, st3a.prompt_tokens, st3a.context_tokens);
    require_or_fail(rc3a == 0 && st3a.generated >= 2, "test3 turn1 failed");
    int32_t full_ctx_t1 = st3a.context_tokens;
    // Verify 1->0 thinking toggle preserves exact delta KV chain with zero wipe.
    require_or_fail(ds4_set_thinking(s3, 0) == 0, "test3 set_thinking(0) toggle failed");
    int32_t rc3b = ds4_chat_role(s3, "user", 4, "and ok yes", 10, 6, 0.0f, collect_piece, &out_t2, &st3b);
    std::fprintf(stderr, "test3 t1_ctx=%d t2_rc=%d t2_gen=%d t2_prompt_new=%d t2_ctx=%d\n",
                 full_ctx_t1, rc3b, st3b.generated, st3b.prompt_tokens, st3b.context_tokens);
    require_or_fail(rc3b == 0 && st3b.generated >= 2, "test3 turn2 failed");
    require_or_fail(st3b.prompt_tokens > 0 && st3b.prompt_tokens <= 45, "test3 turn2 did not reuse exact delta KV after 1->0 toggle (expected <= 45 new tokens)");
    ds4_close(s3);

    const long long sz_main = file_size(kv_main);
    const long long sz_mtp = file_size(kv_mtp);
    const long long sz_mtph = file_size(kv_mtph);
    std::fprintf(stderr, "test3 kv_sizes main=%lld mtp=%lld mtph=%lld\n", sz_main, sz_mtp, sz_mtph);
    require_or_fail(sz_main > 0, "test3 missing mochi_syskv_native.bin");
    require_or_fail(sz_mtp > 0, "test3 missing mochi_syskv_native_mtp.bin");
    require_or_fail(sz_mtph > 0, "test3 missing mochi_syskv_native_mtph.bin");

    MochiDS4Session * s3r = ds4_open(gguf_path, 512, 8, &st3r);
    require_or_fail(s3r != nullptr, "test3 reload ds4_open failed");
    require_or_fail(ds4_set_system(s3r, sys_prompt.c_str(), sys_prompt.size()) == 0, "test3 reload set_system failed");
    require_or_fail(ds4_set_thinking(s3r, 1) == 0, "test3 reload set_thinking(1) failed");
    require_or_fail(ds4_set_sampling(s3r, 0.95f, 0.0f) == 0, "test3 reload set_sampling failed");
    int32_t rc3r = ds4_chat_role(s3r, "user", 4, prompt, std::strlen(prompt), 6, 0.0f, collect_piece, &out_reload, &st3r);
    std::fprintf(stderr, "test3 reload rc=%d gen=%d prompt_new=%d exact=%d\n",
                 rc3r, st3r.generated, st3r.prompt_tokens, (out_reload == out_t1) ? 1 : 0);
    require_or_fail(rc3r == 0 && st3r.generated == st3a.generated, "test3 reload chat failed");
    require_or_fail(out_reload == out_t1, "test3 disk KV reload output mismatch");
    require_or_fail(st3r.prompt_tokens > 0 && st3r.prompt_tokens < st3a.prompt_tokens, "test3 reload did not skip disk-loaded system KV");
    ds4_close(s3r);

    // Verify Turn 1 effort=0 also hits disk-saved effort=1 system KV and matches a fresh effort=0 session.
    MochiDS4Stats st3r0{}, st3f0{}, st3p{};
    std::string out_fresh0;
    MochiDS4Session * s3r0 = ds4_open(gguf_path, 512, 8, &st3r0);
    require_or_fail(s3r0 != nullptr, "test3 reload0 ds4_open failed");
    require_or_fail(ds4_set_system(s3r0, sys_prompt.c_str(), sys_prompt.size()) == 0, "test3 reload0 set_system failed");
    require_or_fail(ds4_set_thinking(s3r0, 0) == 0, "test3 reload0 set_thinking(0) failed");
    require_or_fail(ds4_set_sampling(s3r0, 0.95f, 0.0f) == 0, "test3 reload0 set_sampling failed");
    int32_t rc3r0 = ds4_chat_role(s3r0, "user", 4, prompt, std::strlen(prompt), 4, 0.0f, collect_piece, &out_reload0, &st3r0);
    std::fprintf(stderr, "test3 reload0 rc=%d gen=%d prompt_new=%d t1_prompt=%d\n",
                 rc3r0, st3r0.generated, st3r0.prompt_tokens, st3a.prompt_tokens);
    require_or_fail(rc3r0 == 0 && st3r0.generated >= 2, "test3 reload0 chat failed");
    require_or_fail(st3r0.prompt_tokens > 0 && st3r0.prompt_tokens < st3a.prompt_tokens, "test3 reload0 effort=0 missed effort=1 disk system KV");

    setenv("MOCHI_NO_SYSKV", "1", 1);
    MochiDS4Session * s3f0 = ds4_open(gguf_path, 512, 8, &st3f0);
    require_or_fail(s3f0 != nullptr, "test3 fresh0 ds4_open failed");
    require_or_fail(ds4_set_system(s3f0, sys_prompt.c_str(), sys_prompt.size()) == 0, "test3 fresh0 set_system failed");
    require_or_fail(ds4_set_thinking(s3f0, 0) == 0, "test3 fresh0 set_thinking(0) failed");
    require_or_fail(ds4_set_sampling(s3f0, 0.95f, 0.0f) == 0, "test3 fresh0 set_sampling failed");
    require_or_fail(ds4_prime(s3f0, &st3p) == 0, "test3 fresh0 ds4_prime failed");
    int32_t rc3f0 = ds4_chat_role(s3f0, "user", 4, prompt, std::strlen(prompt), 4, 0.0f, collect_piece, &out_fresh0, &st3f0);
    const int r0_exact = (out_reload0 == out_fresh0) ? 1 : 0;
    std::fprintf(stderr, "test3 reload0_exact=%d fresh0_gen=%d reload0_gen=%d\n",
                 r0_exact, st3f0.generated, st3r0.generated);
    require_or_fail(rc3f0 == 0 && st3f0.generated == st3r0.generated && r0_exact == 1,
                    "test3 reload0 output diverged from fresh effort=0 reference");
    ds4_close(s3f0);

    // Separate section so intentional effort 1->2 KV reset (rolled_back=0) does not trip TEST 3's rollback guard.
    std::fprintf(stderr, "\n=== TEST 3b: Effort 1->2 exact-chain invalidation ===\n");
    require_or_fail(ds4_set_thinking(s3r0, 2) == 0, "test3b set_thinking(2) failed");
    MochiDS4Stats st3e2{};
    std::string out_e2;
    int32_t rc3e2 = ds4_chat_role(s3r0, "user", 4, "check high effort", 17, 4, 0.0f, collect_piece, &out_e2, &st3e2);
    const std::string tel3e2 = read_telemetry(s3r0);
    long long e2_chain = -1;
    require_or_fail(rc3e2 == 0 && st3e2.generated >= 2, "test3b effort12 chat failed");
    require_or_fail(json_get_i64(tel3e2, "last_kv_exact_chain", e2_chain) && e2_chain == 0,
                    "test3b effort 1->2 did not invalidate exact chain");
    std::fprintf(stderr, "test3b effort12_chain=%lld\n", e2_chain);
    ds4_close(s3r0);

    // Test 4: Sampled temp=0.72 zero-sync GPU MTP chain + lossless rejection sampling.
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    setenv("MOCHI_SEED", "12345", 1);
    std::fprintf(stderr, "\n=== TEST 4: Sampled temp=0.72 GPU MTP chain + rejection sampling ===\n");
    MochiDS4Stats st4{};
    MochiDS4Session * s4 = ds4_open(gguf_path, 512, 8, &st4);
    require_or_fail(s4 != nullptr, "test4 ds4_open failed");
    require_or_fail(ds4_set_thinking(s4, 0) == 0, "test4 set_thinking failed");
    require_or_fail(ds4_set_sampling(s4, 0.95f, 0.0f) == 0, "test4 set_sampling failed");
    std::string out_samp;
    int32_t rc4 = ds4_chat_role(s4, "user", 4, prompt, std::strlen(prompt), 8, 0.72f, collect_piece, &out_samp, &st4);
    const std::string tel4 = read_telemetry(s4);
    long long t4_chain = -1;
    require_or_fail(json_get_i64(tel4, "mtp_chain_calls", t4_chain), "test4 missing mtp_chain_calls");
    std::fprintf(stderr, "test4 rc=%d gen=%d err=%s bytes=%zu mtp_chain_calls=%lld\n",
                 rc4, st4.generated, st4.error_name, out_samp.size(), t4_chain);
    require_or_fail(rc4 == 0 && st4.generated >= 2, "test4 sampled decode failed");
    require_or_fail(t4_chain > 0, "test4 expected mtp_chain_calls > 0 at temp=0.72");
    ds4_close(s4);

    // Test 4b: Explicit MOCHI_MTP_CHAIN_STOCHASTIC=0 disables GPU chain in sampled mode.
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("MOCHI_MTP_CHAIN_STOCHASTIC", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    setenv("MOCHI_SEED", "12345", 1);
    std::fprintf(stderr, "\n=== TEST 4b: MOCHI_MTP_CHAIN_STOCHASTIC=0 fallback ===\n");
    MochiDS4Stats st4b{};
    MochiDS4Session * s4b = ds4_open(gguf_path, 512, 8, &st4b);
    require_or_fail(s4b != nullptr, "test4b ds4_open failed");
    require_or_fail(ds4_set_thinking(s4b, 0) == 0, "test4b set_thinking failed");
    require_or_fail(ds4_set_sampling(s4b, 0.95f, 0.0f) == 0, "test4b set_sampling failed");
    std::string out_samp4b;
    int32_t rc4b = ds4_chat_role(s4b, "user", 4, prompt, std::strlen(prompt), 8, 0.72f, collect_piece, &out_samp4b, &st4b);
    const std::string tel4b = read_telemetry(s4b);
    long long t4b_chain = -1;
    require_or_fail(json_get_i64(tel4b, "mtp_chain_calls", t4b_chain), "test4b missing mtp_chain_calls");
    std::fprintf(stderr, "test4b rc=%d gen=%d mtp_chain_calls=%lld\n", rc4b, st4b.generated, t4b_chain);
    require_or_fail(rc4b == 0 && st4b.generated >= 2 && t4b_chain == 0, "test4b expected mtp_chain_calls == 0");
    ds4_close(s4b);

    // Test 4c: Explicit "0" env flags keep MTP/suffix/syskv enabled.
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("MOCHI_NO_DSPARK", "0", 1);
    setenv("MOCHI_Q4_NO_DSPARK", "0", 1);
    setenv("MOCHI_NO_SYSKV", "0", 1);
    setenv("MOCHI_NO_SUFFIX", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    std::fprintf(stderr, "\n=== TEST 4c: Explicit '0' env flags stay enabled ===\n");
    MochiDS4Stats st4c{};
    MochiDS4Session * s4c = ds4_open(gguf_path, 512, 8, &st4c);
    require_or_fail(s4c != nullptr, "test4c ds4_open failed");
    const std::string tel4c = read_telemetry(s4c);
    long long t4c_mtp = -1;
    require_or_fail(json_get_i64(tel4c, "mtp_enabled", t4c_mtp) && t4c_mtp == 1,
                    "test4c explicit '0' flags wrongly disabled MTP");
    std::fprintf(stderr, "test4c mtp_enabled=%lld\n", t4c_mtp);
    ds4_close(s4c);

    // Test 5: Opt-in SV_CAP=1 ios_zero_slot smoke sanity (default remains exact lossless -1).
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("LLAMA_MOE_SPEC_VERIFY_COLD_CAP", "1", 1);
    setenv("LLAMA_MOE_EXACT_EDGE", "0", 1);
    std::fprintf(stderr, "\n=== TEST 5: Opt-in SV_CAP=1 ios_zero_slot smoke ===\n");
    MochiDS4Stats st5{};
    MochiDS4Session * s5 = ds4_open(gguf_path, 512, 8, &st5);
    require_or_fail(s5 != nullptr, "test5 ds4_open failed");
    require_or_fail(ds4_set_thinking(s5, 0) == 0, "test5 set_thinking failed");
    require_or_fail(ds4_set_sampling(s5, 0.95f, 0.0f) == 0, "test5 set_sampling failed");
    std::string out_sv;
    int32_t rc5 = ds4_chat_role(s5, "user", 4, prompt, std::strlen(prompt), 6, 0.0f, collect_piece, &out_sv, &st5);
    std::fprintf(stderr, "test5 rc=%d gen=%d err=%s bytes=%zu\n", rc5, st5.generated, st5.error_name, out_sv.size());
    require_or_fail(rc5 == 0 && st5.generated >= 2, "test5 opt-in SV_CAP failed");
    ds4_close(s5);

    // Test 6: WS-GEMM metallib init, direct GPU IQ4_XS + Q4_K parity, fail-closed checks, and telemetry JSON.
    reset_e2e_env();
    require_or_fail(ws_metallib_path != nullptr, "test6 requires ws_q4_gemm.metallib path as argv[2]");
    setenv("MOCHI_WS_METALLIB_PATH", ws_metallib_path, 1);
    setenv("MOCHI_Q4_WS_GEMM", "1", 1);
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    std::fprintf(stderr, "\n=== TEST 6: WS-GEMM direct GPU parity + defaults + telemetry JSON ===\n");
    mochi_mtlio_drain_prefetch();
    MochiDS4Stats st6{};
    MochiDS4Session * s6 = ds4_open(gguf_path, 512, 8, &st6);
    require_or_fail(s6 != nullptr, "test6 ds4_open failed");
    require_or_fail(ds4_set_thinking(s6, 0) == 0, "test6 set_thinking failed");
    require_or_fail(ds4_set_sampling(s6, 0.95f, 0.0f) == 0, "test6 set_sampling failed");
    std::string out_ws;
    int32_t rc6 = ds4_chat_role(s6, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_ws, &st6);
    require_or_fail(rc6 == 0 && st6.generated == st1.generated && out_ws == out_base,
                    "test6 WS-GEMM session output diverged from reference");
    test_q4_ws_direct_gpu_parity();
    const std::string tel6 = read_telemetry(s6);
    long long t6_ws_ready = -1, t6_ring = -1, t6_ub = -1, t6_disp = -1;
    require_or_fail(json_get_i64(tel6, "ws_gemm_ready", t6_ws_ready) && t6_ws_ready == 1, "test6 ws_gemm_ready != 1");
    require_or_fail(json_get_i64(tel6, "ring_mib", t6_ring) && t6_ring == 4, "test6 ring_mib != 4");
    require_or_fail(json_get_i64(tel6, "n_ubatch", t6_ub) && t6_ub == 256, "test6 n_ubatch != 256");
    require_or_fail(json_get_i64(tel6, "ws_dispatches", t6_disp) && t6_disp >= 2, "test6 ws_dispatches < 2");
    for (const char * k : {"phys_footprint_mib", "thermal_state", "avail_jetsam_mib", "mtlio_direct_gib",
                           "cache_hits", "cache_misses", "mmap_warm_hits", "hw_machine", "gpu_max_tg_threads"}) {
        require_or_fail(tel6.find(std::string("\"") + k + "\":") != std::string::npos, "test6 telemetry missing key");
    }
    std::fprintf(stderr, "test6 ws_ready=%lld ring_mib=%lld ubatch=%lld exact=%d\n",
                 t6_ws_ready, t6_ring, t6_ub, (out_ws == out_base) ? 1 : 0);
    std::fprintf(stderr, "TEST6_TELEMETRY_JSON=%s\n", tel6.c_str());

    const std::string gguf_s(gguf_path);
    const size_t sl_fix = gguf_s.find_last_of('/');
    const std::string fix_dir = (sl_fix == std::string::npos) ? "." : gguf_s.substr(0, sl_fix);
    MochiMTLIOQwen4BenchResult qr{};
    const int32_t qrc = mochi_mtlio_bench_qwen4_io(fix_dir.c_str(), 8U, 4U, &qr);
    require_or_fail(qrc == 0 && qr.ok == 1 && qr.experts_done == 8U, "test6 mochi_mtlio_bench_qwen4_io failed");
    std::fprintf(stderr, "test6 qwen4_bench_ok=1 split_mbps_x10=%u contig_mbps_x10=%u\n", qr.split_mbps_x10, qr.contig_mbps_x10);
    require_or_fail(file_size(gguf_s) >= 1048576LL, "test6 fixture < 1 MiB for MTLIO test");
    const uint64_t pf_offs[2] = {0ULL, 131072ULL};
    const size_t pf_lens[2] = {4096U, 4096U};
    const int32_t pf_issued = mochi_mtlio_prefetch_async(gguf_path, pf_offs, pf_lens, 2);
    require_or_fail(pf_issued == 2, "test6 expected mochi_mtlio_prefetch_async == 2");
    require_or_fail(mochi_mtlio_configure_ring_ex(4U, 2U, 1024U * 1024U) == -3,
                    "test6 expected configure_ring_ex == -3 while prefetch live");

    const char * b_paths[4] = {gguf_path, gguf_path, gguf_path, gguf_path};
    const uint64_t b_offs[4] = {262144ULL, 393216ULL, 524288ULL, 655360ULL};
    const size_t b_lens[4] = {4096U, 4096U, 4096U, 4096U};
    std::vector<unsigned char> raw_buf[4];
    void * b_dsts[4];
    for (int i = 0; i < 4; ++i) {
        raw_buf[i].assign(4097U, 0);
        b_dsts[i] = raw_buf[i].data() + 1;
    }
    const int32_t rb_rc = mochi_mtlio_read_batch(b_paths, b_offs, b_dsts, b_lens, 4);
    require_or_fail(rb_rc == 0, "test6 staged read_batch failed under live prefetch");
    const int fd_ref = open(gguf_path, O_RDONLY);
    require_or_fail(fd_ref >= 0, "test6 open fixture failed");
    for (int i = 0; i < 4; ++i) {
        unsigned char ref[4096];
        size_t got = 0;
        while (got < 4096U) {
            const ssize_t r = pread(fd_ref, ref + got, 4096U - got, static_cast<off_t>(b_offs[i] + got));
            if (r > 0) {
                got += static_cast<size_t>(r);
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                close(fd_ref);
                require_or_fail(false, "test6 pread fixture failed");
            }
        }
        if (std::memcmp(raw_buf[i].data() + 1, ref, 4096U) != 0) {
            close(fd_ref);
            require_or_fail(false, "test6 staged read_batch byte mismatch");
        }
    }
    close(fd_ref);

    ds4_close(s6);
    const int32_t rc_reconf = mochi_mtlio_configure_ring_ex(4U, 2U, 1024U * 1024U);
    require_or_fail(rc_reconf == 0, "test6 expected configure_ring_ex == 0 after ds4_close drain");
    std::fprintf(stderr, "test6 mtlio_deadlock_guard=1 mtlio_reconfig_rc=%d\n", rc_reconf);

    // Cross-layer prefetch parity (LLAMA_MOE_CROSS_LAYER_PF=1).
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_CROSS_LAYER_PF", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    MochiDS4Stats st_pf{};
    MochiDS4Session * s_pf = ds4_open(gguf_path, 512, 8, &st_pf);
    require_or_fail(s_pf != nullptr, "test6 cross_layer_pf ds4_open failed");
    require_or_fail(ds4_set_thinking(s_pf, 0) == 0 && ds4_set_sampling(s_pf, 0.95f, 0.0f) == 0, "test6 cross_layer_pf cfg failed");
    std::string out_pf;
    require_or_fail(ds4_chat_role(s_pf, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_pf, &st_pf) == 0 &&
                    st_pf.generated == st1.generated && out_pf == out_base, "test6 cross_layer_pf diverged");
    ds4_close(s_pf);
    std::fprintf(stderr, "test6 cross_layer_pf_exact=1\n");

    // SKIP_LOGITS=0 vs default 1 greedy parity + MOCHI_MTP_2SHAPE=1 smoke.
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MTP_CHAIN_SKIP_LOGITS", "0", 1);
    setenv("MOCHI_MTP_2SHAPE", "1", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    MochiDS4Stats st_sl{};
    MochiDS4Session * s_sl = ds4_open(gguf_path, 512, 8, &st_sl);
    require_or_fail(s_sl != nullptr, "test6 skip_logits=0 ds4_open failed");
    require_or_fail(ds4_set_thinking(s_sl, 0) == 0 && ds4_set_sampling(s_sl, 0.95f, 0.0f) == 0, "test6 skip_logits=0 cfg failed");
    std::string out_sl;
    require_or_fail(ds4_chat_role(s_sl, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_sl, &st_sl) == 0 &&
                    st_sl.generated == st1.generated && out_sl == out_base, "test6 skip_logits=0/2shape diverged");
    ds4_close(s_sl);
    std::fprintf(stderr, "test6 skip_logits_exact=1 mtp_2shape_ok=1\n");

    // Ring unmask + fail-closed check (26 x 640 KiB -> ceil = 17 MiB; invalid 999 -> fail-closed 4 MiB).
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_NO_SUFFIX", "1", 1);
    setenv("MOCHI_MTLIO_RING_DEPTH", "26", 1);
    setenv("MOCHI_MTLIO_SLOT_KIB", "640", 1);
    setenv("MOCHI_MTLIO_RESERVE_SLOTS", "2", 1);
    MochiDS4Stats st_ru{};
    MochiDS4Session * s_ru = ds4_open(gguf_path, 512, 8, &st_ru);
    require_or_fail(s_ru != nullptr, "test6 ring_unmask ds4_open failed");
    const std::string tel_ru = read_telemetry(s_ru);
    long long ru_ring = -1;
    require_or_fail(json_get_i64(tel_ru, "ring_mib", ru_ring) && ru_ring == 17, "test6 ring_unmask expected ring_mib == 17");
    ds4_close(s_ru);

    setenv("MOCHI_MTLIO_RING_DEPTH", "999", 1);
    MochiDS4Stats st_rf{};
    MochiDS4Session * s_rf = ds4_open(gguf_path, 512, 8, &st_rf);
    require_or_fail(s_rf != nullptr, "test6 ring_failclosed ds4_open failed");
    const std::string tel_rf = read_telemetry(s_rf);
    long long rf_ring = -1;
    require_or_fail(json_get_i64(tel_rf, "ring_mib", rf_ring) && rf_ring == 4, "test6 ring_failclosed expected ring_mib == 4");
    ds4_close(s_rf);
    unsetenv("MOCHI_MTLIO_RING_DEPTH");
    unsetenv("MOCHI_MTLIO_SLOT_KIB");
    unsetenv("MOCHI_MTLIO_RESERVE_SLOTS");

    // Multi-CB popOldestZc exercise: 18 * 64 = 1,152 16 KiB-aligned slices (> 16 CB window).
    const size_t n_zc = 18U * 64U;
    const size_t zc_slice = 16384U;
    void * zc_raw = nullptr;
    require_or_fail(posix_memalign(&zc_raw, 16384U, n_zc * zc_slice) == 0 && zc_raw != nullptr, "test6 zc posix_memalign failed");
    std::vector<const char *> zc_paths(n_zc, gguf_path);
    std::vector<uint64_t> zc_offs(n_zc, 0ULL);
    std::vector<void *> zc_dsts(n_zc, nullptr);
    std::vector<size_t> zc_lens(n_zc, zc_slice);
    auto * zc_bytes = static_cast<unsigned char *>(zc_raw);
    for (size_t i = 0; i < n_zc; ++i) {
        zc_offs[i] = static_cast<uint64_t>((i % 64U) * zc_slice);
        zc_dsts[i] = zc_bytes + i * zc_slice;
    }
    const int32_t zc_rc = mochi_mtlio_read_batch(zc_paths.data(), zc_offs.data(), zc_dsts.data(), zc_lens.data(), static_cast<int32_t>(n_zc));
    if (zc_rc != 0) {
        std::free(zc_raw);
        require_or_fail(false, "test6 pop_oldest_zc read_batch failed");
    }
    const int fd_zc = open(gguf_path, O_RDONLY);
    if (fd_zc < 0) {
        std::free(zc_raw);
        require_or_fail(false, "test6 zc open fixture failed");
    }
    const size_t check_idx[3] = {0U, n_zc / 2U, n_zc - 1U};
    std::vector<unsigned char> zc_ref(zc_slice, 0);
    for (size_t ci = 0; ci < 3U; ++ci) {
        const size_t idx = check_idx[ci];
        size_t got = 0;
        while (got < zc_slice) {
            const ssize_t r = pread(fd_zc, zc_ref.data() + got, zc_slice - got, static_cast<off_t>(zc_offs[idx] + got));
            if (r > 0) {
                got += static_cast<size_t>(r);
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                close(fd_zc);
                std::free(zc_raw);
                require_or_fail(false, "test6 zc pread failed");
            }
        }
        if (std::memcmp(zc_dsts[idx], zc_ref.data(), zc_slice) != 0) {
            close(fd_zc);
            std::free(zc_raw);
            require_or_fail(false, "test6 pop_oldest_zc byte mismatch");
        }
    }
    close(fd_zc);
    std::free(zc_raw);

    // Cancelled ds4_chat_role rollback check (-5 / Cancelled + clean follow-up generation).
    MochiDS4Stats st_cn{};
    MochiDS4Session * s_cn = ds4_open(gguf_path, 512, 8, &st_cn);
    require_or_fail(s_cn != nullptr, "test6 cancel_rollback ds4_open failed");
    require_or_fail(ds4_set_thinking(s_cn, 0) == 0 && ds4_set_sampling(s_cn, 0.95f, 0.0f) == 0, "test6 cancel_rollback cfg failed");
    int cancel_calls = 0;
    auto cancel_first = [](void * ctx, const char *, size_t) -> int32_t {
        (*static_cast<int *>(ctx))++;
        return 1;
    };
    const int32_t rc_cn = ds4_chat_role(s_cn, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, cancel_first, &cancel_calls, &st_cn);
    require_or_fail(rc_cn == -5 && std::strcmp(st_cn.error_name, "Cancelled") == 0, "test6 cancel_rollback expected -5 Cancelled");
    std::string out_after_cn;
    const int32_t rc_ok = ds4_chat_role(s_cn, "user", 4, prompt, std::strlen(prompt), 12, 0.0f, collect_piece, &out_after_cn, &st_cn);
    require_or_fail(rc_ok == 0 && st_cn.generated > 0 && !out_after_cn.empty(), "test6 cancel_rollback follow-up failed");
    ds4_close(s_cn);
    std::fprintf(stderr, "test6 ring_unmask_ok=1 pop_oldest_zc_ok=1 cancel_rollback_ok=1\n");

    std::fprintf(stderr, "\n=== TEST 7: Qwen4 EP=2 multi-slab GPU parity + wire/frag/dedup/codecs ===\n");
    if (ws_metallib_path) {
        setenv("MOCHI_WS_METALLIB_PATH", ws_metallib_path, 1);
    }
    test_q4_ep2_gpu_and_wire_smoke(fix_dir);

    std::fprintf(stderr, "\n=== TEST 7e: Real-scale D=2048 F=512 E=256 EP=2 parity + Wave 6 kernels ===\n");
    test_q4_ep2_real_scale_7e();

    mochi_mtlio_shutdown();
    std::fprintf(stderr, "\nMETAL_E2E_ALL_PASS=1\n");
    return 0;
}
