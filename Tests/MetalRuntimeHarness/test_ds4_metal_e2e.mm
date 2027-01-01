#include "MochiDS4Bridge.h"
#include "MochiMetalIOBridge.h"
#include "MochiWSGemm.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <mach/mach.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

    mochi_mtlio_shutdown();
    std::fprintf(stderr, "\nMETAL_E2E_ALL_PASS=1\n");
    return 0;
}
