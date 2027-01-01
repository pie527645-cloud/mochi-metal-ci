#include "MochiDS4Bridge.h"
#include "MochiMetalIOBridge.h"

#include <mach/mach.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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

static bool file_exists(const std::string & p) {
    return file_size(p) > 0;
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
    unsetenv("MOCHI_FORCE_SYSKV_SPLIT");
    unsetenv("MOCHI_SEED");
    unsetenv("LLAMA_MOE_MTLIO_DIRECT");
    unsetenv("LLAMA_MOE_KEEP_MMAP_CACHE");
    unsetenv("LLAMA_MOE_MMAP_WARM_MIB");
    unsetenv("LLAMA_MOE_ARENA_MIB");
    unsetenv("LLAMA_MOE_SPEC_VERIFY_COLD_CAP");
    unsetenv("LLAMA_MOE_SPEC_VERIFY_EDGE_COLD_CAP");
    unsetenv("LLAMA_MOE_COLD_TAIL_MAX_DROP");
    unsetenv("LLAMA_MOE_EXACT_EDGE");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4exp-fixture.gguf>\n", argv[0]);
        return 2;
    }
    const char * gguf_path = argv[1];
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

    // Verify Turn 1 effort=0 also hits disk-saved effort=1 system KV.
    MochiDS4Stats st3r0{};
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
    ds4_close(s3r0);

    // Test 4: Sampled temp=0.72 lossless rejection sampling + suffix drafting enabled.
    reset_e2e_env();
    setenv("MOCHI_Q4_NO_MTP", "0", 1);
    setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 1);
    setenv("LLAMA_MOE_ARENA_MIB", "0", 1);
    setenv("MOCHI_NO_SYSKV", "1", 1);
    setenv("MOCHI_SEED", "12345", 1);
    std::fprintf(stderr, "\n=== TEST 4: Sampled temp=0.72 rejection sampling + suffix ===\n");
    MochiDS4Stats st4{};
    MochiDS4Session * s4 = ds4_open(gguf_path, 512, 8, &st4);
    require_or_fail(s4 != nullptr, "test4 ds4_open failed");
    require_or_fail(ds4_set_thinking(s4, 0) == 0, "test4 set_thinking failed");
    require_or_fail(ds4_set_sampling(s4, 0.95f, 0.0f) == 0, "test4 set_sampling failed");
    std::string out_samp;
    int32_t rc4 = ds4_chat_role(s4, "user", 4, prompt, std::strlen(prompt), 8, 0.72f, collect_piece, &out_samp, &st4);
    std::fprintf(stderr, "test4 rc=%d gen=%d err=%s bytes=%zu\n", rc4, st4.generated, st4.error_name, out_samp.size());
    require_or_fail(rc4 == 0 && st4.generated >= 2, "test4 sampled decode failed");
    ds4_close(s4);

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

    mochi_mtlio_shutdown();
    std::fprintf(stderr, "\nMETAL_E2E_ALL_PASS=1\n");
    return 0;
}
