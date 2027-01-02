#include "MochiDS4Bridge.h"
#include "MochiMetalIOBridge.h"
#include "MochiWSGemm.h"
#include "mochi_suffix.h"

#include "ggml-backend.h"
#include "ggml-metal.h"
#include "llama.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#if defined(__OBJC__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kMochiKVMagic = 0x31564B4DU; // "MKV1"
constexpr uint32_t kMochiKVVer = 4U;
constexpr llama_token kDS4TokEOS = 1;
constexpr llama_token kDS4TokUser = 128803;
constexpr llama_token kDS4TokThinkBeg = 128821;
constexpr llama_token kDS4TokThinkEnd = 128822;
constexpr int32_t kKVMinPrefix = 64;
constexpr int32_t kKVMaxPrefix = 2048;
constexpr uint64_t kKVMaxBytes = 96ULL << 20;
constexpr int32_t kGenRingCap = 256;
constexpr float kMaxAbsBound = 4.0f;
constexpr float kMaxL2Bound = 40.0f;
constexpr int32_t kCvecMaxEmbd = 65536;
constexpr size_t kMaxLogitBiasEntries = 4096U;
constexpr int32_t kCvecGemma4Start = 12;
constexpr int32_t kCvecGemma4End = 24;
constexpr int32_t kCvecMiniCPM5Start = 10;
constexpr int32_t kCvecMiniCPM5End = 22;

// Qwen4-35B-A3B exact iPhone 17 Pro Max foreground memory budget constants (MiB).
// Real screenshot verified App RAM Budget = 6.00 GB (6,144 MiB exact).
constexpr uint64_t kQ4KV16KMiB = 184ULL;       // Q4_0 16K KV (160) + tail2 Q8_0 (24) incl. indexer
constexpr uint64_t kQ4KVQ816KMiB = 274ULL;     // Optional Q8_0 opt-in via MOCHI_Q4_KV_Q8=1
constexpr uint64_t kQ4Compute512MiB = 140ULL;  // n_ubatch = 512 compute workspace
constexpr uint64_t kQ4Compute256MiB = 96ULL;
constexpr uint64_t kQ4DFlash2MiB = 265ULL;     // dspark.gguf DFlash2 draft model + KV
constexpr uint64_t kQ4NativeMTPKV16KMiB = 22ULL; // blk.40 Q8_0 16K MTP KV (weights already loaded pre-avail)
constexpr uint64_t kQ4MTLIORingMiB = 4ULL;     // 4 x 1 MiB staging fallback ring (aligned slices bypass ring)
constexpr uint64_t kQ4MinSafeAvailMiB = 240ULL;// FG safety floor (post-load avail already excludes 2015.6 dense + 85 app)
[[maybe_unused]] constexpr uint64_t kQ4MaxTier1MiB = 4096ULL;   // No DS-1214 1920 MiB cap!

constexpr int32_t kDFlash2Chunk = 64;
constexpr int32_t kDFlash2MaxBlock = 8;
constexpr int32_t kDFlash2MaxLayersExt = 5;
constexpr int32_t kDFlash2MaxTopK = 16;
constexpr int32_t kDFlash2DefaultMaskId = 248077;
constexpr float kDFlash2DefaultPMin = 0.22f;
constexpr int32_t kTargetTopK = 40;

enum class ModelArch {
    DS41 = 0,
    Qwen4 = 1,
    Gemma4 = 2,
    Qwen35 = 3,
    MiniCPM5 = 4,
};

struct GGUFHeaderInfo {
    ModelArch arch = ModelArch::DS41;
    bool arch_from_meta = false;
    bool has_ple = false;
    uint32_t block_count = 0;
    uint32_t nextn_layers = 0;
};

static std::string build_trunk_exps_regex(uint32_t n_trunk) {
    const uint32_t n = (n_trunk > 0U && n_trunk <= 256U) ? n_trunk : 40U;
    std::string re = "^blk\\.(";
    for (uint32_t i = 0; i < n; ++i) {
        if (i > 0) re.push_back('|');
        re += std::to_string(i);
    }
    re += ")\\.ffn_(up|down|gate|gate_up)_(ch|)exps";
    return re;
}

static bool match_arch_string(const std::string & val, ModelArch & out) {
    if (val == "qwen4" || val == "qwen4exp" || val == "qwen4moe" || val == "qwen4_moe") {
        out = ModelArch::Qwen4;
        return true;
    }
    if (val == "gemma4") {
        out = ModelArch::Gemma4;
        return true;
    }
    if (val == "qwen35" || val == "qwen35moe") {
        out = ModelArch::Qwen35;
        return true;
    }
    if (val == "minicpm5_moe") {
        out = ModelArch::MiniCPM5;
        return true;
    }
    if (val == "deepseek2" || val == "deepseek4" || val == "deepseek_v4") {
        out = ModelArch::DS41;
        return true;
    }
    return false;
}

static size_t gguf_scalar_bytes(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static bool fd_pread_all(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, static_cast<off_t>(off + got));
        if (r > 0) got += static_cast<size_t>(r);
        else if (r < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

static bool read_u32_le_fd(int fd, uint64_t & off, uint32_t & out) {
    uint8_t b[4];
    if (!fd_pread_all(fd, b, 4, off)) return false;
    off += 4;
    out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
          (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

static bool read_u64_le_fd(int fd, uint64_t & off, uint64_t & out) {
    uint32_t lo = 0, hi = 0;
    if (!read_u32_le_fd(fd, off, lo) || !read_u32_le_fd(fd, off, hi)) return false;
    out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return true;
}

static GGUFHeaderInfo detect_gguf_arch(const char * path) {
    GGUFHeaderInfo info{};
    if (!path || !path[0]) return info;
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        struct stat st{};
        const uint64_t fsz = (fstat(fd, &st) == 0 && st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
        uint8_t magic[4]{};
        uint64_t off = 0;
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (fsz >= 24 && fd_pread_all(fd, magic, 4, 0) && std::memcmp(magic, "GGUF", 4) == 0) {
            off = 4;
            if (read_u32_le_fd(fd, off, ver) && (ver == 2U || ver == 3U) &&
                read_u64_le_fd(fd, off, n_tensors) && read_u64_le_fd(fd, off, n_kv) && n_kv <= 100000ULL) {
                const uint64_t scan_kv = std::min<uint64_t>(n_kv, 512ULL);
                const uint64_t scan_lim = std::min<uint64_t>(fsz, 64ULL << 20);
                for (uint64_t i = 0; i < scan_kv && off < scan_lim; ++i) {
                    uint64_t klen = 0;
                    if (!read_u64_le_fd(fd, off, klen) || klen > 512ULL || off + klen + 4 > scan_lim) break;
                    std::string key(static_cast<size_t>(klen), '\0');
                    if (klen > 0 && !fd_pread_all(fd, key.data(), static_cast<size_t>(klen), off)) break;
                    off += klen;
                    uint32_t vt = 0;
                    if (!read_u32_le_fd(fd, off, vt)) break;
                    if (key.find("per_layer_token_embd") != std::string::npos || key.find(".ple.layers") != std::string::npos) {
                        info.has_ple = true;
                    }
                    if (vt == 8U) {
                        uint64_t slen = 0;
                        if (!read_u64_le_fd(fd, off, slen) || slen > 16777216ULL || off + slen > fsz) break;
                        if (key == "general.architecture" && slen <= 64ULL) {
                            std::string val(static_cast<size_t>(slen), '\0');
                            if (slen > 0 && !fd_pread_all(fd, val.data(), static_cast<size_t>(slen), off)) break;
                            info.arch_from_meta = match_arch_string(val, info.arch);
                        }
                        off += slen;
                    } else if (vt == 9U) {
                        uint32_t et = 0;
                        uint64_t cnt = 0;
                        if (!read_u32_le_fd(fd, off, et) || !read_u64_le_fd(fd, off, cnt) || cnt > 1000000ULL) break;
                        const size_t esz = gguf_scalar_bytes(et);
                        if (esz > 0) {
                            if (cnt > (fsz - off) / esz) break;
                            off += cnt * esz;
                        } else if (et == 8U) {
                            bool ok = true;
                            for (uint64_t j = 0; j < cnt; ++j) {
                                uint64_t sl = 0;
                                if (!read_u64_le_fd(fd, off, sl) || sl > 1048576ULL || off + sl > fsz) { ok = false; break; }
                                off += sl;
                            }
                            if (!ok) break;
                        } else {
                            break;
                        }
                    } else {
                        const size_t ssz = gguf_scalar_bytes(vt);
                        if (ssz == 0 || off + ssz > fsz) break;
                        if (vt == 4U) {
                            uint32_t uv = 0;
                            uint64_t tmp_off = off;
                            if (read_u32_le_fd(fd, tmp_off, uv)) {
                                if (key.size() >= 12 && key.compare(key.size() - 12, 12, ".block_count") == 0) {
                                    info.block_count = uv;
                                } else if (key.size() >= 21 && key.compare(key.size() - 21, 21, ".nextn_predict_layers") == 0) {
                                    info.nextn_layers = uv;
                                }
                            }
                        }
                        off += ssz;
                    }
                    if (info.arch_from_meta && info.has_ple && info.block_count > 0 && info.nextn_layers > 0) break;
                }
            }
        }
        close(fd);
    }
    if (!info.arch_from_meta) {
        if (std::strstr(path, "Qwen4") || std::strstr(path, "qwen4") || std::strstr(path, "qwen-4") || std::strstr(path, "Qwen-4")) {
            info.arch = ModelArch::Qwen4;
        } else if (std::strstr(path, "Gemma4") || std::strstr(path, "gemma4") || std::strstr(path, "gemma-4")) {
            info.arch = ModelArch::Gemma4;
        } else if (std::strstr(path, "MiniCPM5") || std::strstr(path, "minicpm5") ||
                   std::strstr(path, "MiniCPM-5") || std::strstr(path, "minicpm-5")) {
            info.arch = ModelArch::MiniCPM5;
        } else if (std::strstr(path, "Qwen3.5") || std::strstr(path, "qwen35") || std::strstr(path, "qwen3.5")) {
            info.arch = ModelArch::Qwen35;
        }
    }
    return info;
}

static std::string resolve_sidecar_path(const char * gguf_path, const char * env_override, const char * leaf) {
    if (env_override) {
        const char * e = std::getenv(env_override);
        if (e && e[0] != '\0' && access(e, R_OK) == 0) {
            return std::string(e);
        }
    }
    if (!gguf_path) return {};
    const char * slash = std::strrchr(gguf_path, '/');
    if (!slash) return {};
    std::string p(gguf_path, static_cast<size_t>(slash - gguf_path + 1));
    p += leaf;
    return (access(p.c_str(), R_OK) == 0) ? p : std::string{};
}

struct DFlash2ProbDist {
    std::array<int32_t, kDFlash2MaxTopK> ids{};
    std::array<float, kDFlash2MaxTopK> probs{};
    int32_t n = 0;
    float top1_p = 0.0f;
};

struct TargetProbDist {
    std::array<int32_t, kTargetTopK> ids{};
    std::array<float, kTargetTopK> probs{};
    int32_t n = 0;
};

struct DFlash2State {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch_draft = nullptr;
    llama_batch_ext * batch_inject = nullptr;
    std::vector<float> feat_buf;
    std::array<int32_t, kDFlash2MaxLayersExt> ext_layers{};
    uint32_t n_layers_ext = 0;
    int32_t n_embd_tgt = 0;
    int32_t n_embd_enc = 0;
    int32_t n_embd_dec = 0;
    int32_t block_size = kDFlash2MaxBlock;
    int32_t n_draft_max = kDFlash2MaxBlock - 1;
    // Adaptive draft length: default B=4 (n_draft=3) when miss-bound; expand to B=6/8 when warm cache wins ms/tok.
    int32_t n_draft_cur = 3;
    bool adaptive_ndraft = true;
    double ema_acc = 0.0;
    double ema_ms_b4 = 0.0;
    double ema_ms_b6 = 0.0;
    double ema_ms_b8 = 0.0;
    uint32_t nd_steps = 0;
    int32_t selector_top_k = kDFlash2MaxTopK;
    int32_t mask_id = kDFlash2DefaultMaskId;
    int32_t ctx_max = 16384;
    int32_t kv_pos = 0;
    float p_min = kDFlash2DefaultPMin;
    bool enabled = false;
    std::mt19937 rng{0xD1B54A32u};
};

struct NativeMTPState {
    static constexpr int32_t kMtpRecentHCap = 32;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    int32_t n_embd_out = 0;
    int32_t n_draft_lo = 3;
    int32_t n_draft_hi = 7;
    int32_t n_draft_max = 7;
    int32_t n_draft_cur = 5;
    bool two_shape = true;
    bool strict_two_shape = false;
    double ema_acc = 0.0;
    double ema_ms_b1 = 0.0;
    double ema_ms_b4 = 0.0;
    double ema_ms_b6 = 0.0;
    double ema_ms_b8 = 0.0;
    uint32_t nd_steps = 0;
    uint32_t cold_skip_streak = 0;
    int32_t ctx_max = 16384;
    int32_t kv_pos = 0;
    std::vector<float> pending_h;
    std::vector<float> scratch_h;
    std::vector<int32_t> recent_pos;
    std::vector<float> recent_h;
    int32_t recent_head = 0;
    bool chain_enabled = false;
    bool chain_stochastic_enabled = true;
    bool amortize_mode = false;
    bool enabled = false;
    uint64_t chain_calls = 0;
    uint64_t draft_calls = 0;
    uint64_t draft_proposed = 0;
    uint64_t draft_accepted = 0;
    std::mt19937 rng{0x9E3779B9u};
};

struct MochiKVHeader {
    uint32_t magic;
    uint32_t ver;
    uint32_t n_tok;
    uint32_t n_ctx;
    uint64_t env_hash;
    uint64_t tok_h0;
    uint64_t tok_h1;
    uint64_t data_len;
    uint64_t data_h0;
    uint64_t data_h1;
};
static_assert(sizeof(MochiKVHeader) == 64, "MochiKVHeader must be 64 bytes");

static bool env_flag_enabled(const char *name) {
    const char *v = std::getenv(name);
    return v && v[0] != '\0' && std::atoi(v) != 0;
}

static bool env_flag_default_true(const char *name) {
    const char *v = std::getenv(name);
    return !v || v[0] == '\0' || std::atoi(v) != 0;
}

bool parse_env_i32(const char *name, int32_t max_v, int32_t *out) {
    const char *s = std::getenv(name);
    if (!s || s[0] < '0' || s[0] > '9') return false;
    uint64_t v = 0;
    const uint64_t lim = (max_v > 0) ? static_cast<uint64_t>(max_v) : 0ULL;
    for (int i = 0; s[i] >= '0' && s[i] <= '9'; ++i) {
        v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
        if (v >= lim) { v = lim; break; }
    }
    *out = static_cast<int32_t>(v);
    return true;
}

static int32_t resolve_env_threads(const char *name, int32_t def_val) {
    int32_t v = 0;
    if (parse_env_i32(name, 16, &v) && v >= 1) return v;
    return def_val;
}

static float resolve_env_f32_clamped(const char *name, float lo, float hi, float def_val) {
    const char *s = std::getenv(name);
    if (!s || s[0] == '\0') return def_val;
    char *endp = nullptr;
    errno = 0;
    const float v = std::strtof(s, &endp);
    if (errno != 0 || endp == s || (*endp != '\0' && *endp != ' ' && *endp != '\t') || !std::isfinite(v)) {
        return def_val;
    }
    return std::clamp(v, lo, hi);
}

void kv_hash_update(uint64_t h[2], const void *ptr, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(ptr);
    uint64_t a = h[0], c = h[1];
    for (size_t i = 0; i < n; ++i) {
        uint64_t v = static_cast<uint64_t>(b[i]);
        a = (a ^ v) * 0x100000001b3ULL;
        c = (c ^ (v + (a >> 56))) * 0x9e3779b185ebca87ULL;
    }
    h[0] = a;
    h[1] = c;
}

void kv_hash_init_and_compute(uint64_t h[2], const void *ptr, size_t n) {
    h[0] = 0xcbf29ce484222325ULL;
    h[1] = 0x84222325cbf29ce4ULL;
    kv_hash_update(h, ptr, n);
}

bool kv_io_all(int fd, void *ptr, size_t n, uint64_t foff, bool is_write) {
    uint8_t *b = static_cast<uint8_t *>(ptr);
    size_t off = 0;
    while (off < n) {
        ssize_t r = is_write ? write(fd, b + off, n - off)
                             : pread(fd, b + off, n - off, static_cast<off_t>(foff + off));
        if (r > 0) off += static_cast<size_t>(r);
        else if (r < 0 && errno == EINTR) continue;
        else return false;
    }
    return true;
}

bool kv_cache_paths(std::string &out_bin, std::string &out_tmp, const char * suffix = "") {
    if (env_flag_enabled("MOCHI_NO_SYSKV")) return false;
    const char *home = std::getenv("HOME");
    if (!home || !home[0]) return false;
    out_bin = std::string(home) + "/Library/Caches/mochi_syskv_native" + suffix + ".bin";
    out_tmp = std::string(home) + "/Library/Caches/mochi_syskv_native" + suffix + ".tmp";
    return true;
}

static inline double finite_d(double v) {
    return std::isfinite(v) ? v : 0.0;
}

std::once_flag g_llama_init_once;
std::atomic<int32_t> g_q4_ws_sessions{0};
std::atomic<int32_t> g_open_sessions{0};
std::atomic<bool> g_q4_ws_hooked{false};

void set_err(MochiDS4Stats *st, const char *name) {
    if (!st) return;
    std::memset(st->error_name, 0, sizeof(st->error_name));
    if (name) {
        std::snprintf(st->error_name, sizeof(st->error_name), "%s", name);
    }
}

void zero_stats(MochiDS4Stats *st) {
    if (st) std::memset(st, 0, sizeof(*st));
}

double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct TurnMsg {
    std::string role;
    std::string content;
};

}  // namespace

struct MochiDS4Session {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_batch_ext *main_batch = nullptr;
    const llama_vocab *vocab = nullptr;
    std::string gguf_path;
    const char *arch_name = "ds41";
    const char *eff_kv_type_name = "q8_0";
    size_t eff_moe_cache_bytes = 0;
    uint32_t mtlio_ring_mib = 0;
    uint32_t qwen4_bench_split_mbps_x10 = 0;
    uint32_t qwen4_bench_contig_mbps_x10 = 0;
    uint32_t qwen4_bench_sp_mtlio_mbps_x10 = 0;
    uint32_t qwen4_bench_sp_nocache_mbps_x10 = 0;
    bool superpack_ready = false;
    bool superpack_nocache = false;
    bool last_kv_exact_chain = false;
    bool last_syskv_hit = false;
    double last_load_seconds = 0.0;
    double last_prefill_seconds = 0.0;
    double last_decode_seconds = 0.0;
    int32_t last_prompt_tokens = 0;
    int32_t last_generated_tokens = 0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    bool is_non_ds41 = false;
    bool is_qwen4 = false;
    bool is_gemma4 = false;
    bool is_minicpm5 = false;
    bool ws_gemm_enabled = false;
    llama_token tok_eos = kDS4TokEOS;
    llama_token tok_im_end = -1;
    llama_token tok_user = kDS4TokUser;
    llama_token tok_think_beg = kDS4TokThinkBeg;
    llama_token tok_think_end = kDS4TokThinkEnd;
    int32_t n_ctx = 8192;
    int32_t n_batch = 1024;
    int32_t n_ubatch = 512;
    int32_t thinking_effort = 1;
    // Certified loop-free defaults (top_p=0.95, ppen=0.25, temp=1.0).
    float top_p = 0.95f;
    float min_p = 0.0f;
    float presence_penalty = 0.25f;
    float default_temperature = 1.0f;
    int32_t kv_in_think = 0;
    int32_t think_toks = 0;
    int32_t think_4g_hits = 0;
    int32_t think_last_4g = 0;
    int32_t gen_ring[kGenRingCap]{};
    int32_t gen_ring_len = 0;
    std::string system_prompt;
    std::vector<TurnMsg> history;
    std::vector<llama_token> kv_tokens;
    bool kv_exact_chain = false;
    bool kv_pending_ended_eog = false;
    bool kv_pending_ended_im_end = false;
    llama_token kv_pending_last_tok = -1;
    size_t kv_hist_count = 0;
    std::string kv_system_prompt;
    int32_t kv_thinking_effort = 1;
    std::vector<llama_logit_bias> logit_bias;
    DFlash2State dflash2;
    NativeMTPState mtp;
    mochi_suffix_ctx suffix_ctx{};
};

static void reset_exact_chain(MochiDS4Session * s) {
    if (!s) return;
    s->kv_exact_chain = false;
    s->kv_pending_ended_eog = false;
    s->kv_pending_ended_im_end = false;
    s->kv_pending_last_tok = -1;
    s->kv_hist_count = 0;
}

static void native_mtp_record_h(NativeMTPState & mtp, int32_t pos, const float * h) {
    if (!h || mtp.n_embd_out <= 0 ||
        mtp.recent_pos.size() != static_cast<size_t>(NativeMTPState::kMtpRecentHCap) ||
        mtp.recent_h.size() != static_cast<size_t>(NativeMTPState::kMtpRecentHCap) * static_cast<size_t>(mtp.n_embd_out)) {
        return;
    }
    const size_t d = static_cast<size_t>(mtp.n_embd_out);
    mtp.recent_pos[static_cast<size_t>(mtp.recent_head)] = pos;
    std::memcpy(mtp.recent_h.data() + static_cast<size_t>(mtp.recent_head) * d, h, d * sizeof(float));
    mtp.recent_head = (mtp.recent_head + 1) % NativeMTPState::kMtpRecentHCap;
}

static bool native_mtp_lookup_h(const NativeMTPState & mtp, int32_t want_pos, float * dst) {
    if (!dst || mtp.n_embd_out <= 0 ||
        mtp.recent_pos.size() != static_cast<size_t>(NativeMTPState::kMtpRecentHCap) ||
        mtp.recent_h.size() != static_cast<size_t>(NativeMTPState::kMtpRecentHCap) * static_cast<size_t>(mtp.n_embd_out)) {
        return false;
    }
    const size_t d = static_cast<size_t>(mtp.n_embd_out);
    const int32_t cap = NativeMTPState::kMtpRecentHCap;
    for (int32_t k = 0; k < cap; ++k) {
        const int32_t idx = (mtp.recent_head - 1 - k + cap) % cap;
        if (mtp.recent_pos[static_cast<size_t>(idx)] == want_pos) {
            std::memcpy(dst, mtp.recent_h.data() + static_cast<size_t>(idx) * d, d * sizeof(float));
            return true;
        }
    }
    return false;
}

static void native_mtp_free(NativeMTPState & mtp) {
    if (mtp.batch) {
        llama_batch_ext_free(mtp.batch);
        mtp.batch = nullptr;
    }
    if (mtp.ctx) {
        llama_free(mtp.ctx);
        mtp.ctx = nullptr;
    }
    mtp.pending_h.clear();
    mtp.pending_h.shrink_to_fit();
    mtp.scratch_h.clear();
    mtp.scratch_h.shrink_to_fit();
    mtp.recent_pos.clear();
    mtp.recent_pos.shrink_to_fit();
    mtp.recent_h.clear();
    mtp.recent_h.shrink_to_fit();
    mtp.recent_head = 0;
    mtp.enabled = false;
    mtp.chain_enabled = false;
    mtp.kv_pos = 0;
}

static void native_mtp_clear(NativeMTPState & mtp) {
    if (mtp.enabled && mtp.ctx) {
        llama_memory_clear(llama_get_memory(mtp.ctx), true);
        mtp.kv_pos = 0;
        std::fill(mtp.pending_h.begin(), mtp.pending_h.end(), 0.0f);
        std::fill(mtp.recent_pos.begin(), mtp.recent_pos.end(), -1);
        mtp.recent_head = 0;
    }
}

static bool native_mtp_init(MochiDS4Session * s) {
    if (!s || !s->model || !s->ctx || !s->is_qwen4) return false;
    if (llama_model_n_layer_nextn(s->model) < 1) return false;

    NativeMTPState & mtp = s->mtp;
    native_mtp_free(mtp);

    // Critical: qwen4exp hidden state width is n_embd * hc (e.g. 2048 * 4 = 8192), NOT n_embd.
    mtp.n_embd_out = llama_model_n_embd_out(s->model);
    if (mtp.n_embd_out <= 0) return false;

    llama_context_params cp = llama_context_default_params();
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_ctx = static_cast<uint32_t>(s->n_ctx);
    cp.n_batch = static_cast<uint32_t>(s->n_batch);
    cp.n_ubatch = static_cast<uint32_t>(s->n_ubatch);
    cp.n_seq_max = 1;
    cp.n_threads = resolve_env_threads("MOCHI_N_THREADS", 6);
    cp.n_threads_batch = resolve_env_threads("MOCHI_N_THREADS_BATCH", 6);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.offload_kqv = true;
    cp.moe_cache_size = 0;
    cp.no_perf = true;

    mtp.ctx = llama_init_from_model(s->model, cp);
    if (!mtp.ctx) {
        std::fprintf(stderr, "[mochi-mtp] llama_init_from_model(LLAMA_CONTEXT_TYPE_MTP) returned null\n");
        return false;
    }
    mtp.batch = llama_batch_ext_init(mtp.ctx);
    if (!mtp.batch) {
        native_mtp_free(mtp);
        return false;
    }

    llama_set_embeddings_nextn(s->ctx, true, false);
    llama_set_embeddings_nextn(mtp.ctx, true, true);

    mtp.ctx_max = s->n_ctx;
    mtp.n_draft_lo = 3;
    mtp.n_draft_hi = kDFlash2MaxBlock - 1;
    mtp.n_draft_max = kDFlash2MaxBlock - 1;
    mtp.n_draft_cur = std::min<int32_t>(5, mtp.n_draft_max);
    mtp.two_shape = true;
    mtp.ema_acc = 0.0;
    mtp.ema_ms_b1 = 0.0;
    mtp.ema_ms_b4 = 0.0;
    mtp.ema_ms_b6 = 0.0;
    mtp.ema_ms_b8 = 0.0;
    mtp.nd_steps = 0;
    int32_t env_nd = 0;
    if (parse_env_i32("MOCHI_Q4_NDRAFT", kDFlash2MaxBlock - 1, &env_nd) && env_nd >= 0) {
        mtp.n_draft_max = env_nd;
        mtp.n_draft_cur = env_nd;
        mtp.two_shape = false;
    }

    mtp.pending_h.assign(static_cast<size_t>(mtp.n_embd_out), 0.0f);
    mtp.scratch_h.assign(static_cast<size_t>(mtp.n_embd_out), 0.0f);
    mtp.recent_pos.assign(static_cast<size_t>(NativeMTPState::kMtpRecentHCap), -1);
    mtp.recent_h.assign(static_cast<size_t>(NativeMTPState::kMtpRecentHCap) * static_cast<size_t>(mtp.n_embd_out), 0.0f);
    mtp.recent_head = 0;
    mtp.chain_enabled = llama_mtp_chain_enabled(mtp.ctx);
    mtp.chain_stochastic_enabled = env_flag_default_true("MOCHI_MTP_CHAIN_STOCHASTIC");
    mtp.strict_two_shape = env_flag_enabled("MOCHI_MTP_2SHAPE");
    mtp.amortize_mode = env_flag_enabled("MOCHI_Q4_MTP_AMORTIZE");
    if (mtp.strict_two_shape && mtp.amortize_mode) {
        std::fprintf(stderr, "[mochi-mtp] MOCHI_Q4_MTP_AMORTIZE=1 overrides MOCHI_MTP_2SHAPE=1\n");
        mtp.strict_two_shape = false;
    }
    if (mtp.strict_two_shape && mtp.two_shape) {
        mtp.n_draft_cur = (mtp.n_draft_max >= 7) ? 7 : mtp.n_draft_max;
    }
    mtp.chain_calls = 0;
    mtp.draft_calls = 0;
    mtp.draft_proposed = 0;
    mtp.draft_accepted = 0;
    mtp.kv_pos = 0;
    mtp.enabled = true;

    std::fprintf(stderr, "[mochi-mtp] ready n_embd_out=%d n_nextn=%d n_draft_lo=%d n_draft_hi=%d chain=%d chain_stoch=%d ctx=%d\n",
                 mtp.n_embd_out, llama_model_n_layer_nextn(s->model),
                 mtp.n_draft_lo, mtp.n_draft_hi, mtp.chain_enabled ? 1 : 0,
                 mtp.chain_stochastic_enabled ? 1 : 0, mtp.ctx_max);
    return true;
}

static bool native_mtp_catchup(MochiDS4Session * s, const llama_token * toks, int32_t n_rows, int32_t pos0) {
    NativeMTPState & mtp = s->mtp;
    if (!mtp.enabled || !mtp.ctx || !mtp.batch || !toks || n_rows <= 0) return false;
    if (mtp.kv_pos != pos0 || pos0 + n_rows > mtp.ctx_max) return false;

    const float * h_tgt = llama_get_embeddings_nextn(s->ctx);
    if (!h_tgt) return false;

    llama_batch_ext_clear(mtp.batch);
    const size_t d = static_cast<size_t>(mtp.n_embd_out);
    for (int32_t i = 0; i < n_rows; ++i) {
        const int32_t idx = llama_batch_ext_add_token(mtp.batch, 0, toks[i]);
        if (idx < 0) return false;
        const llama_pos pos_arr[4] = { pos0 + i, pos0 + i, pos0 + i, 0 };
        if (!llama_batch_ext_set_pos(mtp.batch, idx, pos_arr)) return false;
        const float * h_row = (i == 0) ? mtp.pending_h.data() : (h_tgt + static_cast<size_t>(i - 1) * d);
        llama_embd st{};
        st.data = const_cast<float *>(h_row);
        st.n_rows = 1;
        st.n_embd = d;
        if (!llama_batch_ext_set_embd_state(mtp.batch, idx, st)) return false;
        llama_batch_ext_set_output_logits(mtp.batch, idx, false);
    }
    if (llama_process(mtp.ctx, LLAMA_PROCESS_TYPE_DECODE, mtp.batch) != 0) {
        return false;
    }
    const int32_t rec_n = std::min<int32_t>(n_rows, NativeMTPState::kMtpRecentHCap);
    for (int32_t i = n_rows - rec_n; i < n_rows; ++i) {
        native_mtp_record_h(mtp, pos0 + i, h_tgt + static_cast<size_t>(i) * d);
    }
    std::memcpy(mtp.pending_h.data(), h_tgt + static_cast<size_t>(n_rows - 1) * d, d * sizeof(float));
    mtp.kv_pos = pos0 + n_rows;
    return true;
}

static int32_t native_mtp_draft_block(
    MochiDS4Session * s,
    llama_token id_last,
    int32_t pos0,
    int32_t max_d,
    float eff_temp,
    std::array<llama_token, kDFlash2MaxBlock> & out_draft,
    std::array<DFlash2ProbDist, kDFlash2MaxBlock> & out_qdist,
    std::array<bool, kDFlash2MaxBlock> & out_from_df
) {
    out_from_df.fill(false);
    NativeMTPState & mtp = s->mtp;
    if (!mtp.enabled || !mtp.ctx || !mtp.batch || mtp.kv_pos != pos0) return 0;

    const int32_t n_steps = std::min<int32_t>(max_d, kDFlash2MaxBlock - 1);
    if (n_steps <= 0 || pos0 + n_steps + 1 > mtp.ctx_max) return 0;
    const int32_t n_vocab = s->vocab ? llama_vocab_n_tokens(s->vocab) : 0;
    const size_t d = static_cast<size_t>(mtp.n_embd_out);

    const bool use_chain = mtp.chain_enabled && (eff_temp <= 0.01f || mtp.chain_stochastic_enabled);
    if (use_chain) {
        std::array<llama_token, kDFlash2MaxBlock> chain_toks{};
        int32_t n_done = 0;
        ++mtp.chain_calls;
        llama_mtp_chain_begin(mtp.ctx, id_last, mtp.pending_h.data());
        for (int32_t k = 0; k < n_steps; ++k) {
            llama_batch_ext_clear(mtp.batch);
            const int32_t idx = llama_batch_ext_add_token(mtp.batch, 0, id_last);
            if (idx < 0) break;
            const llama_pos pos_arr[4] = { pos0 + k, pos0 + k, pos0 + k, 0 };
            if (!llama_batch_ext_set_pos(mtp.batch, idx, pos_arr)) break;
            llama_embd st{};
            st.data = mtp.pending_h.data();
            st.n_rows = 1;
            st.n_embd = d;
            if (!llama_batch_ext_set_embd_state(mtp.batch, idx, st)) break;
            llama_batch_ext_set_output_logits(mtp.batch, idx, true);
            if (llama_process(mtp.ctx, LLAMA_PROCESS_TYPE_DECODE, mtp.batch) != 0) break;
            llama_mtp_chain_record(mtp.ctx, k);
            ++n_done;
        }
        // Always call chain_end so model.mtp_chain_active resets even after early break.
        llama_mtp_chain_end(mtp.ctx, chain_toks.data(), n_done);
        (void)llama_memory_seq_rm(llama_get_memory(mtp.ctx), 0, pos0, -1);

        int32_t got = 0;
        for (int32_t i = 0; i < n_done; ++i) {
            const llama_token tok = chain_toks[i];
            if (tok < 0 || (n_vocab > 0 && tok >= n_vocab)) break;
            out_draft[got] = tok;
            if (eff_temp > 0.01f) {
                out_qdist[got].n = 1;
                out_qdist[got].ids[0] = tok;
                out_qdist[got].probs[0] = 1.0f;
                out_qdist[got].top1_p = 1.0f;
            } else {
                out_qdist[got].n = 0;
                out_qdist[got].top1_p = 1.0f;
            }
            out_from_df[got] = true;
            ++got;
        }
        return got;
    }

    int32_t got = 0;
    llama_token cur_tok = id_last;
    for (int32_t k = 0; k < n_steps; ++k) {
        llama_batch_ext_clear(mtp.batch);
        const int32_t idx = llama_batch_ext_add_token(mtp.batch, 0, cur_tok);
        if (idx < 0) break;
        const llama_pos pos_arr[4] = { pos0 + k, pos0 + k, pos0 + k, 0 };
        if (!llama_batch_ext_set_pos(mtp.batch, idx, pos_arr)) break;
        llama_embd st{};
        st.data = (k == 0) ? mtp.pending_h.data() : mtp.scratch_h.data();
        st.n_rows = 1;
        st.n_embd = d;
        if (!llama_batch_ext_set_embd_state(mtp.batch, idx, st)) break;
        llama_batch_ext_set_output_logits(mtp.batch, idx, true);
        if (llama_process(mtp.ctx, LLAMA_PROCESS_TYPE_DECODE, mtp.batch) != 0) break;

        const float * lg = llama_get_logits_ith(mtp.ctx, -1);
        if (!lg || n_vocab <= 0) break;

        llama_token picked = -1;
        if (eff_temp <= 0.01f) {
            float best_v = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float val = lg[v];
                if (!std::isfinite(val)) continue;
                if (val > best_v) { best_v = val; picked = static_cast<llama_token>(v); }
            }
            out_qdist[got].n = 0;
            out_qdist[got].top1_p = 1.0f;
        } else {
            int32_t top_ids[kDFlash2MaxTopK]{};
            float top_vals[kDFlash2MaxTopK]{};
            int32_t kn = 0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float val = lg[v];
                if (!std::isfinite(val)) continue;
                if (kn == kDFlash2MaxTopK && val <= top_vals[kDFlash2MaxTopK - 1]) continue;
                int32_t p = (kn < kDFlash2MaxTopK) ? kn++ : (kDFlash2MaxTopK - 1);
                while (p > 0 && top_vals[p - 1] < val) {
                    top_vals[p] = top_vals[p - 1];
                    top_ids[p] = top_ids[p - 1];
                    --p;
                }
                top_vals[p] = val;
                top_ids[p] = v;
            }
            if (kn <= 0) break;
            const float inv_t = 1.0f / eff_temp;
            float z = 0.0f;
            DFlash2ProbDist & qd = out_qdist[got];
            qd.n = kn;
            for (int32_t i = 0; i < kn; ++i) {
                qd.ids[i] = top_ids[i];
                qd.probs[i] = std::exp((top_vals[i] - top_vals[0]) * inv_t);
                z += qd.probs[i];
            }
            if (z <= 0.0f || !std::isfinite(z)) break;
            const float inv_z = 1.0f / z;
            for (int32_t i = 0; i < kn; ++i) qd.probs[i] *= inv_z;
            qd.top1_p = qd.probs[0];
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(mtp.rng);
            int32_t pick_i = 0;
            for (int32_t i = 0; i < kn; ++i) {
                u -= static_cast<double>(qd.probs[i]);
                if (u <= 0.0 || i + 1 == kn) { pick_i = i; break; }
            }
            picked = static_cast<llama_token>(qd.ids[pick_i]);
        }

        if (picked < 0 || picked >= n_vocab) break;
        out_draft[got] = picked;
        out_from_df[got] = true;
        ++got;
        cur_tok = picked;

        if (k + 1 < n_steps) {
            const float * hn = llama_get_embeddings_nextn_ith(mtp.ctx, 0);
            if (!hn) break;
            std::memcpy(mtp.scratch_h.data(), hn, d * sizeof(float));
        }
    }
    (void)llama_memory_seq_rm(llama_get_memory(mtp.ctx), 0, pos0, -1);
    return got;
}

static void dflash2_free(DFlash2State & df) {
    if (df.batch_draft) {
        llama_batch_ext_free(df.batch_draft);
        df.batch_draft = nullptr;
    }
    if (df.batch_inject) {
        llama_batch_ext_free(df.batch_inject);
        df.batch_inject = nullptr;
    }
    if (df.ctx) {
        llama_free(df.ctx);
        df.ctx = nullptr;
    }
    if (df.model) {
        llama_model_free(df.model);
        df.model = nullptr;
    }
    df.feat_buf.clear();
    df.feat_buf.shrink_to_fit();
    df.enabled = false;
    df.kv_pos = 0;
}

static bool dflash2_init(MochiDS4Session * s, const std::string & dspark_path) {
    if (!s || !s->model || !s->ctx || dspark_path.empty()) return false;
    if (env_flag_enabled("MOCHI_NO_DSPARK") || env_flag_enabled("MOCHI_Q4_NO_DSPARK")) {
        return false;
    }
    DFlash2State & df = s->dflash2;
    dflash2_free(df);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.tensor_buft_overrides = nullptr;
    mp.use_extra_bufts = false;
    mp.check_tensors = false;

    df.model = llama_model_load_from_file(dspark_path.c_str(), mp);
    if (!df.model) return false;

    if (llama_model_dflash_variant(df.model) != LLAMA_DFLASH_VARIANT_DFLASH2) {
        dflash2_free(df);
        return false;
    }

    const int32_t top_k = llama_model_dflash_selector_top_k(df.model);
    const uint32_t n_ext = llama_model_target_layer_ids_n(df.model);
    const int32_t * ext_ids = llama_model_target_layer_ids(df.model);
    if (top_k <= 0 || top_k > kDFlash2MaxTopK || n_ext == 0 || n_ext > kDFlash2MaxLayersExt || !ext_ids) {
        dflash2_free(df);
        return false;
    }

    const int32_t tgt_n_layer = llama_model_n_layer(s->model);
    df.n_layers_ext = n_ext;
    for (uint32_t i = 0; i < n_ext; ++i) {
        if (ext_ids[i] < 0 || ext_ids[i] >= tgt_n_layer) {
            dflash2_free(df);
            return false;
        }
        df.ext_layers[i] = ext_ids[i];
    }

    df.n_embd_tgt = llama_model_n_embd(s->model);
    df.n_embd_dec = llama_model_n_embd(df.model);
    df.n_embd_enc = df.n_embd_tgt * static_cast<int32_t>(n_ext);
    df.selector_top_k = top_k;
    if (df.n_embd_tgt <= 0 || df.n_embd_dec < top_k * (top_k + 1)) {
        dflash2_free(df);
        return false;
    }

    char meta_buf[32]{};
    df.block_size = kDFlash2MaxBlock;
    if (llama_model_meta_val_str(df.model, "dflash.block_size", meta_buf, sizeof(meta_buf)) >= 0) {
        const int32_t parsed = std::atoi(meta_buf);
        if (parsed >= 2 && parsed <= kDFlash2MaxBlock) {
            df.block_size = parsed;
        }
    }
    df.n_draft_max = df.block_size - 1;
    const char * sv_env = std::getenv("LLAMA_MOE_SPEC_VERIFY_COLD_CAP");
    const bool sv_on = (sv_env && std::atoi(sv_env) >= 0);
    df.n_draft_cur = std::min<int32_t>(sv_on ? 5 : 3, df.n_draft_max);
    df.adaptive_ndraft = true;
    df.ema_acc = 0.0;
    df.ema_ms_b4 = 0.0;
    df.ema_ms_b6 = 0.0;
    df.ema_ms_b8 = 0.0;
    df.nd_steps = 0;
    int32_t env_nd = 0;
    if (parse_env_i32("MOCHI_Q4_NDRAFT", df.block_size - 1, &env_nd) && env_nd >= 1) {
        df.n_draft_max = env_nd;
        df.n_draft_cur = env_nd;
        df.adaptive_ndraft = false;
    }

    const llama_vocab * dft_vocab = llama_model_get_vocab(df.model);
    const llama_token v_mask = dft_vocab ? llama_vocab_mask(dft_vocab) : -1;
    df.mask_id = (v_mask >= 0) ? v_mask : kDFlash2DefaultMaskId;
    df.ctx_max = s->n_ctx;
    df.p_min = kDFlash2DefaultPMin;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(df.ctx_max);
    cp.n_batch = kDFlash2Chunk;
    cp.n_ubatch = kDFlash2Chunk;
    cp.n_seq_max = 1;
    cp.n_threads = resolve_env_threads("MOCHI_N_THREADS", 6);
    cp.n_threads_batch = resolve_env_threads("MOCHI_N_THREADS_BATCH", 6);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.offload_kqv = true;
    cp.no_perf = true;
    cp.ctx_other = s->ctx;

    df.ctx = llama_init_from_model(df.model, cp);
    if (!df.ctx) {
        dflash2_free(df);
        return false;
    }

    df.batch_draft = llama_batch_ext_init(df.ctx);
    df.batch_inject = llama_batch_ext_init(df.ctx);
    if (!df.batch_draft || !df.batch_inject) {
        dflash2_free(df);
        return false;
    }

    df.feat_buf.resize(static_cast<size_t>(kDFlash2Chunk) * static_cast<size_t>(df.n_embd_enc));

    for (uint32_t k = 0; k < df.n_layers_ext; ++k) {
        llama_set_embeddings_layer_inp(s->ctx, static_cast<uint32_t>(df.ext_layers[k]), true);
    }
    llama_set_embeddings_nextn(df.ctx, true, false);
    llama_set_causal_attn(df.ctx, false);

    df.kv_pos = 0;
    df.enabled = true;
    std::fprintf(stderr, "[mochi-dflash2] ready block_size=%d n_draft_max=%d top_k=%d n_ext=%u mask=%d ctx=%d\n",
                 df.block_size, df.n_draft_max, df.selector_top_k, df.n_layers_ext, df.mask_id, df.ctx_max);
    return true;
}

static bool dflash2_inject_rows(MochiDS4Session * s, int32_t row_off, int32_t pos0, int32_t n_rows) {
    DFlash2State & df = s->dflash2;
    if (!df.enabled || !df.ctx || n_rows <= 0) return false;
    if (pos0 + n_rows > df.ctx_max) return false;

    int32_t done = 0;
    while (done < n_rows) {
        const int32_t nc = std::min<int32_t>(kDFlash2Chunk, n_rows - done);
        for (uint32_t k = 0; k < df.n_layers_ext; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(s->ctx, static_cast<uint32_t>(df.ext_layers[k]));
            if (!layer) return false;
            const size_t tgt_d = static_cast<size_t>(df.n_embd_tgt);
            const size_t enc_d = static_cast<size_t>(df.n_embd_enc);
            for (int32_t i = 0; i < nc; ++i) {
                std::memcpy(df.feat_buf.data() + static_cast<size_t>(i) * enc_d + static_cast<size_t>(k) * tgt_d,
                            layer + static_cast<size_t>(row_off + done + i) * tgt_d,
                            tgt_d * sizeof(float));
            }
        }
        llama_batch_ext_clear(df.batch_inject);
        for (int32_t i = 0; i < nc; ++i) {
            llama_embd embd{};
            embd.data = df.feat_buf.data() + static_cast<size_t>(i) * static_cast<size_t>(df.n_embd_enc);
            embd.n_rows = 1;
            embd.n_embd = static_cast<size_t>(df.n_embd_enc);
            const int32_t idx = llama_batch_ext_add_embd(df.batch_inject, 0, embd);
            if (idx < 0) return false;
            const llama_pos pos_arr[4] = { pos0 + done + i, pos0 + done + i, pos0 + done + i, 0 };
            if (!llama_batch_ext_set_pos(df.batch_inject, idx, pos_arr)) return false;
            llama_batch_ext_set_output_logits(df.batch_inject, idx, false);
        }
        if (llama_process(df.ctx, LLAMA_PROCESS_TYPE_DECODE, df.batch_inject) != 0) {
            return false;
        }
        done += nc;
    }
    return true;
}

// Walks the DFlash2 selector lattice matching common/speculative.cpp:4470-4520.
// Enforces p_min in both greedy and sampled modes with deterministic token-ID ordering when sampling.
static int32_t dflash2_draft_block(
    MochiDS4Session * s,
    llama_token id_last,
    int32_t pos0,
    int32_t max_d,
    float eff_temp,
    std::array<llama_token, kDFlash2MaxBlock> & out_draft,
    std::array<DFlash2ProbDist, kDFlash2MaxBlock> & out_qdist,
    std::array<bool, kDFlash2MaxBlock> & out_from_df
) {
    out_from_df.fill(false);
    DFlash2State & df = s->dflash2;
    if (!df.enabled || !df.ctx) return 0;
    const int32_t n_draft = std::min<int32_t>(df.n_draft_max, max_d);
    if (n_draft <= 0 || pos0 + n_draft + 1 > df.ctx_max) return 0;
    const int32_t n_blk = n_draft + 1;

    llama_batch_ext_clear(df.batch_draft);
    for (int32_t i = 0; i < n_blk; ++i) {
        const llama_token tok = (i == 0) ? id_last : static_cast<llama_token>(df.mask_id);
        const int32_t idx = llama_batch_ext_add_token(df.batch_draft, 0, tok);
        if (idx < 0) return 0;
        const llama_pos pos_arr[4] = { pos0 + i, pos0 + i, pos0 + i, 0 };
        if (!llama_batch_ext_set_pos(df.batch_draft, idx, pos_arr)) return 0;
        llama_batch_ext_set_output_logits(df.batch_draft, idx, true);
    }
    if (llama_process(df.ctx, LLAMA_PROCESS_TYPE_DECODE, df.batch_draft) != 0) {
        (void)llama_memory_seq_rm(llama_get_memory(df.ctx), 0, pos0, -1);
        return 0;
    }

    const float * lattice = llama_get_embeddings_nextn(df.ctx);
    int32_t got = 0;
    if (lattice) {
        const bool sample = (eff_temp > 0.01f);
        const float walk_temp = sample ? eff_temp : 1.0f;
        const int32_t top_k = df.selector_top_k;
        int32_t pred = 0;

        for (int32_t i = 1; i < n_blk; ++i) {
            const float * row = lattice + static_cast<size_t>(i) * static_cast<size_t>(df.n_embd_dec);
            const float * scores = row + top_k + static_cast<size_t>(pred) * static_cast<size_t>(top_k);
            int32_t argm = 0;
            for (int32_t k = 1; k < top_k; ++k) {
                if (scores[k] > scores[argm]) argm = k;
            }
            float probs[kDFlash2MaxTopK]{};
            float sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                probs[k] = std::exp((scores[k] - scores[argm]) / walk_temp);
                sum += probs[k];
            }
            // Enforce p_min in both greedy and sampled modes (upstream common/speculative.cpp parity).
            if (df.p_min > 0.0f && sum > 0.0f && (1.0f / sum) < df.p_min) {
                break;
            }
            if (sum <= 0.0f || !std::isfinite(sum)) {
                break;
            }
            for (int32_t k = 0; k < top_k; ++k) probs[k] /= sum;

            int32_t pick = argm;
            if (sample) {
                int32_t ord[kDFlash2MaxTopK];
                for (int32_t k = 0; k < top_k; ++k) ord[k] = k;
                std::sort(ord, ord + top_k, [row](int32_t a, int32_t b) { return row[a] < row[b]; });
                double u = std::uniform_real_distribution<double>(0.0, 1.0)(df.rng);
                for (int32_t a = 0; a < top_k; ++a) {
                    const int32_t k = ord[a];
                    u -= static_cast<double>(probs[k]);
                    if (u < 0.0) { pick = k; break; }
                }
                DFlash2ProbDist & qd = out_qdist[got];
                qd.n = top_k;
                qd.top1_p = probs[argm];
                for (int32_t k = 0; k < top_k; ++k) {
                    qd.ids[k] = static_cast<int32_t>(row[k]);
                    qd.probs[k] = probs[k];
                }
            } else {
                out_qdist[got].n = 0;
                out_qdist[got].top1_p = probs[argm];
            }
            const llama_token tok = static_cast<llama_token>(row[pick]);
            const int32_t n_vocab = s->vocab ? llama_vocab_n_tokens(s->vocab) : 0;
            if (tok < 0 || (n_vocab > 0 && tok >= n_vocab)) break;
            out_draft[got] = tok;
            out_from_df[got] = true;
            ++got;
            pred = pick;
        }
    }
    (void)llama_memory_seq_rm(llama_get_memory(df.ctx), 0, pos0, -1);
    return got;
}

static inline float qdist_prob_of(const DFlash2ProbDist & qd, int32_t tok) {
    for (int32_t i = 0; i < qd.n; ++i) {
        if (qd.ids[i] == tok) return qd.probs[i];
    }
    return 0.0f;
}

static inline float tdist_prob_of(const TargetProbDist & pd, int32_t tok) {
    for (int32_t i = 0; i < pd.n; ++i) {
        if (pd.ids[i] == tok) return pd.probs[i];
    }
    return 0.0f;
}

static inline bool gen_ring_has_token(const MochiDS4Session * s, int32_t tok) {
    for (int32_t i = 0; i < s->gen_ring_len; ++i) {
        if (s->gen_ring[i] == tok) return true;
    }
    return false;
}

static inline float session_logit_bias_of(const MochiDS4Session * s, int32_t tok) {
    if (s->logit_bias.empty()) return 0.0f;
    auto it = std::lower_bound(s->logit_bias.begin(), s->logit_bias.end(), tok,
                               [](const llama_logit_bias & lb, int32_t t) { return lb.token < t; });
    return (it != s->logit_bias.end() && it->token == tok) ? it->bias : 0.0f;
}

// Exact target argmax with presence_penalty and logit_bias (fixes step-0 cur_smpl==NULL & dead cur_ppen bugs).
static llama_token compute_target_argmax(const MochiDS4Session * s, const float * logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) return -1;
    const bool use_pen = (s->presence_penalty > 0.0f && s->gen_ring_len > 0);
    const bool use_bias = !s->logit_bias.empty();
    int32_t best_i = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (use_pen && gen_ring_has_token(s, i)) v -= s->presence_penalty;
        if (use_bias) v += session_logit_bias_of(s, i);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return static_cast<llama_token>(best_i);
}

// Exact target distribution mirroring the llama_sampler chain:
// penalties -> logit_bias -> top_k(40) -> top_p -> min_p -> temp -> softmax.
static void compute_target_dist(
    const MochiDS4Session * s,
    const float * logits,
    int32_t n_vocab,
    float eff_temp,
    TargetProbDist & out
) {
    out.n = 0;
    if (!logits || n_vocab <= 0) return;
    if (eff_temp <= 0.01f) {
        const llama_token best = compute_target_argmax(s, logits, n_vocab);
        if (best >= 0) {
            out.ids[0] = best;
            out.probs[0] = 1.0f;
            out.n = 1;
        }
        return;
    }

    const bool use_pen = (s->presence_penalty > 0.0f && s->gen_ring_len > 0);
    const bool use_bias = !s->logit_bias.empty();

    int32_t ids[kTargetTopK]{};
    float vals[kTargetTopK]{};
    int32_t k = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (k == kTargetTopK && !use_bias && v <= vals[kTargetTopK - 1]) continue;
        if (use_pen && gen_ring_has_token(s, i)) v -= s->presence_penalty;
        if (use_bias) v += session_logit_bias_of(s, i);
        if (k == kTargetTopK && v <= vals[kTargetTopK - 1]) continue;
        int32_t pos = (k < kTargetTopK) ? k++ : (kTargetTopK - 1);
        while (pos > 0 && vals[pos - 1] < v) {
            vals[pos] = vals[pos - 1];
            ids[pos] = ids[pos - 1];
            --pos;
        }
        vals[pos] = v;
        ids[pos] = i;
    }
    if (k <= 0) return;

    // top_p (llama_sampler_top_p_apply uses raw-logit softmax at T=1, keeping >= 1).
    if (s->top_p > 0.0f && s->top_p < 1.0f && k > 1) {
        float z = 0.0f;
        float rp[kTargetTopK];
        for (int32_t i = 0; i < k; ++i) {
            rp[i] = std::exp(vals[i] - vals[0]);
            z += rp[i];
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
        float cum = 0.0f;
        int32_t keep = k;
        for (int32_t i = 0; i < k; ++i) {
            cum += rp[i] * inv_z;
            if (cum >= s->top_p) {
                keep = i + 1;
                break;
            }
        }
        k = std::max<int32_t>(1, keep);
    }

    // min_p (llama_sampler_min_p_apply filters logit >= max_logit + logf(min_p), keeping >= 1).
    if (s->min_p > 0.0f && s->min_p < 1.0f && k > 1) {
        const float min_logit = vals[0] + std::log(s->min_p);
        int32_t keep = 1;
        while (keep < k && vals[keep] >= min_logit) ++keep;
        k = keep;
    }

    // temp + softmax (matching llama_sampler_temp_impl + dist).
    const float inv_t = 1.0f / eff_temp;
    float z = 0.0f;
    for (int32_t i = 0; i < k; ++i) {
        out.ids[i] = ids[i];
        out.probs[i] = std::exp((vals[i] - vals[0]) * inv_t);
        z += out.probs[i];
    }
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
    for (int32_t i = 0; i < k; ++i) out.probs[i] *= inv_z;
    out.n = k;
}

static llama_token sample_target_dist(const TargetProbDist & pd, std::mt19937 & rng) {
    if (pd.n <= 0) return -1;
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (int32_t i = 0; i < pd.n; ++i) {
        u -= static_cast<double>(pd.probs[i]);
        if (u <= 0.0 || i + 1 == pd.n) return static_cast<llama_token>(pd.ids[i]);
    }
    return static_cast<llama_token>(pd.ids[0]);
}

static llama_token sample_residual_dist(const TargetProbDist & pd, const DFlash2ProbDist & qd, std::mt19937 & rng) {
    float res[kTargetTopK]{};
    float z = 0.0f;
    for (int32_t i = 0; i < pd.n; ++i) {
        const float pr = std::max(0.0f, pd.probs[i] - qdist_prob_of(qd, pd.ids[i]));
        res[i] = pr;
        z += pr;
    }
    if (z <= 1e-9f) return sample_target_dist(pd, rng);
    double u = std::uniform_real_distribution<double>(0.0, static_cast<double>(z))(rng);
    for (int32_t i = 0; i < pd.n; ++i) {
        if (res[i] <= 0.0f) continue;
        u -= static_cast<double>(res[i]);
        if (u <= 0.0) return static_cast<llama_token>(pd.ids[i]);
    }
    return static_cast<llama_token>(pd.ids[0]);
}

static uint64_t session_kv_env_hash(const MochiDS4Session *s) {
    struct stat st{};
    uint64_t fsz = 0;
    if (!s->gguf_path.empty() && stat(s->gguf_path.c_str(), &st) == 0 && st.st_size > 0) {
        fsz = static_cast<uint64_t>(st.st_size);
    }
    const uint64_t fp[4] = {
        static_cast<uint64_t>(s->n_ctx),
        static_cast<uint64_t>(kMochiKVVer),
        fsz,
        static_cast<uint64_t>(s->n_ubatch),
    };
    uint64_t h[2];
    kv_hash_init_and_compute(h, fp, sizeof(fp));
    if (!s->gguf_path.empty()) {
        kv_hash_update(h, s->gguf_path.data(), s->gguf_path.size());
    }
    return h[0] ^ (h[1] * 0x9e3779b185ebca87ULL);
}

static bool session_kv_try_load_one(MochiDS4Session *s, llama_context *target_ctx, const char *suffix, const llama_token *toks, int32_t pfx) {
    std::string path, tmp;
    if (!s || !target_ctx || !kv_cache_paths(path, tmp, suffix)) return false;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = false, drop_stale = false;
    struct stat st{};
    MochiKVHeader hdr{};
    const uint64_t eh = session_kv_env_hash(s);
    uint64_t th[2], dh[2];
    kv_hash_init_and_compute(th, toks, static_cast<size_t>(pfx) * sizeof(llama_token));
    if (fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) >= sizeof(hdr) + 12 &&
        kv_io_all(fd, &hdr, sizeof(hdr), 0, false) &&
        hdr.magic == kMochiKVMagic && hdr.ver == kMochiKVVer &&
        hdr.n_ctx == static_cast<uint32_t>(s->n_ctx) && hdr.env_hash == eh) {
        if (hdr.n_tok == static_cast<uint32_t>(pfx) && hdr.tok_h0 == th[0] && hdr.tok_h1 == th[1] &&
            hdr.data_len >= 12 && hdr.data_len <= kKVMaxBytes &&
            (static_cast<uint64_t>(st.st_size) - sizeof(hdr)) == hdr.data_len) {
            std::vector<uint8_t> buf(static_cast<size_t>(hdr.data_len));
            if (kv_io_all(fd, buf.data(), buf.size(), sizeof(hdr), false)) {
                kv_hash_init_and_compute(dh, buf.data(), buf.size());
                if (dh[0] == hdr.data_h0 && dh[1] == hdr.data_h1) {
                    llama_memory_t mem = llama_get_memory(target_ctx);
                    llama_memory_clear(mem, true);
                    size_t read_n = llama_state_seq_set_data(target_ctx, buf.data(), buf.size(), 0);
                    llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
                    if (read_n == buf.size() && pmax == pfx - 1) {
                        ok = true;
                    } else {
                        llama_memory_clear(mem, true);
                        drop_stale = true;
                    }
                } else {
                    drop_stale = true;
                }
            }
        }
    } else {
        drop_stale = true;
    }
    close(fd);
    if (drop_stale) unlink(path.c_str());
    return ok;
}

static bool session_kv_try_load_mtph(MochiDS4Session *s, const llama_token *toks, int32_t pfx) {
    std::string path, tmp;
    if (!s || !s->mtp.enabled || !toks || pfx <= 0 || !kv_cache_paths(path, tmp, "_mtph")) return false;
    const size_t want_bytes = static_cast<size_t>(s->mtp.n_embd_out) * sizeof(float);
    if (want_bytes == 0 || s->mtp.pending_h.size() * sizeof(float) != want_bytes) return false;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = false, drop_stale = false;
    struct stat st{};
    MochiKVHeader hdr{};
    const uint64_t eh = session_kv_env_hash(s);
    uint64_t th[2], dh[2];
    kv_hash_init_and_compute(th, toks, static_cast<size_t>(pfx) * sizeof(llama_token));
    if (fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) == sizeof(hdr) + want_bytes &&
        kv_io_all(fd, &hdr, sizeof(hdr), 0, false) &&
        hdr.magic == kMochiKVMagic && hdr.ver == kMochiKVVer &&
        hdr.n_ctx == static_cast<uint32_t>(s->n_ctx) && hdr.env_hash == eh &&
        hdr.n_tok == static_cast<uint32_t>(pfx) && hdr.tok_h0 == th[0] && hdr.tok_h1 == th[1] &&
        hdr.data_len == want_bytes) {
        std::vector<uint8_t> buf(want_bytes);
        if (kv_io_all(fd, buf.data(), want_bytes, sizeof(hdr), false)) {
            kv_hash_init_and_compute(dh, buf.data(), want_bytes);
            if (dh[0] == hdr.data_h0 && dh[1] == hdr.data_h1) {
                std::memcpy(s->mtp.pending_h.data(), buf.data(), want_bytes);
                std::fill(s->mtp.recent_pos.begin(), s->mtp.recent_pos.end(), -1);
                s->mtp.recent_head = 0;
                native_mtp_record_h(s->mtp, pfx - 1, s->mtp.pending_h.data());
                ok = true;
            } else {
                drop_stale = true;
            }
        } else {
            drop_stale = true;
        }
    } else {
        drop_stale = true;
    }
    close(fd);
    if (drop_stale) unlink(path.c_str());
    return ok;
}

static void session_kv_try_save_mtph(MochiDS4Session *s, const llama_token *toks, int32_t pfx) {
    std::string path, tmp;
    if (!s || !s->mtp.enabled || !kv_cache_paths(path, tmp, "_mtph")) return;
    const size_t nbytes = static_cast<size_t>(s->mtp.n_embd_out) * sizeof(float);
    if (nbytes == 0 || s->mtp.pending_h.size() * sizeof(float) != nbytes) return;
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return;
    uint64_t th[2], dh[2];
    kv_hash_init_and_compute(th, toks, static_cast<size_t>(pfx) * sizeof(llama_token));
    kv_hash_init_and_compute(dh, s->mtp.pending_h.data(), nbytes);
    MochiKVHeader hdr{};
    hdr.magic = kMochiKVMagic;
    hdr.ver = kMochiKVVer;
    hdr.n_tok = static_cast<uint32_t>(pfx);
    hdr.n_ctx = static_cast<uint32_t>(s->n_ctx);
    hdr.env_hash = session_kv_env_hash(s);
    hdr.tok_h0 = th[0];
    hdr.tok_h1 = th[1];
    hdr.data_len = nbytes;
    hdr.data_h0 = dh[0];
    hdr.data_h1 = dh[1];
    bool ok = kv_io_all(fd, &hdr, sizeof(hdr), 0, true) &&
              kv_io_all(fd, s->mtp.pending_h.data(), nbytes, sizeof(hdr), true);
    close(fd);
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
    }
}

static bool session_kv_try_load(MochiDS4Session *s, const llama_token *toks, int32_t pfx) {
    if (!session_kv_try_load_one(s, s->ctx, "", toks, pfx)) return false;
    if (s->mtp.enabled) {
        if (!session_kv_try_load_one(s, s->mtp.ctx, "_mtp", toks, pfx) ||
            !session_kv_try_load_mtph(s, toks, pfx)) {
            llama_memory_clear(llama_get_memory(s->ctx), true);
            native_mtp_clear(s->mtp);
            return false;
        }
        s->mtp.kv_pos = pfx;
    } else if (s->dflash2.enabled) {
        if (!session_kv_try_load_one(s, s->dflash2.ctx, "_dflash2", toks, pfx)) {
            llama_memory_clear(llama_get_memory(s->ctx), true);
            llama_memory_clear(llama_get_memory(s->dflash2.ctx), true);
            s->dflash2.kv_pos = 0;
            return false;
        }
        s->dflash2.kv_pos = pfx;
    }
    return true;
}

static void session_kv_try_save_one(MochiDS4Session *s, llama_context *target_ctx, const char *suffix, const llama_token *toks, int32_t pfx) {
    std::string path, tmp;
    if (!s || !target_ctx || !kv_cache_paths(path, tmp, suffix)) return;
    size_t sz = llama_state_seq_get_size(target_ctx, 0);
    if (sz < 12 || sz > kKVMaxBytes) return;
    std::vector<uint8_t> buf(sz);
    size_t got = llama_state_seq_get_data(target_ctx, buf.data(), buf.size(), 0);
    if (got < 12 || got > kKVMaxBytes) return;
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return;
    uint64_t th[2], dh[2];
    kv_hash_init_and_compute(th, toks, static_cast<size_t>(pfx) * sizeof(llama_token));
    kv_hash_init_and_compute(dh, buf.data(), got);
    MochiKVHeader hdr{};
    hdr.magic = kMochiKVMagic;
    hdr.ver = kMochiKVVer;
    hdr.n_tok = static_cast<uint32_t>(pfx);
    hdr.n_ctx = static_cast<uint32_t>(s->n_ctx);
    hdr.env_hash = session_kv_env_hash(s);
    hdr.tok_h0 = th[0];
    hdr.tok_h1 = th[1];
    hdr.data_len = got;
    hdr.data_h0 = dh[0];
    hdr.data_h1 = dh[1];
    bool ok = kv_io_all(fd, &hdr, sizeof(hdr), 0, true) && kv_io_all(fd, buf.data(), got, sizeof(hdr), true);
    close(fd);
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
    }
}

static void session_kv_try_save(MochiDS4Session *s, const llama_token *toks, int32_t pfx) {
    session_kv_try_save_one(s, s->ctx, "", toks, pfx);
    if (s->mtp.enabled) {
        session_kv_try_save_one(s, s->mtp.ctx, "_mtp", toks, pfx);
        session_kv_try_save_mtph(s, toks, pfx);
    } else if (s->dflash2.enabled) {
        session_kv_try_save_one(s, s->dflash2.ctx, "_dflash2", toks, pfx);
    }
}

static llama_token apply_loop_guard(MochiDS4Session *s, llama_token tok) {
    if (!s || tok < 0) return tok;
    if (s->tok_think_beg >= 0 && s->tok_think_end >= 0 && (tok == s->tok_think_beg || tok == s->tok_think_end)) {
        s->kv_in_think = (tok == s->tok_think_beg) ? 1 : 0;
        s->gen_ring_len = 0;
        if (s->kv_in_think) { s->think_toks = 0; s->think_4g_hits = 0; s->think_last_4g = 0; }
        return tok;
    }
    int32_t n = s->gen_ring_len;
    if (n < kGenRingCap) {
        s->gen_ring[n++] = tok;
        s->gen_ring_len = n;
    } else {
        std::memmove(s->gen_ring, s->gen_ring + 1, static_cast<size_t>(kGenRingCap - 1) * sizeof(int32_t));
        s->gen_ring[kGenRingCap - 1] = tok;
    }
    const bool in_think = (s->kv_in_think != 0);
    if (in_think) s->think_toks++;

    int hit = 0;
    for (int L = 1; L <= 48 && !hit; ++L) {
        const int reps = (L == 1) ? (in_think ? 8 : 10) : (L <= 3) ? (in_think ? 5 : 6) : (in_think ? 3 : 4);
        if (reps * L > n) continue;
        bool eq = true;
        for (int r = 1; r < reps && eq; ++r) {
            for (int i = 0; i < L; ++i) {
                if (s->gen_ring[n - (r + 1) * L + i] != s->gen_ring[n - L + i]) { eq = false; break; }
            }
        }
        if (eq) hit = 1;
    }
    if (!hit && in_think && n >= 28 && (s->think_toks - s->think_last_4g) >= 8) {
        const int32_t *gr = s->gen_ring;
        for (int i = 0; i <= n - 28; ++i) {
            if (gr[i] == gr[n - 4] && gr[i + 1] == gr[n - 3] && gr[i + 2] == gr[n - 2] && gr[i + 3] == gr[n - 1]) {
                s->think_last_4g = s->think_toks;
                if (++s->think_4g_hits >= 6 && s->think_toks >= 180) hit = 2;
                break;
            }
        }
    }
    if (hit) {
        s->gen_ring_len = 0;
        if (in_think && s->tok_think_end >= 0) { s->kv_in_think = 0; return s->tok_think_end; }
        return s->tok_eos >= 0 ? s->tok_eos : (s->tok_im_end >= 0 ? s->tok_im_end : llama_vocab_eos(s->vocab));
    }
    return tok;
}

static std::string render_chat_prompt(
    const MochiDS4Session *s,
    const std::vector<TurnMsg> &msgs,
    bool add_assistant
) {
    // Exact Qwen4-35B-A3B.jinja formatting (llama_chat_apply_template lacks Jinja execution).
    if (s->is_qwen4) {
        const char *effort = (s->thinking_effort >= 2) ? "high" : "low";
        std::string out = "<|im_start|>system\nReasoning effort is set to ";
        out += effort;
        out += ".<|im_end|>\n";
        if (!s->system_prompt.empty()) {
            out += "<|im_start|>system\n";
            out += s->system_prompt;
            out += "<|im_end|>\n";
        }
        for (const auto &m : msgs) {
            if (m.role == "system" || m.role == "developer") {
                out += "<|im_start|>system\n";
                out += m.content;
                out += "<|im_end|>\n";
            } else if (m.role == "assistant") {
                out += "<|im_start|>assistant\n";
                const size_t close_pos = m.content.find("</think>");
                if (close_pos != std::string::npos) {
                    if (m.content.rfind("<think>", 0) != 0) out += "<think>";
                    out += m.content;
                } else {
                    out += "<think></think>";
                    out += m.content;
                }
                out += "<|im_end|>\n";
            } else if (m.role == "tool") {
                out += "<|im_start|>tool\n";
                out += m.content;
                out += "\n<|im_end|>\n";
            } else {
                out += "<|im_start|>user\n";
                out += m.content;
                out += "<|im_end|>\n";
            }
        }
        if (add_assistant) {
            out += "<|im_start|>assistant\n<think>";
            if (s->thinking_effort == 0) {
                out += "</think>";
            }
        }
        return out;
    }
    std::vector<llama_chat_message> c_msgs;
    c_msgs.reserve(msgs.size() + 1);
    if (!s->system_prompt.empty()) {
        c_msgs.push_back({"system", s->system_prompt.c_str()});
    }
    for (const auto &m : msgs) {
        c_msgs.push_back({m.role.c_str(), m.content.c_str()});
    }
    const char *tmpl = llama_model_chat_template(s->model, nullptr);
    const bool is_ds41 = (tmpl && std::strstr(tmpl, "<\xEF\xBD\x9C""System\xEF\xBD\x9C>") != nullptr);
    if (tmpl && tmpl[0] != '\0' && !is_ds41) {
        int32_t need = llama_chat_apply_template(tmpl, c_msgs.data(), c_msgs.size(), add_assistant, nullptr, 0);
        if (need > 0 && need < 2 * 1024 * 1024) {
            std::string out(static_cast<size_t>(need) + 1, '\0');
            int32_t written = llama_chat_apply_template(
                tmpl, c_msgs.data(), c_msgs.size(), add_assistant, out.data(), static_cast<int32_t>(out.size())
            );
            if (written > 0) {
                out.resize(static_cast<size_t>(written));
                return out;
            }
        }
    }
    // Native DeepSeek-V4.1 format (llama_chat_apply_template lacks Jinja and drops BOS/System/effort/<think>)
    if (is_ds41) {
        const bool thinking = (s->thinking_effort != 0);
        const int32_t eff = s->thinking_effort;
        int32_t budget = (eff == 1) ? 25 : (eff == 2) ? 50 : (eff == 3) ? 75 : (eff < 1 ? 25 : std::min<int32_t>(eff, 100));
        int32_t env_eff = 0;
        if (parse_env_i32("MOCHI_EFFORT", 100, &env_eff) && env_eff >= 1) budget = env_eff;
        const bool first_msg_is_sys = (s->system_prompt.empty() && !msgs.empty() && msgs[0].role == "system");
        std::string out = "<\xEF\xBD\x9C""begin\xE2\x96\x81""of\xE2\x96\x81""sentence\xEF\xBD\x9C>";
        if (thinking || !s->system_prompt.empty() || first_msg_is_sys) {
            out += "<\xEF\xBD\x9C""System\xEF\xBD\x9C>";
        }
        if (thinking) {
            out += "Reasoning Effort: " + std::to_string(budget) +
                   " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
        }
        if (!s->system_prompt.empty()) {
            out += s->system_prompt;
        }
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto &m = msgs[i];
            if (m.role == "system") {
                if (!(i == 0 && first_msg_is_sys)) {
                    out += "<\xEF\xBD\x9C""System\xEF\xBD\x9C>";
                }
                out += m.content;
            } else if (m.role == "assistant") {
                out += "<\xEF\xBD\x9C""Assistant\xEF\xBD\x9C>";
                if (m.content.find("</think>") != std::string::npos) {
                    if (m.content.rfind("<think>", 0) != 0) out += "<think>";
                } else {
                    out += "</think>";
                }
                out += m.content;
                out += "<\xEF\xBD\x9C""end\xE2\x96\x81""of\xE2\x96\x81""sentence\xEF\xBD\x9C>";
            } else {
                out += "<\xEF\xBD\x9C""User\xEF\xBD\x9C>";
                out += m.content;
            }
        }
        if (add_assistant) {
            out += "<\xEF\xBD\x9C""Assistant\xEF\xBD\x9C>";
            out += thinking ? "<think>" : "</think>";
        }
        return out;
    }
    // Fallback DeepSeek chat markup if embedded template is absent or custom Jinja requires fallback
    std::string out;
    if (!s->system_prompt.empty()) {
        out += s->system_prompt;
        out += "\n\n";
    }
    for (const auto &m : msgs) {
        if (m.role == "assistant") {
            out += "<\xEF\xBD\x9C""Assistant\xEF\xBD\x9C>";
            out += m.content;
            out += "<\xEF\xBD\x9C""end\xE2\x96\x81""of\xE2\x96\x81""sentence\xEF\xBD\x9C>";
        } else {
            out += "<\xEF\xBD\x9C""User\xEF\xBD\x9C>";
            out += m.content;
        }
    }
    if (add_assistant) {
        out += "<\xEF\xBD\x9C""Assistant\xEF\xBD\x9C>";
    }
    return out;
}

static bool tokenize_text(
    const llama_vocab *vocab,
    const std::string &text,
    bool add_special,
    std::vector<llama_token> &out_tokens
) {
    out_tokens.clear();
    int32_t cap = std::max<int32_t>(64, static_cast<int32_t>(text.size()) + 32);
    out_tokens.resize(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out_tokens.data(), cap, add_special, true);
    if (n < 0) {
        cap = -n + 16;
        out_tokens.resize(static_cast<size_t>(cap));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out_tokens.data(), cap, add_special, true);
    }
    if (n < 0) {
        out_tokens.clear();
        return false;
    }
    out_tokens.resize(static_cast<size_t>(n));
    const llama_token bos = llama_vocab_bos(vocab);
    if (bos >= 0 && out_tokens.size() >= 2 && out_tokens[0] == bos && out_tokens[1] == bos) {
        out_tokens.erase(out_tokens.begin());
    }
    return true;
}

static llama_token resolve_single_tok(const llama_vocab *vocab, const char *text) {
    if (!vocab || !text) return -1;
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tmp;
    if (!tokenize_text(vocab, text, false, tmp) || tmp.size() != 1) {
        return -1;
    }
    const llama_token tok = tmp[0];
    if (tok < 0 || (n_vocab > 0 && tok >= n_vocab)) {
        return -1;
    }
    return tok;
}

static int32_t decode_token_span(
    MochiDS4Session *s,
    const llama_token *tokens,
    int32_t count,
    int32_t start_pos
) {
    if (count <= 0) return 0;
    if (!s->main_batch) return -1;
    const int32_t step_lim = (s->mtp.enabled || s->dflash2.enabled) ? s->n_ubatch : s->n_batch;
    int32_t pos = start_pos;
    int32_t off = 0;
    while (off < count) {
        int32_t chunk = std::min<int32_t>(step_lim, count - off);
        llama_batch_ext_clear(s->main_batch);
        for (int32_t i = 0; i < chunk; ++i) {
            const int32_t idx = llama_batch_ext_add_token(s->main_batch, 0, tokens[off + i]);
            if (idx < 0) return -1;
            const llama_pos pos_arr[4] = { pos + i, pos + i, pos + i, 0 };
            if (!llama_batch_ext_set_pos(s->main_batch, idx, pos_arr)) return -1;
            llama_batch_ext_set_output_logits(s->main_batch, idx, (off + i + 1) == count);
        }
        int32_t rc = llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->main_batch);
        if (rc != 0) return rc;
        if (s->mtp.enabled) {
            if (!native_mtp_catchup(s, tokens + off, chunk, pos)) {
                native_mtp_free(s->mtp);
            }
        } else if (s->dflash2.enabled) {
            if (!dflash2_inject_rows(s, 0, pos, chunk)) {
                dflash2_free(s->dflash2);
            } else {
                s->dflash2.kv_pos = pos + chunk;
            }
        }
        pos += chunk;
        off += chunk;
    }
    return 0;
}

extern "C" {

MochiDS4Session *ds4_open(
    const char *gguf_path,
    int32_t context_limit,
    int32_t cache_mb,
    MochiDS4Stats *stats_out
) {
    zero_stats(stats_out);
    if (!gguf_path || gguf_path[0] == '\0') {
        set_err(stats_out, "BadModelPath");
        return nullptr;
    }
    std::call_once(g_llama_init_once, []() { llama_backend_init(); });

    // Detect model architecture from GGUF metadata first, falling back to filename.
    const GGUFHeaderInfo ginfo = detect_gguf_arch(gguf_path);
    const bool is_qwen4 = (ginfo.arch == ModelArch::Qwen4);
    const bool is_gemma4_path = (ginfo.arch == ModelArch::Gemma4);
    const bool is_minicpm5_path = (ginfo.arch == ModelArch::MiniCPM5);
    const bool is_qwen35_path = (ginfo.arch == ModelArch::Qwen35);
    const bool use_non_ds41 = is_qwen4 || is_gemma4_path || is_minicpm5_path || is_qwen35_path;

    // Wire direct NVMe-to-Metal MTLIOCommandBuffer reader into tandem.cpp moe_arena.
    // Note: MTLIOFileHandle opens via URL without F_NOCACHE; F_NOCACHE applies only to POSIX pread fallback.
    uint64_t q4_ring_mib = kQ4MTLIORingMiB;
    if (is_qwen4) {
        // Default 4 x 1 MiB = 4 MiB staging fallback ring; aligned slices bypass it via zero-copy newBufferWithBytesNoCopy.
        auto parse_u32_env = [](const char * name, uint32_t def) -> uint32_t {
            const char * v = std::getenv(name);
            if (!v) return def;
            while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n' || *v == '\v' || *v == '\f') {
                ++v;
            }
            if (*v == '\0' || *v == '-') return def;
            char * endp = nullptr;
            errno = 0;
            const unsigned long p = std::strtoul(v, &endp, 10);
            if (errno != 0 || endp == v || *endp != '\0' || p > UINT32_MAX) return def;
            return static_cast<uint32_t>(p);
        };
        const uint32_t rd = parse_u32_env("MOCHI_MTLIO_RING_DEPTH", 4U);
        const uint32_t rr = parse_u32_env("MOCHI_MTLIO_RESERVE_SLOTS", 0U);
        const uint32_t sk = parse_u32_env("MOCHI_MTLIO_SLOT_KIB", 1024U);
        const size_t sb = (sk <= (UINT32_MAX / 1024U)) ? (static_cast<size_t>(sk) * 1024U) : 0U;
        if (mochi_mtlio_configure_ring_ex(rd, rr, sb) == -1) {
            (void)mochi_mtlio_configure_ring_ex(4U, 2U, 1024U * 1024U); // fail closed
        }
        uint32_t eff_rd = 4U, eff_rr = 2U;
        size_t eff_sb = 1024U * 1024U;
        mochi_mtlio_get_ring_info(&eff_rd, &eff_rr, &eff_sb);
        q4_ring_mib = (static_cast<uint64_t>(eff_rd) * static_cast<uint64_t>(eff_sb) + ((1ULL << 20) - 1ULL)) >> 20;
    }
    mochi_mtlio_init();

    const std::string dspark_path = is_qwen4 ? resolve_sidecar_path(gguf_path, "MOCHI_Q4_DSPARK_PATH", "dspark.gguf") : std::string{};
    const std::string dv_path = is_qwen4 ? resolve_sidecar_path(gguf_path, "MOCHI_Q4_MTP_DV_PATH", "q4_mtp_dv64k_freq.bin") : std::string{};
    const std::string warmlist_path = is_qwen4 ? resolve_sidecar_path(gguf_path, "MOCHI_Q4_WARMLIST_PATH", "q4_warmlist.bin") : std::string{};
    const std::string superpack_path = is_qwen4 ? resolve_sidecar_path(gguf_path, "MOCHI_Q4_SUPERPACK_PATH", "q4_trunk_superpack.bin") : std::string{};
    const bool want_superpack = is_qwen4 && !superpack_path.empty() && env_flag_enabled("MOCHI_Q4_SUPERPACK");
    const bool superpack_nocache = want_superpack && env_flag_enabled("MOCHI_Q4_SUPERPACK_NOCACHE");
    const bool superpack_opened = want_superpack && (mochi_mtlio_superpack_open(superpack_path.c_str(), superpack_nocache ? 1U : 0U) == 0);
    const bool no_mtp = env_flag_enabled("MOCHI_Q4_NO_MTP");
    const bool want_native_mtp = is_qwen4 && !no_mtp && (ginfo.nextn_layers > 0 || !ginfo.arch_from_meta);
    const bool has_dflash2 = is_qwen4 && !want_native_mtp && !dspark_path.empty() &&
                             !env_flag_enabled("MOCHI_NO_DSPARK") &&
                             !env_flag_enabled("MOCHI_Q4_NO_DSPARK");

    const bool q4_kv_q8_pre = is_qwen4 && env_flag_enabled("MOCHI_Q4_KV_Q8");
    uint32_t pre_ubatch = 256U;
    int32_t pre_env_ub = 0;
    if (parse_env_i32("MOCHI_UBATCH", 2048, &pre_env_ub) &&
        (pre_env_ub == 256 || pre_env_ub == 512 || pre_env_ub == 1024 || pre_env_ub == 2048)) {
        pre_ubatch = static_cast<uint32_t>(pre_env_ub);
    }
    const uint64_t q4_pre_comp = (pre_ubatch >= 512U) ? kQ4Compute512MiB : kQ4Compute256MiB;
    const uint64_t q4_pre_kv = q4_kv_q8_pre ? kQ4KVQ816KMiB : kQ4KV16KMiB;
    const uint64_t q4_pre_df = want_native_mtp ? kQ4NativeMTPKV16KMiB : (has_dflash2 ? kQ4DFlash2MiB : 0ULL);
    const uint64_t q4_pre_reserve = q4_pre_kv + q4_pre_comp + q4_pre_df + q4_ring_mib + kQ4MinSafeAvailMiB;
    char q4_res_buf[32]{};
    std::snprintf(q4_res_buf, sizeof(q4_res_buf), "%" PRIu64, q4_pre_reserve);
    setenv("LLAMA_MOE_ARENA_MIB", "auto", 0);
    setenv("LLAMA_MOE_ARENA_RESERVE_MIB", is_qwen4 ? q4_res_buf : "1800", is_qwen4 ? 1 : 0);
    // Default Tier-2 purgeable pool to 0 MiB: Cloud Mac XNU probe (#9) showed drop=0.0 under zero pressure,
    // so opt in via LLAMA_MOE_TIER2_MIB only after on-device iPhone Jetsam measurement.
    setenv("LLAMA_MOE_TIER2_MIB", "0", 0);
#if defined(__APPLE__) && TARGET_OS_IPHONE
    if (is_qwen4) {
        uint64_t phys_mem = 0ULL;
        size_t pm_sz = sizeof(phys_mem);
        const bool high_ram_ios = (sysctlbyname("hw.memsize", &phys_mem, &pm_sz, nullptr, 0) == 0) &&
                                  (phys_mem >= 10000000000ULL);
        setenv("LLAMA_MOE_MMAP_WARM_MIB", high_ram_ios ? "3072" : "0", 0);
    }
#else
    if (is_qwen4) {
        setenv("LLAMA_MOE_MMAP_WARM_MIB", "0", 0);
    }
#endif
    // Qwen4 max expert slice is Q4_K 589,824 B (576 KiB -> 640 KiB chunk); DS-1214 max IQ2_S is 3,690 KiB -> 4096 KiB.
    setenv("LLAMA_MOE_ARENA_CHUNK_KIB", is_qwen4 ? "640" : "4096", is_qwen4 ? 1 : 0);
    setenv("LLAMA_MOE_ARENA_ASYNC", "1", 0);
    // Continuous decayed-frequency victims (half-life 256 steps, tandem.cpp 8a4d3518 tuned for Qwen4).
    setenv("LLAMA_MOE_VRAM_FREQ", is_qwen4 ? "0.9972961" : "auto", is_qwen4 ? 1 : 0);
    setenv("LLAMA_MOE_ARENA_LFU_DECAY", is_qwen4 ? "0.9972961" : "0.965", is_qwen4 ? 1 : 0);
    if (is_qwen4 && !warmlist_path.empty()) {
        setenv("MOCHI_Q4_WARMLIST_PATH", warmlist_path.c_str(), 1);
    }
    setenv("LLAMA_MOE_COLD", "1", 0);
    if (is_qwen4) {
        // Exact lossless defaults proven by Stage 1 A/B (SV_CAP=1 and COLD_TAIL=2 corrupted output & lowered MAL).
        setenv("LLAMA_MOE_OVERLAP", "1", 0);
        setenv("LLAMA_GRAPH_POOL", "2", 0);
        setenv("LLAMA_GRAPH_POOL_MIB", "96", 0);
        setenv("LLAMA_KV_TAIL_Q8_LAYERS", "2", 0);
        setenv("LLAMA_MOE_MTLIO_DIRECT", "1", 0);
        setenv("LLAMA_MOE_SPEC_VERIFY_COLD_CAP", "-1", 0);
        setenv("LLAMA_MOE_SPEC_VERIFY_EDGE_COLD_CAP", "-1", 0);
        setenv("LLAMA_MOE_SPEC_VERIFY_DECAY", "0.65", 0);
        setenv("LLAMA_MOE_COLD_TAIL_MAX_DROP", "0", 0);
        setenv("LLAMA_MOE_COLD_TAIL_MIN_RANK", "6", 0);
        setenv("LLAMA_MOE_EXACT_EDGE", "4", 0);
        if (want_native_mtp) {
            setenv("LLAMA_MTP_EXPERT_TYPE", "q4_K", 0);
            setenv("LLAMA_MTP_DRAFT_TYPE", "q4_K", 0);
            setenv("LLAMA_MTP_CHAIN", "1", 0);
            setenv("LLAMA_MTP_DRAFT_VOCAB", !dv_path.empty() ? dv_path.c_str() : "65536", 0);
        }
    }

    const double t0 = now_sec();

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    const llama_model_tensor_buft_override overrides[] = {
        {"token_embd\\.weight", cpu_buft},
        {"per_layer_token_embd", cpu_buft},
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", cpu_buft},
        {nullptr, nullptr},
    };
    // Exact Qwen4-35B-A3B overrides: stream PLE, token_embd, and ONLY trunk routed experts so MTP blk.40 stays on Metal.
    // GGUF block_count holds n_layer_all (trunk + nextn_predict_layers), so subtract nextn_layers!
    const uint32_t n_trunk = (ginfo.block_count > ginfo.nextn_layers)
        ? (ginfo.block_count - ginfo.nextn_layers)
        : 40U;
    const std::string trunk_exps_re = build_trunk_exps_regex(n_trunk);
    const llama_model_tensor_buft_override qwen4_overrides[] = {
        {"token_embd\\.weight", cpu_buft},
        {"per_layer_token_embd", cpu_buft},
        {trunk_exps_re.c_str(), cpu_buft},
        {nullptr, nullptr},
    };
    const llama_model_tensor_buft_override ple_only_overrides[] = {
        {"per_layer_token_embd", cpu_buft},
        {nullptr, nullptr},
    };
    const llama_model_tensor_buft_override mc5_stream_overrides[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", cpu_buft},
        {nullptr, nullptr},
    };

    int32_t safe_ngl = 99;
    [[maybe_unused]] uint64_t avail_mib = 0ULL;
    bool mc5_streaming = false;
    [[maybe_unused]] uint64_t mc5_gguf_bytes = 0ULL;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    const uint64_t mc5_kv_bpt = env_flag_enabled("MOCHI_MC5_KV_IQ4NL") ? 8064ULL
                              : (env_flag_enabled("MOCHI_MC5_KV_TAILQ8") ? 8576ULL : 15232ULL);
    const bool mc5_maskless = env_flag_enabled("LLAMA_FA_IMPLICIT_CAUSAL");
    const size_t avail_bytes = os_proc_available_memory();
    avail_mib = static_cast<uint64_t>(avail_bytes / (1024ULL * 1024ULL));
    if (avail_mib >= 2400ULL) {
        safe_ngl = 99;
    } else if (avail_mib >= 1800ULL) {
        safe_ngl = 24;
    } else if (avail_mib > 0ULL) {
        safe_ngl = 8;
    }
    if (is_minicpm5_path && avail_bytes > 0ULL) {
        int gfd = open(gguf_path, O_RDONLY);
        if (gfd >= 0) {
            struct stat gst{};
            if (fstat(gfd, &gst) == 0 && gst.st_size > 0) {
                mc5_gguf_bytes = static_cast<uint64_t>(gst.st_size);
            }
            close(gfd);
        }
        const uint64_t mc5_pre_ctx = static_cast<uint64_t>(std::clamp<int32_t>(context_limit > 0 ? context_limit : 32768, 1024, 32768));
        uint64_t mc5_pre_ub = (avail_mib >= 3600ULL) ? 512ULL : 256ULL;
        int32_t mc5_env_ub = 0;
        if (parse_env_i32("MOCHI_UBATCH", 2048, &mc5_env_ub) &&
            (mc5_env_ub == 256 || mc5_env_ub == 512 || mc5_env_ub == 1024 || mc5_env_ub == 2048)) {
            mc5_pre_ub = static_cast<uint64_t>(mc5_env_ub);
        }
        const uint64_t mc5_pre_kv_mb = ((mc5_pre_ctx * mc5_kv_bpt) + 1048575ULL) >> 20;
        const uint64_t mc5_pre_mask_mb = mc5_maskless ? 0ULL : (((mc5_pre_ctx * mc5_pre_ub * 2ULL) + 1048575ULL) >> 20);
        // Post-app reserve matching build_great_sage_ipa.py:295-307 (kv + mask + 89 compute + 32 ring + 128 safe).
        // [DEVICE CAPTURE REQUIRED] for unallocatedNonRoutedMiB and 889.5 vs 851.4.
        const uint64_t mc5_pre_res_mb = mc5_pre_kv_mb + mc5_pre_mask_mb + 89ULL + 32ULL + 128ULL;
        const uint64_t kMC5ReserveBytes = mc5_pre_res_mb * 1024ULL * 1024ULL;
        if (mc5_gguf_bytes > 0ULL && (avail_bytes <= kMC5ReserveBytes || mc5_gguf_bytes > (avail_bytes - kMC5ReserveBytes))) {
            mc5_streaming = true;
        }
    }
#endif

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = (is_minicpm5_path || is_qwen4) ? 99 : safe_ngl;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = is_qwen4 ? LLAMA_LAZY_MODE_ON
                      : ((is_minicpm5_path && mc5_streaming) ? LLAMA_LAZY_MODE_ON
                      : (ginfo.has_ple ? LLAMA_LAZY_MODE_ON
                      : (use_non_ds41 ? LLAMA_LAZY_MODE_OFF : LLAMA_LAZY_MODE_ON)));
    mparams.tensor_buft_overrides = is_qwen4 ? qwen4_overrides
                                  : ((is_minicpm5_path && mc5_streaming) ? mc5_stream_overrides
                                  : (ginfo.has_ple ? ple_only_overrides
                                  : (use_non_ds41 ? nullptr : overrides)));
    mparams.use_extra_bufts = false;
    mparams.check_tensors = false;
    mparams.load_mtp = want_native_mtp;

    llama_model *model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        set_err(stats_out, "DS4ModelLoadFailed");
        return nullptr;
    }

    const int32_t max_ctx = is_minicpm5_path ? 32768 : (is_qwen4 ? 16384 : 8192);
    int32_t eff_ctx = std::clamp<int32_t>(context_limit > 0 ? context_limit : max_ctx, 1024, max_ctx);
    uint32_t eff_ubatch = 256U;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    eff_ubatch = is_qwen4 ? 256U : ((avail_mib >= 3600ULL) ? 512U : 256U);
#endif
    int32_t env_ub = 0;
    if (parse_env_i32("MOCHI_UBATCH", 2048, &env_ub) &&
        (env_ub == 256 || env_ub == 512 || env_ub == 1024 || env_ub == 2048)) {
        eff_ubatch = static_cast<uint32_t>(env_ub);
    }

    const bool q4_kv_q8 = is_qwen4 && env_flag_enabled("MOCHI_Q4_KV_Q8");
    const ggml_type eff_kv_type = is_qwen4 ? (q4_kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0) : GGML_TYPE_Q8_0;

    // Exact post-load Tier-1 cache budget (zero DS-1214 1920 cap and zero double-subtracted 2015.6 dense / 85 app).
    size_t eff_moe_cache_bytes = 0ULL;
    if (is_qwen4) {
        const uint64_t kv_16k = q4_kv_q8 ? kQ4KVQ816KMiB : kQ4KV16KMiB;
        const uint64_t kv_mb = (static_cast<uint64_t>(eff_ctx) > 16384ULL)
            ? ((kv_16k * static_cast<uint64_t>(eff_ctx) + 16383ULL) / 16384ULL)
            : kv_16k;
        const uint64_t comp_mb = (eff_ubatch >= 512U) ? kQ4Compute512MiB : kQ4Compute256MiB;
        const uint64_t df_mb = want_native_mtp ? kQ4NativeMTPKV16KMiB : (has_dflash2 ? kQ4DFlash2MiB : 0ULL);
        [[maybe_unused]] const uint64_t post_res_mb = kv_mb + comp_mb + df_mb + q4_ring_mib + kQ4MinSafeAvailMiB;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        const uint64_t post_avail_mib = static_cast<uint64_t>(os_proc_available_memory() / (1024ULL * 1024ULL));
        if (post_avail_mib > post_res_mb) {
            const uint64_t max_mib = std::min<uint64_t>(post_avail_mib - post_res_mb, kQ4MaxTier1MiB);
            const uint64_t req_mib = (cache_mb > 0 && cache_mb != 1920)
                ? std::min<uint64_t>(static_cast<uint64_t>(cache_mb), max_mib)
                : max_mib;
            eff_moe_cache_bytes = static_cast<size_t>(std::max<uint64_t>(512ULL, req_mib)) * 1024ULL * 1024ULL;
        }
#else
        const uint64_t req_mib = (cache_mb > 0 && cache_mb != 1920) ? static_cast<uint64_t>(cache_mb) : 512ULL;
        eff_moe_cache_bytes = static_cast<size_t>(std::clamp<uint64_t>(req_mib, 2ULL, 512ULL)) * 1024ULL * 1024ULL;
#endif
    } else if (is_minicpm5_path) {
        if (mc5_streaming) {
#if defined(__APPLE__) && TARGET_OS_IPHONE
            const uint64_t post_avail_mib = static_cast<uint64_t>(os_proc_available_memory() / (1024ULL * 1024ULL));
            const uint64_t n_ctx_u = static_cast<uint64_t>(eff_ctx);
            const uint64_t kv_mb = ((n_ctx_u * mc5_kv_bpt) + 1048575ULL) >> 20;
            const uint64_t mask_mb = mc5_maskless ? 0ULL : (((n_ctx_u * static_cast<uint64_t>(eff_ubatch) * 2ULL) + 1048575ULL) >> 20);
            // Exact post-load formula matching build_great_sage_ipa.py:295-307.
            // [DEVICE CAPTURE REQUIRED] for unallocatedNonRoutedMiB and 889.5 vs 851.4.
            const uint64_t post_res_mb = kv_mb + mask_mb + 89ULL + 32ULL + 128ULL;
            if (post_avail_mib > post_res_mb) {
                const uint64_t mc5_routed_cap_mib = (mc5_gguf_bytes > (890ULL << 20)) ? ((mc5_gguf_bytes >> 20) - 890ULL) : 7200ULL;
                const uint64_t mc5_max_mib = std::min<uint64_t>(post_avail_mib - post_res_mb, mc5_routed_cap_mib);
                // Ignore stale DS-763B <=1920 MiB caller defaults on MiniCPM5 streaming.
                const uint64_t mc5_req_mib = (cache_mb > 1920)
                    ? std::min<uint64_t>(static_cast<uint64_t>(cache_mb), mc5_max_mib)
                    : mc5_max_mib;
                eff_moe_cache_bytes = static_cast<size_t>(mc5_req_mib) * 1024ULL * 1024ULL;
            }
#endif
        }
    } else {
        int32_t req_cache_mb = (cache_mb > 0) ? std::min<int32_t>(cache_mb, 1920) : 1664;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        // Post-model_load delta equation; [DEVICE CAPTURE REQUIRED] to itemize unallocatedNonRouted + kv + compute + ring.
        const uint64_t post_avail_mib = static_cast<uint64_t>(os_proc_available_memory() / (1024ULL * 1024ULL));
        const uint64_t ds41_min_safe_mib = 512ULL;
        const uint64_t ds41_res_mib = ds41_min_safe_mib;
        if (post_avail_mib > ds41_res_mib) {
            const uint64_t max_mib = std::min<uint64_t>(post_avail_mib - ds41_res_mib, 1920ULL);
            eff_moe_cache_bytes = static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(req_cache_mb), max_mib)) * 1024ULL * 1024ULL;
        }
#else
        eff_moe_cache_bytes = static_cast<size_t>(std::min<int32_t>(req_cache_mb, 192)) * 1024ULL * 1024ULL;
#endif
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(eff_ctx);
    cparams.n_batch = 1024;
    cparams.n_ubatch = eff_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = is_qwen4 ? 16U : 0U;
    cparams.n_threads = resolve_env_threads("MOCHI_N_THREADS", 6);
    cparams.n_threads_batch = resolve_env_threads("MOCHI_N_THREADS_BATCH", 6);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = eff_kv_type;
    cparams.type_v = eff_kv_type;
#if defined(MOCHI_HAS_KV_SWA_SPLIT)
    // Opt-in split KV cache (matches runtime/mochi_engine_kv_swa_split.patch):
    // set MOCHI_GEMMA4_KV_SWA_TYPE=q4_0|q8_0|f16 (default: inherit type_k/type_v).
    if (is_gemma4_path) {
        const char *swa_env = std::getenv("MOCHI_GEMMA4_KV_SWA_TYPE");
        if (swa_env && swa_env[0] != '\0') {
            if (std::strcmp(swa_env, "q4_0") == 0) {
                cparams.type_k_swa = GGML_TYPE_Q4_0;
                cparams.type_v_swa = GGML_TYPE_Q4_0;
            } else if (std::strcmp(swa_env, "q8_0") == 0) {
                cparams.type_k_swa = GGML_TYPE_Q8_0;
                cparams.type_v_swa = GGML_TYPE_Q8_0;
            } else if (std::strcmp(swa_env, "f16") == 0) {
                cparams.type_k_swa = GGML_TYPE_F16;
                cparams.type_v_swa = GGML_TYPE_F16;
            }
        }
    }
#endif
    cparams.offload_kqv = true;
    cparams.moe_cache_size = eff_moe_cache_bytes;
    cparams.moe_cache_cpu_share = resolve_env_f32_clamped("MOCHI_MOE_CPU_SHARE", 0.0f, 1.0f, 0.5f);
    cparams.no_perf = true;

    // Control vector steering is exposed via ds4_set_cvec(...) below (Gemma 4: 12..24, MiniCPM5: 10..22).

    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        set_err(stats_out, "DS4ContextInitFailed");
        return nullptr;
    }
    llama_batch_ext *main_batch = llama_batch_ext_init(ctx);
    if (!main_batch) {
        llama_free(ctx);
        llama_model_free(model);
        set_err(stats_out, "DS4BatchInitFailed");
        return nullptr;
    }

    auto *s = new MochiDS4Session();
    s->model = model;
    s->ctx = ctx;
    s->main_batch = main_batch;
    s->vocab = llama_model_get_vocab(model);
    s->gguf_path = gguf_path;
    s->arch_name = is_qwen4 ? "qwen4" : (is_minicpm5_path ? "minicpm5" : (is_gemma4_path ? "gemma4" : (use_non_ds41 ? "other" : "ds41")));
    s->eff_kv_type_name = (eff_kv_type == GGML_TYPE_Q4_0) ? "q4_0" : "q8_0";
    s->eff_moe_cache_bytes = eff_moe_cache_bytes;
    s->mtlio_ring_mib = is_qwen4 ? static_cast<uint32_t>(q4_ring_mib) : 0U;
    s->is_non_ds41 = use_non_ds41;
    s->is_qwen4 = is_qwen4;
    s->is_gemma4 = is_gemma4_path;
    s->is_minicpm5 = is_minicpm5_path;
    if (use_non_ds41) {
        const int32_t n_vocab = llama_vocab_n_tokens(s->vocab);
        if (is_gemma4_path) {
            // Verified google/gemma-4-26b-a4b-it tokenizer IDs: <eos>=1 <|channel>=100 <channel|>=101 <|turn>=105 <turn|>=106
            const llama_token t_end = resolve_single_tok(s->vocab, "<turn|>");
            const llama_token t_user = resolve_single_tok(s->vocab, "<|turn>");
            const llama_token t_tbeg = resolve_single_tok(s->vocab, "<|channel>");
            const llama_token t_tend = resolve_single_tok(s->vocab, "<channel|>");
            s->tok_eos = (t_end >= 0) ? t_end : ((n_vocab > 106) ? 106 : llama_vocab_eos(s->vocab));
            s->tok_im_end = -1;
            s->tok_user = (t_user >= 0) ? t_user : ((n_vocab > 105) ? 105 : -1);
            s->tok_think_beg = (t_tbeg >= 0) ? t_tbeg : ((n_vocab > 100) ? 100 : -1);
            s->tok_think_end = (t_tend >= 0) ? t_tend : ((n_vocab > 101) ? 101 : -1);
        } else if (is_minicpm5_path) {
            // openbmb/MiniCPM5-15B-A2.5B (minicpm5_moe): <s>=0 </s>=1 <think>=8 </think>=9 <|im_start|>=130072 <|im_end|>=130073.
            // Resolve dynamically with single-token and vocab-bounds validation (remapped on pruned 80K vocabs).
            llama_token t_im_end = resolve_single_tok(s->vocab, "<|im_end|>");
            llama_token t_eos = resolve_single_tok(s->vocab, "</s>");
            const llama_token v_eos = llama_vocab_eos(s->vocab);
            if (t_eos < 0 && v_eos >= 0 && (n_vocab <= 0 || v_eos < n_vocab)) {
                t_eos = v_eos;
            }
            if (t_im_end < 0 && n_vocab > 130073 && llama_vocab_is_eog(s->vocab, 130073)) {
                t_im_end = 130073;
            }
            if (t_im_end >= 0 && llama_vocab_is_eog(s->vocab, t_im_end)) {
                s->tok_eos = t_im_end;
            } else if (t_eos >= 0 && llama_vocab_is_eog(s->vocab, t_eos)) {
                s->tok_eos = t_eos;
            } else {
                s->tok_eos = (t_im_end >= 0) ? t_im_end : t_eos;
            }
            s->tok_im_end = t_im_end;
            s->tok_user = resolve_single_tok(s->vocab, "<|im_start|>");
            s->tok_think_beg = resolve_single_tok(s->vocab, "<think>");
            s->tok_think_end = resolve_single_tok(s->vocab, "</think>");
        } else {
            // Qwen4 / generic ChatML: validate single-token IDs within vocab bounds; track tok_im_end separately.
            llama_token t_im_end = resolve_single_tok(s->vocab, "<|im_end|>");
            llama_token t_eos = llama_vocab_eos(s->vocab);
            if (t_eos < 0 || (n_vocab > 0 && t_eos >= n_vocab)) {
                t_eos = resolve_single_tok(s->vocab, "<|endoftext|>");
            }
            if (t_im_end >= 0 && llama_vocab_is_eog(s->vocab, t_im_end)) {
                s->tok_eos = t_im_end;
            } else if (t_eos >= 0 && llama_vocab_is_eog(s->vocab, t_eos)) {
                s->tok_eos = t_eos;
            } else {
                s->tok_eos = (t_im_end >= 0) ? t_im_end : t_eos;
            }
            s->tok_im_end = t_im_end;
            s->tok_user = resolve_single_tok(s->vocab, "<|im_start|>");
            s->tok_think_beg = resolve_single_tok(s->vocab, "<think>");
            s->tok_think_end = resolve_single_tok(s->vocab, "</think>");
        }
    }
    s->n_ctx = eff_ctx;
    s->n_batch = 1024;
    s->n_ubatch = static_cast<int32_t>(eff_ubatch);

    if (is_qwen4) {
        if (env_flag_enabled("MOCHI_Q4_WS_GEMM")) {
            if (mochi_q4_ws_init(nullptr) == 0) {
                g_q4_ws_sessions.fetch_add(1, std::memory_order_acq_rel);
                bool expected = false;
                if (g_q4_ws_hooked.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                    ggml_metal_set_q4_ws_gemm_hook(mochi_q4_ws_encode_ggml);
                }
                s->ws_gemm_enabled = true;
            }
        }
    }

    if (want_native_mtp) {
        (void)native_mtp_init(s);
    }
    if (!s->mtp.enabled && has_dflash2) {
        (void)dflash2_init(s, dspark_path);
    }
    s->superpack_ready = superpack_opened;
    s->superpack_nocache = superpack_nocache;
    if (is_qwen4 && env_flag_enabled("MOCHI_MTLIO_RUN_BENCH")) {
        const size_t sl = s->gguf_path.find_last_of('/');
        if (sl != std::string::npos) {
            const std::string mdir = s->gguf_path.substr(0, sl);
            MochiMTLIOQwen4BenchResult br{};
            if (mochi_mtlio_bench_qwen4_io(mdir.c_str(), 16U, 8U, &br) == 0 && br.ok) {
                s->qwen4_bench_split_mbps_x10 = br.split_mbps_x10;
                s->qwen4_bench_contig_mbps_x10 = br.contig_mbps_x10;
            }
            if (s->superpack_ready) {
                MochiMTLIOQwen4SuperpackBenchResult sbr{};
                if (mochi_mtlio_bench_qwen4_superpack_io(nullptr, superpack_path.c_str(), 16U, 8U, &sbr) == 0 && sbr.ok) {
                    s->qwen4_bench_sp_mtlio_mbps_x10 = sbr.sp_mtlio_mbps_x10;
                    s->qwen4_bench_sp_nocache_mbps_x10 = sbr.sp_nocache_mbps_x10;
                }
            }
        }
    }

    s->last_load_seconds = std::max(0.0, now_sec() - t0);
    if (stats_out) {
        stats_out->load_seconds = s->last_load_seconds;
        stats_out->context_tokens = 0;
    }
    g_open_sessions.fetch_add(1, std::memory_order_acq_rel);
    return s;
}

int32_t ds4_set_system(MochiDS4Session *session, const char *text, size_t len) {
    if (!session) return -1;
    std::string next_sys(text ? text : "", text ? len : 0);
    if (next_sys != session->system_prompt) {
        session->system_prompt = std::move(next_sys);
        reset_exact_chain(session);
    }
    return 0;
}

int32_t ds4_set_thinking(MochiDS4Session *session, int32_t effort) {
    if (!session) return -1;
    if (effort != session->thinking_effort) {
        session->thinking_effort = effort;
    }
    return 0;
}

int32_t ds4_set_sampling(MochiDS4Session *session, float top_p, float presence_penalty) {
    if (!session) return -1;
    if (std::isfinite(top_p) && top_p > 0.0f && top_p <= 1.0f) {
        session->top_p = top_p;
    }
    if (std::isfinite(presence_penalty) && presence_penalty >= 0.0f && presence_penalty <= 4.0f) {
        int32_t env_pp = 0;
        if (parse_env_i32("MOCHI_PPEN_X100", 400, &env_pp)) {
            const float fl = static_cast<float>(env_pp) * 0.01f;
            if (env_pp == 0) presence_penalty = 0.0f;
            else if (presence_penalty < fl) presence_penalty = fl;
        } else if (session->thinking_effort != 0 && presence_penalty < 0.25f) {
            presence_penalty = 0.25f;
        }
        session->presence_penalty = presence_penalty;
    }
    return 0;
}

int32_t ds4_set_min_p(MochiDS4Session *session, float min_p) {
    if (!session) return -1;
    if (!std::isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) return -2;
    session->min_p = min_p;
    return 0;
}

int32_t ds4_set_logit_bias(
    MochiDS4Session *session,
    const int32_t *tokens,
    const float *biases,
    size_t count
) {
    if (!session) return -1;
    if (count == 0) {
        session->logit_bias.clear();
        return 0;
    }
    if (!tokens || !biases) return -2;
    if (count > kMaxLogitBiasEntries) return -3;

    const int32_t n_vocab = session->vocab ? llama_vocab_n_tokens(session->vocab) : 0;
    struct BiasEntry {
        llama_token token;
        size_t order;
        float bias;
    };
    std::vector<BiasEntry> entries;
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const float b = biases[i];
        const int32_t tok = tokens[i];
        if (!std::isfinite(b)) return -4;
        if (tok < 0) return -5;
        if (n_vocab > 0 && tok >= n_vocab) continue;
        entries.push_back({static_cast<llama_token>(tok), i, b});
    }

    std::sort(entries.begin(), entries.end(), [](const BiasEntry &a, const BiasEntry &b) {
        if (a.token != b.token) return a.token < b.token;
        return a.order < b.order;
    });

    std::vector<llama_logit_bias> deduped;
    deduped.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i + 1 < entries.size() && entries[i].token == entries[i + 1].token) {
            continue;
        }
        if (entries[i].bias != 0.0f) {
            deduped.push_back({entries[i].token, entries[i].bias});
        }
    }
    session->logit_bias = std::move(deduped);
    return 0;
}

int32_t ds4_set_cvec(
    MochiDS4Session *s,
    const float *data,
    size_t len,
    int32_t n_embd,
    int32_t il_start,
    int32_t il_end
) {
    if (!s || !s->ctx) return -1;
    if (data == nullptr || len == 0) {
        return llama_set_adapter_cvec(s->ctx, nullptr, 0, 0, -1, -1);
    }
    if (n_embd <= 0 || n_embd > kCvecMaxEmbd) return -2;
    const int32_t model_n_embd = s->model ? llama_model_n_embd(s->model) : 0;
    if (model_n_embd > 0 && n_embd != model_n_embd) return -2;
    if (len % static_cast<size_t>(n_embd) != 0) return -3;
    const size_t n_layers_buf = len / static_cast<size_t>(n_embd);
    if (n_layers_buf == 0 || n_layers_buf > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return -3;

    const int32_t model_n_layer = s->model ? llama_model_n_layer(s->model) : 0;
    const int32_t max_usable_layer = (model_n_layer >= 2) ? (model_n_layer - 1) : static_cast<int32_t>(n_layers_buf);
    int32_t eff_start = il_start;
    int32_t eff_end = il_end;
    if (eff_start < 0) {
        eff_start = s->is_minicpm5 ? kCvecMiniCPM5Start : (s->is_gemma4 ? kCvecGemma4Start : 1);
    }
    if (eff_end < 0) {
        eff_end = s->is_minicpm5 ? kCvecMiniCPM5End : (s->is_gemma4 ? kCvecGemma4End : max_usable_layer);
    }
    if (eff_start < 1 || eff_end < eff_start || eff_end > max_usable_layer ||
        static_cast<size_t>(eff_end) > n_layers_buf) {
        return -4;
    }

    for (size_t il = 0; il < n_layers_buf; ++il) {
        const float *row = data + il * static_cast<size_t>(n_embd);
        double sum_sq = 0.0;
        for (int32_t j = 0; j < n_embd; ++j) {
            const float v = row[j];
            if (!std::isfinite(v)) return -5;
            if (std::fabs(v) > kMaxAbsBound) return -6;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float l2 = static_cast<float>(std::sqrt(sum_sq));
        if (!std::isfinite(l2) || l2 > kMaxL2Bound) return -7;
    }
    return llama_set_adapter_cvec(s->ctx, data, len, n_embd, eff_start, eff_end);
}

int32_t ds4_seed_turn(
    MochiDS4Session *session,
    const char *role,
    size_t role_len,
    const char *text,
    size_t text_len
) {
    if (!session || !role) return -1;
    TurnMsg msg;
    msg.role.assign(role, role_len);
    msg.content.assign(text ? text : "", text ? text_len : 0);
    session->history.push_back(std::move(msg));
    reset_exact_chain(session);
    return 0;
}

int32_t ds4_reset(MochiDS4Session *session) {
    if (!session) return -1;
    session->history.clear();
    session->kv_tokens.clear();
    reset_exact_chain(session);
    std::memset(&session->suffix_ctx, 0, sizeof(session->suffix_ctx));
    if (session->ctx) {
        llama_memory_clear(llama_get_memory(session->ctx), true);
    }
    native_mtp_clear(session->mtp);
    if (session->dflash2.enabled && session->dflash2.ctx) {
        llama_memory_clear(llama_get_memory(session->dflash2.ctx), true);
        session->dflash2.kv_pos = 0;
    }
    return 0;
}

int32_t ds4_prime(MochiDS4Session *session, MochiDS4Stats *stats_out) {
    zero_stats(stats_out);
    if (!session || !session->ctx || !session->vocab) {
        set_err(stats_out, "NotLoaded");
        return -1;
    }
    if (session->system_prompt.empty() && session->history.empty()) {
        return 0;
    }
    const double t0 = now_sec();
    std::string prompt = render_chat_prompt(session, session->history, false);
    std::vector<llama_token> toks;
    if (!tokenize_text(session->vocab, prompt, true, toks) || toks.empty()) {
        set_err(stats_out, "TokenizeFailed");
        return -2;
    }
    if (static_cast<int32_t>(toks.size()) >= session->n_ctx - 64) {
        set_err(stats_out, "ContextFull");
        return -3;
    }
    llama_memory_clear(llama_get_memory(session->ctx), true);
    native_mtp_clear(session->mtp);
    if (session->dflash2.enabled && session->dflash2.ctx) {
        llama_memory_clear(llama_get_memory(session->dflash2.ctx), true);
        session->dflash2.kv_pos = 0;
    }
    session->kv_tokens.clear();
    reset_exact_chain(session);
    int32_t rc = decode_token_span(session, toks.data(), static_cast<int32_t>(toks.size()), 0);
    if (rc != 0) {
        set_err(stats_out, "PrimeDecodeFailed");
        return rc;
    }
    session->kv_tokens = std::move(toks);
    const double dt = std::max(1e-6, now_sec() - t0);
    if (stats_out) {
        stats_out->prefill_seconds = dt;
        stats_out->prompt_tokens = static_cast<int32_t>(session->kv_tokens.size());
        stats_out->context_tokens = static_cast<int32_t>(session->kv_tokens.size());
        stats_out->prefill_tokens_per_second = static_cast<double>(session->kv_tokens.size()) / dt;
    }
    return 0;
}

int32_t ds4_chat_role(
    MochiDS4Session *session,
    const char *role,
    size_t role_len,
    const char *text,
    size_t text_len,
    int32_t max_tokens,
    float temperature,
    MochiDS4Piece cb,
    void *user_ctx,
    MochiDS4Stats *stats_out
) {
    zero_stats(stats_out);
    if (!session || !session->ctx || !session->vocab) {
        set_err(stats_out, "NotLoaded");
        return -1;
    }

    TurnMsg user_msg;
    user_msg.role.assign(role ? role : "user", role ? role_len : 4);
    user_msg.content.assign(text ? text : "", text ? text_len : 0);
    const size_t hist_before_push = session->history.size();
    session->history.push_back(user_msg);

    std::vector<llama_token> prompt_toks;
    bool used_exact_chain = false;
    if (session->is_qwen4 &&
        session->kv_exact_chain &&
        !session->kv_tokens.empty() &&
        session->kv_hist_count + 1 == session->history.size() &&
        session->kv_system_prompt == session->system_prompt &&
        ((session->kv_thinking_effort >= 2) == (session->thinking_effort >= 2)) &&
        session->kv_pending_last_tok >= 0) {
        std::string delta_str;
        if (session->kv_pending_ended_im_end) {
            delta_str = "\n";
        } else if (session->kv_in_think != 0) {
            delta_str = "</think><|im_end|>\n";
        } else {
            delta_str = "<|im_end|>\n";
        }
        if (user_msg.role == "system" || user_msg.role == "developer") {
            delta_str += "<|im_start|>system\n";
            delta_str += user_msg.content;
            delta_str += "<|im_end|>\n";
        } else if (user_msg.role == "tool") {
            delta_str += "<|im_start|>tool\n";
            delta_str += user_msg.content;
            delta_str += "\n<|im_end|>\n";
        } else {
            delta_str += "<|im_start|>user\n";
            delta_str += user_msg.content;
            delta_str += "<|im_end|>\n";
        }
        delta_str += "<|im_start|>assistant\n<think>";
        if (session->thinking_effort == 0) {
            delta_str += "</think>";
        }
        std::vector<llama_token> delta_toks;
        if (tokenize_text(session->vocab, delta_str, false, delta_toks) && !delta_toks.empty()) {
            prompt_toks = session->kv_tokens;
            if (!session->kv_pending_ended_eog || session->kv_pending_ended_im_end) {
                prompt_toks.push_back(session->kv_pending_last_tok);
            }
            prompt_toks.insert(prompt_toks.end(), delta_toks.begin(), delta_toks.end());
            used_exact_chain = true;
        }
    }
    if (!used_exact_chain) {
        reset_exact_chain(session);
        std::string prompt = render_chat_prompt(session, session->history, true);
        if (!tokenize_text(session->vocab, prompt, true, prompt_toks) || prompt_toks.empty()) {
            session->history.pop_back();
            set_err(stats_out, "TokenizeFailed");
            return -2;
        }
    }

    if (static_cast<int32_t>(prompt_toks.size()) >= session->n_ctx - 32) {
        session->history.pop_back();
        set_err(stats_out, "ContextFull");
        return -3;
    }

    // Reuse KV cache prefix; attempt partial rollback if kv_tokens diverged slightly (e.g. tail BPE merge)
    size_t common = 0;
    const size_t prev_kv_size = session->kv_tokens.size();
    const size_t lim = std::min(prev_kv_size, prompt_toks.size());
    while (common < lim && session->kv_tokens[common] == prompt_toks[common]) {
        ++common;
    }
    if (common == prompt_toks.size() && common > 0) {
        --common;
    }
    if (common < prev_kv_size) {
        bool rolled_back = false;
        bool mtp_h_ok = true;
        bool main_ok = false;
        bool aux_ok = true;
        if (common > 0 && common < prompt_toks.size()) {
            const llama_pos target_pos = static_cast<llama_pos>(common);
            std::vector<float> restored_h;
            if (session->mtp.enabled) {
                restored_h.resize(static_cast<size_t>(session->mtp.n_embd_out));
                mtp_h_ok = native_mtp_lookup_h(session->mtp, static_cast<int32_t>(common) - 1, restored_h.data());
            }
            llama_memory_t mem = llama_get_memory(session->ctx);
            main_ok = mtp_h_ok && mem &&
                      llama_memory_seq_rm(mem, 0, target_pos, -1) &&
                      llama_memory_seq_pos_max(mem, 0) == target_pos - 1;
            if (main_ok) {
                if (session->mtp.enabled && session->mtp.ctx) {
                    llama_memory_t mmem = llama_get_memory(session->mtp.ctx);
                    aux_ok = mmem &&
                             llama_memory_seq_rm(mmem, 0, target_pos, -1) &&
                             llama_memory_seq_pos_max(mmem, 0) == target_pos - 1;
                    if (aux_ok) {
                        std::memcpy(session->mtp.pending_h.data(), restored_h.data(),
                                    restored_h.size() * sizeof(float));
                        session->mtp.kv_pos = static_cast<int32_t>(common);
                        for (int32_t & rp : session->mtp.recent_pos) {
                            if (rp >= static_cast<int32_t>(common)) rp = -1;
                        }
                    }
                } else if (session->dflash2.enabled && session->dflash2.ctx) {
                    llama_memory_t dmem = llama_get_memory(session->dflash2.ctx);
                    aux_ok = dmem &&
                             llama_memory_seq_rm(dmem, 0, target_pos, -1) &&
                             llama_memory_seq_pos_max(dmem, 0) == target_pos - 1;
                    if (aux_ok) {
                        session->dflash2.kv_pos = static_cast<int32_t>(common);
                    }
                }
                if (aux_ok) {
                    session->kv_tokens.resize(common);
                    rolled_back = true;
                }
            }
        }
        std::fprintf(stderr, "[mochi-kv] prev=%zu common=%zu prompt=%zu rolled_back=%d mtp_h_ok=%d main_ok=%d aux_ok=%d\n",
                     prev_kv_size, common, prompt_toks.size(), rolled_back ? 1 : 0,
                     mtp_h_ok ? 1 : 0, main_ok ? 1 : 0, aux_ok ? 1 : 0);
        if (!rolled_back) {
            llama_memory_clear(llama_get_memory(session->ctx), true);
            native_mtp_clear(session->mtp);
            if (session->dflash2.enabled && session->dflash2.ctx) {
                llama_memory_clear(llama_get_memory(session->dflash2.ctx), true);
                session->dflash2.kv_pos = 0;
            }
            session->kv_tokens.clear();
            common = 0;
        }
    }

    const int32_t new_prompt_count = static_cast<int32_t>(prompt_toks.size() - common);
    int32_t actual_prompt_decoded = new_prompt_count;
    const double t_pre0 = now_sec();
    int32_t rc = 0;
    bool kv_handled = false;
    if (common == 0) {
        int32_t pfx = 0;
        if (session->is_qwen4) {
            std::string sys_only = render_chat_prompt(session, {}, false);
            std::vector<llama_token> sys_toks;
            if (!sys_only.empty() && tokenize_text(session->vocab, sys_only, true, sys_toks) &&
                sys_toks.size() < prompt_toks.size() &&
                std::equal(sys_toks.begin(), sys_toks.end(), prompt_toks.begin())) {
                pfx = static_cast<int32_t>(sys_toks.size());
            }
        } else {
            for (int32_t i = 0; session->tok_user >= 0 && i < new_prompt_count; ++i) {
                if (prompt_toks[static_cast<size_t>(i)] == session->tok_user) { pfx = i; break; }
            }
        }
        if (pfx >= kKVMinPrefix && pfx < new_prompt_count && pfx <= kKVMaxPrefix) {
            if (session_kv_try_load(session, prompt_toks.data(), pfx)) {
                actual_prompt_decoded = new_prompt_count - pfx;
                rc = decode_token_span(session, prompt_toks.data() + pfx, actual_prompt_decoded, pfx);
                kv_handled = true;
            } else if (!env_flag_enabled("MOCHI_NO_SYSKV") &&
                       (pfx >= 128 || new_prompt_count > session->n_ubatch || env_flag_enabled("MOCHI_FORCE_SYSKV_SPLIT"))) {
                rc = decode_token_span(session, prompt_toks.data(), pfx, 0);
                if (rc == 0) {
                    session_kv_try_save(session, prompt_toks.data(), pfx);
                    rc = decode_token_span(session, prompt_toks.data() + pfx, new_prompt_count - pfx, pfx);
                }
                kv_handled = true;
            }
        }
    }
    if (!kv_handled) {
        rc = decode_token_span(
            session,
            prompt_toks.data() + common,
            new_prompt_count,
            static_cast<int32_t>(common)
        );
    }
    const double t_pre = std::max(1e-6, now_sec() - t_pre0);
    if (rc != 0) {
        llama_memory_clear(llama_get_memory(session->ctx), true);
        native_mtp_clear(session->mtp);
        if (session->dflash2.enabled && session->dflash2.ctx) {
            llama_memory_clear(llama_get_memory(session->dflash2.ctx), true);
            session->dflash2.kv_pos = 0;
        }
        session->kv_tokens.clear();
        reset_exact_chain(session);
        set_err(stats_out, "PrefillFailed");
        return rc;
    }
    session->kv_tokens = prompt_toks;
    if (session->is_qwen4 && new_prompt_count > 0) {
        sfx_push_span(&session->suffix_ctx, prompt_toks.data() + common, new_prompt_count);
    }
    session->gen_ring_len = 0;
    session->think_toks = 0;
    session->think_4g_hits = 0;
    session->think_last_4g = 0;
    const size_t ptn = prompt_toks.size();
    const bool ended_think_close = (session->tok_think_end >= 0 && prompt_toks[ptn - 1] == session->tok_think_end);
    session->kv_in_think = (!ended_think_close && session->tok_think_beg >= 0 && (prompt_toks[ptn - 1] == session->tok_think_beg || (ptn >= 2 && prompt_toks[ptn - 2] == session->tok_think_beg))) ? 1 : 0;

    // Build sampler chain (temperature < 0 selects session default 1.0f).
    const float eff_temp = (temperature < 0.0f) ? session->default_temperature : temperature;
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler *smpl = llama_sampler_chain_init(sparams);
    const int32_t n_vocab = llama_vocab_n_tokens(session->vocab);
    if (session->presence_penalty > 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(n_vocab, kGenRingCap, 1.0f, 0.0f, session->presence_penalty));
    }
    if (!session->logit_bias.empty() && n_vocab > 0) {
        std::vector<llama_logit_bias> valid_bias;
        valid_bias.reserve(session->logit_bias.size());
        for (const auto &lb : session->logit_bias) {
            if (lb.token >= 0 && lb.token < n_vocab && std::isfinite(lb.bias)) {
                valid_bias.push_back(lb);
            }
        }
        if (!valid_bias.empty()) {
            llama_sampler_chain_add(
                smpl,
                llama_sampler_init_logit_bias(
                    n_vocab,
                    static_cast<int32_t>(valid_bias.size()),
                    valid_bias.data()
                )
            );
        }
    }
    if (eff_temp <= 0.01f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(session->top_p, 1));
        if (session->min_p > 0.0f && session->min_p < 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_min_p(session->min_p, 1));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(eff_temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    const int32_t room = std::max<int32_t>(1, session->n_ctx - static_cast<int32_t>(session->kv_tokens.size()) - 1);
    const int32_t gen_limit = std::min<int32_t>(std::max<int32_t>(1, max_tokens), room);
    int32_t generated = 0;
    bool hit_limit = false;
    bool cancelled = false;
    llama_token chain_last_tok = -1;
    bool chain_ended_eog = false;
    bool chain_ended_im_end = false;
    std::string assistant_reply;
    assistant_reply.reserve(1024);

    const double t_dec0 = now_sec();
    char piece_buf[256];
    auto emit_token = [&](llama_token raw_tok, llama_token & out_tok, bool & out_stop, bool & out_rewritten) -> bool {
        llama_token tok = apply_loop_guard(session, raw_tok);
        out_tok = tok;
        out_rewritten = (tok != raw_tok);
        llama_sampler_accept(smpl, tok);
        const bool is_im_end = (session->tok_im_end >= 0 && tok == session->tok_im_end);
        const bool is_eog = llama_vocab_is_eog(session->vocab, tok) ||
            (session->tok_eos >= 0 && tok == session->tok_eos);
        chain_last_tok = tok;
        chain_ended_im_end = is_im_end;
        chain_ended_eog = is_eog;
        if (is_eog || is_im_end) {
            out_stop = true;
            return true;
        }
        int32_t plen = llama_token_to_piece(session->vocab, tok, piece_buf, sizeof(piece_buf), 0, true);
        if (plen > 0) {
            assistant_reply.append(piece_buf, static_cast<size_t>(plen));
            if (cb && cb(user_ctx, piece_buf, static_cast<size_t>(plen)) != 0) {
                cancelled = true;
                generated += 1;
                out_stop = true;
                return true;
            }
        }
        generated += 1;
        if (session->is_qwen4) {
            sfx_push_tok(&session->suffix_ctx, tok);
        }
        out_stop = false;
        return false;
    };

    if ((session->mtp.enabled || session->dflash2.enabled) && !session->kv_tokens.empty()) {
        const bool use_mtp = session->mtp.enabled;
        std::mt19937 & spec_rng = use_mtp ? session->mtp.rng : session->dflash2.rng;
        // Re-seed verifier RNG per turn (matches non-speculative LLAMA_DEFAULT_SEED random draw; override via MOCHI_SEED).
        if (const char * seed_env = std::getenv("MOCHI_SEED"); seed_env && seed_env[0] != '\0') {
            spec_rng.seed(static_cast<uint32_t>(std::strtoul(seed_env, nullptr, 10)) ^ 0x85ebca6bu);
        } else {
            spec_rng.seed(std::random_device{}());
        }
        // Native blk.40 MTP (primary) / DFlash2 (fallback) speculative loop with exact target sampler parity.
        int32_t sfx_min_draft = 2;
        int32_t env_sfx_min = 0;
        if (parse_env_i32("MOCHI_SUFFIX_MIN_DRAFT", kDFlash2MaxBlock - 1, &env_sfx_min) && env_sfx_min >= 2) {
            sfx_min_draft = env_sfx_min;
        }
        llama_token last_tok = session->kv_tokens.back();
        int32_t pos_next = static_cast<int32_t>(session->kv_tokens.size());
        bool first_step = true;
        while (generated < gen_limit && !cancelled) {
            if (first_step) {
                // Step 0: always apply penalties, logit_bias, and target sampling (no cur_smpl==NULL greedy bug).
                first_step = false;
                const float * lg0 = llama_get_logits_ith(session->ctx, -1);
                llama_token tok0 = -1;
                if (eff_temp <= 0.01f) {
                    tok0 = compute_target_argmax(session, lg0, n_vocab);
                } else {
                    TargetProbDist pd0;
                    compute_target_dist(session, lg0, n_vocab, eff_temp, pd0);
                    tok0 = sample_target_dist(pd0, spec_rng);
                }
                if (tok0 < 0) break;
                llama_token emitted0 = tok0;
                bool stop0 = false;
                bool rew0 = false;
                (void)emit_token(tok0, emitted0, stop0, rew0);
                if (stop0 || cancelled) break;
                if (generated >= gen_limit) { hit_limit = true; break; }
                last_tok = emitted0;
                continue;
            }

            const bool cur_mtp = session->mtp.enabled;
            const int32_t room_now = session->n_ctx - pos_next - 2;
            const int32_t draft_budget = cur_mtp
                ? (session->mtp.two_shape ? session->mtp.n_draft_cur : session->mtp.n_draft_max)
                : (session->dflash2.adaptive_ndraft ? session->dflash2.n_draft_cur : session->dflash2.n_draft_max);
            const int32_t max_d = std::min<int32_t>(std::min<int32_t>(draft_budget, room_now),
                                                    std::max<int32_t>(0, gen_limit - generated - 1));
            std::array<llama_token, kDFlash2MaxBlock> draft{};
            std::array<DFlash2ProbDist, kDFlash2MaxBlock> qdist{};
            std::array<bool, kDFlash2MaxBlock> from_df{};
            int32_t n_d = 0;
            bool used_suffix = false;
            llama_moe_apple_stats moe_before{};
            const bool track_misses = session->mtp.enabled && session->mtp.strict_two_shape && session->ctx != nullptr;
            if (track_misses) {
                (void)llama_moe_get_apple_stats(session->ctx, &moe_before);
            }
            const double t_step0 = now_sec();
            if (max_d > 0 && session->is_qwen4 && !env_flag_enabled("MOCHI_NO_SUFFIX")) {
                int32_t sfx_buf[kDFlash2MaxBlock]{};
                const int32_t sfx_n = sfx_lookup_ext(&session->suffix_ctx, nullptr, 0, max_d, sfx_buf);
                if (sfx_n >= sfx_min_draft) {
                    for (int32_t si = 0; si < sfx_n && si < max_d; ++si) {
                        const llama_token st = static_cast<llama_token>(sfx_buf[si]);
                        if (st < 0 || (n_vocab > 0 && st >= n_vocab) ||
                            llama_vocab_is_eog(session->vocab, st) ||
                            (session->tok_eos >= 0 && st == session->tok_eos) ||
                            (session->tok_im_end >= 0 && st == session->tok_im_end)) {
                            break;
                        }
                        draft[n_d] = st;
                        if (eff_temp > 0.01f) {
                            qdist[n_d].n = 1;
                            qdist[n_d].ids[0] = st;
                            qdist[n_d].probs[0] = 1.0f;
                            qdist[n_d].top1_p = 1.0f;
                        } else {
                            qdist[n_d].n = 0;
                            qdist[n_d].top1_p = 1.0f;
                        }
                        from_df[n_d] = true;
                        ++n_d;
                    }
                    if (n_d < sfx_min_draft) {
                        n_d = 0;
                        from_df.fill(false);
                    } else {
                        used_suffix = true;
                    }
                }
            }
            if (n_d == 0 && max_d > 0) {
                if (cur_mtp && session->mtp.kv_pos == pos_next) {
                    n_d = native_mtp_draft_block(session, last_tok, pos_next, max_d, eff_temp, draft, qdist, from_df);
                } else if (!cur_mtp && session->dflash2.enabled && session->dflash2.kv_pos == pos_next) {
                    n_d = dflash2_draft_block(session, last_tok, pos_next, max_d, eff_temp, draft, qdist, from_df);
                }
            }

            const int32_t n_v = 1 + n_d;
            std::array<llama_token, kDFlash2MaxBlock> vtoks{};
            vtoks[0] = last_tok;
            if (!session->main_batch) {
                llama_sampler_free(smpl);
                set_err(stats_out, "DecodeFailed");
                return -1;
            }
            llama_batch_ext_clear(session->main_batch);
            const int32_t idx0 = llama_batch_ext_add_token(session->main_batch, 0, last_tok);
            bool batch_ok = (idx0 >= 0);
            if (batch_ok) {
                const llama_pos pos_arr0[4] = { pos_next, pos_next, pos_next, 0 };
                batch_ok = llama_batch_ext_set_pos(session->main_batch, idx0, pos_arr0);
                llama_batch_ext_set_output_logits(session->main_batch, idx0, true);
            }
            for (int32_t i = 0; batch_ok && i < n_d; ++i) {
                vtoks[1 + i] = draft[i];
                const int32_t idxi = llama_batch_ext_add_token(session->main_batch, 0, draft[i]);
                if (idxi < 0) { batch_ok = false; break; }
                const llama_pos pos_arri[4] = { pos_next + 1 + i, pos_next + 1 + i, pos_next + 1 + i, 0 };
                if (!llama_batch_ext_set_pos(session->main_batch, idxi, pos_arri)) { batch_ok = false; break; }
                llama_batch_ext_set_output_logits(session->main_batch, idxi, true);
            }
            const int32_t vrc = batch_ok ? llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, session->main_batch) : -1;
            if (vrc != 0) {
                llama_memory_clear(llama_get_memory(session->ctx), true);
                native_mtp_free(session->mtp);
                dflash2_free(session->dflash2);
                session->kv_tokens.clear();
                reset_exact_chain(session);
                llama_sampler_free(smpl);
                set_err(stats_out, "DecodeFailed");
                return vrc;
            }

            int32_t k_acc = 0;
            llama_token bonus = -1;
            bool stop_seq = false;
            bool skip_bonus = false;
            llama_token last_emitted = last_tok;
            for (int32_t i = 0; i < n_d; ++i) {
                const float * lg = llama_get_logits_ith(session->ctx, i);
                const llama_token dtok = draft[i];
                bool accept = false;
                llama_token t_i = -1;
                if (eff_temp <= 0.01f) {
                    t_i = compute_target_argmax(session, lg, n_vocab);
                    accept = (t_i == dtok);
                } else {
                    TargetProbDist pd;
                    compute_target_dist(session, lg, n_vocab, eff_temp, pd);
                    const float qt = from_df[i] ? qdist_prob_of(qdist[i], dtok) : 0.0f;
                    const float pt = tdist_prob_of(pd, dtok);
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(spec_rng);
                    if (qt > 0.0f && (pt >= qt || u * static_cast<double>(qt) < static_cast<double>(pt))) {
                        accept = true;
                        t_i = dtok;
                    } else {
                        t_i = from_df[i] ? sample_residual_dist(pd, qdist[i], spec_rng)
                                         : sample_target_dist(pd, spec_rng);
                    }
                }
                if (accept) {
                    session->kv_tokens.push_back(last_tok);
                    ++k_acc;
                    llama_token emitted_i = t_i;
                    bool rew_i = false;
                    const bool stop_i = emit_token(t_i, emitted_i, stop_seq, rew_i);
                    last_tok = emitted_i;
                    last_emitted = emitted_i;
                    if (stop_i) break;
                    if (generated >= gen_limit) { hit_limit = true; stop_seq = true; break; }
                    if (rew_i) { skip_bonus = true; break; }
                } else {
                    bonus = t_i;
                    break;
                }
            }

            if (!stop_seq && !cancelled && !skip_bonus && generated < gen_limit) {
                if (bonus < 0) {
                    const float * lg_b = llama_get_logits_ith(session->ctx, k_acc);
                    if (eff_temp <= 0.01f) {
                        bonus = compute_target_argmax(session, lg_b, n_vocab);
                    } else {
                        TargetProbDist pdb;
                        compute_target_dist(session, lg_b, n_vocab, eff_temp, pdb);
                        bonus = sample_target_dist(pdb, spec_rng);
                    }
                }
                session->kv_tokens.push_back(last_tok);
                llama_token emitted_b = bonus;
                bool rew_b = false;
                (void)emit_token(bonus, emitted_b, stop_seq, rew_b);
                last_tok = emitted_b;
                last_emitted = emitted_b;
                if (generated >= gen_limit && !stop_seq) hit_limit = true;
            }

            if (cur_mtp && !used_suffix && n_d > 0) {
                ++session->mtp.draft_calls;
                session->mtp.draft_proposed += static_cast<uint64_t>(n_d);
                session->mtp.draft_accepted += static_cast<uint64_t>(k_acc);
            }
            const int32_t n_keep = static_cast<int32_t>(session->kv_tokens.size()) - pos_next;
            if (n_keep < n_v) {
                if (!llama_memory_seq_rm(llama_get_memory(session->ctx), 0, pos_next + n_keep, -1)) {
                    native_mtp_free(session->mtp);
                    dflash2_free(session->dflash2);
                    reset_exact_chain(session);
                    llama_sampler_free(smpl);
                    set_err(stats_out, "KVRollbackFailed");
                    return -4;
                }
            }
            if (session->mtp.enabled && n_keep > 0) {
                if (!native_mtp_catchup(session, vtoks.data(), n_keep, pos_next)) {
                    native_mtp_free(session->mtp);
                }
            } else if (session->dflash2.enabled && n_keep > 0) {
                if (pos_next + n_keep <= session->dflash2.ctx_max &&
                    dflash2_inject_rows(session, 0, pos_next, n_keep)) {
                    session->dflash2.kv_pos = pos_next + n_keep;
                } else {
                    dflash2_free(session->dflash2);
                }
            }
            pos_next += n_keep;
            if (session->mtp.enabled && session->mtp.two_shape && !used_suffix && (n_d > 0 || session->mtp.n_draft_cur == 0) && n_keep > 0) {
                const double step_ms = std::max(0.01, (now_sec() - t_step0) * 1000.0);
                const double ms_per_tok = step_ms / static_cast<double>(n_keep);
                auto upd = [](double & ema, double v) { ema = (ema <= 0.0) ? v : (0.75 * ema + 0.25 * v); };
                if (n_d > 0) {
                    const double acc_r = static_cast<double>(k_acc) / static_cast<double>(n_d);
                    upd(session->mtp.ema_acc, acc_r);
                }
                bool skip_cold_ema = false;
                if (session->mtp.strict_two_shape || session->mtp.amortize_mode) {
                    uint64_t step_misses = 0ULL;
                    if (track_misses) {
                        llama_moe_apple_stats moe_after{};
                        (void)llama_moe_get_apple_stats(session->ctx, &moe_after);
                        if (moe_after.n_misses >= moe_before.n_misses) {
                            step_misses = moe_after.n_misses - moe_before.n_misses;
                        }
                    }
                    const double cb1 = session->mtp.ema_ms_b1;
                    const double cb4 = session->mtp.ema_ms_b4;
                    const double cb6 = session->mtp.ema_ms_b6;
                    const double cb8 = session->mtp.ema_ms_b8;
                    const double min48 = (cb4 > 0.0 && cb8 > 0.0) ? std::min(cb4, cb8)
                                       : ((cb4 > 0.0) ? cb4 : cb8);
                    const double ref_bucket = (n_d == 0) ? cb1
                                            : ((n_d <= 3) ? cb4 : ((n_d <= 5) ? cb6 : cb8));
                    const double ref_ms = (ref_bucket > 0.0) ? ref_bucket : min48;
                    const bool miss_spike = !session->mtp.amortize_mode &&
                        (step_misses >= 8ULL && ms_per_tok > 1.5 * ref_ms);
                    const bool spike = (ref_ms > 0.0) && (ms_per_tok > 2.5 * ref_ms || miss_spike);
                    if (spike && session->mtp.cold_skip_streak < 4U) {
                        ++session->mtp.cold_skip_streak;
                        skip_cold_ema = true;
                    } else {
                        session->mtp.cold_skip_streak = 0U;
                    }
                }
                if (!skip_cold_ema) {
                    if (n_d == 0) upd(session->mtp.ema_ms_b1, ms_per_tok);
                    else if (n_d <= 3) upd(session->mtp.ema_ms_b4, ms_per_tok);
                    else if (n_d <= 5) upd(session->mtp.ema_ms_b6, ms_per_tok);
                    else upd(session->mtp.ema_ms_b8, ms_per_tok);
                }
                const uint32_t st = skip_cold_ema ? session->mtp.nd_steps : ++session->mtp.nd_steps;
                const int32_t cap = session->mtp.n_draft_max;
                if (!skip_cold_ema && (st % 6U) == 0U && cap > 0) {
                    const bool reprobe = ((st % 24U) == 0U);
                    const double b1 = session->mtp.ema_ms_b1;
                    const double b4 = session->mtp.ema_ms_b4;
                    const double b6 = session->mtp.ema_ms_b6;
                    const double b8 = session->mtp.ema_ms_b8;
                    if (session->mtp.amortize_mode) {
                        // Solo NVMe mode: climb/drop purely on measured ms/tok hysteresis (auto-drops to B=1 when rho < rho*).
                        if (session->mtp.n_draft_cur == 0) {
                            if (cap >= 3 && (b4 <= 0.0 || reprobe || (b1 > 0.0 && b4 < b1 * 0.98))) {
                                if (reprobe) session->mtp.ema_ms_b4 = 0.0;
                                session->mtp.n_draft_cur = std::min<int32_t>(3, cap);
                            }
                        } else if (session->mtp.n_draft_cur <= 3) {
                            if (b1 > 0.0 && b4 > b1 * 1.02) {
                                session->mtp.n_draft_cur = 0;
                            } else if (cap >= 5 && (b6 <= 0.0 || reprobe || (b4 > 0.0 && b6 < b4 * 0.98))) {
                                if (reprobe) session->mtp.ema_ms_b6 = 0.0;
                                session->mtp.n_draft_cur = std::min<int32_t>(5, cap);
                            }
                        } else if (session->mtp.n_draft_cur <= 5) {
                            if (b4 > 0.0 && b6 > b4 * 1.02) {
                                session->mtp.n_draft_cur = 3;
                            } else if (cap >= 7 && (b8 <= 0.0 || reprobe || (b6 > 0.0 && b8 < b6 * 0.98))) {
                                if (reprobe) session->mtp.ema_ms_b8 = 0.0;
                                session->mtp.n_draft_cur = 7;
                            }
                        } else {
                            if (b6 > 0.0 && b8 > b6 * 1.02) {
                                session->mtp.n_draft_cur = 5;
                            }
                        }
                    } else if (session->mtp.strict_two_shape) {
                        const int32_t s_lo = std::min<int32_t>(3, cap);
                        const int32_t s_hi = std::min<int32_t>(7, cap);
                        if (s_hi > s_lo) {
                            if (session->mtp.n_draft_cur <= s_lo) {
                                if (b8 <= 0.0 || reprobe || (b4 > 0.0 && b8 <= b4 * 1.05)) {
                                    if (reprobe) session->mtp.ema_ms_b8 = 0.0;
                                    session->mtp.n_draft_cur = s_hi;
                                }
                            } else {
                                if (b4 <= 0.0 || reprobe || (b8 > 0.0 && b4 * 1.05 < b8)) {
                                    if (reprobe) session->mtp.ema_ms_b4 = 0.0;
                                    session->mtp.n_draft_cur = s_lo;
                                }
                            }
                        } else {
                            session->mtp.n_draft_cur = s_hi;
                        }
                    } else if (session->mtp.n_draft_cur == 0) {
                        if (cap >= 3 && (b4 <= 0.0 || reprobe || (b1 > 0.0 && b4 < b1 * 0.98))) {
                            if (reprobe) session->mtp.ema_ms_b4 = 0.0;
                            session->mtp.n_draft_cur = std::min<int32_t>(3, cap);
                        }
                    } else if (session->mtp.n_draft_cur <= 3) {
                        if ((b1 <= 0.0 && session->mtp.ema_acc < 0.50) || (b1 > 0.0 && b4 > b1 * 1.02) || session->mtp.ema_acc < 0.28 || (reprobe && session->mtp.ema_acc < 0.45 && b1 > 0.0)) {
                            if (reprobe && session->mtp.ema_acc < 0.45 && b1 > 0.0) session->mtp.ema_ms_b1 = 0.0;
                            session->mtp.n_draft_cur = 0;
                        } else if (cap >= 5 && ((session->mtp.ema_acc >= 0.65 && (b6 <= 0.0 || b4 <= 0.0 || b6 < b4 * 0.98)) || (reprobe && session->mtp.ema_acc >= 0.55))) {
                            if (reprobe) session->mtp.ema_ms_b6 = 0.0;
                            session->mtp.n_draft_cur = std::min<int32_t>(5, cap);
                        }
                    } else if (session->mtp.n_draft_cur <= 5) {
                        if ((b4 <= 0.0 && session->mtp.ema_acc < 0.60) || (b4 > 0.0 && b6 > b4 * 1.02) || session->mtp.ema_acc < 0.42 || (reprobe && session->mtp.ema_acc < 0.55 && b4 > 0.0)) {
                            if (reprobe && session->mtp.ema_acc < 0.55 && b4 > 0.0) session->mtp.ema_ms_b4 = 0.0;
                            session->mtp.n_draft_cur = 3;
                        } else if (cap >= 7 && session->mtp.ema_acc >= 0.78 && (b8 <= 0.0 || b8 < b6 * 0.98 || reprobe)) {
                            if (reprobe) session->mtp.ema_ms_b8 = 0.0;
                            session->mtp.n_draft_cur = 7;
                        }
                    } else {
                        if ((b6 > 0.0 && b8 > b6 * 1.02) || session->mtp.ema_acc < 0.60) {
                            session->mtp.n_draft_cur = 5;
                        }
                    }
                }
            } else if (session->dflash2.enabled && session->dflash2.adaptive_ndraft && n_d > 0 && n_keep > 0) {
                // Update ms/tok hill-climber across B=4 (n_draft=3), B=6 (5), B=8 (7).
                const double step_ms = std::max(0.01, (now_sec() - t_step0) * 1000.0);
                const double ms_per_tok = step_ms / static_cast<double>(n_keep);
                const double acc_r = static_cast<double>(k_acc) / static_cast<double>(n_d);
                auto upd = [](double & ema, double v) { ema = (ema <= 0.0) ? v : (0.75 * ema + 0.25 * v); };
                upd(session->dflash2.ema_acc, acc_r);
                if (draft_budget <= 3) upd(session->dflash2.ema_ms_b4, ms_per_tok);
                else if (draft_budget <= 5) upd(session->dflash2.ema_ms_b6, ms_per_tok);
                else upd(session->dflash2.ema_ms_b8, ms_per_tok);
                const uint32_t st = ++session->dflash2.nd_steps;
                const int32_t cap = session->dflash2.n_draft_max;
                if ((st % 8U) == 0U && cap > 3) {
                    const double b4 = session->dflash2.ema_ms_b4;
                    const double b6 = session->dflash2.ema_ms_b6;
                    const double b8 = session->dflash2.ema_ms_b8;
                    if (session->dflash2.n_draft_cur <= 3) {
                        if (session->dflash2.ema_acc >= 0.72 && (b6 <= 0.0 || b4 <= 0.0 || b6 < b4 * 0.98)) {
                            session->dflash2.n_draft_cur = std::min<int32_t>(5, cap);
                        }
                    } else if (session->dflash2.n_draft_cur <= 5) {
                        if (b4 > 0.0 && b6 > b4 * 1.02) {
                            session->dflash2.n_draft_cur = 3;
                        } else if (cap >= 7 && session->dflash2.ema_acc >= 0.80 && (b8 <= 0.0 || b8 < b6 * 0.98)) {
                            session->dflash2.n_draft_cur = 7;
                        }
                    } else {
                        if (b6 > 0.0 && b8 > b6 * 1.02) {
                            session->dflash2.n_draft_cur = 5;
                        }
                    }
                }
            }
            (void)last_emitted;
            if (stop_seq || cancelled) break;
        }
    } else {
        for (int32_t step = 0; step < gen_limit; ++step) {
            llama_token tok = llama_sampler_sample(smpl, session->ctx, -1);
            tok = apply_loop_guard(session, tok);
            llama_sampler_accept(smpl, tok);
            const bool is_im_end = (session->tok_im_end >= 0 && tok == session->tok_im_end);
            const bool is_eog = llama_vocab_is_eog(session->vocab, tok) ||
                (session->tok_eos >= 0 && tok == session->tok_eos);
            chain_last_tok = tok;
            chain_ended_im_end = is_im_end;
            chain_ended_eog = is_eog;
            if (is_eog || is_im_end) {
                break;
            }
            int32_t plen = llama_token_to_piece(session->vocab, tok, piece_buf, sizeof(piece_buf), 0, true);
            if (plen > 0) {
                assistant_reply.append(piece_buf, static_cast<size_t>(plen));
                if (cb && cb(user_ctx, piece_buf, static_cast<size_t>(plen)) != 0) {
                    cancelled = true;
                    generated += 1;
                    break;
                }
            }
            generated += 1;

            if (step + 1 < gen_limit) {
                int32_t pos = static_cast<int32_t>(session->kv_tokens.size());
                int32_t drc = decode_token_span(session, &tok, 1, pos);
                if (drc != 0) {
                    reset_exact_chain(session);
                    llama_sampler_free(smpl);
                    set_err(stats_out, "DecodeFailed");
                    return drc;
                }
                session->kv_tokens.push_back(tok);
            } else {
                hit_limit = true;
            }
        }
    }
    const double t_dec = std::max(1e-6, now_sec() - t_dec0);
    llama_sampler_free(smpl);

    if (!cancelled) {
        session->history.push_back({"assistant", std::move(assistant_reply)});
        if (session->is_qwen4 && chain_last_tok >= 0 && (!chain_ended_eog || chain_ended_im_end)) {
            session->kv_exact_chain = true;
            session->kv_pending_last_tok = chain_last_tok;
            session->kv_pending_ended_eog = chain_ended_eog;
            session->kv_pending_ended_im_end = chain_ended_im_end;
            session->kv_hist_count = session->history.size();
            session->kv_system_prompt = session->system_prompt;
            session->kv_thinking_effort = session->thinking_effort;
        } else {
            reset_exact_chain(session);
        }
    } else {
        if (session->history.size() == hist_before_push + 1) {
            session->history.pop_back();
        }
        reset_exact_chain(session);
    }
    session->last_kv_exact_chain = used_exact_chain;
    session->last_syskv_hit = (kv_handled && actual_prompt_decoded < new_prompt_count);
    session->last_prefill_seconds = t_pre;
    session->last_decode_seconds = t_dec;
    session->last_prompt_tokens = actual_prompt_decoded;
    session->last_generated_tokens = generated;
    session->last_prefill_tps = static_cast<double>(actual_prompt_decoded) / t_pre;
    session->last_decode_tps = generated > 0 ? (static_cast<double>(generated) / t_dec) : 0.0;
    if (stats_out) {
        stats_out->prefill_seconds = t_pre;
        stats_out->decode_seconds = t_dec;
        stats_out->prompt_tokens = actual_prompt_decoded;
        stats_out->generated = generated;
        stats_out->context_tokens = static_cast<int32_t>(session->kv_tokens.size());
        stats_out->prefill_tokens_per_second = session->last_prefill_tps;
        stats_out->decode_tokens_per_second = session->last_decode_tps;
        if (cancelled) {
            set_err(stats_out, "Cancelled");
        } else if (hit_limit) {
            set_err(stats_out, "TokenLimit");
        }
    }
    return cancelled ? -5 : 0;
}

int32_t ds4_get_telemetry_json(MochiDS4Session *session, char *buf, size_t buf_cap) {
    if (!session || !buf || buf_cap == 0) return -1;
    std::string gpu_name_esc = "unknown";
    std::string hw_machine_esc = "unknown";
    int gpu_apple7 = 0;
    int gpu_apple9 = 0;
    int gpu_apple10 = 0;
    uint32_t gpu_max_tg_threads = 0;
    double gpu_rec_max_ws_mib = 0.0;
#if defined(__APPLE__)
    {
        char mach_buf[64]{};
        size_t mach_len = sizeof(mach_buf) - 1;
        if (sysctlbyname("hw.machine", mach_buf, &mach_len, nullptr, 0) == 0 && mach_buf[0] != '\0') {
            hw_machine_esc.clear();
            for (const char *p = mach_buf; *p != '\0'; ++p) {
                const unsigned char c = static_cast<unsigned char>(*p);
                if (c == '"' || c == '\\' || c < 0x20U) hw_machine_esc.push_back(' ');
                else hw_machine_esc.push_back(static_cast<char>(c));
            }
        }
    }
#endif
#if defined(__APPLE__) && defined(__OBJC__)
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            NSString *ns_name = [dev name];
            if (ns_name) {
                const char *raw = [ns_name UTF8String];
                if (raw && raw[0] != '\0') {
                    gpu_name_esc.clear();
                    for (const char *p = raw; *p != '\0'; ++p) {
                        const unsigned char c = static_cast<unsigned char>(*p);
                        if (c == '"' || c == '\\' || c < 0x20U) gpu_name_esc.push_back(' ');
                        else gpu_name_esc.push_back(static_cast<char>(c));
                    }
                }
            }
            if ([dev supportsFamily:MTLGPUFamilyApple7]) gpu_apple7 = 1;
            if ([dev supportsFamily:MTLGPUFamilyApple9]) gpu_apple9 = 1;
#if defined(__IPHONE_26_0) || defined(__MAC_26_0)
            if (@available(iOS 26.0, macOS 26.0, *)) {
                if ([dev supportsFamily:MTLGPUFamilyApple10]) gpu_apple10 = 1;
            }
#else
            if ([NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:(NSOperatingSystemVersion){26, 0, 0}]) {
                if ([dev supportsFamily:static_cast<MTLGPUFamily>(1010)]) gpu_apple10 = 1;
            }
#endif
            gpu_max_tg_threads = static_cast<uint32_t>([dev maxThreadsPerThreadgroup].width);
            gpu_rec_max_ws_mib = static_cast<double>([dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0);
        }
    }
#endif
    uint32_t avail_jetsam_mib = 0;
    uint32_t phys_footprint_mib = 0;
    uint8_t thermal_state = 0;
    mochi_mtlio_snapshot_telemetry(&avail_jetsam_mib, &phys_footprint_mib, &thermal_state);
    llama_moe_apple_stats moe_st{};
    if (session->ctx) {
        (void)llama_moe_get_apple_stats(session->ctx, &moe_st);
    }
    double os_avail_mib = 0.0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    os_avail_mib = static_cast<double>(os_proc_available_memory()) / (1024.0 * 1024.0);
#endif
    const double moe_cache_mib = static_cast<double>(session->eff_moe_cache_bytes) / (1024.0 * 1024.0);
    const double mtlio_direct_gib = static_cast<double>(moe_st.n_apple_direct_bytes) / 1073741824.0;
    const int n = std::snprintf(
        buf, buf_cap,
        "{\"arch\":\"%s\",\"hw_machine\":\"%s\",\"gpu_name\":\"%s\",\"gpu_apple7\":%d,\"gpu_apple9\":%d,\"gpu_apple10\":%d,"
        "\"gpu_max_tg_threads\":%u,\"gpu_rec_max_ws_mib\":%.2f,\"os_proc_avail_mib\":%.2f,"
        "\"avail_jetsam_mib\":%u,\"phys_footprint_mib\":%u,\"thermal_state\":%u,"
        "\"n_ctx\":%d,\"n_batch\":%d,\"n_ubatch\":%d,\"kv_type\":\"%s\","
        "\"ring_mib\":%u,\"moe_cache_mib\":%.2f,"
        "\"cache_hits\":%" PRIu64 ",\"cache_misses\":%" PRIu64 ",\"mtlio_direct_gib\":%.4f,"
        "\"mmap_warm_mib\":%u,\"mmap_warm_hits\":%" PRIu64 ",\"t2_hits\":%" PRIu64 ","
        "\"sv_batches\":%" PRIu64 ",\"sv_dropped\":%" PRIu64 ",\"ct_dropped\":%" PRIu64 ","
        "\"qwen4_bench_split_mbps_x10\":%u,\"qwen4_bench_contig_mbps_x10\":%u,"
        "\"qwen4_bench_sp_mtlio_mbps_x10\":%u,\"qwen4_bench_sp_nocache_mbps_x10\":%u,"
        "\"superpack_ready\":%d,\"superpack_nocache\":%d,\"mtp_amortize\":%d,"
        "\"ws_gemm_enabled\":%d,\"ws_gemm_ready\":%d,\"ws_dispatches\":%" PRIu64 ","
        "\"mtp_enabled\":%d,\"mtp_chain_enabled\":%d,\"mtp_chain_stochastic\":%d,"
        "\"mtp_chain_calls\":%" PRIu64 ",\"mtp_draft_calls\":%" PRIu64 ","
        "\"mtp_draft_proposed\":%" PRIu64 ",\"mtp_draft_accepted\":%" PRIu64 ","
        "\"dflash2_enabled\":%d,\"last_kv_exact_chain\":%d,\"last_syskv_hit\":%d,"
        "\"context_tokens\":%zu,\"last_load_seconds\":%.4f,"
        "\"last_prefill_seconds\":%.4f,\"last_decode_seconds\":%.4f,"
        "\"last_prompt_tokens\":%d,\"last_generated_tokens\":%d,"
        "\"last_prefill_tps\":%.2f,\"last_decode_tps\":%.2f}",
        session->arch_name ? session->arch_name : "unknown",
        hw_machine_esc.c_str(),
        gpu_name_esc.c_str(),
        gpu_apple7,
        gpu_apple9,
        gpu_apple10,
        gpu_max_tg_threads,
        finite_d(gpu_rec_max_ws_mib),
        finite_d(os_avail_mib),
        avail_jetsam_mib,
        phys_footprint_mib,
        static_cast<unsigned>(thermal_state),
        session->n_ctx,
        session->n_batch,
        session->n_ubatch,
        session->eff_kv_type_name ? session->eff_kv_type_name : "q8_0",
        session->mtlio_ring_mib,
        finite_d(moe_cache_mib),
        moe_st.n_hits,
        moe_st.n_misses,
        finite_d(mtlio_direct_gib),
        moe_st.apple_mmap_warm_mib,
        moe_st.n_apple_mmap_warm_hits,
        moe_st.n_apple_t2_hits,
        moe_st.n_sv_batches,
        moe_st.n_sv_dropped,
        moe_st.n_ct_dropped,
        session->qwen4_bench_split_mbps_x10,
        session->qwen4_bench_contig_mbps_x10,
        session->qwen4_bench_sp_mtlio_mbps_x10,
        session->qwen4_bench_sp_nocache_mbps_x10,
        session->superpack_ready ? 1 : 0,
        session->superpack_nocache ? 1 : 0,
        session->mtp.amortize_mode ? 1 : 0,
        session->ws_gemm_enabled ? 1 : 0,
        mochi_q4_ws_is_ready(),
        mochi_q4_ws_dispatch_count(),
        session->mtp.enabled ? 1 : 0,
        session->mtp.chain_enabled ? 1 : 0,
        session->mtp.chain_stochastic_enabled ? 1 : 0,
        session->mtp.chain_calls,
        session->mtp.draft_calls,
        session->mtp.draft_proposed,
        session->mtp.draft_accepted,
        session->dflash2.enabled ? 1 : 0,
        session->last_kv_exact_chain ? 1 : 0,
        session->last_syskv_hit ? 1 : 0,
        session->kv_tokens.size(),
        finite_d(session->last_load_seconds),
        finite_d(session->last_prefill_seconds),
        finite_d(session->last_decode_seconds),
        session->last_prompt_tokens,
        session->last_generated_tokens,
        finite_d(session->last_prefill_tps),
        finite_d(session->last_decode_tps)
    );
    if (n < 0 || static_cast<size_t>(n) >= buf_cap) return -2;
    return n;
}

void ds4_close(MochiDS4Session *session) {
    if (!session) return;
    if (session->ws_gemm_enabled) {
        if (g_q4_ws_sessions.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (g_q4_ws_hooked.exchange(false, std::memory_order_acq_rel)) {
                ggml_metal_set_q4_ws_gemm_hook(nullptr);
            }
            mochi_q4_ws_shutdown();
        }
        session->ws_gemm_enabled = false;
    }
    native_mtp_free(session->mtp);
    dflash2_free(session->dflash2);
    if (session->main_batch) {
        llama_batch_ext_free(session->main_batch);
        session->main_batch = nullptr;
    }
    if (g_open_sessions.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        mochi_mtlio_drain_prefetch();
        mochi_mtlio_superpack_close();
    }
    if (session->ctx) {
        llama_free(session->ctx);
        session->ctx = nullptr;
    }
    if (session->model) {
        llama_model_free(session->model);
        session->model = nullptr;
    }
    delete session;
}

}  // extern "C"
