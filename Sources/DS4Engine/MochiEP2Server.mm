#import "MochiEP2Server.h"
#import "MochiEP2Protocol.h"
#import "MochiMetalIOBridge.h"
#import "MochiWSGemm.h"

#import <CommonCrypto/CommonDigest.h>
#import <CommonCrypto/CommonHMAC.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <arpa/inet.h>
#import <errno.h>
#import <fcntl.h>
#import <netinet/in.h>
#import <netinet/tcp.h>
#import <poll.h>
#import <pthread/qos.h>
#import <sys/socket.h>
#import <sys/stat.h>
#import <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr size_t kLegacyDS1214CsyncBytes = MOCHI_EP2_N_LAYERS * (MOCHI_EP2_N_EXPERTS / 8); // 40 * 48 = 1,920 B
constexpr size_t kMaxCsyncBytes = (MOCHI_Q4EP_MAX_LAYERS + 1u) * (MOCHI_Q4EP_MAX_EXPERTS / 8u);
constexpr size_t kMaxManifestBytes = 64u * 1024u * 1024u;
constexpr uint64_t kMaxMetalSlabBytes = 0xD0000000ULL; // 3.25 GiB (fits uint32_t byte_off with margin)
constexpr uint32_t kAbsentLocBufId = UINT32_MAX;

// ---------------------------------------------------------------------------
// Utility & crypto helpers (zero external deps, strict finite/bounds checks)
// ---------------------------------------------------------------------------

uint64_t now_us() {
    const auto d = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(d).count());
}

void zeroize_bytes(void * ptr, size_t n) {
    if (!ptr || n == 0) return;
    volatile uint8_t * p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < n; ++i) {
        p[i] = 0;
    }
}

bool ct_equal_32(const uint8_t * a, const uint8_t * b) {
    uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0;
}

void compute_hmac_sha256(const std::vector<uint8_t> & key, const void * data, size_t len, uint8_t out[32]) {
    CCHmac(kCCHmacAlgSHA256, key.data(), key.size(), data, len, out);
}

void sha256_update_chunked(CC_SHA256_CTX * ctx, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t rem = len;
    while (rem > 0) {
        const size_t chunk = (rem > (1u << 28)) ? (1u << 28) : rem;
        CC_SHA256_Update(ctx, p, static_cast<CC_LONG>(chunk));
        p += chunk;
        rem -= chunk;
    }
}

void compute_sha256(const void * data, size_t len, uint8_t out[32]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    sha256_update_chunked(&ctx, data, len);
    CC_SHA256_Final(out, &ctx);
}

bool is_private_or_loopback_ipv4(uint32_t net_addr) {
    const uint32_t ip = ntohl(net_addr);
    const uint8_t a = static_cast<uint8_t>((ip >> 24) & 0xFFu);
    const uint8_t b = static_cast<uint8_t>((ip >> 16) & 0xFFu);
    const uint8_t c = static_cast<uint8_t>((ip >> 8) & 0xFFu);
    const uint8_t d = static_cast<uint8_t>(ip & 0xFFu);
    if (a == 0u || a >= 224u) return false;
    if (a == 192u && b == 0u && c == 2u) return false;
    if (a == 198u && b == 51u && c == 100u) return false;
    if (a == 203u && b == 0u && c == 113u) return false;
    if (d == 0u || d == 255u) return false;
    if (a == 172u && b == 20u && c == 10u && d == 15u) return false;
    if (a == 127u) return true;
    if (a == 10u) return true;
    if (a == 172u && b >= 16u && b <= 31u) return true;
    if (a == 192u && b == 168u) return true;
    if (a == 169u && b == 254u) return true;
    return false;
}

bool is_ncm_ipv4_no_loopback(uint32_t net_addr) {
    const uint32_t ip = ntohl(net_addr);
    const uint8_t a = static_cast<uint8_t>((ip >> 24) & 0xFFu);
    return (a != 127u) && is_private_or_loopback_ipv4(net_addr);
}

bool is_wouldblock(int e) {
    return (e == EAGAIN || e == EWOULDBLOCK);
}

bool pread_full(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, p + got, n - got, static_cast<off_t>(off + got));
        if (r > 0) {
            got += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

void set_sock_bufs(int fd, int buf_sz) {
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
}

void apply_net_service_type(int fd) {
#ifdef SO_NET_SERVICE_TYPE
    const char * env = std::getenv("MOCHI_EP2_NET_SERVICE_TYPE");
    if (!env || env[0] == '\0') return;
    char * end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') return;
    int nst = -1;
#ifdef NET_SERVICE_TYPE_BE
    if (val == 0) nst = NET_SERVICE_TYPE_BE;
#endif
#ifdef NET_SERVICE_TYPE_VO
    if (val == 4) nst = NET_SERVICE_TYPE_VO;
#endif
#ifdef NET_SERVICE_TYPE_RV
    if (val == 5) nst = NET_SERVICE_TYPE_RV;
#endif
#ifdef NET_SERVICE_TYPE_RD
    if (val == 8) nst = NET_SERVICE_TYPE_RD;
#endif
    if (nst >= 0) {
        (void)setsockopt(fd, SOL_SOCKET, SO_NET_SERVICE_TYPE, &nst, sizeof(nst));
    }
#else
    (void)fd;
#endif
}

void set_fd_nonblock_cloexec(int fd) {
    const int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) {
        (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
    const int fdfl = fcntl(fd, F_GETFD, 0);
    if (fdfl >= 0) {
        (void)fcntl(fd, F_SETFD, fdfl | FD_CLOEXEC);
    }
}

void drain_wakeup_pipe(int rfd) {
    if (rfd < 0) return;
    uint8_t tmp[64];
    while (read(rfd, tmp, sizeof(tmp)) > 0) {}
}

// ---------------------------------------------------------------------------
// Exact MEP2 v1.2 wire codecs (ported verbatim from mep2_q4_worker.c)
// ---------------------------------------------------------------------------

inline int q4_f32_finite(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    return (u & 0x7F800000u) != 0x7F800000u;
}

inline float q4_fabs(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    u &= 0x7FFFFFFFu;
    float r = 0.0f;
    std::memcpy(&r, &u, 4u);
    return r;
}

inline int32_t q4_nearbyint_even(float x) {
    if (!q4_f32_finite(x)) return 0;
    if (x >= 8388608.0f || x <= -8388608.0f) {
        if (x >= 2147483520.0f) return 2147483647;
        if (x <= -2147483648.0f) return (-2147483647 - 1);
        return static_cast<int32_t>(x);
    }
    const int32_t ti = static_cast<int32_t>(x);
    const float frac = x - static_cast<float>(ti);
    if (frac > 0.5f) return ti + 1;
    if (frac < -0.5f) return ti - 1;
    if (frac == 0.5f) return (ti & 1) ? (ti + 1) : ti;
    if (frac == -0.5f) return (ti & 1) ? (ti - 1) : ti;
    return ti;
}

inline uint16_t q4_f32_to_f16(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, 4u);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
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

inline float q4_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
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

inline int q4_f16_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

inline size_t q4_fp16_bytes(uint32_t d) { return static_cast<size_t>(d) * 2u; }
inline size_t q4_q8_act_bytes(uint32_t d) { return static_cast<size_t>(d) + (static_cast<size_t>(d) / 256u) * 4u; }
inline size_t q4_q8_out_bytes(uint32_t d) { return (static_cast<size_t>(d) / 32u) * 34u; }
inline size_t q4_q4_bytes(uint32_t d) {
    return (static_cast<size_t>(d) / 32u) * 20u + static_cast<size_t>(MOCHI_EP2_Q4_OUTLIER_K) * 4u;
}

int q4_f16_to_f32_vec_checked(const uint8_t * src, uint32_t n, float * dst) {
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t h = 0u;
        std::memcpy(&h, src + static_cast<size_t>(i) * 2u, 2u);
        if (!q4_f16_finite(h)) return -EINVAL;
        dst[i] = q4_f16_to_f32(h);
    }
    return 0;
}

int q4_f32_to_f16_vec_checked(const float * src, uint32_t n, uint8_t * dst) {
    for (uint32_t i = 0; i < n; ++i) {
        if (!q4_f32_finite(src[i])) return -EINVAL;
        const uint16_t h = q4_f32_to_f16(src[i]);
        if (!q4_f16_finite(h)) return -EINVAL;
        std::memcpy(dst + static_cast<size_t>(i) * 2u, &h, 2u);
    }
    return 0;
}

int q4_unpack_q8_256(const uint8_t * src, uint32_t h, float * dst) {
    if (!src || !dst || h == 0u || h > MOCHI_Q4EP_MAX_HIDDEN || (h & 255u) != 0u) return -EINVAL;
    const uint32_t n_blk = h / 256u;
    const int8_t * qs = reinterpret_cast<const int8_t *>(src);
    const uint8_t * ds = src + h;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        float d = 0.0f;
        std::memcpy(&d, ds + static_cast<size_t>(b) * 4u, 4u);
        if (!q4_f32_finite(d)) return -EINVAL;
        for (uint32_t j = 0u; j < 256u; ++j) {
            dst[b * 256u + j] = d * static_cast<float>(qs[b * 256u + j]);
        }
    }
    return 0;
}

int q4_pack_q8_0(const float * src, uint32_t h, uint8_t * dst) {
    if (!src || !dst || h == 0u || h > MOCHI_Q4EP_MAX_HIDDEN || (h & 31u) != 0u) return -EINVAL;
    for (uint32_t i = 0u; i < h; ++i) {
        if (!q4_f32_finite(src[i])) return -EINVAL;
    }
    const uint32_t n_blk = h / 32u;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float * xb = src + b * 32u;
        uint8_t * ob = dst + b * 34u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float a = q4_fabs(xb[j]);
            if (a > amax) amax = a;
        }
        const uint16_t dh = q4_f32_to_f16(amax / 127.0f);
        const float d_ex = q4_f16_to_f32(dh);
        if (!q4_f32_finite(d_ex)) return -EINVAL;
        const float id = (d_ex > 0.0f) ? (1.0f / d_ex) : 0.0f;
        std::memcpy(ob, &dh, 2u);
        int8_t * qb = reinterpret_cast<int8_t *>(ob + 2u);
        for (uint32_t j = 0u; j < 32u; ++j) {
            int32_t q = q4_nearbyint_even(xb[j] * id);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qb[j] = static_cast<int8_t>(q);
        }
    }
    return 0;
}

int q4_pack_q4_asym32(const float * src, uint32_t h, uint8_t * dst) {
    if (!src || !dst || h == 0u || h > MOCHI_Q4EP_MAX_HIDDEN || (h & 31u) != 0u) return -EINVAL;
    double sum_abs = 0.0;
    for (uint32_t i = 0u; i < h; ++i) {
        if (!q4_f32_finite(src[i])) return -EINVAL;
        sum_abs += static_cast<double>(q4_fabs(src[i]));
    }
    const uint32_t n_blk = h / 32u;
    const size_t blk_bytes = static_cast<size_t>(n_blk) * 20u;
    const float thr = static_cast<float>(2.2 * sum_abs / static_cast<double>(h));
    float top_abs[MOCHI_EP2_Q4_OUTLIER_K]{};
    uint16_t top_idx[MOCHI_EP2_Q4_OUTLIER_K]{};
    uint32_t cnt = 0u;
    uint32_t min_pos = 0u;
    float min_val = 0.0f;
    for (uint32_t i = 0u; i < h; ++i) {
        const float a = q4_fabs(src[i]);
        if (a <= thr) continue;
        if (cnt < MOCHI_EP2_Q4_OUTLIER_K) {
            top_abs[cnt] = a;
            top_idx[cnt] = static_cast<uint16_t>(i);
            if (cnt == 0u || a < min_val) {
                min_val = a;
                min_pos = cnt;
            }
            ++cnt;
        } else if (a > min_val) {
            top_abs[min_pos] = a;
            top_idx[min_pos] = static_cast<uint16_t>(i);
            min_val = top_abs[0];
            min_pos = 0u;
            for (uint32_t k = 1u; k < MOCHI_EP2_Q4_OUTLIER_K; ++k) {
                if (top_abs[k] < min_val) {
                    min_val = top_abs[k];
                    min_pos = k;
                }
            }
        }
    }
    uint32_t mask[MOCHI_Q4EP_MAX_HIDDEN / 32u]{};
    uint8_t * ot = dst + blk_bytes;
    for (uint32_t k = 0u; k < MOCHI_EP2_Q4_OUTLIER_K; ++k) {
        uint16_t idx_k = 0xFFFFu;
        uint16_t val_h = 0u;
        if (k < cnt) {
            idx_k = top_idx[k];
            val_h = q4_f32_to_f16(src[idx_k]);
            if (!q4_f16_finite(val_h)) return -EINVAL;
            mask[idx_k >> 5] |= (1u << (idx_k & 31u));
        }
        std::memcpy(ot + k * 4u, &idx_k, 2u);
        std::memcpy(ot + k * 4u + 2u, &val_h, 2u);
    }
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float * xb = src + b * 32u;
        uint8_t * ob = dst + b * 20u;
        const uint32_t m = mask[b];
        float vals[32];
        const float * vp = xb;
        if (m != 0u) {
            float sum = 0.0f;
            uint32_t n_in = 0u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                if ((m & (1u << j)) == 0u) {
                    sum += xb[j];
                    ++n_in;
                }
            }
            const float rep = (n_in > 0u) ? (sum / static_cast<float>(n_in)) : 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                vals[j] = ((m & (1u << j)) != 0u) ? rep : xb[j];
            }
            vp = vals;
        }
        float fmin = vp[0];
        float fmax = vp[0];
        for (uint32_t j = 1u; j < 32u; ++j) {
            if (vp[j] < fmin) fmin = vp[j];
            if (vp[j] > fmax) fmax = vp[j];
        }
        const uint16_t mn_h = q4_f32_to_f16(fmin);
        if (!q4_f16_finite(mn_h)) return -EINVAL;
        const float mn_ex = q4_f16_to_f32(mn_h);
        const float span = (fmax > mn_ex) ? (fmax - mn_ex) : 0.0f;
        const uint16_t d_h = q4_f32_to_f16(span / 15.0f);
        if (!q4_f16_finite(d_h)) return -EINVAL;
        const float d_ex = q4_f16_to_f32(d_h);
        const float id = (d_ex > 0.0f) ? (1.0f / d_ex) : 0.0f;
        std::memcpy(ob, &mn_h, 2u);
        std::memcpy(ob + 2u, &d_h, 2u);
        for (uint32_t j = 0u; j < 16u; ++j) {
            int32_t q0 = q4_nearbyint_even((vp[2u * j + 0u] - mn_ex) * id);
            int32_t q1 = q4_nearbyint_even((vp[2u * j + 1u] - mn_ex) * id);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            ob[4u + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return 0;
}

int q4_unpack_q4_asym32(const uint8_t * src, uint32_t h, float * dst) {
    if (!src || !dst || h == 0u || h > MOCHI_Q4EP_MAX_HIDDEN || (h & 31u) != 0u) return -EINVAL;
    const uint32_t n_blk = h / 32u;
    const size_t blk_bytes = static_cast<size_t>(n_blk) * 20u;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint8_t * sb = src + b * 20u;
        uint16_t mn_h = 0u;
        uint16_t d_h = 0u;
        std::memcpy(&mn_h, sb, 2u);
        std::memcpy(&d_h, sb + 2u, 2u);
        const float mn = q4_f16_to_f32(mn_h);
        const float d = q4_f16_to_f32(d_h);
        if (!q4_f32_finite(mn) || !q4_f32_finite(d)) return -EINVAL;
        float * db = dst + b * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t byte = sb[4u + j];
            db[2u * j + 0u] = mn + d * static_cast<float>(byte & 0x0Fu);
            db[2u * j + 1u] = mn + d * static_cast<float>(byte >> 4);
        }
    }
    const uint8_t * ot = src + blk_bytes;
    for (uint32_t k = 0u; k < MOCHI_EP2_Q4_OUTLIER_K; ++k) {
        uint16_t idx_k = 0u;
        uint16_t val_h = 0u;
        std::memcpy(&idx_k, ot + k * 4u, 2u);
        std::memcpy(&val_h, ot + k * 4u + 2u, 2u);
        if (idx_k == 0xFFFFu) continue;
        if (idx_k >= h) return -EINVAL;
        const float v = q4_f16_to_f32(val_h);
        if (!q4_f32_finite(v)) return -EINVAL;
        dst[idx_k] = v;
    }
    return 0;
}

int q4_decode_act(const uint8_t * raw, uint32_t d, bool use_q4, bool use_q8, float * dst) {
    if (use_q4) return q4_unpack_q4_asym32(raw, d, dst);
    if (use_q8) return q4_unpack_q8_256(raw, d, dst);
    return q4_f16_to_f32_vec_checked(raw, d, dst);
}

int q4_encode_out(const float * src, uint32_t d, bool use_q4, bool use_q8, uint8_t * dst) {
    if (use_q4) return q4_pack_q4_asym32(src, d, dst);
    if (use_q8) return q4_pack_q8_0(src, d, dst);
    return q4_f32_to_f16_vec_checked(src, d, dst);
}

int q4_act_wire_bytes(uint32_t d_model, uint16_t flags, size_t * out_xs) {
    const bool use_q4a = (flags & MOCHI_EP2_FLAG_Q4_ACT) != 0u;
    const bool use_q8a = (flags & MOCHI_EP2_FLAG_Q8_ACT) != 0u;
    if (!out_xs || (use_q4a && use_q8a)) return -EINVAL;
    *out_xs = use_q4a ? q4_q4_bytes(d_model) : (use_q8a ? q4_q8_act_bytes(d_model) : q4_fp16_bytes(d_model));
    return 0;
}

int q4_validate_exec_req_payload(
    const uint8_t * pay,
    uint32_t pay_len,
    uint32_t d_model,
    MochiEP2ExpertReq * out_er,
    MochiQ4EP2Pair out_ps[MOCHI_EP2_MAX_EXEC_EXPERTS],
    const uint8_t ** out_xraw
) {
    if (!pay || !out_er || !out_ps || !out_xraw || pay_len < sizeof(MochiEP2ExpertReq)) return -EINVAL;
    std::memcpy(out_er, pay, sizeof(*out_er));
    if (out_er->n_tokens != 1u || out_er->n_assigned > MOCHI_EP2_MAX_EXEC_EXPERTS) return -EINVAL;
    size_t xs = 0u;
    if (q4_act_wire_bytes(d_model, out_er->flags, &xs) != 0) return -EINVAL;
    const uint64_t act_bytes = static_cast<uint64_t>(out_er->n_tokens) * static_cast<uint64_t>(xs);
    if (act_bytes > UINT64_MAX - sizeof(MochiEP2ExpertReq) ||
        sizeof(MochiEP2ExpertReq) + act_bytes != static_cast<uint64_t>(pay_len)) {
        return -EINVAL;
    }
    for (uint16_t i = 0u; i < out_er->n_assigned; ++i) {
        out_ps[i].tok_idx = 0u;
        out_ps[i].expert_id = out_er->expert_ids[i];
        out_ps[i].weight = out_er->expert_weights[i];
    }
    *out_xraw = pay + sizeof(MochiEP2ExpertReq);
    return 0;
}

int q4_validate_exec_batch_payload(
    const uint8_t * pay,
    uint32_t pay_len,
    uint32_t d_model,
    MochiEP2BatchReqHdr * out_bh,
    MochiQ4EP2Pair * out_ps,
    const uint8_t ** out_xraw
) {
    if (!pay || !out_bh || !out_ps || !out_xraw || pay_len < sizeof(MochiEP2BatchReqHdr)) return -EINVAL;
    std::memcpy(out_bh, pay, sizeof(*out_bh));
    if (out_bh->n_tokens == 0u || out_bh->n_tokens > MOCHI_EP2_MAX_BATCH_TOKENS ||
        out_bh->n_pairs > MOCHI_EP2_MAX_BATCH_PAIRS) {
        return -EINVAL;
    }
    size_t xs = 0u;
    if (q4_act_wire_bytes(d_model, out_bh->flags, &xs) != 0) return -EINVAL;
    const uint64_t pairs_bytes = static_cast<uint64_t>(out_bh->n_pairs) * sizeof(MochiEP2BatchPair);
    const uint64_t act_bytes = static_cast<uint64_t>(out_bh->n_tokens) * static_cast<uint64_t>(xs);
    if (pairs_bytes > UINT64_MAX - sizeof(MochiEP2BatchReqHdr)) return -EINVAL;
    const uint64_t hdr_and_pairs = sizeof(MochiEP2BatchReqHdr) + pairs_bytes;
    if (act_bytes > UINT64_MAX - hdr_and_pairs || hdr_and_pairs + act_bytes != static_cast<uint64_t>(pay_len)) {
        return -EINVAL;
    }
    for (uint16_t i = 0u; i < out_bh->n_pairs; ++i) {
        MochiEP2BatchPair bp{};
        std::memcpy(&bp, pay + sizeof(MochiEP2BatchReqHdr) + static_cast<size_t>(i) * sizeof(MochiEP2BatchPair), sizeof(bp));
        out_ps[i].tok_idx = bp.tok_idx;
        out_ps[i].expert_id = bp.expert_id;
        out_ps[i].weight = bp.weight;
    }
    *out_xraw = pay + static_cast<size_t>(hdr_and_pairs);
    return 0;
}

// ---------------------------------------------------------------------------
// Q4EP v1 validation (matching mep2_q4_worker.c verbatim)
// ---------------------------------------------------------------------------

struct PackRange {
    uint32_t pack_id;
    uint64_t start;
    uint64_t end;
};

int validate_q4ep_buffer(
    const uint8_t * raw,
    size_t len,
    MochiQ4EPManifestHdr * out_hdr,
    std::vector<MochiQ4EPLayerDesc> * out_descs,
    std::vector<MochiQ4EPPinRec> * out_recs,
    std::vector<MochiQ4EPPackDesc> * out_packs
) {
    if (!raw || len < sizeof(MochiQ4EPManifestHdr)) return -EINVAL;
    MochiQ4EPManifestHdr h{};
    std::memcpy(&h, raw, sizeof(h));
    if (std::memcmp(h.magic, "Q4EP", 4u) != 0 || h.ver != 1u) return -EINVAL;
    if (h.n_layers == 0u || h.n_layers > MOCHI_Q4EP_MAX_LAYERS ||
        h.n_experts == 0u || h.n_experts > 256u ||
        h.d_model == 0u || h.d_model > MOCHI_Q4EP_MAX_HIDDEN || (h.d_model & 255u) != 0u ||
        h.d_ff == 0u || h.d_ff > MOCHI_Q4EP_MAX_FF || (h.d_ff & 255u) != 0u ||
        h.top_k == 0u || h.top_k > 32u ||
        h.n_packs == 0u || h.n_packs > MOCHI_Q4EP_MAX_PACKS ||
        static_cast<uint64_t>(h.n_pinned_total) > static_cast<uint64_t>(h.n_layers) * static_cast<uint64_t>(h.n_experts) ||
        h.file_align < 4096u || (h.file_align & (h.file_align - 1u)) != 0u ||
        h.slab_guard_bytes < MOCHI_Q4EP_GUARD_BYTES) {
        return -EINVAL;
    }

    const uint64_t desc_bytes = static_cast<uint64_t>(h.n_layers) * sizeof(MochiQ4EPLayerDesc);
    const uint64_t rec_bytes = static_cast<uint64_t>(h.n_pinned_total) * sizeof(MochiQ4EPPinRec);
    const uint64_t pack_bytes = static_cast<uint64_t>(h.n_packs) * sizeof(MochiQ4EPPackDesc);
    if (h.desc_off != sizeof(MochiQ4EPManifestHdr) ||
        static_cast<uint64_t>(h.rec_off) != static_cast<uint64_t>(h.desc_off) + desc_bytes ||
        static_cast<uint64_t>(h.pack_tbl_off) != static_cast<uint64_t>(h.rec_off) + rec_bytes ||
        static_cast<uint64_t>(h.pack_tbl_off) > static_cast<uint64_t>(len) ||
        pack_bytes > static_cast<uint64_t>(len) - static_cast<uint64_t>(h.pack_tbl_off)) {
        return -EINVAL;
    }

    uint8_t digest[32];
    compute_sha256(raw + h.desc_off, static_cast<size_t>(desc_bytes + rec_bytes + pack_bytes), digest);
    if (!ct_equal_32(digest, h.hdr_table_sha256)) return -EINVAL;

    std::vector<MochiQ4EPLayerDesc> descs(h.n_layers);
    std::vector<MochiQ4EPPinRec> recs(h.n_pinned_total);
    std::vector<MochiQ4EPPackDesc> packs(h.n_packs);
    std::memcpy(descs.data(), raw + h.desc_off, static_cast<size_t>(desc_bytes));
    if (rec_bytes > 0u) std::memcpy(recs.data(), raw + h.rec_off, static_cast<size_t>(rec_bytes));
    std::memcpy(packs.data(), raw + h.pack_tbl_off, static_cast<size_t>(pack_bytes));

    const uint64_t min_gu = static_cast<uint64_t>(h.d_ff) * static_cast<uint64_t>(h.d_model / 256u) * 136ULL;
    const uint64_t min_dn = static_cast<uint64_t>(h.d_model) * static_cast<uint64_t>(h.d_ff / 256u) * 144ULL;
    for (uint32_t l = 0u; l < h.n_layers; ++l) {
        const MochiQ4EPLayerDesc & d = descs[l];
        if (d.gate_type != MOCHI_Q4EP_GGML_IQ4_XS || d.up_type != MOCHI_Q4EP_GGML_IQ4_XS ||
            d.down_type != MOCHI_Q4EP_GGML_Q4_K ||
            d.n_local > h.n_experts || !q4_f32_finite(d.clamp_f32) || d.clamp_f32 < 0.0f ||
            d.data_bytes == 0u || d.file_stride < d.data_bytes ||
            (d.file_stride % h.file_align) != 0u ||
            d.slab_stride < d.file_stride ||
            static_cast<uint64_t>(d.slab_stride) < static_cast<uint64_t>(d.data_bytes) + static_cast<uint64_t>(h.slab_guard_bytes) ||
            (d.slab_stride & 4095u) != 0u ||
            static_cast<uint64_t>(d.gate_bytes) < min_gu ||
            static_cast<uint64_t>(d.up_bytes) < min_gu ||
            static_cast<uint64_t>(d.down_bytes) < min_dn ||
            static_cast<uint64_t>(d.gate_off) + static_cast<uint64_t>(d.gate_bytes) > static_cast<uint64_t>(d.data_bytes) ||
            static_cast<uint64_t>(d.up_off) + static_cast<uint64_t>(d.up_bytes) > static_cast<uint64_t>(d.data_bytes) ||
            static_cast<uint64_t>(d.down_off) + static_cast<uint64_t>(d.down_bytes) > static_cast<uint64_t>(d.data_bytes) ||
            (d.gate_off & 4095u) != 0u || (d.up_off & 4095u) != 0u || (d.down_off & 4095u) != 0u) {
            return -EINVAL;
        }
        uint64_t iv_s[3] = { d.gate_off, d.up_off, d.down_off };
        uint64_t iv_e[3] = { iv_s[0] + d.gate_bytes, iv_s[1] + d.up_bytes, iv_s[2] + d.down_bytes };
        for (int a = 0; a < 2; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (iv_s[b] < iv_s[a]) {
                    std::swap(iv_s[a], iv_s[b]);
                    std::swap(iv_e[a], iv_e[b]);
                }
            }
        }
        if (iv_e[0] > iv_s[1] || iv_e[1] > iv_s[2]) return -EINVAL;
    }

    for (uint32_t p = 0u; p < h.n_packs; ++p) {
        if ((packs[p].file_size % h.file_align) != 0u || packs[p].n_records == 0u) return -EINVAL;
    }

    uint64_t pack_cnt[MOCHI_Q4EP_MAX_PACKS]{};
    std::vector<PackRange> rngs;
    rngs.reserve(h.n_pinned_total);
    for (uint32_t i = 0u; i < h.n_pinned_total; ++i) {
        const MochiQ4EPPinRec & r = recs[i];
        if (r.layer >= h.n_layers || r.expert_id >= h.n_experts || r.pack_id >= h.n_packs ||
            (r.file_off % h.file_align) != 0u) {
            return -EINVAL;
        }
        const MochiQ4EPLayerDesc & d = descs[r.layer];
        if (static_cast<uint64_t>(d.file_stride) > packs[r.pack_id].file_size ||
            r.file_off > packs[r.pack_id].file_size - static_cast<uint64_t>(d.file_stride)) {
            return -EINVAL;
        }
        if (i > 0u) {
            const MochiQ4EPPinRec & pr = recs[i - 1u];
            if (r.layer < pr.layer || (r.layer == pr.layer && r.expert_id <= pr.expert_id)) {
                return -EINVAL;
            }
        }
        rngs.push_back({ r.pack_id, r.file_off, r.file_off + static_cast<uint64_t>(d.file_stride) });
        ++pack_cnt[r.pack_id];
    }

    if (rngs.size() > 1u) {
        std::sort(rngs.begin(), rngs.end(), [](const PackRange & a, const PackRange & b) {
            if (a.pack_id != b.pack_id) return a.pack_id < b.pack_id;
            if (a.start != b.start) return a.start < b.start;
            return a.end < b.end;
        });
        for (size_t i = 1u; i < rngs.size(); ++i) {
            if (rngs[i].pack_id == rngs[i - 1u].pack_id && rngs[i].start < rngs[i - 1u].end) {
                return -EINVAL;
            }
        }
    }
    for (uint32_t p = 0u; p < h.n_packs; ++p) {
        if (pack_cnt[p] != packs[p].n_records) return -EINVAL;
    }

    if (out_hdr) *out_hdr = h;
    if (out_descs) *out_descs = std::move(descs);
    if (out_recs) *out_recs = std::move(recs);
    if (out_packs) *out_packs = std::move(packs);
    return 0;
}

// ---------------------------------------------------------------------------
// UDP 0x0026 fragmentation reassembly & 32-slot SEQ_DEDUP reply cache
// ---------------------------------------------------------------------------

struct FragSlot {
    bool     active = false;
    uint32_t seq = 0u;
    uint32_t full_len = 0u;
    uint16_t n_frags = 0u;
    uint16_t orig_opcode = 0u;
    uint64_t got_mask = 0ULL;
    uint32_t peer_addr = 0u;
    uint16_t peer_port = 0u;
    uint64_t t0_us = 0ULL;
    uint32_t seg_off[MOCHI_EP2_FRAG_MAX_N]{};
    uint32_t seg_len[MOCHI_EP2_FRAG_MAX_N]{};
    uint8_t  buf[MOCHI_EP2_FRAG_MAX_FULL]{};
};

struct FragPool {
    FragSlot slots[MOCHI_EP2_UDP_FRAG_SLOTS];
    uint64_t frag_ok = 0ULL;
    uint64_t frag_dup = 0ULL;
    uint64_t frag_err = 0ULL;
    uint64_t frag_exp = 0ULL;

    void reset() {
        for (uint32_t i = 0; i < MOCHI_EP2_UDP_FRAG_SLOTS; ++i) {
            slots[i].active = false;
        }
    }

    void expire(uint64_t cur_us) {
        for (uint32_t i = 0; i < MOCHI_EP2_UDP_FRAG_SLOTS; ++i) {
            if (slots[i].active && cur_us >= slots[i].t0_us &&
                (cur_us - slots[i].t0_us) >= MOCHI_EP2_FRAG_TTL_US) {
                slots[i].active = false;
                ++frag_exp;
            }
        }
    }

    static bool check_partition(const FragSlot & s) {
        const uint16_t nf = s.n_frags;
        if (nf < 2u || nf > MOCHI_EP2_FRAG_MAX_N) return false;
        uint32_t oo[MOCHI_EP2_FRAG_MAX_N];
        uint32_t ol[MOCHI_EP2_FRAG_MAX_N];
        for (uint16_t i = 0u; i < nf; ++i) {
            oo[i] = s.seg_off[i];
            ol[i] = s.seg_len[i];
        }
        for (uint16_t i = 1u; i < nf; ++i) {
            const uint32_t ko = oo[i];
            const uint32_t kl = ol[i];
            uint16_t j = i;
            while (j > 0u && oo[j - 1u] > ko) {
                oo[j] = oo[j - 1u];
                ol[j] = ol[j - 1u];
                --j;
            }
            oo[j] = ko;
            ol[j] = kl;
        }
        uint32_t cur = 0u;
        for (uint16_t i = 0u; i < nf; ++i) {
            if (ol[i] == 0u || oo[i] != cur || ol[i] > s.full_len - cur) return false;
            cur += ol[i];
        }
        return (cur == s.full_len);
    }

    int ingest(
        uint32_t seq,
        const uint8_t * pay,
        uint32_t pay_len,
        uint32_t peer_addr,
        uint16_t peer_port,
        uint64_t cur_us,
        const uint8_t ** out_buf,
        uint32_t * out_len,
        uint16_t * out_orig_op,
        int * out_slot
    ) {
        if (!pay || !out_buf || !out_len || !out_orig_op || !out_slot) return -1;
        expire(cur_us);
        if (pay_len <= sizeof(MochiEP2FragHdr)) {
            ++frag_err;
            return -1;
        }
        MochiEP2FragHdr fm{};
        std::memcpy(&fm, pay, sizeof(fm));
        const uint32_t flen = pay_len - static_cast<uint32_t>(sizeof(MochiEP2FragHdr));
        if ((fm.orig_opcode != EP2_OP_EXPERT_BATCH_REQ && fm.orig_opcode != EP2_OP_EXPERT_EXEC_REQ) ||
            fm.reserved != 0u ||
            fm.full_payload_len == 0u || fm.full_payload_len > MOCHI_EP2_FRAG_MAX_FULL ||
            fm.n_frags < 2u || fm.n_frags > MOCHI_EP2_FRAG_MAX_N ||
            static_cast<uint32_t>(fm.n_frags) > fm.full_payload_len ||
            fm.frag_idx >= fm.n_frags ||
            flen == 0u || flen > MOCHI_EP2_FRAG_CHUNK_MAX ||
            fm.frag_offset >= fm.full_payload_len ||
            flen > fm.full_payload_len - fm.frag_offset) {
            ++frag_err;
            return -1;
        }
        int idx = -1;
        for (uint32_t i = 0; i < MOCHI_EP2_UDP_FRAG_SLOTS; ++i) {
            if (slots[i].active && slots[i].seq == seq &&
                slots[i].peer_addr == peer_addr && slots[i].peer_port == peer_port) {
                idx = static_cast<int>(i);
                break;
            }
        }
        if (idx < 0) {
            uint64_t oldest = UINT64_MAX;
            for (uint32_t i = 0; i < MOCHI_EP2_UDP_FRAG_SLOTS; ++i) {
                if (!slots[i].active) {
                    idx = static_cast<int>(i);
                    break;
                }
                if (slots[i].t0_us < oldest) {
                    oldest = slots[i].t0_us;
                    idx = static_cast<int>(i);
                }
            }
            FragSlot & s = slots[idx];
            s.active = true;
            s.seq = seq;
            s.full_len = fm.full_payload_len;
            s.n_frags = fm.n_frags;
            s.orig_opcode = fm.orig_opcode;
            s.got_mask = 0ULL;
            s.peer_addr = peer_addr;
            s.peer_port = peer_port;
            s.t0_us = cur_us;
            std::memset(s.seg_off, 0, sizeof(s.seg_off));
            std::memset(s.seg_len, 0, sizeof(s.seg_len));
        }
        FragSlot & s = slots[idx];
        if (s.full_len != fm.full_payload_len || s.n_frags != fm.n_frags || s.orig_opcode != fm.orig_opcode) {
            ++frag_err;
            if (fm.frag_idx != 0u) {
                s.active = false;
                return -1;
            }
            // Reset stale slot when a restarted peer reuses seq starting at frag 0.
            s.full_len = fm.full_payload_len;
            s.n_frags = fm.n_frags;
            s.orig_opcode = fm.orig_opcode;
            s.got_mask = 0ULL;
            s.t0_us = cur_us;
            std::memset(s.seg_off, 0, sizeof(s.seg_off));
            std::memset(s.seg_len, 0, sizeof(s.seg_len));
        }
        const uint64_t bit = 1ULL << fm.frag_idx;
        if ((s.got_mask & bit) != 0ULL) {
            if (s.seg_off[fm.frag_idx] != fm.frag_offset || s.seg_len[fm.frag_idx] != flen) {
                s.active = false;
                ++frag_err;
                return -1;
            }
            ++frag_dup;
            return 0;
        }
        std::memcpy(s.buf + fm.frag_offset, pay + sizeof(MochiEP2FragHdr), flen);
        s.seg_off[fm.frag_idx] = fm.frag_offset;
        s.seg_len[fm.frag_idx] = flen;
        s.got_mask |= bit;
        const uint64_t full_mask = (s.n_frags == 64u) ? ~0ULL : ((1ULL << s.n_frags) - 1ULL);
        if (s.got_mask == full_mask) {
            if (!check_partition(s)) {
                s.active = false;
                ++frag_err;
                return -1;
            }
            ++frag_ok;
            *out_buf = s.buf;
            *out_len = s.full_len;
            *out_orig_op = s.orig_opcode;
            *out_slot = idx;
            return 1;
        }
        return 0;
    }
};

struct DedupEntry {
    bool     active = false;
    uint32_t seq = 0u;
    uint32_t peer_addr = 0u;
    uint16_t peer_port = 0u;
    uint16_t req_flags = 0u;
    uint16_t req_op = 0u;
    uint32_t fsz = 0u;
    uint8_t  buf[MOCHI_EP2_DEDUP_MAX_BYTES]{};
};

struct DedupPool {
    uint32_t next = 0u;
    DedupEntry slots[MOCHI_EP2_DEDUP_SLOTS];

    void reset() {
        next = 0u;
        for (uint32_t i = 0; i < MOCHI_EP2_DEDUP_SLOTS; ++i) {
            slots[i].active = false;
        }
    }

    const DedupEntry * lookup(
        uint32_t seq,
        uint32_t peer_addr,
        uint16_t peer_port,
        uint16_t req_flags,
        uint16_t req_op
    ) const {
        for (uint32_t i = 0; i < MOCHI_EP2_DEDUP_SLOTS; ++i) {
            const DedupEntry & e = slots[i];
            if (e.active && e.seq == seq && e.peer_addr == peer_addr &&
                e.peer_port == peer_port && e.req_flags == req_flags && e.req_op == req_op) {
                return &e;
            }
        }
        return nullptr;
    }

    void store(
        uint32_t seq,
        uint32_t peer_addr,
        uint16_t peer_port,
        uint16_t req_flags,
        uint16_t req_op,
        const uint8_t * frame,
        size_t fsz
    ) {
        if (!frame || fsz == 0u || fsz > MOCHI_EP2_DEDUP_MAX_BYTES) return;
        DedupEntry & e = slots[next];
        next = (next + 1u) % MOCHI_EP2_DEDUP_SLOTS;
        e.active = true;
        e.seq = seq;
        e.peer_addr = peer_addr;
        e.peer_port = peer_port;
        e.req_flags = req_flags;
        e.req_op = req_op;
        e.fsz = static_cast<uint32_t>(fsz);
        std::memcpy(e.buf, frame, fsz);
    }
};

// ---------------------------------------------------------------------------
// Global server & ARC-safe Q4EP Metal slab state
// ---------------------------------------------------------------------------

struct Q4PackState {
    bool loaded = false;
    MochiQ4EPManifestHdr hdr{};
    std::vector<MochiQ4EPLayerDesc> descs;
    std::vector<MochiQ4EPPinRec> recs;
    std::vector<MochiQ4EPPackDesc> packs;
    std::vector<MochiQ4ExpLoc> expLocs; // size n_layers * n_experts, buf_id == kAbsentLocBufId if missing
    std::vector<uint8_t> residentBm;
    uint32_t csyncBytes = 0u;
    std::vector<id<MTLBuffer>> slabBuffers;
    std::vector<void *> slabPtrs;
    std::vector<size_t> slabSizes;

    void clear() {
        loaded = false;
        hdr = MochiQ4EPManifestHdr{};
        descs.clear();
        recs.clear();
        packs.clear();
        expLocs.clear();
        residentBm.clear();
        csyncBytes = 0u;
        slabPtrs.clear();
        slabSizes.clear();
        slabBuffers.clear();
    }
};

struct EP2ServerState {
    std::mutex lifecycleMu;
    std::mutex mu;
    std::vector<uint8_t> secret;
    std::string modelDir;
    bool bindModeSet = false;
    bool allowLan = false;
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    int listenFd = -1;
    int udpFd = -1;
    int clientFd = -1;
    int wakeupPipe[2] = { -1, -1 };
    uint16_t tcpPort = MOCHI_EP2_DEFAULT_PORT;
    uint16_t udpPort = MOCHI_EP2_DEFAULT_UDP_PORT;
    std::thread worker;
    uint8_t peerHotBitset[kMaxCsyncBytes]{};
    uint32_t lastMtlioMbpsX10 = 0u;
    uint8_t seenNonces[64][32]{};
    size_t seenNonceHead = 0u;
    size_t seenNonceCount = 0u;

    std::atomic<bool> packLoading{false};
    std::atomic<bool> useGpuRaw{false};
    std::atomic<bool> rejectQ4AO{true};
    std::atomic<bool> strictNcm{false};
    std::atomic<uint64_t> udpSendErrs{0ULL};
    bool effectiveAllowLan = false;
    in_addr bindAddr{};
    in_addr pendingBindAddr{};
    std::atomic<bool> keepaliveOn{false};
    std::atomic<bool> rebindRequested{false};
    std::atomic<uint64_t> rebindCount{0ULL};
    std::atomic<uint64_t> rebindErrs{0ULL};
    std::atomic<uint8_t> cachedTherm{0u};
    std::atomic<uint64_t> cachedThermUs{0ULL};
    id<NSObject> thermObserver = nil;
    std::mutex packMu;
    Q4PackState pack;
};

EP2ServerState & g_ep2() {
    static EP2ServerState s;
    return s;
}

uint8_t cached_thermal_state(EP2ServerState & srv) {
    const uint64_t cur = now_us();
    const uint64_t prev = srv.cachedThermUs.load(std::memory_order_relaxed);
    if (prev == 0ULL || cur < prev || (cur - prev) >= 250000ULL) {
        uint8_t st = 0u;
        @autoreleasepool {
            st = static_cast<uint8_t>([NSProcessInfo processInfo].thermalState);
        }
        srv.cachedTherm.store(st, std::memory_order_relaxed);
        srv.cachedThermUs.store(cur, std::memory_order_relaxed);
        return st;
    }
    return srv.cachedTherm.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Socket framing helpers
// ---------------------------------------------------------------------------

bool send_exact(
    int fd,
    const void * src,
    size_t n,
    int wake_r = -1,
    const std::atomic<bool> * running = nullptr
) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t sent = 0;
    const uint64_t deadline = now_us() + 2000ULL * 1000ULL;
    while (sent < n) {
        if (running && !running->load()) return false;
        int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
        flags |= MSG_NOSIGNAL;
#endif
        const ssize_t w = send(fd, p + sent, n - sent, flags);
        if (w > 0) {
            sent += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && is_wouldblock(errno)) {
            const uint64_t cur = now_us();
            if (cur >= deadline) return false;
            int rem = static_cast<int>((deadline - cur + 999ULL) / 1000ULL);
            if (rem < 1) rem = 1;
            struct pollfd pfds[2];
            nfds_t nf = 1;
            pfds[0] = { fd, POLLOUT, 0 };
            if (wake_r >= 0) {
                pfds[1] = { wake_r, POLLIN, 0 };
                nf = 2;
            }
            const int pr = poll(pfds, nf, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) return false;
            if (nf == 2 && (pfds[1].revents & POLLIN) != 0) return false;
            if ((pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
            continue;
        }
        return false;
    }
    return true;
}

bool send_frame(
    int fd,
    uint16_t opcode,
    uint32_t seq,
    const void * payload,
    uint32_t len,
    int wake_r = -1,
    const std::atomic<bool> * running = nullptr
) {
    MochiEP2Header hdr{};
    hdr.magic = MOCHI_EP2_MAGIC;
    hdr.version = MOCHI_EP2_VERSION;
    hdr.opcode = opcode;
    hdr.seq = seq;
    hdr.payload_len = len;
    if (!send_exact(fd, &hdr, sizeof(hdr), wake_r, running)) return false;
    if (len > 0 && payload != nullptr) {
        return send_exact(fd, payload, len, wake_r, running);
    }
    return true;
}

bool is_fatal_udp_send_errno(int e) {
    return e == EBADF || e == ENETDOWN || e == ENETRESET ||
           e == EPIPE || e == ENOTCONN || e == EDESTADDRREQ || e == EADDRNOTAVAIL;
}

bool udp_send_dgram(int ufd, const void * data, size_t len,
                    const struct sockaddr_in * peer, socklen_t plen,
                    int * out_err = nullptr) {
    if (out_err) *out_err = 0;
    if (ufd < 0 || !data || len == 0u || !peer) {
        if (out_err) *out_err = EINVAL;
        return false;
    }
    ssize_t w = -1;
    do {
        w = sendto(ufd, data, len, MSG_DONTWAIT,
                   reinterpret_cast<const struct sockaddr *>(peer), plen);
    } while (w < 0 && errno == EINTR);
    if (w < 0 || static_cast<size_t>(w) != len) {
        if (out_err) *out_err = (w < 0) ? errno : EIO;
        g_ep2().udpSendErrs.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    return true;
}

bool udp_send_rsp(int ufd, const struct sockaddr_in * peer, socklen_t plen,
                  const uint8_t * frame, size_t fsz, uint16_t req_flags,
                  bool * out_fatal = nullptr) {
    if (out_fatal) *out_fatal = false;
    if (ufd < 0 || !peer || fsz == 0u) return false;
    const size_t direct_max = ((req_flags & MOCHI_EP2_FLAG_RSP_FRAG) != 0u) ? 1472u : static_cast<size_t>(MOCHI_EP2_UDP_MAX_BYTES);
    if (fsz <= direct_max) {
        int err = 0;
        if (!udp_send_dgram(ufd, frame, fsz, peer, plen, &err)) {
            if (out_fatal) *out_fatal = is_fatal_udp_send_errno(err);
            return false;
        }
        return true;
    }
    if ((req_flags & MOCHI_EP2_FLAG_RSP_FRAG) == 0u || fsz < sizeof(MochiEP2Header) ||
        fsz > sizeof(MochiEP2Header) + MOCHI_EP2_FRAG_MAX_FULL) {
        g_ep2().udpSendErrs.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    MochiEP2Header rh{};
    std::memcpy(&rh, frame, sizeof(rh));
    const uint32_t full_pay = rh.payload_len;
    if (sizeof(MochiEP2Header) + static_cast<size_t>(full_pay) != fsz) return false;
    const uint16_t nf = static_cast<uint16_t>((full_pay + MOCHI_EP2_FRAG_CHUNK_MAX - 1u) / MOCHI_EP2_FRAG_CHUNK_MAX);
    if (nf < 2u || nf > MOCHI_EP2_FRAG_MAX_N) return false;

    uint8_t pkt[sizeof(MochiEP2Header) + sizeof(MochiEP2FragHdr) + MOCHI_EP2_FRAG_CHUNK_MAX];
    for (uint16_t fi = 0u; fi < nf; ++fi) {
        const uint32_t off = static_cast<uint32_t>(fi) * MOCHI_EP2_FRAG_CHUNK_MAX;
        const uint32_t len = ((full_pay - off) > MOCHI_EP2_FRAG_CHUNK_MAX) ? MOCHI_EP2_FRAG_CHUNK_MAX : (full_pay - off);
        MochiEP2Header fh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, EP2_OP_EXEC_FRAG, rh.seq,
                              static_cast<uint32_t>(sizeof(MochiEP2FragHdr)) + len };
        MochiEP2FragHdr fm = { full_pay, off, fi, nf, rh.opcode, 0u };
        std::memcpy(pkt, &fh, sizeof(fh));
        std::memcpy(pkt + sizeof(fh), &fm, sizeof(fm));
        std::memcpy(pkt + sizeof(fh) + sizeof(fm), frame + sizeof(MochiEP2Header) + off, len);
        int err = 0;
        if (!udp_send_dgram(ufd, pkt, sizeof(fh) + sizeof(fm) + len, peer, plen, &err)) {
            if (out_fatal) *out_fatal = is_fatal_udp_send_errno(err);
            return false;
        }
    }
    return true;
}

size_t format_exec_error(
    std::vector<uint8_t> & tx,
    uint16_t op,
    uint32_t seq,
    uint16_t lid,
    uint16_t nt,
    uint8_t status,
    uint16_t flags,
    uint8_t therm
) {
    const uint32_t ext_len = ((flags & MOCHI_EP2_FLAG_RSP_CPU_US) != 0u) ? static_cast<uint32_t>(sizeof(MochiEP2ExecRspExt16))
                           : ((flags & MOCHI_EP2_FLAG_HITMASK64) != 0u) ? static_cast<uint32_t>(sizeof(MochiEP2ExecRspExt8))
                           : 0u;
    const uint32_t plen = static_cast<uint32_t>(sizeof(MochiEP2ExpertRsp)) + ext_len;
    tx.assign(sizeof(MochiEP2Header) + plen, 0u);
    MochiEP2Header rh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, op, seq, plen };
    MochiEP2ExpertRsp rsp{};
    rsp.layer_id = lid;
    rsp.n_tokens = nt;
    rsp.thermal_state = therm;
    rsp.status = status;
    std::memcpy(tx.data(), &rh, sizeof(rh));
    std::memcpy(tx.data() + sizeof(rh), &rsp, sizeof(rsp));
    return tx.size();
}

// ---------------------------------------------------------------------------
// Qwen4 / DS-1214 execution dispatch
// ---------------------------------------------------------------------------

size_t exec_dispatch_qwen4(
    EP2ServerState & srv,
    uint16_t op_rsp,
    uint32_t seq,
    uint16_t lid,
    uint16_t n_tok,
    uint16_t n_pairs,
    uint16_t flags,
    const MochiQ4EP2Pair * pairs,
    const uint8_t * x_raw,
    std::vector<uint8_t> & tx,
    std::vector<float> & x_tile,
    std::vector<float> & y_tile
) {
    const uint64_t tw0 = now_us();
    const uint8_t therm = cached_thermal_state(srv);
    if (therm >= 3u) {
        return format_exec_error(tx, op_rsp, seq, lid, n_tok, 2u, flags, therm);
    }

    const bool use_q4a = (flags & MOCHI_EP2_FLAG_Q4_ACT) != 0u;
    const bool use_q8a = (flags & MOCHI_EP2_FLAG_Q8_ACT) != 0u;
    const bool use_q4o = (flags & MOCHI_EP2_FLAG_Q4_OUT) != 0u;
    const bool use_q8o = (flags & MOCHI_EP2_FLAG_Q8_OUT) != 0u;
    if (srv.rejectQ4AO.load(std::memory_order_relaxed) && (use_q4a || use_q4o)) {
        return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
    }
    if ((use_q4a && use_q8a) || (use_q4o && use_q8o) || n_tok == 0u || n_tok > MOCHI_EP2_MAX_BATCH_TOKENS) {
        return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
    }

    std::lock_guard<std::mutex> plk(srv.packMu);
    const Q4PackState & pk = srv.pack;
    if (!pk.loaded) {
        return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
    }
    if (lid >= pk.hdr.n_layers) {
        return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
    }

    const uint32_t d_model = pk.hdr.d_model;
    const uint32_t n_experts = pk.hdr.n_experts;
    const size_t xs = use_q4a ? q4_q4_bytes(d_model) : (use_q8a ? q4_q8_act_bytes(d_model) : q4_fp16_bytes(d_model));
    const size_t ys = use_q4o ? q4_q4_bytes(d_model) : (use_q8o ? q4_q8_out_bytes(d_model) : q4_fp16_bytes(d_model));
    const uint32_t ext_len = ((flags & MOCHI_EP2_FLAG_RSP_CPU_US) != 0u) ? static_cast<uint32_t>(sizeof(MochiEP2ExecRspExt16))
                           : ((flags & MOCHI_EP2_FLAG_HITMASK64) != 0u) ? static_cast<uint32_t>(sizeof(MochiEP2ExecRspExt8))
                           : 0u;
    const size_t plen = sizeof(MochiEP2ExpertRsp) + ext_len + static_cast<size_t>(n_tok) * ys;

    uint8_t uniq_seen[256]{};
    uint32_t n_uniq = 0u;
    for (uint32_t i = 0; i < n_pairs; ++i) {
        if (pairs[i].tok_idx >= n_tok || pairs[i].expert_id < 0 ||
            static_cast<uint32_t>(pairs[i].expert_id) >= n_experts ||
            !q4_f32_finite(pairs[i].weight)) {
            return format_exec_error(tx, op_rsp, seq, lid, n_tok, 2u, flags, therm);
        }
        const size_t li = static_cast<size_t>(lid) * n_experts + static_cast<size_t>(pairs[i].expert_id);
        if (pk.expLocs[li].buf_id == kAbsentLocBufId) {
            return format_exec_error(tx, op_rsp, seq, lid, n_tok, 3u, flags, therm);
        }
        if (!uniq_seen[pairs[i].expert_id]) {
            uniq_seen[pairs[i].expert_id] = 1u;
            ++n_uniq;
        }
    }

    const MochiQ4EPLayerDesc & pld = pk.descs[lid];
    MochiQ4EP2LayerDesc gld{};
    gld.d_model = d_model;
    gld.d_ff = pk.hdr.d_ff;
    gld.n_experts = n_experts;
    gld.gate_off = pld.gate_off;
    gld.up_off = pld.up_off;
    gld.down_off = pld.down_off;
    gld.gate_bytes = pld.gate_bytes;
    gld.up_bytes = pld.up_bytes;
    gld.down_bytes = pld.down_bytes;
    gld.clamp_f32 = pld.clamp_f32;

    // Gate raw GPU path strictly behind MOCHI_EP2_GPU_RAW=1 and exclude Q4_ACT/Q4_OUT.
    // Lock order remains packMu -> ws_state().mu / ctx.mu.
    const bool use_gpu_raw = srv.useGpuRaw.load(std::memory_order_relaxed) &&
                             !use_q4a && !use_q4o &&
                             (mochi_q4_ep2_raw_is_ready() == 1);

    uint32_t gpu_us = 0u;
    if (use_gpu_raw) {
        tx.resize(sizeof(MochiEP2Header) + plen);
        uint8_t * y_all = tx.data() + sizeof(MochiEP2Header) + sizeof(MochiEP2ExpertRsp) + ext_len;
        const uint32_t act_fmt = use_q8a ? MOCHI_Q4_EP2_FMT_Q8 : MOCHI_Q4_EP2_FMT_FP16;
        const uint32_t out_fmt = use_q8o ? MOCHI_Q4_EP2_FMT_Q8 : MOCHI_Q4_EP2_FMT_FP16;
        const int32_t rc = mochi_q4_ep2_exec_layer_gpu_raw(
            &gld,
            pk.slabPtrs.data(),
            static_cast<uint32_t>(pk.slabPtrs.size()),
            pk.expLocs.data() + static_cast<size_t>(lid) * n_experts,
            n_tok,
            n_pairs,
            pairs,
            act_fmt,
            out_fmt,
            x_raw,
            static_cast<size_t>(n_tok) * xs,
            y_all,
            static_cast<size_t>(n_tok) * ys,
            &gpu_us
        );
        if (rc != 0) {
            return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
        }
    } else {
        x_tile.resize(static_cast<size_t>(n_tok) * d_model);
        // GPU zeroes any 0-pair rows cleanly; skip dead CPU zero-fill.
        y_tile.resize(static_cast<size_t>(n_tok) * d_model);
        for (uint32_t t = 0; t < n_tok; ++t) {
            if (q4_decode_act(x_raw + static_cast<size_t>(t) * xs, d_model, use_q4a, use_q8a,
                              x_tile.data() + static_cast<size_t>(t) * d_model) != 0) {
                return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
            }
        }

        const int32_t rc = mochi_q4_ep2_exec_layer_gpu(
            &gld,
            pk.slabPtrs.data(),
            static_cast<uint32_t>(pk.slabPtrs.size()),
            pk.expLocs.data() + static_cast<size_t>(lid) * n_experts,
            n_tok,
            n_pairs,
            pairs,
            x_tile.data(),
            y_tile.data(),
            &gpu_us
        );
        if (rc != 0) {
            return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
        }

        tx.resize(sizeof(MochiEP2Header) + plen);
        uint8_t * y_all = tx.data() + sizeof(MochiEP2Header) + sizeof(MochiEP2ExpertRsp) + ext_len;
        for (uint32_t t = 0; t < n_tok; ++t) {
            if (q4_encode_out(y_tile.data() + static_cast<size_t>(t) * d_model, d_model,
                              use_q4o, use_q8o, y_all + static_cast<size_t>(t) * ys) != 0) {
                return format_exec_error(tx, op_rsp, seq, lid, n_tok, 1u, flags, therm);
            }
        }
    }

    const uint64_t hit_bits = (n_uniq >= 64u) ? ~0ULL : ((1ULL << n_uniq) - 1ULL);
    MochiEP2Header rh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, op_rsp, seq, static_cast<uint32_t>(plen) };
    MochiEP2ExpertRsp rsp{};
    rsp.layer_id = lid;
    rsp.n_tokens = n_tok;
    rsp.cache_hit_mask = static_cast<uint16_t>(hit_bits & 0xFFFFu);
    rsp.thermal_state = therm;
    rsp.status = 0u;
    rsp.io_us = 0u;
    rsp.gpu_us = gpu_us;
    std::memcpy(tx.data(), &rh, sizeof(rh));
    std::memcpy(tx.data() + sizeof(rh), &rsp, sizeof(rsp));
    if (ext_len > 0u) {
        MochiEP2ExecRspExt16 e16{};
        e16.ext8.hit_mask_hi = static_cast<uint32_t>((hit_bits >> 16) & 0xFFFFFFFFULL);
        e16.ext8.n_hits_total = static_cast<uint16_t>(n_uniq);
        e16.ext8.n_gpu_hits = static_cast<uint16_t>(n_uniq);
        const uint64_t tw1 = now_us();
        const uint32_t wall_us = (tw1 >= tw0) ? static_cast<uint32_t>(tw1 - tw0) : 0u;
        e16.cpu_us = (wall_us > gpu_us) ? (wall_us - gpu_us) : 0u;
        e16.wall_us = wall_us;
        std::memcpy(tx.data() + sizeof(rh) + sizeof(rsp), &e16, ext_len);
    }
    return tx.size();
}

void build_csync_reply(
    EP2ServerState & srv,
    uint32_t seq,
    uint32_t pay_len,
    std::vector<uint8_t> & tx
) {
    tx.assign(sizeof(MochiEP2Header) + pay_len, 0u);
    MochiEP2Header rh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, EP2_OP_CACHE_SYNC, seq, pay_len };
    std::memcpy(tx.data(), &rh, sizeof(rh));
    std::lock_guard<std::mutex> plk(srv.packMu);
    if (srv.pack.loaded && !srv.pack.residentBm.empty()) {
        const size_t copyN = std::min<size_t>(pay_len, srv.pack.residentBm.size());
        std::memcpy(tx.data() + sizeof(rh), srv.pack.residentBm.data(), copyN);
    }
}

struct ClientSession {
    int fd = -1;
    uint32_t peerAddr = 0u;
    bool isQwen4 = false;
    uint32_t modelDModel = MOCHI_EP2_HIDDEN_DIM;
    uint32_t peerCsyncBytes = static_cast<uint32_t>(kLegacyDS1214CsyncBytes);
    std::vector<uint8_t> tcpRx;
    uint64_t lastRxUs = 0ULL;
};

struct PendingHello {
    int fd = -1;
    uint32_t peerAddr = 0u;
    uint8_t buf[sizeof(MochiEP2Header) + sizeof(MochiEP2HelloReq)]{};
    size_t got = 0u;
    uint64_t t0Us = 0ULL;
    uint64_t deadlineUs = 0ULL;

    void reset() {
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
        peerAddr = 0u;
        got = 0u;
        t0Us = 0ULL;
        deadlineUs = 0ULL;
    }
};

// Non-blocking HELLO authentication off the UDP 48733 receive loop (fixes D05).
bool begin_pending_hello(EP2ServerState & srv, int lfd, PendingHello & ph) {
    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    const int cfd = accept(lfd, reinterpret_cast<sockaddr *>(&peer), &plen);
    if (cfd < 0) {
        if (errno == EMFILE || errno == ENFILE) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return false;
    }
    const bool addrOk = srv.strictNcm.load(std::memory_order_relaxed)
        ? is_ncm_ipv4_no_loopback(peer.sin_addr.s_addr)
        : is_private_or_loopback_ipv4(peer.sin_addr.s_addr);
    if (!addrOk) {
        close(cfd);
        return false;
    }
    const uint64_t now = now_us();
    if (ph.fd >= 0) {
        // Evict stale incomplete handshake after 250 ms so one stalled TCP peer cannot starve reconnect.
        if (now < ph.t0Us || (now - ph.t0Us) < 250000ULL) {
            close(cfd);
            return false;
        }
        ph.reset();
    }
    int one = 1;
    (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    (void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    struct timeval tv = { 3, 0 };
    (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    set_sock_bufs(cfd, 4 * 1024 * 1024);
    apply_net_service_type(cfd);
    if (srv.keepaliveOn.load(std::memory_order_relaxed)) {
        int kaOn = 1;
        (void)setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &kaOn, sizeof(kaOn));
#ifdef TCP_KEEPALIVE
        // Darwin XNU uses TCP_KEEPALIVE (seconds), not Linux TCP_KEEPIDLE.
        int kaIdleSec = 2;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_KEEPALIVE, &kaIdleSec, sizeof(kaIdleSec));
#endif
#ifdef TCP_KEEPINTVL
        int kaIntvSec = 1;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_KEEPINTVL, &kaIntvSec, sizeof(kaIntvSec));
#endif
#ifdef TCP_KEEPCNT
        int kaCnt = 3;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_KEEPCNT, &kaCnt, sizeof(kaCnt));
#endif
    }
    set_fd_nonblock_cloexec(cfd);

    ph.fd = cfd;
    ph.peerAddr = peer.sin_addr.s_addr;
    ph.got = 0u;
    ph.t0Us = now;
    ph.deadlineUs = now + 1500000ULL;
    return true;
}

bool complete_hello_frame(
    EP2ServerState & srv,
    int wake_r,
    int cfd,
    uint32_t peerAddr,
    const MochiEP2Header & hdr,
    const MochiEP2HelloReq & req,
    ClientSession * out_sess
) {
    if (hdr.magic != MOCHI_EP2_MAGIC || hdr.version != MOCHI_EP2_VERSION ||
        hdr.opcode != EP2_OP_HELLO_REQ || hdr.payload_len != sizeof(req)) {
        close(cfd);
        return false;
    }

    bool isQwen4 = false;
    uint32_t packPinned = 0u;
    bool packLoaded = false;
    bool dimsOk = false;
    {
        std::lock_guard<std::mutex> plk(srv.packMu);
        if (srv.pack.loaded) {
            packLoaded = true;
            packPinned = srv.pack.hdr.n_pinned_total;
            if (req.vocab_size == srv.pack.hdr.vocab_size &&
                (req.n_layers == srv.pack.hdr.n_layers || req.n_layers == srv.pack.hdr.n_layers + 1u) &&
                req.n_experts == srv.pack.hdr.n_experts &&
                req.hidden_dim == srv.pack.hdr.d_model) {
                isQwen4 = true;
                dimsOk = true;
            }
        } else if (req.vocab_size == MOCHI_EP2_QWEN4_VOCAB &&
                   (req.n_layers == MOCHI_EP2_QWEN4_N_LAYERS || req.n_layers == MOCHI_EP2_QWEN4_N_LAYERS + 1u) &&
                   req.n_experts == MOCHI_EP2_QWEN4_N_EXPERTS &&
                   req.hidden_dim == MOCHI_EP2_QWEN4_HIDDEN_DIM) {
            isQwen4 = true;
            dimsOk = true;
        } else if (req.vocab_size == MOCHI_EP2_MODEL_VOCAB &&
                   req.n_layers == MOCHI_EP2_N_LAYERS &&
                   req.n_experts == MOCHI_EP2_N_EXPERTS &&
                   req.hidden_dim == MOCHI_EP2_HIDDEN_DIM) {
            isQwen4 = false;
            dimsOk = true;
        }
    }
    if (!dimsOk) {
        (void)send_frame(cfd, EP2_OP_ERROR, hdr.seq, nullptr, 0, wake_r, &srv.running);
        close(cfd);
        return false;
    }

    std::vector<uint8_t> keyCopy;
    bool nonceReplay = false;
    uint32_t lastMbps = 0u;
    {
        std::lock_guard<std::mutex> lk(srv.mu);
        keyCopy = srv.secret;
        lastMbps = srv.lastMtlioMbpsX10;
        for (size_t ni = 0; ni < srv.seenNonceCount; ++ni) {
            if (ct_equal_32(srv.seenNonces[ni], req.nonce)) {
                nonceReplay = true;
                break;
            }
        }
    }
    if (keyCopy.size() < 32u || nonceReplay) {
        zeroize_bytes(keyCopy.data(), keyCopy.size());
        (void)send_frame(cfd, EP2_OP_ERROR, hdr.seq, nullptr, 0, wake_r, &srv.running);
        close(cfd);
        return false;
    }

    uint8_t macInput[5 + 32 + 4 + 2];
    std::memcpy(macInput, "MEP2|", 5);
    std::memcpy(macInput + 5, req.nonce, 32);
    std::memcpy(macInput + 37, &req.vocab_size, 4);
    std::memcpy(macInput + 41, &req.n_layers, 2);
    uint8_t expected[32];
    compute_hmac_sha256(keyCopy, macInput, sizeof(macInput), expected);
    if (!ct_equal_32(expected, req.hmac_sha256)) {
        zeroize_bytes(keyCopy.data(), keyCopy.size());
        (void)send_frame(cfd, EP2_OP_ERROR, hdr.seq, nullptr, 0, wake_r, &srv.running);
        close(cfd);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(srv.mu);
        std::memcpy(srv.seenNonces[srv.seenNonceHead], req.nonce, 32);
        srv.seenNonceHead = (srv.seenNonceHead + 1u) % 64u;
        if (srv.seenNonceCount < 64u) {
            ++srv.seenNonceCount;
        }
    }

    MochiEP2HelloAck ack{};
    uint8_t ackInput[9 + 32];
    std::memcpy(ackInput, "MEP2_ACK|", 9);
    std::memcpy(ackInput + 9, req.nonce, 32);
    compute_hmac_sha256(keyCopy, ackInput, sizeof(ackInput), ack.hmac_sha256);
    zeroize_bytes(keyCopy.data(), keyCopy.size());

    uint32_t availMiB = 0u;
    uint32_t footMiB = 0u;
    uint8_t therm = 0u;
    mochi_mtlio_snapshot_telemetry(&availMiB, &footMiB, &therm);
    ack.avail_jetsam_mib = availMiB;
    if (isQwen4) {
        ack.hot_cache_slots = packLoaded ? packPinned : 0u;
        ack.reserved[0] = static_cast<uint8_t>(MOCHI_EP2_CORE_CAPS);
        ack.reserved[1] = static_cast<uint8_t>(MOCHI_EP2_CAP2_RSP_FRAG | MOCHI_EP2_CAP2_SEQ_DEDUP);
        ack.reserved[2] = 0u;
    } else {
        const uint32_t freeForCacheMiB = (availMiB > 3000u) ? (availMiB - 3000u) : 0u;
        ack.hot_cache_slots = static_cast<uint32_t>(static_cast<double>(freeForCacheMiB) / 7.113);
    }
    ack.mtlio_mbps_x10 = lastMbps;
    ack.thermal_state = therm;
    if (!send_frame(cfd, EP2_OP_HELLO_ACK, hdr.seq, &ack, sizeof(ack), wake_r, &srv.running)) {
        close(cfd);
        return false;
    }

    out_sess->fd = cfd;
    out_sess->peerAddr = peerAddr;
    out_sess->isQwen4 = isQwen4;
    out_sess->modelDModel = req.hidden_dim;
    out_sess->peerCsyncBytes = static_cast<uint32_t>(req.n_layers) * ((static_cast<uint32_t>(req.n_experts) + 7u) / 8u);
    out_sess->tcpRx.clear();
    out_sess->lastRxUs = now_us();
    return true;
}

void close_session(EP2ServerState & srv, ClientSession & sess) {
    {
        std::lock_guard<std::mutex> lk(srv.mu);
        srv.clientFd = -1;
    }
    if (sess.fd >= 0) {
        close(sess.fd);
        sess.fd = -1;
    }
    sess.tcpRx.clear();
    sess.peerAddr = 0u;
    srv.connected.store(false);
}

void handle_exec_req_common(
    EP2ServerState & srv,
    const ClientSession & sess,
    uint16_t eff_op,
    uint32_t seq,
    const uint8_t * pay,
    uint32_t pay_len,
    std::vector<uint8_t> & tx,
    std::vector<MochiQ4EP2Pair> & pairs_buf,
    std::vector<float> & x_tile,
    std::vector<float> & y_tile,
    uint16_t * out_req_flags,
    size_t * out_fsz
) {
    *out_req_flags = 0u;
    *out_fsz = 0u;
    if (eff_op == EP2_OP_EXPERT_EXEC_REQ) {
        if (!sess.isQwen4) {
            if (pay_len < sizeof(MochiEP2ExpertReq)) {
                *out_fsz = format_exec_error(tx, EP2_OP_EXPERT_EXEC_RSP, seq, 0u, 0u, 1u, 0u, 0u);
                return;
            }
            MochiEP2ExpertReq ereq{};
            std::memcpy(&ereq, pay, sizeof(ereq));
            *out_req_flags = ereq.flags;
            const uint16_t nTok = std::clamp<uint16_t>(ereq.n_tokens ? ereq.n_tokens : 1u, 1u, 32u);
            const size_t hiddenBytes = static_cast<size_t>(nTok) * MOCHI_EP2_HIDDEN_DIM * sizeof(uint16_t);
            if (pay_len < sizeof(MochiEP2ExpertReq) + hiddenBytes || ereq.layer_id >= MOCHI_EP2_N_LAYERS) {
                *out_fsz = format_exec_error(tx, EP2_OP_EXPERT_EXEC_RSP, seq, ereq.layer_id, nTok, 1u, ereq.flags, 0u);
                return;
            }
            const uint8_t therm = cached_thermal_state(srv);
            const uint32_t plen = static_cast<uint32_t>(sizeof(MochiEP2ExpertRsp) + hiddenBytes);
            tx.assign(sizeof(MochiEP2Header) + plen, 0u);
            MochiEP2Header rh = { MOCHI_EP2_MAGIC, MOCHI_EP2_VERSION, EP2_OP_EXPERT_EXEC_RSP, seq, plen };
            MochiEP2ExpertRsp ersp{};
            ersp.layer_id = ereq.layer_id;
            ersp.n_tokens = nTok;
            ersp.thermal_state = therm;
            ersp.status = (therm >= 3u) ? 2u : 1u;
            std::memcpy(tx.data(), &rh, sizeof(rh));
            std::memcpy(tx.data() + sizeof(rh), &ersp, sizeof(ersp));
            *out_fsz = tx.size();
            return;
        }
        MochiEP2ExpertReq er{};
        MochiQ4EP2Pair ps[MOCHI_EP2_MAX_EXEC_EXPERTS]{};
        const uint8_t * xr = nullptr;
        if (q4_validate_exec_req_payload(pay, pay_len, sess.modelDModel, &er, ps, &xr) != 0) {
            uint16_t lid = 0u, nt = 0u, fl = 0u;
            if (pay_len >= sizeof(MochiEP2ExpertReq)) {
                std::memcpy(&er, pay, sizeof(er));
                lid = er.layer_id; nt = er.n_tokens; fl = er.flags;
            }
            *out_req_flags = fl;
            *out_fsz = format_exec_error(tx, EP2_OP_EXPERT_EXEC_RSP, seq, lid, nt, 1u, fl, 0u);
            return;
        }
        *out_req_flags = er.flags;
        *out_fsz = exec_dispatch_qwen4(
            srv, EP2_OP_EXPERT_EXEC_RSP, seq, er.layer_id, er.n_tokens, er.n_assigned,
            er.flags, ps, xr, tx, x_tile, y_tile
        );
        return;
    }

    if (eff_op == EP2_OP_EXPERT_BATCH_REQ) {
        MochiEP2BatchReqHdr bh{};
        const uint8_t * xr = nullptr;
        pairs_buf.resize(MOCHI_EP2_MAX_BATCH_PAIRS);
        if (q4_validate_exec_batch_payload(pay, pay_len, sess.modelDModel, &bh, pairs_buf.data(), &xr) != 0) {
            uint16_t lid = 0u, nt = 0u, fl = 0u;
            if (pay_len >= sizeof(MochiEP2BatchReqHdr)) {
                std::memcpy(&bh, pay, sizeof(bh));
                lid = bh.layer_id; nt = bh.n_tokens; fl = bh.flags;
            }
            *out_req_flags = fl;
            *out_fsz = format_exec_error(tx, EP2_OP_EXPERT_BATCH_RSP, seq, lid, nt, 1u, fl, 0u);
            return;
        }
        *out_req_flags = bh.flags;
        *out_fsz = exec_dispatch_qwen4(
            srv, EP2_OP_EXPERT_BATCH_RSP, seq, bh.layer_id, bh.n_tokens, bh.n_pairs,
            bh.flags, pairs_buf.data(), xr, tx, x_tile, y_tile
        );
    }
}

void close_faulted_udp(EP2ServerState & srv, int & ufd) {
    if (ufd >= 0) {
        close(ufd);
        ufd = -1;
    }
    {
        std::lock_guard<std::mutex> lk(srv.mu);
        srv.udpFd = -1;
    }
    srv.rebindErrs.fetch_add(1ULL, std::memory_order_relaxed);
}

bool bind_ep2_pair(in_addr bindAddr, uint16_t effTcp, uint16_t effUdp, int * outLfd, int * outUfd) {
    if (!outLfd || !outUfd) return false;
    const int lfd = socket(AF_INET, SOCK_STREAM, 0);
    const int ufd = socket(AF_INET, SOCK_DGRAM, 0);
    if (lfd < 0 || ufd < 0) {
        if (lfd >= 0) close(lfd);
        if (ufd >= 0) close(ufd);
        return false;
    }
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    (void)setsockopt(ufd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    (void)setsockopt(lfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    set_sock_bufs(lfd, 4 * 1024 * 1024);
    set_sock_bufs(ufd, 4 * 1024 * 1024);
    apply_net_service_type(ufd);
    set_fd_nonblock_cloexec(lfd);
    set_fd_nonblock_cloexec(ufd);

    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr = bindAddr;
    sa.sin_port = htons(effTcp);
    if (bind(lfd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0 || listen(lfd, 4) != 0) {
        close(lfd);
        close(ufd);
        return false;
    }
    sa.sin_port = htons(effUdp);
    if (bind(ufd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
        close(lfd);
        close(ufd);
        return false;
    }
    *outLfd = lfd;
    *outUfd = ufd;
    return true;
}

void server_loop() {
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    auto & srv = g_ep2();
    int lfd = -1;
    int ufd = -1;
    int wakeR = -1;
    {
        std::lock_guard<std::mutex> lk(srv.mu);
        lfd = srv.listenFd;
        ufd = srv.udpFd;
        wakeR = srv.wakeupPipe[0];
    }
    if (lfd < 0 || ufd < 0 || wakeR < 0) {
        srv.running.store(false);
        return;
    }

    ClientSession sess;
    PendingHello pendingHello;
    auto fragPool = std::make_unique<FragPool>();
    auto dedupPool = std::make_unique<DedupPool>();
    std::vector<uint8_t> udpRx(MOCHI_EP2_UDP_MAX_BYTES, 0u);
    std::vector<uint8_t> tx;
    std::vector<MochiQ4EP2Pair> pairsBuf;
    std::vector<float> xTile;
    std::vector<float> yTile;
    tx.reserve(MOCHI_EP2_FRAG_MAX_FULL + 1024u);

    while (srv.running.load()) {
        struct pollfd pfds[5];
        nfds_t nf = 1;
        int udpIdx = -1;
        int lisIdx = -1;
        int sessIdx = -1;
        int pendIdx = -1;
        pfds[0] = { wakeR, POLLIN, 0 };
        if (ufd >= 0) {
            udpIdx = static_cast<int>(nf);
            pfds[nf++] = { ufd, POLLIN, 0 };
        }
        if (lfd >= 0) {
            lisIdx = static_cast<int>(nf);
            pfds[nf++] = { lfd, POLLIN, 0 };
        }
        if (sess.fd >= 0) {
            sessIdx = static_cast<int>(nf);
            pfds[nf++] = { sess.fd, POLLIN, 0 };
        }
        if (pendingHello.fd >= 0) {
            pendIdx = static_cast<int>(nf);
            pfds[nf++] = { pendingHello.fd, POLLIN, 0 };
        }

        const int pr = poll(pfds, nf, 250);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (!srv.running.load()) break;
        if ((pfds[0].revents & POLLIN) != 0) {
            drain_wakeup_pipe(wakeR);
            if (!srv.running.load()) break;
            bool doRebind = false;
            in_addr curAddr{};
            in_addr targetAddr{};
            uint16_t tcpPort = MOCHI_EP2_DEFAULT_PORT;
            uint16_t udpPort = MOCHI_EP2_DEFAULT_UDP_PORT;
            {
                std::lock_guard<std::mutex> lk(srv.mu);
                if (srv.rebindRequested.exchange(false, std::memory_order_acq_rel)) {
                    doRebind = true;
                    curAddr = srv.bindAddr;
                    targetAddr = srv.pendingBindAddr;
                    tcpPort = srv.tcpPort;
                    udpPort = srv.udpPort;
                }
            }
            if (doRebind) {
                const bool sameIp = (targetAddr.s_addr == curAddr.s_addr);
                if (sameIp) {
                    // Darwin XNU SO_REUSEADDR rejects binding onto an active same IP:port.
                    // Close old descriptors first so rebind does not fail with EADDRINUSE.
                    pendingHello.reset();
                    close_session(srv, sess);
                    fragPool->reset();
                    dedupPool->reset();
                    if (lfd >= 0) { close(lfd); lfd = -1; }
                    if (ufd >= 0) { close(ufd); ufd = -1; }
                    {
                        std::lock_guard<std::mutex> lk(srv.mu);
                        srv.listenFd = -1;
                        srv.udpFd = -1;
                    }
                }
                int newLfd = -1;
                int newUfd = -1;
                if (bind_ep2_pair(targetAddr, tcpPort, udpPort, &newLfd, &newUfd)) {
                    if (lfd >= 0) close(lfd);
                    if (ufd >= 0) close(ufd);
                    lfd = newLfd;
                    ufd = newUfd;
                    {
                        std::lock_guard<std::mutex> lk(srv.mu);
                        srv.listenFd = lfd;
                        srv.udpFd = ufd;
                        srv.bindAddr = targetAddr;
                    }
                    if (!sameIp) {
                        pendingHello.reset();
                        close_session(srv, sess);
                        fragPool->reset();
                        dedupPool->reset();
                    }
                    srv.rebindCount.fetch_add(1ULL, std::memory_order_relaxed);
                    continue;
                }
                srv.rebindErrs.fetch_add(1ULL, std::memory_order_relaxed);
                if (sameIp) {
                    continue;
                }
            }
        }

        if (pendingHello.fd >= 0 && now_us() >= pendingHello.deadlineUs) {
            pendingHello.reset();
            pendIdx = -1;
        }

        // Queue incoming TCP peer non-blockingly so UDP 48733 never stalls during HELLO auth.
        if (lisIdx >= 0 && lfd >= 0 && (pfds[lisIdx].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            // Prevent 100% CPU busy-spin on faulted listener post-unplug until rebind restores lfd.
            close(lfd);
            lfd = -1;
            {
                std::lock_guard<std::mutex> lk(srv.mu);
                srv.listenFd = -1;
            }
            srv.rebindErrs.fetch_add(1ULL, std::memory_order_relaxed);
        } else if (lisIdx >= 0 && lfd >= 0 && (pfds[lisIdx].revents & POLLIN) != 0) {
            if (begin_pending_hello(srv, lfd, pendingHello)) {
                // Skip revents from any evicted old socket at pendIdx on this poll iteration.
                pendIdx = -1;
            }
        }

        // Advance pending non-blocking HELLO; displace active session only after full valid auth.
        if (pendIdx >= 0 && pendingHello.fd >= 0 &&
            (pfds[pendIdx].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0) {
            const size_t wantTotal = sizeof(pendingHello.buf);
            bool dropPending = false;
            while (pendingHello.got < wantTotal) {
                const ssize_t r = recv(pendingHello.fd, pendingHello.buf + pendingHello.got,
                                       wantTotal - pendingHello.got, MSG_DONTWAIT);
                if (r > 0) {
                    pendingHello.got += static_cast<size_t>(r);
                } else if (r < 0 && errno == EINTR) {
                    continue;
                } else if (r < 0 && is_wouldblock(errno)) {
                    break;
                } else {
                    dropPending = true;
                    break;
                }
            }
            if (dropPending) {
                pendingHello.reset();
            } else if (pendingHello.got >= sizeof(MochiEP2Header)) {
                MochiEP2Header hdr{};
                std::memcpy(&hdr, pendingHello.buf, sizeof(hdr));
                if (hdr.magic != MOCHI_EP2_MAGIC || hdr.version != MOCHI_EP2_VERSION ||
                    hdr.opcode != EP2_OP_HELLO_REQ || hdr.payload_len != sizeof(MochiEP2HelloReq)) {
                    pendingHello.reset();
                } else if (pendingHello.got == wantTotal) {
                    MochiEP2HelloReq req{};
                    std::memcpy(&req, pendingHello.buf + sizeof(MochiEP2Header), sizeof(req));
                    const int pfd = pendingHello.fd;
                    const uint32_t paddr = pendingHello.peerAddr;
                    pendingHello.fd = -1;
                    pendingHello.reset();
                    ClientSession nextSess;
                    if (complete_hello_frame(srv, wakeR, pfd, paddr, hdr, req, &nextSess)) {
                        close_session(srv, sess);
                        sess = std::move(nextSess);
                        fragPool->reset();
                        dedupPool->reset();
                        {
                            std::lock_guard<std::mutex> lk(srv.mu);
                            srv.clientFd = sess.fd;
                        }
                        srv.connected.store(true);
                        continue;
                    }
                }
            }
        }

        // UDP 48733 receive loop (bound strictly to the currently authenticated peer IPv4).
        if (udpIdx >= 0 && ufd >= 0 && (pfds[udpIdx].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            // Prevent 100% CPU busy-spin on faulted UDP socket post-unplug until rebind restores ufd.
            close_faulted_udp(srv, ufd);
        } else if (udpIdx >= 0 && ufd >= 0 && (pfds[udpIdx].revents & POLLIN) != 0) {
            for (uint32_t ui = 0; ui < MOCHI_EP2_FRAG_MAX_N && srv.running.load(); ++ui) {
                bool udpDead = false;
                sockaddr_in peer{};
                socklen_t plen = sizeof(peer);
                const ssize_t rn = recvfrom(ufd, udpRx.data(), udpRx.size(), MSG_DONTWAIT,
                                            reinterpret_cast<sockaddr *>(&peer), &plen);
                if (rn < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (sess.fd < 0 || !srv.connected.load()) {
                    // Bound pre-auth datagram draining per poll tick so UDP spam cannot starve TCP HELLO.
                    if (ui >= 3u) break;
                    continue;
                }
                if (plen < static_cast<socklen_t>(sizeof(sockaddr_in)) || peer.sin_family != AF_INET) {
                    continue;
                }
                if (peer.sin_addr.s_addr != sess.peerAddr || !is_private_or_loopback_ipv4(peer.sin_addr.s_addr)) {
                    continue;
                }
                if (static_cast<size_t>(rn) < sizeof(MochiEP2Header)) continue;

                size_t off = 0u;
                while (off + sizeof(MochiEP2Header) <= static_cast<size_t>(rn) && srv.running.load()) {
                    MochiEP2Header hdr{};
                    std::memcpy(&hdr, udpRx.data() + off, sizeof(hdr));
                    off += sizeof(hdr);
                    if (hdr.magic != MOCHI_EP2_MAGIC || hdr.version != MOCHI_EP2_VERSION ||
                        hdr.payload_len > static_cast<size_t>(rn) - off) {
                        break;
                    }
                    const uint8_t * pay = udpRx.data() + off;
                    uint32_t payLen = hdr.payload_len;
                    uint16_t effOp = hdr.opcode;
                    int fragSlot = -1;
                    off += hdr.payload_len;

                    if (hdr.opcode == EP2_OP_EXEC_FRAG) {
                        const uint8_t * rbuf = nullptr;
                        uint32_t rlen = 0u;
                        uint16_t rop = 0u;
                        const int fr = fragPool->ingest(
                            hdr.seq, pay, payLen, peer.sin_addr.s_addr, peer.sin_port,
                            now_us(), &rbuf, &rlen, &rop, &fragSlot
                        );
                        if (fr != 1) continue;
                        pay = rbuf;
                        payLen = rlen;
                        effOp = rop;
                    }

                    if (effOp == EP2_OP_EXPERT_EXEC_REQ || effOp == EP2_OP_EXPERT_BATCH_REQ) {
                        uint16_t reqFlags = 0u;
                        if (effOp == EP2_OP_EXPERT_EXEC_REQ && payLen >= sizeof(MochiEP2ExpertReq)) {
                            MochiEP2ExpertReq tmp{};
                            std::memcpy(&tmp, pay, sizeof(tmp));
                            reqFlags = tmp.flags;
                        } else if (effOp == EP2_OP_EXPERT_BATCH_REQ && payLen >= sizeof(MochiEP2BatchReqHdr)) {
                            MochiEP2BatchReqHdr tmp{};
                            std::memcpy(&tmp, pay, sizeof(tmp));
                            reqFlags = tmp.flags;
                        }
                        const DedupEntry * dhit = dedupPool->lookup(
                            hdr.seq, peer.sin_addr.s_addr, peer.sin_port, reqFlags, effOp
                        );
                        if (dhit) {
                            bool fatal = false;
                            if (!udp_send_rsp(ufd, &peer, plen, dhit->buf, dhit->fsz, reqFlags, &fatal) && fatal) {
                                udpDead = true;
                            }
                        } else {
                            size_t fsz = 0u;
                            handle_exec_req_common(srv, sess, effOp, hdr.seq, pay, payLen,
                                                   tx, pairsBuf, xTile, yTile, &reqFlags, &fsz);
                            if (fsz > 0u) {
                                bool fatal = false;
                                if (!udp_send_rsp(ufd, &peer, plen, tx.data(), fsz, reqFlags, &fatal) && fatal) {
                                    udpDead = true;
                                }
                                bool cacheReply = false;
                                if (fsz >= sizeof(MochiEP2Header) + sizeof(MochiEP2ExpertRsp)) {
                                    MochiEP2ExpertRsp rspHdr{};
                                    std::memcpy(&rspHdr, tx.data() + sizeof(MochiEP2Header), sizeof(rspHdr));
                                    cacheReply = (rspHdr.status == 0u);
                                }
                                if (cacheReply) {
                                    dedupPool->store(hdr.seq, peer.sin_addr.s_addr, peer.sin_port,
                                                     reqFlags, effOp, tx.data(), fsz);
                                }
                            }
                        }
                    } else if (effOp == EP2_OP_CACHE_SYNC &&
                               payLen <= kMaxCsyncBytes &&
                               (payLen == sess.peerCsyncBytes || payLen == kLegacyDS1214CsyncBytes)) {
                        build_csync_reply(srv, hdr.seq, payLen, tx);
                        int sendErr = 0;
                        if (!udp_send_dgram(ufd, tx.data(), tx.size(), &peer, plen, &sendErr) &&
                            is_fatal_udp_send_errno(sendErr)) {
                            udpDead = true;
                        }
                    }
                    if (fragSlot >= 0) {
                        fragPool->slots[fragSlot].active = false;
                    }
                    if (udpDead) {
                        close_faulted_udp(srv, ufd);
                        break;
                    }
                }
                if (udpDead) break;
            }
        }

        // TCP 48732 receive loop (no fatal lastSeq drop; handles 0x0020/0x0022/0x0031/0x0040/0x0030).
        if (sessIdx >= 0 && sess.fd >= 0 && (pfds[sessIdx].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0) {
            uint8_t chunk[64 * 1024];
            bool dead = false;
            for (;;) {
                const ssize_t r = recv(sess.fd, chunk, sizeof(chunk), MSG_DONTWAIT);
                if (r > 0) {
                    if (sess.tcpRx.size() + static_cast<size_t>(r) > sizeof(MochiEP2Header) + MOCHI_EP2_MAX_TCP_BYTES) {
                        dead = true;
                        break;
                    }
                    sess.tcpRx.insert(sess.tcpRx.end(), chunk, chunk + r);
                    sess.lastRxUs = now_us();
                } else if (r == 0) {
                    dead = true;
                    break;
                } else {
                    const int e = errno;
                    if (e == EINTR) continue;
                    if (!is_wouldblock(e)) dead = true;
                    break;
                }
            }

            size_t consumed = 0u;
            while (!dead && srv.running.load() && sess.tcpRx.size() - consumed >= sizeof(MochiEP2Header)) {
                MochiEP2Header hdr{};
                std::memcpy(&hdr, sess.tcpRx.data() + consumed, sizeof(hdr));
                if (hdr.magic != MOCHI_EP2_MAGIC || hdr.version != MOCHI_EP2_VERSION ||
                    hdr.payload_len > MOCHI_EP2_MAX_TCP_BYTES) {
                    dead = true;
                    break;
                }
                const size_t need = sizeof(MochiEP2Header) + static_cast<size_t>(hdr.payload_len);
                if (sess.tcpRx.size() - consumed < need) {
                    break;
                }
                const uint8_t * pay = sess.tcpRx.data() + consumed + sizeof(MochiEP2Header);
                const uint32_t payLen = hdr.payload_len;
                consumed += need;

                switch (hdr.opcode) {
                    case EP2_OP_PING_BENCH: {
                        // Note: mtlio_reads > 0 executes synchronously on server_loop;
                        // callers must not send storage bench probes mid-decode.
                        if (payLen < sizeof(MochiEP2BenchReq)) {
                            if (!send_frame(sess.fd, EP2_OP_ERROR, hdr.seq, nullptr, 0, wakeR, &srv.running)) dead = true;
                            break;
                        }
                        MochiEP2BenchReq breq{};
                        std::memcpy(&breq, pay, sizeof(breq));
                        MochiEP2BenchRsp brsp{};
                        if (breq.mtlio_reads > 0u) {
                            std::string mdir;
                            {
                                std::lock_guard<std::mutex> lk(srv.mu);
                                mdir = srv.modelDir;
                            }
                            if (sess.isQwen4) {
                                MochiMTLIOQwen4BenchResult qr{};
                                (void)mochi_mtlio_bench_qwen4_io(mdir.c_str(), breq.mtlio_reads, breq.mtlio_qd, &qr);
                                brsp.mtlio_reads_done = qr.experts_done;
                                brsp.mtlio_elapsed_us = qr.contig_elapsed_us;
                                brsp.mtlio_mbps_x10 = qr.contig_mbps_x10;
                                brsp.avail_jetsam_mib = qr.avail_jetsam_mib;
                                brsp.phys_footprint_mib = qr.phys_footprint_mib;
                                brsp.thermal_state = qr.thermal_state;
                                if (qr.ok && qr.contig_mbps_x10 > 0u) {
                                    std::lock_guard<std::mutex> lk(srv.mu);
                                    srv.lastMtlioMbpsX10 = qr.contig_mbps_x10;
                                }
                            } else {
                                MochiMTLIOBenchResult res{};
                                (void)mochi_mtlio_bench_random_237m(mdir.c_str(), breq.mtlio_reads, breq.mtlio_qd, &res);
                                brsp.mtlio_reads_done = res.reads_done;
                                brsp.mtlio_elapsed_us = res.elapsed_us;
                                brsp.mtlio_mbps_x10 = res.mbps_x10;
                                brsp.avail_jetsam_mib = res.avail_jetsam_mib;
                                brsp.phys_footprint_mib = res.phys_footprint_mib;
                                brsp.thermal_state = res.thermal_state;
                                if (res.ok && res.mbps_x10 > 0u) {
                                    std::lock_guard<std::mutex> lk(srv.mu);
                                    srv.lastMtlioMbpsX10 = res.mbps_x10;
                                }
                            }
                        } else {
                            mochi_mtlio_snapshot_telemetry(&brsp.avail_jetsam_mib, &brsp.phys_footprint_mib, &brsp.thermal_state);
                        }

                        const uint32_t echoN = std::min<uint32_t>(breq.payload_echo_bytes, 256u * 1024u);
                        std::vector<uint8_t> out(sizeof(brsp) + echoN, 0u);
                        std::memcpy(out.data(), &brsp, sizeof(brsp));
                        const uint32_t availEcho = static_cast<uint32_t>(
                            std::min<size_t>(echoN, payLen - sizeof(MochiEP2BenchReq))
                        );
                        if (availEcho > 0u) {
                            std::memcpy(out.data() + sizeof(brsp), pay + sizeof(MochiEP2BenchReq), availEcho);
                        }
                        if (!send_frame(sess.fd, EP2_OP_PONG_BENCH, hdr.seq, out.data(), static_cast<uint32_t>(out.size()), wakeR, &srv.running)) {
                            dead = true;
                        }
                        break;
                    }

                    case EP2_OP_CACHE_SYNC: {
                        if (payLen == sess.peerCsyncBytes || payLen == kLegacyDS1214CsyncBytes) {
                            if (payLen > 0u && payLen <= kMaxCsyncBytes) {
                                std::lock_guard<std::mutex> lk(srv.mu);
                                std::memcpy(srv.peerHotBitset, pay, payLen);
                            }
                            build_csync_reply(srv, hdr.seq, payLen, tx);
                            if (!send_exact(sess.fd, tx.data(), tx.size(), wakeR, &srv.running)) dead = true;
                        }
                        break;
                    }

                    case EP2_OP_SHADOW_PREFETCH:
                        // Zero-flash: all assigned experts stay pinned in shared Metal slabs.
                        break;

                    case EP2_OP_EXPERT_EXEC_REQ:
                    case EP2_OP_EXPERT_BATCH_REQ: {
                        const size_t minHdr = (hdr.opcode == EP2_OP_EXPERT_EXEC_REQ)
                            ? sizeof(MochiEP2ExpertReq)
                            : sizeof(MochiEP2BatchReqHdr);
                        if (payLen < minHdr) {
                            dead = true;
                            break;
                        }
                        uint16_t reqFlags = 0u;
                        size_t fsz = 0u;
                        handle_exec_req_common(srv, sess, hdr.opcode, hdr.seq, pay, payLen,
                                               tx, pairsBuf, xTile, yTile, &reqFlags, &fsz);
                        if (fsz == 0u || !send_exact(sess.fd, tx.data(), fsz, wakeR, &srv.running)) {
                            dead = true;
                        }
                        break;
                    }

                    default:
                        break;
                }
            }

            if (consumed > 0u) {
                sess.tcpRx.erase(sess.tcpRx.begin(), sess.tcpRx.begin() + static_cast<std::ptrdiff_t>(consumed));
            }
            if (dead) {
                close_session(srv, sess);
                fragPool->reset();
                dedupPool->reset();
            }
        }
    }

    pendingHello.reset();
    close_session(srv, sess);
}

} // namespace

// Defined in MochiWSGemm.mm (Wave 6); matches MochiWSGemm.h ABI verbatim.
extern "C" int32_t mochi_q4_ep2_set_residency_slabs(void * const * slab_bufs, uint32_t n_slabs);

extern "C" {

int32_t mochi_ep2_set_secret(const uint8_t * secret, size_t len) {
    if (!secret || len < 32u) return -1;
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    if (!g_ep2().secret.empty()) {
        zeroize_bytes(g_ep2().secret.data(), g_ep2().secret.size());
    }
    g_ep2().secret.assign(secret, secret + len);
    return 0;
}

void mochi_ep2_clear_secret(void) {
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    if (!g_ep2().secret.empty()) {
        zeroize_bytes(g_ep2().secret.data(), g_ep2().secret.size());
        g_ep2().secret.clear();
        g_ep2().secret.shrink_to_fit();
    }
}

int32_t mochi_ep2_set_bind_mode(int32_t allow_lan) {
    if (allow_lan != 0 && allow_lan != 1) return -1;
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    g_ep2().bindModeSet = true;
    g_ep2().allowLan = (allow_lan == 1);
    return 0;
}

int32_t mochi_ep2_set_model_dir(const char * dir_path) {
    if (!dir_path || dir_path[0] == '\0') return -1;
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    g_ep2().modelDir = dir_path;
    return 0;
}

void mochi_ep2_clear_model_dir(void) {
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    g_ep2().modelDir.clear();
    g_ep2().modelDir.shrink_to_fit();
}

int32_t mochi_ep2_load_q4_pack(const char * pack_dir, int32_t verify_sha) {
    if (!pack_dir || pack_dir[0] == '\0') return -1;
    if (g_ep2().packLoading.exchange(true)) return -EBUSY;
    struct PackLoadGuard {
        std::atomic<bool> & flag;
        ~PackLoadGuard() { flag.store(false); }
    } loadGuard{ g_ep2().packLoading };
    {
        std::lock_guard<std::mutex> plk(g_ep2().packMu);
        if (g_ep2().pack.loaded) return -EBUSY;
    }

    std::string mpath = std::string(pack_dir) + "/q4ep_manifest.bin";
    struct stat msb{};
    int mfd = open(mpath.c_str(), O_RDONLY | O_CLOEXEC);
    if (mfd < 0) return -ENOENT;
    if (fstat(mfd, &msb) != 0 || msb.st_size <= 0 || static_cast<uint64_t>(msb.st_size) > kMaxManifestBytes) {
        close(mfd);
        return -EINVAL;
    }
    std::vector<uint8_t> mraw(static_cast<size_t>(msb.st_size));
    const bool m_ok = pread_full(mfd, mraw.data(), mraw.size(), 0ULL);
    close(mfd);
    if (!m_ok) return -EIO;

    Q4PackState next;
    if (validate_q4ep_buffer(mraw.data(), mraw.size(), &next.hdr, &next.descs, &next.recs, &next.packs) != 0) {
        return -EINVAL;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -ENODEV;
        if (mochi_q4_ws_init((__bridge void *)dev) != 0) return -EIO;
        if (mochi_q4_ep2_post_init((__bridge void *)dev) != 0) return -EIO;

        const uint64_t devMaxLen = static_cast<uint64_t>(dev.maxBufferLength);
        const uint64_t maxSlabBytes = (devMaxLen > 0ULL) ? std::min<uint64_t>(kMaxMetalSlabBytes, devMaxLen) : kMaxMetalSlabBytes;

        // Pass 1: assign all whole packs first (assigning final non-overlapping offsets inline).
        std::vector<uint64_t> slabNeed;
        std::vector<uint32_t> recSlab(next.recs.size(), 0u);
        std::vector<uint64_t> recOff(next.recs.size(), 0ULL);
        std::vector<bool> packPlaced(next.hdr.n_packs, false);

        for (uint32_t p = 0u; p < next.hdr.n_packs; ++p) {
            uint64_t pb = 0ULL;
            for (size_t i = 0; i < next.recs.size(); ++i) {
                if (next.recs[i].pack_id != p) continue;
                const uint64_t stride = next.descs[next.recs[i].layer].slab_stride;
                if (pb > UINT64_MAX - stride) return -EINVAL;
                pb += stride;
            }
            int32_t targetSlab = -1;
            if (slabNeed.size() < MOCHI_Q4_WS_MAX_SLABS && pb <= maxSlabBytes) {
                targetSlab = static_cast<int32_t>(slabNeed.size());
                slabNeed.push_back(0ULL);
            } else if (pb <= maxSlabBytes) {
                for (size_t si = 0; si < slabNeed.size(); ++si) {
                    if (slabNeed[si] <= maxSlabBytes - pb) {
                        targetSlab = static_cast<int32_t>(si);
                        break;
                    }
                }
            }
            if (targetSlab >= 0) {
                const uint32_t si = static_cast<uint32_t>(targetSlab);
                for (size_t i = 0; i < next.recs.size(); ++i) {
                    if (next.recs[i].pack_id != p) continue;
                    const uint64_t stride = next.descs[next.recs[i].layer].slab_stride;
                    recSlab[i] = si;
                    recOff[i] = slabNeed[si];
                    slabNeed[si] += stride;
                }
                packPlaced[p] = true;
            }
        }

        // Pass 2: split any remaining oversize or overflow packs across available slab headroom.
        for (uint32_t p = 0u; p < next.hdr.n_packs; ++p) {
            if (packPlaced[p]) continue;
            for (size_t i = 0; i < next.recs.size(); ++i) {
                if (next.recs[i].pack_id != p) continue;
                const uint64_t stride = next.descs[next.recs[i].layer].slab_stride;
                if (stride > maxSlabBytes) return -ENOMEM;
                int32_t placed = -1;
                for (size_t si = 0; si < slabNeed.size(); ++si) {
                    if (slabNeed[si] <= maxSlabBytes - stride) {
                        placed = static_cast<int32_t>(si);
                        recSlab[i] = static_cast<uint32_t>(placed);
                        recOff[i] = slabNeed[si];
                        slabNeed[si] += stride;
                        break;
                    }
                }
                if (placed < 0) {
                    if (slabNeed.size() >= MOCHI_Q4_WS_MAX_SLABS) return -ENOMEM;
                    placed = static_cast<int32_t>(slabNeed.size());
                    slabNeed.push_back(stride);
                    recSlab[i] = static_cast<uint32_t>(placed);
                    recOff[i] = 0ULL;
                }
            }
        }

        if (slabNeed.empty()) {
            slabNeed.push_back(4096ULL);
        }

        next.slabBuffers.reserve(slabNeed.size());
        next.slabPtrs.reserve(slabNeed.size());
        next.slabSizes.reserve(slabNeed.size());
        for (size_t si = 0; si < slabNeed.size(); ++si) {
            const size_t allocBytes = static_cast<size_t>((slabNeed[si] > 0ULL) ? slabNeed[si] : 4096ULL);
            id<MTLBuffer> buf = [dev newBufferWithLength:allocBytes options:MTLResourceStorageModeShared];
            if (!buf) {
                next.clear();
                return -ENOMEM;
            }
            next.slabBuffers.push_back(buf);
            next.slabPtrs.push_back((__bridge void *)buf);
            next.slabSizes.push_back(allocBytes);
        }

        const size_t csyncRowBytes = (static_cast<size_t>(next.hdr.n_experts) + 7u) / 8u;
        next.csyncBytes = static_cast<uint32_t>(static_cast<size_t>(next.hdr.n_layers) * csyncRowBytes);
        next.residentBm.assign(next.csyncBytes, 0u);
        next.expLocs.assign(
            static_cast<size_t>(next.hdr.n_layers) * static_cast<size_t>(next.hdr.n_experts),
            MochiQ4ExpLoc{ 0u, kAbsentLocBufId }
        );

        size_t bounceCap = 0u;
        for (const auto & ld : next.descs) {
            const size_t fs = static_cast<size_t>(ld.file_stride);
            if (fs > bounceCap) bounceCap = fs;
        }
        bounceCap = (bounceCap + 16383u) & ~static_cast<size_t>(16383u);
        void * bounceRaw = nullptr;
        if (bounceCap > 0u && posix_memalign(&bounceRaw, 16384u, bounceCap) != 0) {
            bounceRaw = nullptr;
        }
        std::unique_ptr<void, decltype(&std::free)> bounceGuard(bounceRaw, &std::free);
        uint8_t * const bounce = static_cast<uint8_t *>(bounceGuard.get());

        for (uint32_t p = 0u; p < next.hdr.n_packs; ++p) {
            std::string ppath = std::string(pack_dir) + "/q4ep_pack_" + std::to_string(p) + ".bin";
            const int pfd = open(ppath.c_str(), O_RDONLY | O_CLOEXEC);
            if (pfd < 0) {
                next.clear();
                return -ENOENT;
            }
#ifdef F_NOCACHE
            (void)fcntl(pfd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
            (void)fcntl(pfd, F_RDAHEAD, 0);
#endif
            struct stat psb{};
            if (fstat(pfd, &psb) != 0 || static_cast<uint64_t>(psb.st_size) != next.packs[p].file_size) {
                close(pfd);
                next.clear();
                return -EINVAL;
            }
            CC_SHA256_CTX sc;
            if (verify_sha != 0) CC_SHA256_Init(&sc);
            std::vector<size_t> packRecIdx;
            packRecIdx.reserve(static_cast<size_t>(next.packs[p].n_records));
            for (size_t i = 0; i < next.recs.size(); ++i) {
                if (next.recs[i].pack_id == p) packRecIdx.push_back(i);
            }
            if (static_cast<uint64_t>(packRecIdx.size()) != next.packs[p].n_records) {
                close(pfd);
                next.clear();
                return -EINVAL;
            }
            std::sort(packRecIdx.begin(), packRecIdx.end(), [&](size_t a, size_t b) {
                return next.recs[a].file_off < next.recs[b].file_off;
            });
            uint64_t expectedOff = 0ULL;
            for (size_t i : packRecIdx) {
                const MochiQ4EPPinRec & r = next.recs[i];
                if (r.file_off != expectedOff) {
                    close(pfd);
                    next.clear();
                    return -EINVAL;
                }
                const MochiQ4EPLayerDesc & ld = next.descs[r.layer];
                const uint32_t si = recSlab[i];
                const uint64_t off = recOff[i];
                if (off > std::numeric_limits<uint32_t>::max()) {
                    close(pfd);
                    next.clear();
                    return -EOVERFLOW;
                }
                uint8_t * dst = static_cast<uint8_t *>(next.slabBuffers[si].contents) + off;
                const bool useBounce = (bounce != nullptr) &&
                    ((reinterpret_cast<uintptr_t>(dst) & 16383u) != 0u) &&
                    ((r.file_off & 16383u) == 0u) &&
                    ((ld.file_stride & 16383u) == 0u) &&
                    (static_cast<size_t>(ld.file_stride) <= bounceCap);
                uint8_t * const readDst = useBounce ? bounce : dst;
                if (!pread_full(pfd, readDst, ld.file_stride, r.file_off)) {
                    close(pfd);
                    next.clear();
                    return -EIO;
                }
                if (verify_sha != 0) {
                    sha256_update_chunked(&sc, readDst, ld.file_stride);
                }
                if (useBounce) {
                    std::memcpy(dst, bounce, ld.file_stride);
                }
                if (ld.slab_stride > ld.data_bytes) {
                    std::memset(dst + ld.data_bytes, 0, ld.slab_stride - ld.data_bytes);
                }
                const size_t li = static_cast<size_t>(r.layer) * next.hdr.n_experts + r.expert_id;
                next.expLocs[li].byte_off = static_cast<uint32_t>(off);
                next.expLocs[li].buf_id = si;
                next.residentBm[static_cast<size_t>(r.layer) * csyncRowBytes + (r.expert_id >> 3)] |=
                    static_cast<uint8_t>(1u << (r.expert_id & 7u));
                expectedOff += static_cast<uint64_t>(ld.file_stride);
            }
            if (expectedOff != next.packs[p].file_size) {
                close(pfd);
                next.clear();
                return -EINVAL;
            }
            close(pfd);
            if (verify_sha != 0) {
                uint8_t dig[32];
                CC_SHA256_Final(dig, &sc);
                if (!ct_equal_32(dig, next.packs[p].sha256)) {
                    next.clear();
                    return -EINVAL;
                }
            }
        }
    }

    next.loaded = true;
    bool busy = false;
    {
        std::lock_guard<std::mutex> plk(g_ep2().packMu);
        if (g_ep2().pack.loaded) {
            busy = true;
        } else {
            g_ep2().pack = std::move(next);
            (void)mochi_q4_ep2_set_residency_slabs(
                g_ep2().pack.slabPtrs.data(),
                static_cast<uint32_t>(g_ep2().pack.slabPtrs.size())
            );
        }
    }
    if (busy) {
        @autoreleasepool {
            next.clear();
        }
        return -EBUSY;
    }
    return 0;
}

void mochi_ep2_unload_q4_pack(void) {
    Q4PackState dropped;
    {
        // Hold packMu across set_residency_slabs(nullptr, 0) to keep packMu -> ctx.mu
        // lock order and prevent a delayed unload from wiping a concurrent reload.
        std::lock_guard<std::mutex> plk(g_ep2().packMu);
        dropped = std::move(g_ep2().pack);
        g_ep2().pack.clear();
        (void)mochi_q4_ep2_set_residency_slabs(nullptr, 0u);
    }
    @autoreleasepool {
        dropped.clear();
    }
}

int32_t mochi_ep2_has_loaded_pack(void) {
    std::lock_guard<std::mutex> plk(g_ep2().packMu);
    return g_ep2().pack.loaded ? 1 : 0;
}

int32_t mochi_ep2_server_start_ex(uint16_t tcp_port, uint16_t udp_port) {
    auto & srv = g_ep2();
    std::lock_guard<std::mutex> llk(srv.lifecycleMu);
    if (srv.running.exchange(true)) {
        return 0;
    }

    const uint16_t effTcp = tcp_port ? tcp_port : MOCHI_EP2_DEFAULT_PORT;
    const uint16_t effUdp = udp_port ? udp_port
        : ((effTcp == MOCHI_EP2_DEFAULT_PORT) ? MOCHI_EP2_DEFAULT_UDP_PORT : static_cast<uint16_t>(effTcp + 1u));

    bool allowLan = false;
    {
        std::lock_guard<std::mutex> lk(srv.mu);
        if (srv.bindModeSet) {
            allowLan = srv.allowLan;
        } else {
            const char * env = std::getenv("MOCHI_EP2_ALLOW_LAN");
            allowLan = (env && env[0] == '1' && env[1] == '\0');
        }
    }
    {
        const char * rawEnv = std::getenv("MOCHI_EP2_GPU_RAW");
        const bool enableRaw = (rawEnv && rawEnv[0] == '1' && rawEnv[1] == '\0');
        srv.useGpuRaw.store(enableRaw, std::memory_order_relaxed);
    }
    {
        // Fail-closed default: reject Q4_ACT/Q4_OUT on the wire unless explicitly opted out via "0".
        const char * rejEnv = std::getenv("MOCHI_EP2_REJECT_Q4_AO");
        const bool rejQ4 = !(rejEnv && rejEnv[0] == '0' && rejEnv[1] == '\0');
        srv.rejectQ4AO.store(rejQ4, std::memory_order_relaxed);
    }
    bool strictNcm = false;
    {
        const char * sncm = std::getenv("MOCHI_EP2_STRICT_NCM");
        strictNcm = (sncm && sncm[0] == '1' && sncm[1] == '\0');
        srv.strictNcm.store(strictNcm, std::memory_order_relaxed);
    }
    {
        // Default-OFF parity with PC LLAMA_MOE_EP_RECONNECT=0.
        const char * kaEnv = std::getenv("MOCHI_EP2_KEEPALIVE");
        const bool enableKa = (kaEnv && kaEnv[0] == '1' && kaEnv[1] == '\0');
        srv.keepaliveOn.store(enableKa, std::memory_order_relaxed);
    }
    srv.udpSendErrs.store(0ULL, std::memory_order_relaxed);
    in_addr bindAddr{};
    if (allowLan) {
        const char * bip = std::getenv("MOCHI_EP2_BIND_IP");
        if (bip && bip[0] != '\0') {
            if (inet_pton(AF_INET, bip, &bindAddr) != 1 ||
                !(strictNcm ? is_ncm_ipv4_no_loopback(bindAddr.s_addr) : is_private_or_loopback_ipv4(bindAddr.s_addr))) {
                srv.running.store(false);
                return -EINVAL;
            }
        } else if (strictNcm) {
            // Strict NCM mode refuses INADDR_ANY wildcard binding.
            srv.running.store(false);
            return -EINVAL;
        } else {
            bindAddr.s_addr = htonl(INADDR_ANY);
        }
    } else {
        bindAddr.s_addr = htonl(INADDR_LOOPBACK);
    }

    int pfd[2] = { -1, -1 };
    if (pipe(pfd) != 0) {
        srv.running.store(false);
        return -1;
    }
    set_fd_nonblock_cloexec(pfd[0]);
    set_fd_nonblock_cloexec(pfd[1]);

    const int lfd = socket(AF_INET, SOCK_STREAM, 0);
    const int ufd = socket(AF_INET, SOCK_DGRAM, 0);
    if (lfd < 0 || ufd < 0) {
        if (lfd >= 0) close(lfd);
        if (ufd >= 0) close(ufd);
        close(pfd[0]);
        close(pfd[1]);
        srv.running.store(false);
        return -1;
    }

    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    (void)setsockopt(ufd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    (void)setsockopt(lfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    set_sock_bufs(lfd, 4 * 1024 * 1024);
    set_sock_bufs(ufd, 4 * 1024 * 1024);
    apply_net_service_type(ufd);
    set_fd_nonblock_cloexec(lfd);
    set_fd_nonblock_cloexec(ufd);

    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr = bindAddr;
    sa.sin_port = htons(effTcp);
    if (bind(lfd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0 || listen(lfd, 4) != 0) {
        close(lfd);
        close(ufd);
        close(pfd[0]);
        close(pfd[1]);
        srv.running.store(false);
        return -1;
    }

    sa.sin_port = htons(effUdp);
    if (bind(ufd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
        close(lfd);
        close(ufd);
        close(pfd[0]);
        close(pfd[1]);
        srv.running.store(false);
        return -1;
    }

    id<NSObject> thermObs = nil;
    @autoreleasepool {
        const uint8_t initTherm = static_cast<uint8_t>([NSProcessInfo processInfo].thermalState);
        srv.cachedTherm.store(initTherm, std::memory_order_relaxed);
        srv.cachedThermUs.store(now_us(), std::memory_order_relaxed);
        thermObs = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSProcessInfoThermalStateDidChangeNotification
                        object:nil
                         queue:nil
                    usingBlock:^(NSNotification * note) {
                        (void)note;
                        const uint8_t st = static_cast<uint8_t>([NSProcessInfo processInfo].thermalState);
                        g_ep2().cachedTherm.store(st, std::memory_order_relaxed);
                        g_ep2().cachedThermUs.store(now_us(), std::memory_order_relaxed);
                    }];
    }

    {
        std::lock_guard<std::mutex> lk(srv.mu);
        srv.tcpPort = effTcp;
        srv.udpPort = effUdp;
        srv.effectiveAllowLan = allowLan;
        srv.bindAddr = bindAddr;
        srv.pendingBindAddr = bindAddr;
        srv.listenFd = lfd;
        srv.udpFd = ufd;
        srv.wakeupPipe[0] = pfd[0];
        srv.wakeupPipe[1] = pfd[1];
        srv.thermObserver = thermObs;
    }

    mochi_mtlio_init();
    srv.worker = std::thread(server_loop);
    return 0;
}

int32_t mochi_ep2_server_start(uint16_t port) {
    const uint16_t effTcp = port ? port : MOCHI_EP2_DEFAULT_PORT;
    const uint16_t effUdp = (effTcp == MOCHI_EP2_DEFAULT_PORT)
        ? MOCHI_EP2_DEFAULT_UDP_PORT
        : static_cast<uint16_t>(effTcp + 1u);
    return mochi_ep2_server_start_ex(effTcp, effUdp);
}

void mochi_ep2_server_stop(void) {
    auto & srv = g_ep2();
    std::lock_guard<std::mutex> llk(srv.lifecycleMu);
    const bool wasRunning = srv.running.exchange(false);
    if (wasRunning) {
        int wakeW = -1;
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            wakeW = srv.wakeupPipe[1];
            if (srv.clientFd >= 0) {
                (void)shutdown(srv.clientFd, SHUT_RDWR);
            }
        }
        if (wakeW >= 0) {
            const uint8_t b = 1u;
            const ssize_t wr = write(wakeW, &b, 1u);
            (void)wr;
        }
        if (srv.worker.joinable()) {
            srv.worker.join();
        }
        id<NSObject> thermObs = nil;
        {
            std::lock_guard<std::mutex> lk(srv.mu);
            if (srv.listenFd >= 0) { close(srv.listenFd); srv.listenFd = -1; }
            if (srv.udpFd >= 0) { close(srv.udpFd); srv.udpFd = -1; }
            if (srv.clientFd >= 0) { close(srv.clientFd); srv.clientFd = -1; }
            if (srv.wakeupPipe[0] >= 0) { close(srv.wakeupPipe[0]); srv.wakeupPipe[0] = -1; }
            if (srv.wakeupPipe[1] >= 0) { close(srv.wakeupPipe[1]); srv.wakeupPipe[1] = -1; }
            thermObs = srv.thermObserver;
            srv.thermObserver = nil;
        }
        if (thermObs) {
            @autoreleasepool {
                [[NSNotificationCenter defaultCenter] removeObserver:thermObs];
            }
        }
        srv.connected.store(false);
    }
    srv.useGpuRaw.store(false, std::memory_order_relaxed);
    srv.rejectQ4AO.store(true, std::memory_order_relaxed);
    srv.strictNcm.store(false, std::memory_order_relaxed);
    srv.keepaliveOn.store(false, std::memory_order_relaxed);
    srv.rebindRequested.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(srv.mu);
        srv.effectiveAllowLan = false;
        srv.bindAddr = in_addr{};
        srv.pendingBindAddr = in_addr{};
    }
    mochi_ep2_unload_q4_pack();
}

int32_t mochi_ep2_is_connected(void) {
    return g_ep2().connected.load() ? 1 : 0;
}

int32_t mochi_ep2_server_rebind_sockets(const char * bind_ip_or_null) {
    auto & srv = g_ep2();
    std::lock_guard<std::mutex> lk(srv.mu);
    if (!srv.running.load() || srv.wakeupPipe[1] < 0) return -ENOTCONN;
    const bool allowLan = srv.effectiveAllowLan;
    const bool strict = srv.strictNcm.load(std::memory_order_relaxed);
    in_addr nextAddr{};
    if (bind_ip_or_null && bind_ip_or_null[0] != '\0') {
        if (inet_pton(AF_INET, bind_ip_or_null, &nextAddr) != 1) {
            return -EINVAL;
        }
        if (!allowLan) {
            if (nextAddr.s_addr != htonl(INADDR_LOOPBACK)) return -EINVAL;
        } else if (!(strict ? is_ncm_ipv4_no_loopback(nextAddr.s_addr) : is_private_or_loopback_ipv4(nextAddr.s_addr))) {
            return -EINVAL;
        }
    } else {
        nextAddr = srv.bindAddr;
        if (!allowLan && nextAddr.s_addr != htonl(INADDR_LOOPBACK)) return -EINVAL;
        if (allowLan && strict && !is_ncm_ipv4_no_loopback(nextAddr.s_addr)) return -EINVAL;
    }
    srv.pendingBindAddr = nextAddr;
    srv.rebindRequested.store(true, std::memory_order_release);
    const uint8_t b = 1u;
    ssize_t wr = -1;
    do {
        wr = write(srv.wakeupPipe[1], &b, 1u);
    } while (wr < 0 && errno == EINTR);
    if (wr < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
        srv.pendingBindAddr = srv.bindAddr;
        srv.rebindRequested.store(false, std::memory_order_release);
        return -EIO;
    }
    return 0;
}

uint64_t mochi_ep2_rebind_count(void) {
    return g_ep2().rebindCount.load(std::memory_order_relaxed);
}

uint64_t mochi_ep2_rebind_errs(void) {
    return g_ep2().rebindErrs.load(std::memory_order_relaxed);
}

} // extern "C"
