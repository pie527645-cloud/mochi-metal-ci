#import "MochiEP2Server.h"
#import "MochiEP2Protocol.h"
#import "MochiMetalIOBridge.h"

#import <CommonCrypto/CommonHMAC.h>
#import <arpa/inet.h>
#import <netinet/in.h>
#import <netinet/tcp.h>
#import <sys/socket.h>
#import <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kMaxEP2Payload = 4 * 1024 * 1024; // 4 MiB safety cap per frame
constexpr size_t kCacheBitsetBytes = MOCHI_EP2_N_LAYERS * (MOCHI_EP2_N_EXPERTS / 8); // 40 * 48 = 1,920 bytes

struct EP2ServerState {
    std::mutex mu;
    std::vector<uint8_t> secret;
    std::string modelDir;
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    int listenFd = -1;
    int clientFd = -1;
    uint16_t port = MOCHI_EP2_DEFAULT_PORT;
    std::thread worker;
    uint8_t peerHotBitset[kCacheBitsetBytes]{};
    uint32_t lastMtlioMbpsX10 = 0;
    uint8_t seenNonces[64][32]{};
    size_t seenNonceHead = 0;
    size_t seenNonceCount = 0;
};

EP2ServerState & g_ep2() {
    static EP2ServerState s;
    return s;
}

bool is_private_or_loopback_ipv4(uint32_t net_addr) {
    const uint32_t ip = ntohl(net_addr);
    const uint8_t a = static_cast<uint8_t>((ip >> 24) & 0xFF);
    const uint8_t b = static_cast<uint8_t>((ip >> 16) & 0xFF);
    if (a == 127) return true;                            // 127.0.0.0/8 (usbmux loopback)
    if (a == 10) return true;                             // 10.0.0.0/8 (private LAN)
    if (a == 172 && b >= 16 && b <= 31) return true;      // 172.16.0.0/12 (USB-C NCM 172.20.10.x + RFC1918)
    if (a == 192 && b == 168) return true;                // 192.168.0.0/16 (private Wi-Fi LAN)
    if (a == 169 && b == 254) return true;                // 169.254.0.0/16 (USB-C link-local)
    return false;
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

bool recv_exact(int fd, void * dst, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool send_exact(int fd, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, 0);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool send_frame(int fd, uint16_t opcode, uint32_t seq, const void * payload, uint32_t len) {
    MochiEP2Header hdr{};
    hdr.magic = MOCHI_EP2_MAGIC;
    hdr.version = MOCHI_EP2_VERSION;
    hdr.opcode = opcode;
    hdr.seq = seq;
    hdr.payload_len = len;
    if (!send_exact(fd, &hdr, sizeof(hdr))) return false;
    if (len > 0 && payload != nullptr) {
        return send_exact(fd, payload, len);
    }
    return true;
}

void handle_client(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    bool authed = false;
    uint32_t lastSeq = 0;
    std::vector<uint8_t> rx;
    rx.reserve(64 * 1024);

    while (g_ep2().running.load()) {
        MochiEP2Header hdr{};
        if (!recv_exact(fd, &hdr, sizeof(hdr))) {
            break;
        }
        if (hdr.magic != MOCHI_EP2_MAGIC || hdr.version != MOCHI_EP2_VERSION || hdr.payload_len > kMaxEP2Payload) {
            break;
        }
        if (authed && hdr.seq <= lastSeq) {
            break;
        }
        rx.resize(hdr.payload_len);
        if (hdr.payload_len > 0 && !recv_exact(fd, rx.data(), hdr.payload_len)) {
            break;
        }
        lastSeq = hdr.seq;

        if (!authed) {
            if (hdr.opcode != EP2_OP_HELLO_REQ || hdr.payload_len != sizeof(MochiEP2HelloReq)) {
                break;
            }
            MochiEP2HelloReq req{};
            std::memcpy(&req, rx.data(), sizeof(req));
            if (req.vocab_size != MOCHI_EP2_MODEL_VOCAB ||
                req.n_layers != MOCHI_EP2_N_LAYERS ||
                req.n_experts != MOCHI_EP2_N_EXPERTS ||
                req.hidden_dim != MOCHI_EP2_HIDDEN_DIM) {
                send_frame(fd, EP2_OP_ERROR, hdr.seq, nullptr, 0);
                break;
            }

            std::vector<uint8_t> keyCopy;
            bool nonceReplay = false;
            {
                std::lock_guard<std::mutex> lk(g_ep2().mu);
                keyCopy = g_ep2().secret;
                for (size_t ni = 0; ni < g_ep2().seenNonceCount; ++ni) {
                    if (ct_equal_32(g_ep2().seenNonces[ni], req.nonce)) {
                        nonceReplay = true;
                        break;
                    }
                }
            }
            if (keyCopy.size() < 32 || nonceReplay) {
                send_frame(fd, EP2_OP_ERROR, hdr.seq, nullptr, 0);
                break;
            }

            // Verify HMAC(secret, "MEP2|" || nonce[32] || vocab[4] || n_layers[2])
            uint8_t macInput[5 + 32 + 4 + 2];
            std::memcpy(macInput, "MEP2|", 5);
            std::memcpy(macInput + 5, req.nonce, 32);
            std::memcpy(macInput + 37, &req.vocab_size, 4);
            std::memcpy(macInput + 41, &req.n_layers, 2);
            uint8_t expected[32];
            compute_hmac_sha256(keyCopy, macInput, sizeof(macInput), expected);
            if (!ct_equal_32(expected, req.hmac_sha256)) {
                send_frame(fd, EP2_OP_ERROR, hdr.seq, nullptr, 0);
                break;
            }

            {
                std::lock_guard<std::mutex> lk(g_ep2().mu);
                std::memcpy(g_ep2().seenNonces[g_ep2().seenNonceHead], req.nonce, 32);
                g_ep2().seenNonceHead = (g_ep2().seenNonceHead + 1) % 64;
                if (g_ep2().seenNonceCount < 64) {
                    ++g_ep2().seenNonceCount;
                }
            }
            authed = true;
            g_ep2().connected.store(true);

            MochiEP2HelloAck ack{};
            uint8_t ackInput[9 + 32];
            std::memcpy(ackInput, "MEP2_ACK|", 9);
            std::memcpy(ackInput + 9, req.nonce, 32);
            compute_hmac_sha256(keyCopy, ackInput, sizeof(ackInput), ack.hmac_sha256);

            uint32_t availMiB = 0, footMiB = 0;
            uint8_t therm = 0;
            mochi_mtlio_snapshot_telemetry(&availMiB, &footMiB, &therm);
            ack.avail_jetsam_mib = availMiB;
            // Under EP=2 dense split (blk.0..19 = 2.42 GiB), reserve 512 MiB headroom + 2.42 GiB dense -> remaining / 7.113 MiB
            const uint32_t freeForCacheMiB = (availMiB > 3000) ? (availMiB - 3000) : 0;
            ack.hot_cache_slots = static_cast<uint32_t>(static_cast<double>(freeForCacheMiB) / 7.113);
            ack.mtlio_mbps_x10 = g_ep2().lastMtlioMbpsX10;
            ack.thermal_state = therm;
            if (!send_frame(fd, EP2_OP_HELLO_ACK, hdr.seq, &ack, sizeof(ack))) {
                break;
            }
            continue;
        }

        switch (hdr.opcode) {
            case EP2_OP_PING_BENCH: {
                if (hdr.payload_len < sizeof(MochiEP2BenchReq)) {
                    send_frame(fd, EP2_OP_ERROR, hdr.seq, nullptr, 0);
                    break;
                }
                MochiEP2BenchReq breq{};
                std::memcpy(&breq, rx.data(), sizeof(breq));
                MochiEP2BenchRsp brsp{};
                if (breq.mtlio_reads > 0) {
                    std::string mdir;
                    {
                        std::lock_guard<std::mutex> lk(g_ep2().mu);
                        mdir = g_ep2().modelDir;
                    }
                    MochiMTLIOBenchResult res{};
                    mochi_mtlio_bench_random_237m(mdir.c_str(), breq.mtlio_reads, breq.mtlio_qd, &res);
                    brsp.mtlio_reads_done = res.reads_done;
                    brsp.mtlio_elapsed_us = res.elapsed_us;
                    brsp.mtlio_mbps_x10 = res.mbps_x10;
                    brsp.avail_jetsam_mib = res.avail_jetsam_mib;
                    brsp.phys_footprint_mib = res.phys_footprint_mib;
                    brsp.thermal_state = res.thermal_state;
                    if (res.ok && res.mbps_x10 > 0) {
                        std::lock_guard<std::mutex> lk(g_ep2().mu);
                        g_ep2().lastMtlioMbpsX10 = res.mbps_x10;
                    }
                } else {
                    mochi_mtlio_snapshot_telemetry(&brsp.avail_jetsam_mib, &brsp.phys_footprint_mib, &brsp.thermal_state);
                }

                // Echo requested bytes (e.g. 40 KB) right after MochiEP2BenchRsp so caller measures true 40 KB wire RTT
                const uint32_t echoN = std::min<uint32_t>(breq.payload_echo_bytes, 256 * 1024);
                std::vector<uint8_t> out(sizeof(brsp) + echoN, 0);
                std::memcpy(out.data(), &brsp, sizeof(brsp));
                const uint32_t availEcho = static_cast<uint32_t>(
                    std::min<size_t>(echoN, hdr.payload_len - sizeof(MochiEP2BenchReq))
                );
                if (availEcho > 0) {
                    std::memcpy(out.data() + sizeof(brsp), rx.data() + sizeof(MochiEP2BenchReq), availEcho);
                }
                if (!send_frame(fd, EP2_OP_PONG_BENCH, hdr.seq, out.data(), static_cast<uint32_t>(out.size()))) {
                    goto disconnect;
                }
                break;
            }

            case EP2_OP_CACHE_SYNC: {
                if (hdr.payload_len == kCacheBitsetBytes) {
                    std::lock_guard<std::mutex> lk(g_ep2().mu);
                    std::memcpy(g_ep2().peerHotBitset, rx.data(), kCacheBitsetBytes);
                }
                break;
            }

            case EP2_OP_SHADOW_PREFETCH: {
                // Fire-and-forget async MTLIO prefetch hint (no response wait)
                break;
            }

            case EP2_OP_EXPERT_EXEC_REQ: {
                if (hdr.payload_len < sizeof(MochiEP2ExpertReq)) {
                    send_frame(fd, EP2_OP_ERROR, hdr.seq, nullptr, 0);
                    break;
                }
                MochiEP2ExpertReq ereq{};
                std::memcpy(&ereq, rx.data(), sizeof(ereq));
                const uint16_t nTok = std::clamp<uint16_t>(ereq.n_tokens ? ereq.n_tokens : 1, 1, 32);
                const size_t hiddenBytes = static_cast<size_t>(nTok) * MOCHI_EP2_HIDDEN_DIM * sizeof(uint16_t);
                if (hdr.payload_len < sizeof(MochiEP2ExpertReq) + hiddenBytes || ereq.layer_id >= MOCHI_EP2_N_LAYERS) {
                    send_frame(fd, EP2_OP_ERROR, hdr.seq, nullptr, 0);
                    break;
                }
                // Respond with properly framed partial-sum packet; full Metal MUL_MAT_ID expert kernel binding
                // attaches here once PC-side --ep-peer tensor dispatch lands.
                uint32_t availMiB = 0, footMiB = 0;
                uint8_t therm = 0;
                mochi_mtlio_snapshot_telemetry(&availMiB, &footMiB, &therm);
                MochiEP2ExpertRsp ersp{};
                ersp.layer_id = ereq.layer_id;
                ersp.n_tokens = nTok;
                ersp.cache_hit_mask = 0;
                ersp.thermal_state = therm;
                ersp.status = (therm >= 3) ? 2 : 1; // 1 = wire-ready, pending Metal expert-shard session attach
                std::vector<uint8_t> out(sizeof(ersp) + hiddenBytes, 0);
                std::memcpy(out.data(), &ersp, sizeof(ersp));
                if (!send_frame(fd, EP2_OP_EXPERT_EXEC_RSP, hdr.seq, out.data(), static_cast<uint32_t>(out.size()))) {
                    goto disconnect;
                }
                break;
            }

            default:
                break;
        }
    }

disconnect:
    g_ep2().connected.store(false);
    close(fd);
}

void server_loop() {
    auto & s = g_ep2();
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        s.running.store(false);
        return;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(s.port);
    // Default to loopback (usbmux); allow private LAN / USB-C NCM only when MOCHI_EP2_ALLOW_LAN=1 is set explicitly.
    const char * allowLanEnv = std::getenv("MOCHI_EP2_ALLOW_LAN");
    const bool allowLan = (allowLanEnv && allowLanEnv[0] == '1' && allowLanEnv[1] == '\0');
    addr.sin_addr.s_addr = htonl(allowLan ? INADDR_ANY : INADDR_LOOPBACK);
    if (bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || listen(lfd, 2) != 0) {
        close(lfd);
        s.running.store(false);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.listenFd = lfd;
    }

    while (s.running.load()) {
        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        int cfd = accept(lfd, reinterpret_cast<sockaddr *>(&peer), &plen);
        if (cfd < 0) {
            if (!s.running.load()) break;
            continue;
        }
        if (!is_private_or_loopback_ipv4(peer.sin_addr.s_addr)) {
            close(cfd);
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(s.mu);
            s.clientFd = cfd;
        }
        handle_client(cfd);
        {
            std::lock_guard<std::mutex> lk(s.mu);
            s.clientFd = -1;
        }
    }

    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.listenFd >= 0) {
            close(s.listenFd);
            s.listenFd = -1;
        }
    }
}

}  // namespace

extern "C" {

int32_t mochi_ep2_set_secret(const uint8_t * secret, size_t len) {
    if (!secret || len < 32) return -1;
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    g_ep2().secret.assign(secret, secret + len);
    return 0;
}

int32_t mochi_ep2_set_model_dir(const char * dir_path) {
    if (!dir_path || dir_path[0] == '\0') return -1;
    std::lock_guard<std::mutex> lk(g_ep2().mu);
    g_ep2().modelDir = dir_path;
    return 0;
}

int32_t mochi_ep2_server_start(uint16_t port) {
    auto & s = g_ep2();
    if (s.running.exchange(true)) {
        return 0;
    }
    s.port = port ? port : MOCHI_EP2_DEFAULT_PORT;
    mochi_mtlio_init();
    s.worker = std::thread(server_loop);
    return 0;
}

void mochi_ep2_server_stop(void) {
    auto & s = g_ep2();
    if (!s.running.exchange(false)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.listenFd >= 0) {
            shutdown(s.listenFd, SHUT_RDWR);
            close(s.listenFd);
            s.listenFd = -1;
        }
        if (s.clientFd >= 0) {
            shutdown(s.clientFd, SHUT_RDWR);
            close(s.clientFd);
            s.clientFd = -1;
        }
    }
    if (s.worker.joinable()) {
        s.worker.join();
    }
    s.connected.store(false);
}

int32_t mochi_ep2_is_connected(void) {
    return g_ep2().connected.load() ? 1 : 0;
}

}  // extern "C"
