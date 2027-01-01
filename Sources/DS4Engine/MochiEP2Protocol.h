#pragma once
// Shared binary wire protocol for Dual-Device Hybrid Dense-PP + Expert-EP (EP=2)
// Laptop (mochi-engine --ep-peer <host:port>) <-> iPhone18,2 (MochiEP2Peer on port 48732)
// Transport: TCP_NODELAY=1 over USB-C NCM virtual Ethernet (172.20.10.x), Wi-Fi 6E/7 LAN, or usbmux fallback.
// Security: Single-handshake HMAC-SHA256 authentication using shared 32-byte session secret before any frame;
//           strictly local/offline (loopback/USB-C/LAN private RFC1918 only; zero WAN/cloud).

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static const uint32_t MOCHI_EP2_MAGIC        = 0x3250454Du; // "MEP2"
static const uint16_t MOCHI_EP2_VERSION      = 1;
static const uint16_t MOCHI_EP2_DEFAULT_PORT = 48732;
static const uint32_t MOCHI_EP2_MODEL_VOCAB  = 129280;
static const uint16_t MOCHI_EP2_N_LAYERS     = 40;
static const uint16_t MOCHI_EP2_N_EXPERTS    = 384;
static const uint16_t MOCHI_EP2_K_MAX        = 6;
static const uint16_t MOCHI_EP2_HIDDEN_DIM   = 5120;

typedef enum MochiEP2Opcode {
    EP2_OP_HELLO_REQ        = 0x0001, // Client nonce + HMAC-SHA256 + model SHA prefix + vocab check
    EP2_OP_HELLO_ACK        = 0x0002, // Peer capabilities: avail_jetsam_mib, cache_slots, mtlio_mbps_est
    EP2_OP_DENSE_HALF_FWD   = 0x0010, // Optional Hybrid Dense-PP: send token/HC hidden [4 x 5120 FP16 = 40 KB] for blk.0..19
    EP2_OP_EXPERT_EXEC_REQ  = 0x0020, // Per-layer EP=2: layer_id, n_tok, n_exp, exp_ids[k], weights[k], hidden[n_tok x 5120 FP16]
    EP2_OP_EXPERT_EXEC_RSP  = 0x0021, // Partial weighted MoE sum: partial_out[n_tok x 5120 FP16 = 10 KB * n_tok] + hit_mask
    EP2_OP_SHADOW_PREFETCH  = 0x0030, // Async fire-and-forget 40-layer MTLIOCommandBuffer touch_bulk hint (no reply wait)
    EP2_OP_CACHE_SYNC       = 0x0031, // Advertise disjoint LFU hot-expert bitset (40 x 48 B = 1,920 B) so PC & iPhone never duplicate slots
    EP2_OP_PING_BENCH       = 0x0040, // Live 40 KB RTT + random 2.37 MiB MTLIO micro-bench command for @verifier-v2
    EP2_OP_PONG_BENCH       = 0x0041, // Micro-bench receipts: rtt_us, mtlio_rand237_mbps, avail_jetsam_mib, thermal_state
    EP2_OP_ERROR            = 0x00FF
} MochiEP2Opcode;

#pragma pack(push, 1)
typedef struct MochiEP2Header {
    uint32_t magic;       // MOCHI_EP2_MAGIC
    uint16_t version;     // MOCHI_EP2_VERSION
    uint16_t opcode;      // MochiEP2Opcode
    uint32_t seq;         // Strictly monotonic sequence number
    uint32_t payload_len; // Byte length following this 16-byte header
} MochiEP2Header;

typedef struct MochiEP2HelloReq {
    uint8_t  nonce[32];
    uint8_t  hmac_sha256[32]; // HMAC(session_secret, "MEP2|" || nonce || vocab || n_layers)
    uint32_t vocab_size;
    uint16_t n_layers;
    uint16_t n_experts;
    uint16_t hidden_dim;
    uint16_t dense_split_layer; // e.g. 20: iPhone owns blk.0..19 dense (2.42 GiB), PC owns blk.20..39 (2.42 GiB VRAM) + out/engram (640 MiB RAM)
} MochiEP2HelloReq;

typedef struct MochiEP2HelloAck {
    uint8_t  hmac_sha256[32]; // Mutual auth HMAC(session_secret, "MEP2_ACK|" || nonce)
    uint32_t avail_jetsam_mib;
    uint32_t hot_cache_slots; // Disjoint Global Scan-Resistant LFU slots on iPhone (~430 slots in 3.0 GiB)
    uint32_t mtlio_mbps_x10;  // Live-measured sustained random 2.37 MiB MTLIO MB/s * 10
    uint8_t  thermal_state;   // 0=nominal, 1=fair, 2=serious, 3=critical
    uint8_t  reserved[3];
} MochiEP2HelloAck;

// Payload for EP2_OP_EXPERT_EXEC_REQ: header + fixed descriptor + n_tok * 5120 * 2 bytes FP16 hidden
// Total per-layer wire (n_tok=1): 16 + 40 + 10,240 = 10,296 bytes (10.05 KB)
typedef struct MochiEP2ExpertReq {
    uint16_t layer_id;        // 0..39
    uint16_t n_tokens;        // 1..32
    uint16_t n_assigned;      // Number of experts assigned to iPhone by greedy min-makespan scheduler (1..6)
    uint16_t flags;           // bit 0: fp16_hidden (1), bit 1: also_update_lfu (1)
    int16_t  expert_ids[6];   // Assigned expert IDs (greedy: m=1->(1,0), m=2->(2,0), m=3->(2,1), m=4->(3,1), m=5->(4,1), m=6->(4,2))
    float    expert_weights[6]; // Normalized router weights for assigned experts
} MochiEP2ExpertReq;

// Payload for EP2_OP_EXPERT_EXEC_RSP: header + fixed descriptor + n_tok * 5120 * 2 bytes FP16 partial MoE output
// Total per-layer wire (n_tok=1): 16 + 16 + 10,240 = 10,272 bytes (10.03 KB)
typedef struct MochiEP2ExpertRsp {
    uint16_t layer_id;
    uint16_t n_tokens;
    uint16_t cache_hit_mask;  // bit i = 1 if assigned expert i hit iPhone LFU Metal cache
    uint8_t  thermal_state;
    uint8_t  status;          // 0 = OK, non-zero = error/thermal_critical
    uint32_t io_us;           // Actual MTLIOCommandBuffer wait time in microseconds
    uint32_t gpu_us;          // Actual Metal MUL_MAT_ID compute time in microseconds
} MochiEP2ExpertRsp;

// Payload for EP2_OP_PING_BENCH / EP2_OP_PONG_BENCH (live @verifier-v2 probe)
typedef struct MochiEP2BenchReq {
    uint32_t payload_echo_bytes; // e.g. 40960 (40 KB) for RTT measurement
    uint32_t mtlio_reads;        // e.g. 64 random 2.37 MiB MTLIO reads across shards 4..7 (0 = RTT only)
    uint32_t mtlio_qd;           // e.g. 16 or 32 concurrent MTLIOCommandBuffer loads
    uint32_t reserved;
} MochiEP2BenchReq;

typedef struct MochiEP2BenchRsp {
    uint32_t mtlio_reads_done;
    uint32_t mtlio_elapsed_us;
    uint32_t mtlio_mbps_x10;
    uint32_t avail_jetsam_mib;
    uint32_t phys_footprint_mib;
    uint8_t  thermal_state;
    uint8_t  reserved[3];
} MochiEP2BenchRsp;
#pragma pack(pop)

// Greedy min-makespan discrete-expert assignment for m cold misses (fixing #1140 straggler trap).
// Given iPhone random MTLIO speed bw_phone and Laptop O_DIRECT IOCP speed bw_pc, picks n_phone in [0..m]
// minimizing max(n_phone / bw_phone, (m - n_phone) / bw_pc).
static inline int mochi_ep2_assign_phone_misses(int m, double bw_phone_mbs, double bw_pc_mbs) {
    if (m <= 0) return 0;
    if (bw_phone_mbs <= 0.0) return 0;
    if (bw_pc_mbs <= 0.0) return m;
    int best_p = m;
    double best_t = (double) m / bw_phone_mbs;
    for (int p = 0; p <= m; ++p) {
        double tp = (double) p / bw_phone_mbs;
        double tc = (double) (m - p) / bw_pc_mbs;
        double t = tp > tc ? tp : tc;
        if (t < best_t) {
            best_t = t;
            best_p = p;
        }
    }
    return best_p;
}

#ifdef __cplusplus
}
#endif
