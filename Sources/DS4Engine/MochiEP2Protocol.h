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

static const uint32_t MOCHI_EP2_MAGIC            = 0x3250454Du; // "MEP2"
static const uint16_t MOCHI_EP2_VERSION          = 1;
static const uint16_t MOCHI_EP2_DEFAULT_PORT     = 48732;
static const uint16_t MOCHI_EP2_DEFAULT_UDP_PORT = 48733;
static const uint32_t MOCHI_EP2_MODEL_VOCAB      = 129280;
static const uint16_t MOCHI_EP2_N_LAYERS         = 40;
static const uint16_t MOCHI_EP2_N_EXPERTS        = 384;
static const uint16_t MOCHI_EP2_K_MAX            = 6;
static const uint16_t MOCHI_EP2_HIDDEN_DIM       = 5120;

static const uint32_t MOCHI_EP2_QWEN4_VOCAB      = 248320;
static const uint16_t MOCHI_EP2_QWEN4_N_LAYERS   = 40;
static const uint16_t MOCHI_EP2_QWEN4_N_EXPERTS  = 256;
static const uint16_t MOCHI_EP2_QWEN4_K_MAX      = 8;
static const uint16_t MOCHI_EP2_QWEN4_HIDDEN_DIM = 2048;
static const uint16_t MOCHI_EP2_QWEN4_FF_DIM     = 512;

#define MOCHI_EP2_FLAG_CLAMP        0x0001u
#define MOCHI_EP2_FLAG_UPDATE_LFU   0x0002u
#define MOCHI_EP2_FLAG_Q8_ACT       0x0004u
#define MOCHI_EP2_FLAG_Q8_OUT       0x0008u
#define MOCHI_EP2_FLAG_ASYNC_COLD   0x0010u
#define MOCHI_EP2_FLAG_Q4_OUT       0x0020u
#define MOCHI_EP2_FLAG_Q4_ACT       0x0040u
#define MOCHI_EP2_FLAG_HITMASK64    0x0080u
#define MOCHI_EP2_FLAG_RSP_CPU_US   0x0100u
#define MOCHI_EP2_FLAG_RSP_FRAG     0x0200u

#define MOCHI_EP2_CAP_Q8_ACT        0x01u
#define MOCHI_EP2_CAP_UDP           0x02u
#define MOCHI_EP2_CAP_RSP_CPU_US    0x04u
#define MOCHI_EP2_CAP_Q8_OUT        0x08u
#define MOCHI_EP2_CAP_Q4_OUT        0x10u
#define MOCHI_EP2_CAP_Q4_ACT        0x20u
#define MOCHI_EP2_CAP_HITMASK64     0x40u
#define MOCHI_EP2_CAP_REQ_FRAG      0x80u
#define MOCHI_EP2_CORE_CAPS         0xCFu  /* 0xFFu & ~(Q4_OUT | Q4_ACT) */
#ifdef __cplusplus
static_assert(MOCHI_EP2_CORE_CAPS == (0xFFu & ~(MOCHI_EP2_CAP_Q4_OUT | MOCHI_EP2_CAP_Q4_ACT)), "MOCHI_EP2_CORE_CAPS must equal 0xCFu");
static_assert((MOCHI_EP2_CORE_CAPS & (MOCHI_EP2_CAP_Q4_OUT | MOCHI_EP2_CAP_Q4_ACT)) == 0u, "Q4_A/O cap bits must stay cleared");
#else
_Static_assert(MOCHI_EP2_CORE_CAPS == (0xFFu & ~(MOCHI_EP2_CAP_Q4_OUT | MOCHI_EP2_CAP_Q4_ACT)), "MOCHI_EP2_CORE_CAPS must equal 0xCFu");
_Static_assert((MOCHI_EP2_CORE_CAPS & (MOCHI_EP2_CAP_Q4_OUT | MOCHI_EP2_CAP_Q4_ACT)) == 0u, "Q4_A/O cap bits must stay cleared");
#endif
#define MOCHI_EP2_CAP2_RSP_FRAG     0x01u
#define MOCHI_EP2_CAP2_SEQ_DEDUP    0x02u

#define MOCHI_EP2_UDP_MAX_BYTES     64000u
#define MOCHI_EP2_MAX_TCP_BYTES     (16u * 1024u * 1024u)
#define MOCHI_EP2_FRAG_MAX_FULL     131072u
#define MOCHI_EP2_FRAG_CHUNK_MAX    1400u
#define MOCHI_EP2_FRAG_MAX_N        64u
#define MOCHI_EP2_FRAG_TTL_US       50000ULL
#define MOCHI_EP2_UDP_FRAG_SLOTS    4u
#define MOCHI_EP2_DEDUP_SLOTS       32u
#define MOCHI_EP2_DEDUP_MAX_BYTES   40960u
#define MOCHI_EP2_MAX_BATCH_TOKENS  512u
#define MOCHI_EP2_MAX_BATCH_PAIRS   (MOCHI_EP2_MAX_BATCH_TOKENS * 8u)
#define MOCHI_EP2_MAX_EXEC_EXPERTS  6u
#define MOCHI_EP2_Q4_OUTLIER_K      32u

#define MOCHI_Q4EP_MAX_LAYERS       128u
#define MOCHI_Q4EP_MAX_EXPERTS      512u
#define MOCHI_Q4EP_MAX_HIDDEN       4096u
#define MOCHI_Q4EP_MAX_FF           2048u
#define MOCHI_Q4EP_MAX_PACKS        32u
#define MOCHI_Q4EP_GUARD_BYTES      64u
#define MOCHI_Q4EP_GGML_Q4_K        12u
#define MOCHI_Q4EP_GGML_IQ4_XS      23u

typedef enum MochiEP2Opcode {
    EP2_OP_HELLO_REQ        = 0x0001, // Client nonce + HMAC-SHA256 + model SHA prefix + vocab check
    EP2_OP_HELLO_ACK        = 0x0002, // Peer capabilities: avail_jetsam_mib, cache_slots, mtlio_mbps_est
    EP2_OP_DENSE_HALF_FWD   = 0x0010, // Optional Hybrid Dense-PP: send token/HC hidden [4 x 5120 FP16 = 40 KB] for blk.0..19
    EP2_OP_EXPERT_EXEC_REQ  = 0x0020, // Single-token EP=2: layer_id, n_tok=1, n_exp<=6, exp_ids[6], weights[6], hidden
    EP2_OP_EXPERT_EXEC_RSP  = 0x0021, // Partial weighted MoE sum + hit_mask + optional ext8/ext16
    EP2_OP_EXPERT_BATCH_REQ = 0x0022, // Batched Qwen4 EP=2: layer_id, n_tok, n_pairs, flags, pairs[], hidden[]
    EP2_OP_EXPERT_BATCH_RSP = 0x0023, // Batched partial sum + hit_mask + optional ext8/ext16
    EP2_OP_EXEC_FRAG        = 0x0026, // UDP fragment wrapper for 0x0020/0x0022/0x0021/0x0023
    EP2_OP_SHADOW_PREFETCH  = 0x0030, // Async fire-and-forget touch_bulk hint (no reply wait)
    EP2_OP_CACHE_SYNC       = 0x0031, // Disjoint LFU hot-expert bitset exchange
    EP2_OP_PING_BENCH       = 0x0040, // Live echo RTT + MTLIO micro-bench command
    EP2_OP_PONG_BENCH       = 0x0041, // Micro-bench receipts: mtlio stats, avail_jetsam_mib, thermal_state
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

typedef struct MochiEP2ExecRspExt8 {
    uint32_t hit_mask_hi;
    uint16_t n_hits_total;
    uint16_t n_gpu_hits;
} MochiEP2ExecRspExt8;

typedef struct MochiEP2ExecRspExt16 {
    MochiEP2ExecRspExt8 ext8;
    uint32_t            cpu_us;
    uint32_t            wall_us;
} MochiEP2ExecRspExt16;

typedef struct MochiEP2PrefetchReq {
    uint16_t layer_id;
    uint16_t n_experts;
    int16_t  expert_ids[8];
} MochiEP2PrefetchReq;

typedef struct MochiEP2BatchReqHdr {
    uint16_t layer_id;
    uint16_t n_tokens;
    uint16_t n_pairs;
    uint16_t flags;
} MochiEP2BatchReqHdr;

typedef struct MochiEP2BatchPair {
    uint16_t tok_idx;
    int16_t  expert_id;
    float    weight;
} MochiEP2BatchPair;

typedef struct MochiEP2FragHdr {
    uint32_t full_payload_len;
    uint32_t frag_offset;
    uint16_t frag_idx;
    uint16_t n_frags;
    uint16_t orig_opcode;
    uint16_t reserved;
} MochiEP2FragHdr;

typedef struct MochiQ4EPManifestHdr {
    char     magic[4];
    uint16_t ver;
    uint16_t flags;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t top_k;
    uint32_t vocab_size;
    uint32_t n_packs;
    uint32_t n_pinned_total;
    uint32_t file_align;
    uint32_t slab_guard_bytes;
    uint32_t desc_off;
    uint32_t rec_off;
    uint32_t pack_tbl_off;
    uint32_t reserved0;
    uint8_t  local_mask_sha256[32];
    uint8_t  hdr_table_sha256[32];
} MochiQ4EPManifestHdr;

typedef struct MochiQ4EPLayerDesc {
    uint16_t gate_type;
    uint16_t up_type;
    uint16_t down_type;
    uint16_t n_local;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t data_bytes;
    uint32_t file_stride;
    uint32_t slab_stride;
    float    clamp_f32;
    uint32_t first_rec_idx;
    uint32_t act_kind;
    uint64_t reserved;
} MochiQ4EPLayerDesc;

typedef struct MochiQ4EPPinRec {
    uint16_t layer;
    uint16_t expert_id;
    uint16_t pack_id;
    uint16_t flags;
    uint64_t file_off;
} MochiQ4EPPinRec;

typedef struct MochiQ4EPPackDesc {
    uint64_t file_size;
    uint64_t n_records;
    uint8_t  sha256[32];
} MochiQ4EPPackDesc;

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

#ifdef __cplusplus
static_assert(sizeof(MochiEP2Header) == 16, "MochiEP2Header must be 16 B");
static_assert(sizeof(MochiEP2HelloReq) == 76, "MochiEP2HelloReq must be 76 B");
static_assert(sizeof(MochiEP2HelloAck) == 48, "MochiEP2HelloAck must be 48 B");
static_assert(sizeof(MochiEP2ExpertReq) == 44, "MochiEP2ExpertReq must be 44 B");
static_assert(sizeof(MochiEP2ExpertRsp) == 16, "MochiEP2ExpertRsp must be 16 B");
static_assert(sizeof(MochiEP2ExecRspExt8) == 8, "MochiEP2ExecRspExt8 must be 8 B");
static_assert(sizeof(MochiEP2ExecRspExt16) == 16, "MochiEP2ExecRspExt16 must be 16 B");
static_assert(sizeof(MochiEP2PrefetchReq) == 20, "MochiEP2PrefetchReq must be 20 B");
static_assert(sizeof(MochiEP2BatchReqHdr) == 8, "MochiEP2BatchReqHdr must be 8 B");
static_assert(sizeof(MochiEP2BatchPair) == 8, "MochiEP2BatchPair must be 8 B");
static_assert(sizeof(MochiEP2FragHdr) == 16, "MochiEP2FragHdr must be 16 B");
static_assert(sizeof(MochiQ4EPManifestHdr) == 128, "MochiQ4EPManifestHdr must be 128 B");
static_assert(sizeof(MochiQ4EPLayerDesc) == 64, "MochiQ4EPLayerDesc must be 64 B");
static_assert(sizeof(MochiQ4EPPinRec) == 16, "MochiQ4EPPinRec must be 16 B");
static_assert(sizeof(MochiQ4EPPackDesc) == 48, "MochiQ4EPPackDesc must be 48 B");
#else
_Static_assert(sizeof(MochiEP2Header) == 16, "MochiEP2Header must be 16 B");
_Static_assert(sizeof(MochiEP2HelloReq) == 76, "MochiEP2HelloReq must be 76 B");
_Static_assert(sizeof(MochiEP2HelloAck) == 48, "MochiEP2HelloAck must be 48 B");
_Static_assert(sizeof(MochiEP2ExpertReq) == 44, "MochiEP2ExpertReq must be 44 B");
_Static_assert(sizeof(MochiEP2ExpertRsp) == 16, "MochiEP2ExpertRsp must be 16 B");
_Static_assert(sizeof(MochiEP2ExecRspExt8) == 8, "MochiEP2ExecRspExt8 must be 8 B");
_Static_assert(sizeof(MochiEP2ExecRspExt16) == 16, "MochiEP2ExecRspExt16 must be 16 B");
_Static_assert(sizeof(MochiEP2PrefetchReq) == 20, "MochiEP2PrefetchReq must be 20 B");
_Static_assert(sizeof(MochiEP2BatchReqHdr) == 8, "MochiEP2BatchReqHdr must be 8 B");
_Static_assert(sizeof(MochiEP2BatchPair) == 8, "MochiEP2BatchPair must be 8 B");
_Static_assert(sizeof(MochiEP2FragHdr) == 16, "MochiEP2FragHdr must be 16 B");
_Static_assert(sizeof(MochiQ4EPManifestHdr) == 128, "MochiQ4EPManifestHdr must be 128 B");
_Static_assert(sizeof(MochiQ4EPLayerDesc) == 64, "MochiQ4EPLayerDesc must be 64 B");
_Static_assert(sizeof(MochiQ4EPPinRec) == 16, "MochiQ4EPPinRec must be 16 B");
_Static_assert(sizeof(MochiQ4EPPackDesc) == 48, "MochiQ4EPPackDesc must be 48 B");
#endif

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
