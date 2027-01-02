#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MochiMTLIOBenchResult {
    uint32_t reads_done;
    uint32_t elapsed_us;
    uint32_t mbps_x10;
    uint32_t avail_jetsam_mib;
    uint32_t phys_footprint_mib;
    uint8_t  thermal_state;
    uint8_t  ok;
    uint8_t  reserved[2];
} MochiMTLIOBenchResult;

typedef struct MochiMTLIOQwen4BenchResult {
    uint32_t experts_done;
    uint32_t split_elapsed_us;
    uint32_t split_mbps_x10;
    uint32_t contig_elapsed_us;
    uint32_t contig_mbps_x10;
    uint32_t avail_jetsam_mib;
    uint32_t phys_footprint_mib;
    uint8_t  thermal_state;
    uint8_t  ok;
    uint8_t  reserved[2];
} MochiMTLIOQwen4BenchResult;

typedef struct MochiMTLIOQwen4SuperpackBenchResult {
    uint32_t experts_done;
    uint32_t split_elapsed_us;
    uint32_t split_mbps_x10;
    uint32_t sp_mtlio_elapsed_us;
    uint32_t sp_mtlio_mbps_x10;
    uint32_t sp_nocache_elapsed_us;
    uint32_t sp_nocache_mbps_x10;
    uint32_t avail_jetsam_mib;
    uint32_t phys_footprint_mib;
    uint8_t  thermal_state;
    uint8_t  ok;
    uint8_t  reserved[2];
} MochiMTLIOQwen4SuperpackBenchResult;

// Marker: MOCHI_MTLIO_STAGED_FIX_WAVE23
#define MOCHI_MTLIO_STAGED_FIX_WAVE23 1

// Configure bounded staging ring depth and reserved foreground sync slots (4 MiB slots, default 8 = 32 MiB).
// Returns 0 on success, -1 on invalid args, -3 if slots, prefetch entries, or tickets are busy.
int32_t mochi_mtlio_configure_ring(uint32_t ring_depth, uint32_t reserve_sync_slots);

// Configure bounded staging ring with explicit slot byte size (e.g. 48 x 1 MiB = 48 MiB for Qwen4-35B-A3B).
// Total ring bytes are clamped to <= 64 MiB; slot_bytes must be a 4 KiB multiple in [256 KiB, 4 MiB].
// Returns 0 on success, -1 on invalid args, -3 if slots, prefetch entries, or tickets are busy.
int32_t mochi_mtlio_configure_ring_ex(uint32_t ring_depth, uint32_t reserve_sync_slots, size_t slot_bytes);

// Return active staging slot size in bytes and slot count (safe for callers checking ring capacity).
void mochi_mtlio_get_ring_info(uint32_t * out_ring_depth, uint32_t * out_reserve_slots, size_t * out_slot_bytes);

// Initialize Metal MTLIOCommandQueue (iOS 16+ / macOS 13+, non-simulator) with configurable
// ring depth (MOCHI_MTLIO_RING_DEPTH, default 8 x 4 MiB = 32 MiB) and register C reader hook.
int32_t mochi_mtlio_init(void);

// Direct NVMe-to-Metal-shared-buffer read via MTLIOCommandBuffer (supports arbitrary 512B+ offsets/sizes).
// Returns 0 on success, non-zero on error.
int32_t mochi_mtlio_read_chunk(const char * path, uint64_t file_offset, void * dst, size_t nbytes);

// Elevator-sorted, 4 KiB-aligned, extent-coalesced, double-buffered batched NVMe-to-Metal read.
// Returns 0 on success, non-zero on error.
int32_t mochi_mtlio_read_batch(
    const char * const * paths,
    const uint64_t * offsets,
    void * const * dsts,
    const size_t * lengths,
    int32_t count
);

// Async cross-layer MTLIOCommandQueue prefetch into pinned staging slots (zero page-cache pollution).
// Returns number of newly enqueued reads (or already-cached/in-flight hits).
int32_t mochi_mtlio_prefetch_async(const char * path, const uint64_t * offsets, const size_t * lengths, int32_t count);

// Submit a non-blocking 4 KiB-aligned batch read via MTLIOCommandQueue into caller-owned staging.
// Returns an opaque ticket >= 0 on success (must be completed via mochi_mtlio_wait_ticket), or < 0 on fallback.
int32_t mochi_mtlio_submit_batch_async(
    const char * const * paths,
    const uint64_t * offsets,
    void * const * dsts,
    const size_t * lengths,
    int32_t count
);

// Wait for an async ticket returned by mochi_mtlio_submit_batch_async and finalize scatter copies.
// Returns 0 on success, non-zero on error.
int32_t mochi_mtlio_wait_ticket(int32_t ticket);

// Async cross-layer MTLIOCommandQueue prefetch across arbitrary shard paths (zero page-cache pollution).
// Coalesces nearby aligned extents and overlaps layer L+1 cold reads with layer L GPU compute.
// Returns number of newly enqueued reads (or already-cached/in-flight hits).
int32_t mochi_mtlio_prefetch_multi_async(
    const char * const * paths,
    const uint64_t * offsets,
    const size_t * lengths,
    int32_t count
);

// Cancel/drain any pending prefetch slots (call on layer reset or teardown).
void mochi_mtlio_drain_prefetch(void);

// Live sustained random 2.37 MiB MTLIOCommandBuffer micro-benchmark against real DS4 shards in model_dir.
int32_t mochi_mtlio_bench_random_237m(
    const char * model_dir,
    uint32_t n_reads,
    uint32_t queue_depth,
    MochiMTLIOBenchResult * out
);

// Qwen4-sized random NVMe micro-bench comparing 3 x {557056,557056,589824} B vs 1 x 1,703,936 B loads.
int32_t mochi_mtlio_bench_qwen4_io(
    const char * model_dir,
    uint32_t n_experts,
    uint32_t queue_depth,
    MochiMTLIOQwen4BenchResult * out
);

// Open and validate a Q4SP v1 16 KiB-aligned super-pack (40 x 256 x 1,703,936 B triples + bijection slot_table).
// When use_nocache_pread != 0, reads bypass MTLIOFileHandle and use O_RDONLY + F_NOCACHE=1 + F_RDAHEAD=0 pread.
// Returns -6 if a super-pack is already open or closing; call mochi_mtlio_superpack_close() before reopening.
int32_t mochi_mtlio_superpack_open(const char * superpack_path, uint8_t use_nocache_pread);

// Returns 1 if a validated Q4SP super-pack is currently open, else 0.
int32_t mochi_mtlio_superpack_is_ready(void);

// Elevator-sorted contiguous 1,703,936 B triple reads from the active Q4SP super-pack.
int32_t mochi_mtlio_superpack_read_experts(
    const int32_t * layers,
    const int32_t * experts,
    void * const * dsts,
    int32_t count
);

// Option B zero-copy 3-dst scatter read: splits contiguous [gate(557056)|up(557056)|down(589824)]
// triples directly into separate g.banks[0..2] pointers without a bounce buffer.
int32_t mochi_mtlio_superpack_read_experts_scatter(
    const int32_t * layers,
    const int32_t * experts,
    void * const * dst_gates,
    void * const * dst_ups,
    void * const * dst_downs,
    int32_t count
);

// Close the active Q4SP super-pack descriptor and clear its slot table.
void mochi_mtlio_superpack_close(void);

// Compare 3x split GGUF MTLIO vs 1x Q4SP MTLIO vs 1x Q4SP F_NOCACHE+F_RDAHEAD=0 pread on identical PRNG sequence.
int32_t mochi_mtlio_bench_qwen4_superpack_io(
    const char * model_dir,
    const char * superpack_path,
    uint32_t n_experts,
    uint32_t queue_depth,
    MochiMTLIOQwen4SuperpackBenchResult * out
);

// Query live iOS Jetsam headroom, footprint, and ProcessInfo thermal state.
void mochi_mtlio_snapshot_telemetry(
    uint32_t * avail_jetsam_mib_out,
    uint32_t * phys_footprint_mib_out,
    uint8_t  * thermal_state_out
);

void mochi_mtlio_shutdown(void);

#ifdef __cplusplus
}
#endif
