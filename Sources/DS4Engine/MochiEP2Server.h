#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Configure the >=32-byte shared HMAC-SHA256 secret (identical to PCBridgeServer.sessionSecret).
int32_t mochi_ep2_set_secret(const uint8_t * secret, size_t len);

// Zeroize and clear the in-memory shared HMAC-SHA256 secret.
void mochi_ep2_clear_secret(void);

// Configure explicit bind mode: 0 = loopback only (default), 1 = private RFC1918 / USB-C NCM LAN.
int32_t mochi_ep2_set_bind_mode(int32_t allow_lan);

// Configure the active model shard directory for live MTLIO micro-benchmarks.
int32_t mochi_ep2_set_model_dir(const char * dir_path);

// Clear the active model shard directory so stale paths are never reused after unload.
void mochi_ep2_clear_model_dir(void);

// Load and validate a Q4EP v1 packed expert set into shared MTLBuffer slabs (<= 19 slabs).
// Closes all pack file descriptors before returning so serve loop executes with zero flash I/O.
int32_t mochi_ep2_load_q4_pack(const char * pack_dir, int32_t verify_sha);

// Release all loaded Q4EP MTLBuffer slabs and metadata.
void mochi_ep2_unload_q4_pack(void);

// Returns 1 if a Q4EP v1 expert pack is currently loaded in Metal memory, 0 otherwise.
int32_t mochi_ep2_has_loaded_pack(void);

// Start dedicated binary TCP worker thread on port (default 48732) and paired UDP port (48733 or port+1).
int32_t mochi_ep2_server_start(uint16_t port);

// Start dedicated binary TCP+UDP worker thread binding both sockets synchronously before returning.
// Returns 0 on success, non-zero on bind/listen/pipe error.
int32_t mochi_ep2_server_start_ex(uint16_t tcp_port, uint16_t udp_port);

// Stop worker cleanly, close active sockets, and unload any resident Q4EP Metal slabs.
void mochi_ep2_server_stop(void);

// Returns 1 if an authenticated EP=2 laptop peer is currently connected.
int32_t mochi_ep2_is_connected(void);

// Rebind TCP listen and UDP sockets onto bind_ip_or_null (or last configured IP if NULL)
// without unloading resident Q4EP Metal slabs. Returns 0 if queued, negative errno on error.
int32_t mochi_ep2_server_rebind_sockets(const char * bind_ip_or_null);

// Monotonic counters for completed socket rebinds and failed rebind attempts.
uint64_t mochi_ep2_rebind_count(void);
uint64_t mochi_ep2_rebind_errs(void);

#ifdef __cplusplus
}
#endif
