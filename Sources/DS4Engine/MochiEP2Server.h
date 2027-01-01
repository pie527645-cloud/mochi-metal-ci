#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Configure the 32-byte shared HMAC-SHA256 secret (identical to PCBridgeServer.sessionSecret).
int32_t mochi_ep2_set_secret(const uint8_t * secret, size_t len);

// Configure the active DeepSeek-V4.1-Flash-1214 shard directory for live MTLIO bench & expert execution.
int32_t mochi_ep2_set_model_dir(const char * dir_path);

// Start dedicated binary TCP worker thread on port (default 48732, TCP_NODELAY=1, local/private RFC1918 + loopback only).
int32_t mochi_ep2_server_start(uint16_t port);

// Stop worker cleanly and close active sockets.
void mochi_ep2_server_stop(void);

// Returns 1 if an authenticated EP=2 laptop peer is currently connected.
int32_t mochi_ep2_is_connected(void);

#ifdef __cplusplus
}
#endif
