#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MochiDS4Stats {
    double load_seconds;
    double prefill_seconds;
    double decode_seconds;
    double prefill_tokens_per_second;
    double decode_tokens_per_second;
    int32_t prompt_tokens;
    int32_t generated;
    int32_t context_tokens;
    char error_name[64];
} MochiDS4Stats;

typedef int32_t (*MochiDS4Piece)(void *user_ctx, const char *bytes, size_t len);

typedef struct MochiDS4Session MochiDS4Session;

MochiDS4Session *ds4_open(
    const char *gguf_path,
    int32_t context_limit,
    int32_t cache_mb,
    MochiDS4Stats *stats_out
);

int32_t ds4_set_system(MochiDS4Session *session, const char *text, size_t len);
int32_t ds4_set_thinking(MochiDS4Session *session, int32_t effort);
int32_t ds4_set_sampling(MochiDS4Session *session, float top_p, float presence_penalty);
int32_t ds4_set_min_p(MochiDS4Session *session, float min_p);
int32_t ds4_set_logit_bias(
    MochiDS4Session *session,
    const int32_t *tokens,
    const float *biases,
    size_t count
);
int32_t ds4_set_cvec(
    MochiDS4Session *session,
    const float *data,
    size_t len,
    int32_t n_embd,
    int32_t il_start,
    int32_t il_end
);
int32_t ds4_seed_turn(
    MochiDS4Session *session,
    const char *role,
    size_t role_len,
    const char *text,
    size_t text_len
);
int32_t ds4_prime(MochiDS4Session *session, MochiDS4Stats *stats_out);
int32_t ds4_reset(MochiDS4Session *session);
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
);
int32_t ds4_get_telemetry_json(MochiDS4Session *session, char *buf, size_t buf_cap);
void ds4_close(MochiDS4Session *session);

#ifdef __cplusplus
}
#endif
