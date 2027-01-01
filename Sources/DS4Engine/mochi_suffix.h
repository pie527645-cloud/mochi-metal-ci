#ifndef MOCHI_SUFFIX_H
#define MOCHI_SUFFIX_H

#include <stdint.h>

/* Zero-overhead cross-turn + in-turn SuffixDecoding / SAM exact suffix drafter (< 200 KiB RAM). */

#define MOCHI_SFX_RING_SIZE 32768U
#define MOCHI_SFX_RING_MASK (MOCHI_SFX_RING_SIZE - 1U)
#define MOCHI_SFX_HTAB_SIZE 4096U
#define MOCHI_SFX_HTAB_MASK (MOCHI_SFX_HTAB_SIZE - 1U)
#define MOCHI_SFX_WAYS      4
#define MOCHI_SFX_MIN_MATCH 4
#define MOCHI_SFX_MAX_MATCH 8

struct mochi_suffix_ctx {
    int32_t  ring[MOCHI_SFX_RING_SIZE];
    uint32_t head[MOCHI_SFX_HTAB_SIZE][MOCHI_SFX_WAYS];
    uint32_t total;
};

__attribute__((noinline))
static uint32_t sfx_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint32_t h = (uint32_t)a * 0x9E3779B1U;
    h = (h ^ (uint32_t)b) * 0x85EBCA77U;
    h = (h ^ (uint32_t)c) * 0xC2B2AE3DU;
    h = (h ^ (uint32_t)d) * 0x27D4EB2FU;
    h ^= h >> 16;
    return h & MOCHI_SFX_HTAB_MASK;
}

__attribute__((noinline))
static void sfx_push_tok(struct mochi_suffix_ctx * sx, int32_t tok) {
    if (!sx || tok < 0) return;
    uint32_t pos = sx->total;
    sx->ring[pos & MOCHI_SFX_RING_MASK] = tok;
    sx->total = pos + 1U;
    if (sx->total >= 4U) {
        uint32_t p0 = pos - 3U;
        uint32_t b = sfx_hash4(
            sx->ring[p0 & MOCHI_SFX_RING_MASK],
            sx->ring[(p0 + 1U) & MOCHI_SFX_RING_MASK],
            sx->ring[(p0 + 2U) & MOCHI_SFX_RING_MASK],
            tok
        );
        for (int w = MOCHI_SFX_WAYS - 1; w > 0; w--) sx->head[b][w] = sx->head[b][w - 1];
        sx->head[b][0] = pos + 1U;
    }
}

static void sfx_push_span(struct mochi_suffix_ctx * sx, const int32_t * toks, int32_t count) {
    if (!sx || !toks) return;
    for (int32_t i = 0; i < count; i++) sfx_push_tok(sx, toks[i]);
}

/* Unified ring tail + optional extra draft tokens lookup (longest-first L=8..4, stops before chat specials). */
__attribute__((noinline))
static int32_t sfx_lookup_ext(const struct mochi_suffix_ctx * sx, const int32_t * ext, int32_t ext_n,
                              int32_t max_out, int32_t * out) {
    if (!sx || !out || sx->total < 8U || max_out <= 0) return 0;
    if (ext_n < 0) ext_n = 0;
    if (!ext && ext_n > 0) return 0;
    int32_t tail[MOCHI_SFX_MAX_MATCH];
    int32_t tlen = 0;
    int32_t nh = MOCHI_SFX_MAX_MATCH - ext_n;
    if (nh > 0) {
        if ((uint32_t)nh > sx->total) nh = (int32_t)sx->total;
        uint32_t bp = sx->total - (uint32_t)nh;
        for (int32_t i = 0; i < nh; i++) tail[tlen++] = sx->ring[(bp + (uint32_t)i) & MOCHI_SFX_RING_MASK];
    }
    int32_t es = (ext_n > MOCHI_SFX_MAX_MATCH) ? (ext_n - MOCHI_SFX_MAX_MATCH) : 0;
    for (int32_t i = es; i < ext_n && tlen < MOCHI_SFX_MAX_MATCH; i++) tail[tlen++] = ext[i];
    if (tlen < MOCHI_SFX_MIN_MATCH) return 0;

    uint32_t b = sfx_hash4(tail[tlen - 4], tail[tlen - 3], tail[tlen - 2], tail[tlen - 1]);
    uint32_t oldest = (sx->total > MOCHI_SFX_RING_SIZE) ? (sx->total - MOCHI_SFX_RING_SIZE) : 0U;
    int32_t best_match = 0;
    uint32_t best_next = 0;
    for (int w = 0; w < MOCHI_SFX_WAYS; w++) {
        uint32_t end1 = sx->head[b][w];
        if (end1 == 0U || end1 + 2U >= sx->total) continue;
        uint32_t end_pos = end1 - 1U;
        if (end_pos < oldest + 3U) continue;
        int32_t mlen = 0;
        while (mlen < tlen && end_pos >= oldest + (uint32_t)mlen &&
               sx->ring[(end_pos - (uint32_t)mlen) & MOCHI_SFX_RING_MASK] == tail[tlen - 1 - mlen]) {
            mlen++;
        }
        if (mlen >= MOCHI_SFX_MIN_MATCH && mlen > best_match) {
            best_match = mlen;
            best_next = end1;
            if (best_match == tlen) break;
        }
    }
    if (best_match < MOCHI_SFX_MIN_MATCH) return 0;
    int32_t got = 0;
    while (got < max_out && best_next + (uint32_t)got < sx->total) {
        int32_t tok = sx->ring[(best_next + (uint32_t)got) & MOCHI_SFX_RING_MASK];
        if (tok >= 248044 || (tok >= 128798 && tok <= 128810)) break;
        out[got++] = tok;
    }
    return got;
}

#endif /* MOCHI_SUFFIX_H */
