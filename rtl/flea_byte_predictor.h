/*
 * flea_byte_predictor.h — Zero-Multiplier Hardware-Minimal Bit-Level Predictor & CABAC/WNC Codec (S=0)
 *
 * Pure ISO C99, ZERO floating-point, ZERO hardware multipliers, ZERO hardware divides in the entire
 * encode/decode hot path (arms A0..A4):
 *   - Shift-EMA bit state models (Contiguous Order 0,1,2,3,4,6)
 *   - M85 {1, 3, 5, 12} Golomb gapped Plank contexts + word-boundary Plank
 *   - Miniature Flea L1 16-slot Match Ring + L2 Match Spill + Hadamard-16 S_jungle Nogood Bounce
 *   - 2-bit Belnap Visor (OP_ROLL / OP_BOUNCE / OP_POP_NUL conflict damper / OP_BLIND_PROBE fast-learn)
 *   - 2-term CSD (Canonical Signed Digit) power-of-two shift logit mixer + power-of-two gradient update
 *   - Hardware CABAC/Q-coder style LUT-driven zero-multiplier WNC-1987 binary arithmetic encoder & decoder
 *
 * Licensed under Apache-2.0. certifies_zero_unknowns = false.
 */
#ifndef FLEA_BYTE_PREDICTOR_H
#define FLEA_BYTE_PREDICTOR_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "flea_imax_core.h"

/* Arm bitmask flags */
#define FLEA_ARM_CONTIG   (1u << 0)  /* Order 1, 2, 3, 4, 6 contiguous N-grams */
#define FLEA_ARM_PLANKS   (1u << 1)  /* {1,3,5,12} Golomb gapped Planks + boundary Plank */
#define FLEA_ARM_L1MATCH  (1u << 2)  /* L1 16-slot ring + L2 spill + Hadamard-16 nogood bounce */
#define FLEA_ARM_BELNAP   (1u << 3)  /* 2-bit Belnap conflict damper & blind-probe boost */

#define FLEA_N_MODELS     11u
#define FLEA_W_STRIDE     16u       /* power-of-2 stride -> pure shift indexing, zero imul */
#define FLEA_N_MIX_CTX    24u

/* Fixed table sizes (compact ~2.3 MB total RAM -> stays hot in L2/L3 cache) */
#define FLEA_SZ_O1        65536u
#define FLEA_SZ_HASH      262144u   /* 2^18 entries per hashed model */
#define FLEA_MASK_HASH    (FLEA_SZ_HASH - 1u)
#define FLEA_SZ_L2_MATCH  65536u    /* 2^16 entries for L2 match table */
#define FLEA_MASK_L2      (FLEA_SZ_L2_MATCH - 1u)

/* Precomputed exact ROM tables (built once without multiply/divide in hot loop) */
typedef struct {
    int16_t  stretch_lut[256];       /* p_q8 in [0..255] -> Q8 logit in [-1536, +1536] */
    uint16_t squash_lut[512];        /* (logit >> 3) + 256 in [0..511] -> p_q12 in [8..4087] */
    uint16_t rlps_lut[32][64];       /* r_idx (0..31) x p_lps (0..63) -> top 16 bits of r_lps */
    int32_t  neglog2_q16[4096];      /* -log2(p/4096) in Q16 bits (scoring only, not in codec!) */
} flea_rom_t;

/* Packed 2-byte adaptive bit state: p_q12 (12b) + count (4b saturating 0..15 -> mapped to shift) */
typedef struct {
    uint16_t p;     /* 8..4087 (Q12) */
    uint8_t  cnt;   /* 0..63 */
} flea_bitstate_t;

/* Miniature Flea L1 16-slot recent-anchor ring + Hadamard-16 nogood carrier */
typedef struct {
    uint16_t tag[16];
    uint32_t pos[16];
    uint16_t valid_mask;
    uint16_t nogood_mask;
    int8_t   s_jungle[16];
    uint8_t  ring_ptr;
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t hadamard_bounces;
} flea_l1_match_ring_t;

/* Zero-multiplier WNC-1987 + CABAC-LUT binary arithmetic codec */
typedef struct {
    uint32_t low;
    uint32_t high;
    uint32_t pending;
    uint32_t code;
    uint8_t *buf;
    size_t   cap;
    size_t   byte_pos;
    uint8_t  cur_byte;
    uint8_t  bit_cnt;
    uint8_t  in_bit_pos;
} flea_ac_t;

static inline void flea_ac_put_bit(flea_ac_t *ac, uint8_t b) {
    ac->cur_byte = (uint8_t)((ac->cur_byte << 1) | (b & 1u));
    ac->bit_cnt++;
    if (ac->bit_cnt == 8u) {
        if (ac->byte_pos < ac->cap) ac->buf[ac->byte_pos] = ac->cur_byte;
        ac->byte_pos++;
        ac->cur_byte = 0u;
        ac->bit_cnt = 0u;
    }
}

static inline void flea_ac_emit_plus_pending(flea_ac_t *ac, uint8_t b) {
    flea_ac_put_bit(ac, b);
    uint8_t inv = (uint8_t)(b ^ 1u);
    while (ac->pending > 0u) {
        flea_ac_put_bit(ac, inv);
        ac->pending--;
    }
}

static inline uint8_t flea_ac_get_bit(flea_ac_t *ac) {
    uint8_t b = 0u;
    if (ac->byte_pos < ac->cap) {
        b = (uint8_t)((ac->buf[ac->byte_pos] >> (7u - ac->in_bit_pos)) & 1u);
    }
    ac->in_bit_pos++;
    if (ac->in_bit_pos == 8u) {
        ac->in_bit_pos = 0u;
        ac->byte_pos++;
    }
    return b;
}

static inline void flea_ac_enc_init(flea_ac_t *ac, uint8_t *buf, size_t cap) {
    ac->low = 0u;
    ac->high = 0xFFFFFFFFu;
    ac->pending = 0u;
    ac->code = 0u;
    ac->buf = buf;
    ac->cap = cap;
    ac->byte_pos = 0u;
    ac->cur_byte = 0u;
    ac->bit_cnt = 0u;
    ac->in_bit_pos = 0u;
}

static inline void flea_ac_dec_init(flea_ac_t *ac, uint8_t *buf, size_t len) {
    uint8_t i;
    ac->low = 0u;
    ac->high = 0xFFFFFFFFu;
    ac->pending = 0u;
    ac->code = 0u;
    ac->buf = buf;
    ac->cap = len;
    ac->byte_pos = 0u;
    ac->cur_byte = 0u;
    ac->bit_cnt = 0u;
    ac->in_bit_pos = 0u;
    for (i = 0u; i < 32u; ++i) {
        ac->code = (ac->code << 1) | flea_ac_get_bit(ac);
    }
}

/*
 * Exact zero-multiplier split point using 5-bit span index (8..31) x 6-bit LPS probability (1..63).
 * Guarantees strictly: low <= mid < high (zero overflow, zero divide, zero multiply!).
 * Bit=1 occupies [low, mid], Bit=0 occupies [mid + 1, high].
 */
static inline uint32_t flea_ac_mid_zeromul(const flea_rom_t *rom, uint32_t low, uint32_t high, uint16_t p_q12) {
    uint32_t span = high - low;
    uint32_t r_idx = span >> 27; /* in [8, 31] after WNC renorm */
    if (r_idx < 8u) r_idx = 8u;
    if (r_idx > 31u) r_idx = 31u;

    uint16_t p_q7 = (uint16_t)(p_q12 >> 5); /* 0..127 */
    if (p_q7 < 1u) p_q7 = 1u;
    if (p_q7 > 127u) p_q7 = 127u;

    uint32_t p1_width;
    if (p_q7 <= 63u) {
        /* bit=1 is LPS */
        p1_width = ((uint32_t)rom->rlps_lut[r_idx][p_q7]) << 16;
    } else {
        /* bit=0 is LPS */
        uint16_t q_lps = (uint16_t)(128u - p_q7); /* 1..64 -> clamp 63 */
        if (q_lps > 63u) q_lps = 63u;
        uint32_t r_lps = ((uint32_t)rom->rlps_lut[r_idx][q_lps]) << 16;
        p1_width = span - r_lps;
    }
    if (p1_width < 1u) p1_width = 1u;
    if (p1_width >= span) p1_width = span - 1u;
    return low + p1_width - 1u;
}

static inline void flea_ac_encode_bit(flea_ac_t *ac, const flea_rom_t *rom, uint16_t p_q12, uint8_t bit) {
    uint32_t mid = flea_ac_mid_zeromul(rom, ac->low, ac->high, p_q12);
    if (bit) {
        ac->high = mid;
    } else {
        ac->low = mid + 1u;
    }
    for (;;) {
        if (ac->high < 0x80000000u) {
            flea_ac_emit_plus_pending(ac, 0u);
        } else if (ac->low >= 0x80000000u) {
            flea_ac_emit_plus_pending(ac, 1u);
            ac->low -= 0x80000000u;
            ac->high -= 0x80000000u;
        } else if (ac->low >= 0x40000000u && ac->high < 0xC0000000u) {
            ac->pending++;
            ac->low -= 0x40000000u;
            ac->high -= 0x40000000u;
        } else {
            break;
        }
        ac->low <<= 1;
        ac->high = (ac->high << 1) | 1u;
    }
}

static inline size_t flea_ac_enc_finish(flea_ac_t *ac) {
    ac->pending++;
    if (ac->low < 0x40000000u) {
        flea_ac_emit_plus_pending(ac, 0u);
    } else {
        flea_ac_emit_plus_pending(ac, 1u);
    }
    while (ac->bit_cnt != 0u) {
        flea_ac_put_bit(ac, 0u);
    }
    return ac->byte_pos;
}

static inline uint8_t flea_ac_decode_bit(flea_ac_t *ac, const flea_rom_t *rom, uint16_t p_q12) {
    uint32_t mid = flea_ac_mid_zeromul(rom, ac->low, ac->high, p_q12);
    uint8_t bit;
    if (ac->code <= mid) {
        bit = 1u;
        ac->high = mid;
    } else {
        bit = 0u;
        ac->low = mid + 1u;
    }
    for (;;) {
        if (ac->high < 0x80000000u) {
            /* nothing */
        } else if (ac->low >= 0x80000000u) {
            ac->code -= 0x80000000u;
            ac->low -= 0x80000000u;
            ac->high -= 0x80000000u;
        } else if (ac->low >= 0x40000000u && ac->high < 0xC0000000u) {
            ac->code -= 0x40000000u;
            ac->low -= 0x40000000u;
            ac->high -= 0x40000000u;
        } else {
            break;
        }
        ac->low <<= 1;
        ac->high = (ac->high << 1) | 1u;
        ac->code = (ac->code << 1) | flea_ac_get_bit(ac);
    }
    return bit;
}

/* Zero-multiplier GF(2) shift-XOR hash mixing (cannot be folded into hardware `imul`!) */
static inline uint32_t flea_mix_h(uint32_t h, uint32_t v) {
    h ^= (h << 5) ^ (h >> 2) ^ v;
    h ^= (h << 11);
    h ^= (h >> 13);
    h ^= (h << 7);
    return h;
}

/*
 * Zero-multiplier 5-bit binary shift-add weight scaling (Q8 weight: 256 = 1.0):
 * Uses UNSIGNED magnitude shifts (truncate toward zero -> ZERO negative-shift bias!)
 * Maps signed weight w_q8 ([-256, +640]) x logit x (Q8) using ONLY shifts & adds.
 */
static inline int32_t flea_csd_scale_zeromul(int32_t x, int16_t w_q8) {
    uint8_t neg = (uint8_t)((x < 0) ^ (w_q8 < 0));
    uint32_t ax = (x < 0) ? (uint32_t)(-x) : (uint32_t)x;
    uint32_t aw = (w_q8 < 0) ? (uint32_t)(-(int32_t)w_q8) : (uint32_t)w_q8;
    uint32_t w32 = (aw + 4u) >> 3; /* step = 1/32 */
    if (w32 > 80u) w32 = 80u;      /* cap at 2.50 */

    uint32_t res = 0u;
    if (w32 & 64u) res += (ax << 1);  /* +2.0000 */
    if (w32 & 32u) res += ax;         /* +1.0000 */
    if (w32 & 16u) res += (ax >> 1);  /* +0.5000 */
    if (w32 & 8u)  res += (ax >> 2);  /* +0.2500 */
    if (w32 & 4u)  res += (ax >> 3);  /* +0.1250 */
    if (w32 & 2u)  res += (ax >> 4);  /* +0.0625 */
    if (w32 & 1u)  res += (ax >> 5);  /* +0.03125 */
    return neg ? -(int32_t)res : (int32_t)res;
}

/* Quantize |err| in [0..4096] to right-shift count (Q8 weight lr ~ 0.012 -> shift 7..12) */
static inline uint8_t flea_err_to_shift(int32_t abs_err) {
    if (abs_err >= 2048) return 7u;
    if (abs_err >= 1024) return 8u;
    if (abs_err >= 512)  return 9u;
    if (abs_err >= 256)  return 10u;
    if (abs_err >= 128)  return 11u;
    return 12u;
}

/* Shift-EMA single-bit state update (zero multipliers) */
static inline void flea_bitstate_update(flea_bitstate_t *st, uint8_t bit, uint8_t blind_probe_boost) {
    uint8_t sh;
    if (st->cnt < 2u)       sh = 2u;
    else if (st->cnt < 6u)  sh = 3u;
    else if (st->cnt < 16u) sh = 4u;
    else if (st->cnt < 40u) sh = 5u;
    else                    sh = 6u;
    if (blind_probe_boost && sh > 2u) sh--;

    int32_t target = bit ? 4095 : 0;
    int32_t p = (int32_t)st->p;
    int32_t delta = (target - p) >> sh;
    if (delta == 0) {
        if (bit && p < 4087) delta = 1;
        else if (!bit && p > 8) delta = -1;
    }
    p += delta;
    if (p < 8) p = 8;
    if (p > 4087) p = 4087;
    st->p = (uint16_t)p;
    if (st->cnt < 63u) st->cnt++;
}

typedef struct {
    uint32_t arm_flags;
    flea_bitstate_t o0[256];
    flea_bitstate_t *o1;      /* 65536 */
    flea_bitstate_t *o2;      /* 262144 */
    flea_bitstate_t *o3;      /* 262144 */
    flea_bitstate_t *o4;      /* 262144 */
    flea_bitstate_t *o6;      /* 262144 */
    flea_bitstate_t *p13;     /* Golomb {1,3} */
    flea_bitstate_t *p15;     /* Golomb {1,5} */
    flea_bitstate_t *p3512;   /* Golomb {3,5,12} */
    flea_bitstate_t *pword;   /* Word/tag-boundary Plank */
    flea_bitstate_t match_st[256]; /* 2 (pred_bit) x 16 (len_bucket) x 8 (bit_pos) */

    flea_l1_match_ring_t l1_ring;
    uint32_t *l2_match;       /* 65536 */

    /* Zero-multiplier integer mixer weights (Q8, 24 contexts x 16 padded stride -> shift-only index) */
    int16_t w_int[FLEA_N_MIX_CTX][FLEA_W_STRIDE];

    /* Ring history of last 16 bytes + full decoded buffer pointer for match lookup */
    uint8_t hist[16];
    uint8_t last_sep;
    uint8_t word_len;

    /* Current active match state for current byte */
    uint8_t  match_active;
    uint8_t  match_from_l1;
    uint8_t  match_l1_slot;
    uint8_t  match_pred_byte;
    uint8_t  match_len;
    uint32_t match_pos;

    /* Telemetry counters */
    uint64_t belnap_roll_cnt;
    uint64_t belnap_bounce_cnt;
    uint64_t belnap_pop_nul_cnt;
    uint64_t belnap_blind_probe_cnt;
    uint64_t total_bits;
} flea_predictor_t;

static inline void flea_init_bitstates(flea_bitstate_t *arr, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        arr[i].p = 2048u;
        arr[i].cnt = 0u;
    }
}

static inline int flea_predictor_alloc(flea_predictor_t *pr, uint32_t arm_flags) {
    memset(pr, 0, sizeof(*pr));
    pr->arm_flags = arm_flags;
    pr->o1    = (flea_bitstate_t *)malloc(FLEA_SZ_O1 * sizeof(flea_bitstate_t));
    pr->o2    = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->o3    = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->o4    = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->o6    = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->p13   = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->p15   = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->p3512 = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->pword = (flea_bitstate_t *)malloc(FLEA_SZ_HASH * sizeof(flea_bitstate_t));
    pr->l2_match = (uint32_t *)malloc(FLEA_SZ_L2_MATCH * sizeof(uint32_t));
    if (!pr->o1 || !pr->o2 || !pr->o3 || !pr->o4 || !pr->o6 ||
        !pr->p13 || !pr->p15 || !pr->p3512 || !pr->pword || !pr->l2_match) {
        return 0;
    }
    flea_init_bitstates(pr->o0, 256u);
    flea_init_bitstates(pr->o1, FLEA_SZ_O1);
    flea_init_bitstates(pr->o2, FLEA_SZ_HASH);
    flea_init_bitstates(pr->o3, FLEA_SZ_HASH);
    flea_init_bitstates(pr->o4, FLEA_SZ_HASH);
    flea_init_bitstates(pr->o6, FLEA_SZ_HASH);
    flea_init_bitstates(pr->p13, FLEA_SZ_HASH);
    flea_init_bitstates(pr->p15, FLEA_SZ_HASH);
    flea_init_bitstates(pr->p3512, FLEA_SZ_HASH);
    flea_init_bitstates(pr->pword, FLEA_SZ_HASH);
    flea_init_bitstates(pr->match_st, 256u);
    memset(pr->l2_match, 0, FLEA_SZ_L2_MATCH * sizeof(uint32_t));
    flea_hadamard16_encode(0u, pr->l1_ring.s_jungle);

    for (uint32_t c = 0u; c < FLEA_N_MIX_CTX; ++c) {
        /* Sensible initial Q6 weights (64 = 1.0) */
        pr->w_int[c][0] = 24;   /* O0 */
        pr->w_int[c][1] = 48;   /* O1 */
        pr->w_int[c][2] = 64;   /* O2 */
        pr->w_int[c][3] = 72;   /* O3 */
        pr->w_int[c][4] = 80;   /* O4 */
        pr->w_int[c][5] = 88;   /* O6 */
        pr->w_int[c][6] = 48;   /* Plank {1,3} */
        pr->w_int[c][7] = 40;   /* Plank {1,5} */
        pr->w_int[c][8] = 32;   /* Plank {3,5,12} */
        pr->w_int[c][9] = 48;   /* Word-boundary Plank */
        pr->w_int[c][10] = 96;  /* L1/L2 Match */
    }
    return 1;
}

static inline void flea_predictor_free(flea_predictor_t *pr) {
    free(pr->o1); free(pr->o2); free(pr->o3); free(pr->o4); free(pr->o6);
    free(pr->p13); free(pr->p15); free(pr->p3512); free(pr->pword); free(pr->l2_match);
}

/* Prepare byte-level match lookup & anchor hashes BEFORE coding the 8 bits of byte at index `pos` */
static inline void flea_begin_byte(flea_predictor_t *pr, const uint8_t *history_buf, uint32_t pos) {
    if (!(pr->arm_flags & FLEA_ARM_L1MATCH) || pos < 6u) {
        pr->match_active = 0u;
        return;
    }

    /* Continue existing match if still matching previous byte */
    if (pr->match_active && pr->match_pos < pos) {
        if (history_buf[pr->match_pos - 1u] == pr->hist[0]) {
            pr->match_pred_byte = history_buf[pr->match_pos];
            if (pr->match_len < 63u) pr->match_len++;
            return;
        } else {
            /* Match broke! If from L1 ring, write a Hadamard-16 nogood bit for this stale slot! */
            if (pr->match_from_l1) {
                pr->l1_ring.nogood_mask = (uint16_t)(pr->l1_ring.nogood_mask | (uint16_t)(1u << pr->match_l1_slot));
                flea_hadamard16_encode(pr->l1_ring.nogood_mask, pr->l1_ring.s_jungle);
            }
            pr->match_active = 0u;
            pr->match_len = 0u;
        }
    }

    /* Fresh 4-byte anchor lookup: check L1 16-slot ring first (with Hadamard-16 nogood check!), then L2 */
    uint32_t h4 = flea_mix_h(flea_mix_h(flea_mix_h(pr->hist[3], pr->hist[2]), pr->hist[1]), pr->hist[0]);
    uint16_t tag16 = (uint16_t)(h4 & 0xFFFFu);

    uint8_t s;
    for (s = 0u; s < 16u; ++s) {
        if (((pr->l1_ring.valid_mask >> s) & 1u) && pr->l1_ring.tag[s] == tag16) {
            /* Zero-multiplier Hadamard-16 nogood probe on S_jungle! */
            int16_t dot = flea_hadamard16_dot(pr->l1_ring.s_jungle, s);
            if (dot > 0) {
                pr->l1_ring.hadamard_bounces++;
                continue; /* OP_BOUNCE: stale/failed L1 anchor skipped */
            }
            uint32_t p_cand = pr->l1_ring.pos[s];
            if (p_cand >= 4u && p_cand < pos &&
                history_buf[p_cand - 1u] == pr->hist[0] &&
                history_buf[p_cand - 2u] == pr->hist[1] &&
                history_buf[p_cand - 3u] == pr->hist[2] &&
                history_buf[p_cand - 4u] == pr->hist[3]) {
                pr->match_active = 1u;
                pr->match_from_l1 = 1u;
                pr->match_l1_slot = s;
                pr->match_pos = p_cand;
                pr->match_pred_byte = history_buf[p_cand];
                pr->match_len = 4u;
                pr->l1_ring.l1_hits++;
                return;
            }
        }
    }

    /* L2 spill lookup */
    uint32_t p_l2 = pr->l2_match[tag16];
    if (p_l2 >= 4u && p_l2 < pos &&
        history_buf[p_l2 - 1u] == pr->hist[0] &&
        history_buf[p_l2 - 2u] == pr->hist[1] &&
        history_buf[p_l2 - 3u] == pr->hist[2] &&
        history_buf[p_l2 - 4u] == pr->hist[3]) {
        pr->match_active = 1u;
        pr->match_from_l1 = 0u;
        pr->match_pos = p_l2;
        pr->match_pred_byte = history_buf[p_l2];
        pr->match_len = 4u;
        pr->l1_ring.l2_hits++;
    }
}

/* Update history ring, L1 16-slot ring (+ deterministic L2 spill), and word-boundary Plank after byte */
static inline void flea_end_byte(flea_predictor_t *pr, uint8_t byte_val, uint32_t pos) {
    if ((pr->arm_flags & FLEA_ARM_L1MATCH) && pos >= 4u) {
        uint32_t h4 = flea_mix_h(flea_mix_h(flea_mix_h(pr->hist[3], pr->hist[2]), pr->hist[1]), pr->hist[0]);
        uint16_t tag16 = (uint16_t)(h4 & 0xFFFFu);

        /* Always refresh L2; insert/refresh L1 16-slot ring (clearing nogood bit on fresh write!) */
        uint8_t found = 16u;
        for (uint8_t s = 0u; s < 16u; ++s) {
            if (((pr->l1_ring.valid_mask >> s) & 1u) && pr->l1_ring.tag[s] == tag16) {
                found = s;
                break;
            }
        }
        if (found < 16u) {
            pr->l1_ring.pos[found] = pos;
            pr->l1_ring.nogood_mask = (uint16_t)(pr->l1_ring.nogood_mask & (uint16_t)(~(1u << found)));
            flea_hadamard16_encode(pr->l1_ring.nogood_mask, pr->l1_ring.s_jungle);
        } else {
            uint8_t ptr = pr->l1_ring.ring_ptr & 0x0Fu;
            if ((pr->l1_ring.valid_mask >> ptr) & 1u) {
                /* Deterministic L1 -> L2 eviction */
                pr->l2_match[pr->l1_ring.tag[ptr]] = pr->l1_ring.pos[ptr];
            }
            pr->l1_ring.tag[ptr] = tag16;
            pr->l1_ring.pos[ptr] = pos;
            pr->l1_ring.valid_mask = (uint16_t)(pr->l1_ring.valid_mask | (uint16_t)(1u << ptr));
            pr->l1_ring.nogood_mask = (uint16_t)(pr->l1_ring.nogood_mask & (uint16_t)(~(1u << ptr)));
            pr->l1_ring.ring_ptr = (uint8_t)((ptr + 1u) & 0x0Fu);
            flea_hadamard16_encode(pr->l1_ring.nogood_mask, pr->l1_ring.s_jungle);
        }
        pr->l2_match[tag16] = pos;
        if (pr->match_active) pr->match_pos++;
    }

    /* Update 16-byte sliding history */
    for (int i = 15; i > 0; --i) pr->hist[i] = pr->hist[i - 1];
    pr->hist[0] = byte_val;

    /* Word/tag boundary tracker */
    uint8_t is_alnum = (uint8_t)(
        (byte_val >= (uint8_t)'a' && byte_val <= (uint8_t)'z') ||
        (byte_val >= (uint8_t)'A' && byte_val <= (uint8_t)'Z') ||
        (byte_val >= (uint8_t)'0' && byte_val <= (uint8_t)'9')
    );
    if (is_alnum) {
        if (pr->word_len < 15u) pr->word_len++;
    } else {
        pr->last_sep = byte_val;
        pr->word_len = 0u;
    }
}

/* Predict one bit (ZERO multipliers, ZERO floats!) and return model pointers + logits for update */
typedef struct {
    flea_bitstate_t *ptrs[FLEA_N_MODELS];
    int16_t          logits[FLEA_N_MODELS];
    uint8_t          active[FLEA_N_MODELS];
    uint8_t          mix_ctx;
    uint8_t          belnap_op;
    uint16_t         p_mix;
} flea_bit_step_t;

static inline void flea_predict_bit_zeromul(
    flea_predictor_t *pr,
    const flea_rom_t *rom,
    uint8_t c0,       /* partial byte with leading sentinel 1 (1..255) */
    uint8_t bit_pos,  /* 0..7 (MSB first) */
    flea_bit_step_t *step
) {
    uint32_t m;
    for (m = 0u; m < FLEA_N_MODELS; ++m) {
        step->ptrs[m] = NULL;
        step->logits[m] = 0;
        step->active[m] = 0u;
    }

    /* M0: Order-0 (always active) */
    step->ptrs[0] = &pr->o0[c0];
    step->active[0] = 1u;

    /* Contiguous N-grams M1..M5 */
    if (pr->arm_flags & FLEA_ARM_CONTIG) {
        uint32_t b1 = pr->hist[0], b2 = pr->hist[1], b3 = pr->hist[2];
        uint32_t b4 = pr->hist[3], b5 = pr->hist[4], b6 = pr->hist[5];

        step->ptrs[1] = &pr->o1[(b1 << 8) | c0];
        step->active[1] = 1u;

        uint32_t h2 = flea_mix_h(flea_mix_h(b2, b1), c0);
        step->ptrs[2] = &pr->o2[h2 & FLEA_MASK_HASH];
        step->active[2] = 1u;

        uint32_t h3 = flea_mix_h(flea_mix_h(flea_mix_h(b3, b2), b1), c0);
        step->ptrs[3] = &pr->o3[h3 & FLEA_MASK_HASH];
        step->active[3] = 1u;

        uint32_t h4 = flea_mix_h(flea_mix_h(flea_mix_h(flea_mix_h(b4, b3), b2), b1), c0);
        step->ptrs[4] = &pr->o4[h4 & FLEA_MASK_HASH];
        step->active[4] = 1u;

        uint32_t h6 = flea_mix_h(flea_mix_h(h4, b5), b6);
        step->ptrs[5] = &pr->o6[h6 & FLEA_MASK_HASH];
        step->active[5] = 1u;
    }

    /* M85 {1, 3, 5, 12} Golomb Gapped Planks + Word-Boundary Plank M6..M9 */
    if (pr->arm_flags & FLEA_ARM_PLANKS) {
        uint32_t b1 = pr->hist[0], b3 = pr->hist[2], b5 = pr->hist[4], b12 = pr->hist[11];

        uint32_t hp13 = flea_mix_h(flea_mix_h(b3, b1), c0);
        step->ptrs[6] = &pr->p13[hp13 & FLEA_MASK_HASH];
        step->active[6] = 1u;

        uint32_t hp15 = flea_mix_h(flea_mix_h(b5, b1), c0);
        step->ptrs[7] = &pr->p15[hp15 & FLEA_MASK_HASH];
        step->active[7] = 1u;

        uint32_t hp3512 = flea_mix_h(flea_mix_h(flea_mix_h(b12, b5), b3), c0);
        step->ptrs[8] = &pr->p3512[hp3512 & FLEA_MASK_HASH];
        step->active[8] = 1u;

        uint32_t hpw = flea_mix_h(flea_mix_h(flea_mix_h(pr->last_sep, pr->word_len), b1), c0);
        step->ptrs[9] = &pr->pword[hpw & FLEA_MASK_HASH];
        step->active[9] = 1u;
    }

    /* L1/L2 Match predictor M10 (only active while prefix of match_pred_byte still matches c0!) */
    if ((pr->arm_flags & FLEA_ARM_L1MATCH) && pr->match_active) {
        uint8_t prefix_ok = 1u;
        if (bit_pos > 0u) {
            uint8_t expected_prefix = (uint8_t)((1u << bit_pos) | (pr->match_pred_byte >> (8u - bit_pos)));
            if (expected_prefix != c0) prefix_ok = 0u;
        }
        if (prefix_ok) {
            uint8_t pred_bit = (uint8_t)((pr->match_pred_byte >> (7u - bit_pos)) & 1u);
            uint8_t lb = (pr->match_len >= 16u) ? 3u : ((pr->match_len >= 8u) ? 2u : ((pr->match_len >= 5u) ? 1u : 0u));
            uint32_t idx = ((uint32_t)pred_bit << 5) | ((uint32_t)lb << 3) | (uint32_t)bit_pos;
            step->ptrs[10] = &pr->match_st[idx & 0xFFu];
            step->active[10] = 1u;
        }
    }

    /* Pure Order-0 Toggle-OFF fast path */
    if (pr->arm_flags == 0u) {
        step->p_mix = step->ptrs[0]->p;
        step->belnap_op = FLEA_OP_ROLL;
        step->mix_ctx = 0u;
        return;
    }

    /* Stretch each active model into Q8 logit via 256-entry ROM */
    uint8_t bclass = (pr->hist[0] < 64u) ? 0u : ((pr->hist[0] < 96u) ? 1u : 2u);
    step->mix_ctx = (uint8_t)((bclass << 3) | (bit_pos & 7u));

    int32_t sum_local = 0;
    int32_t sum_long = 0;
    for (m = 0u; m < FLEA_N_MODELS; ++m) {
        if (step->active[m]) {
            uint8_t pq8 = (uint8_t)(step->ptrs[m]->p >> 4);
            int16_t lx = rom->stretch_lut[pq8];
            step->logits[m] = lx;
            int32_t contrib = flea_csd_scale_zeromul((int32_t)lx, pr->w_int[step->mix_ctx][m]);
            if (m <= 5u) sum_local += contrib;
            else         sum_long  += contrib;
        }
    }

    /* 2-bit Belnap Visor over (local_confident, long_conflict_or_nogood) in Q8 logit scale */
    int32_t abs_loc  = (sum_local < 0) ? -sum_local : sum_local;
    int32_t abs_long = (sum_long < 0)  ? -sum_long  : sum_long;
    uint8_t in_known = (uint8_t)(abs_loc >= 320);
    uint8_t conflict = (uint8_t)(abs_long >= 192 && ((sum_local ^ sum_long) < 0));
    flea_visor_out_t v = flea_belnap_visor_comb(
        (uint8_t)((pr->arm_flags & FLEA_ARM_BELNAP) ? 1u : 0u),
        in_known,
        conflict,
        0u,
        0u
    );
    step->belnap_op = v.opcode;

    int32_t total_logit = sum_local + sum_long;
    if (pr->arm_flags & FLEA_ARM_BELNAP) {
        if (v.opcode == FLEA_OP_POP_NUL) {
            /* Conflict seam between local N-gram and long-range Plank/Match: dampen by 12.5% */
            total_logit -= (total_logit >> 3);
            pr->belnap_pop_nul_cnt++;
        } else if (v.opcode == FLEA_OP_BLIND_PROBE) {
            pr->belnap_blind_probe_cnt++;
        } else if (v.opcode == FLEA_OP_BOUNCE) {
            pr->belnap_bounce_cnt++;
        } else {
            pr->belnap_roll_cnt++;
        }
    }

    /* Direct Q8 -> squash_lut[512] mapping (index = (total_logit >> 3) + 256, 1:1 with float ref!) */
    int32_t sq_idx = (total_logit >> 3) + 256;
    if (sq_idx < 0) sq_idx = 0;
    if (sq_idx > 511) sq_idx = 511;
    step->p_mix = rom->squash_lut[sq_idx];
}

static inline void flea_update_bit_zeromul(flea_predictor_t *pr, const flea_bit_step_t *step, uint8_t bit) {
    uint8_t boost = (uint8_t)((pr->arm_flags & FLEA_ARM_BELNAP) && (step->belnap_op == FLEA_OP_BLIND_PROBE));
    uint32_t m;
    for (m = 0u; m < FLEA_N_MODELS; ++m) {
        if (step->active[m]) {
            flea_bitstate_update(step->ptrs[m], bit, boost);
        }
    }

    if (pr->arm_flags != 0u) {
        /* Zero-multiplier unsigned-magnitude power-of-two gradient update in Q8 (256 = 1.0) */
        int32_t err = (bit ? 4096 : 0) - (int32_t)step->p_mix;
        int32_t abs_err = (err < 0) ? -err : err;
        if (abs_err >= 64) {
            uint8_t sh = flea_err_to_shift(abs_err);
            for (m = 0u; m < FLEA_N_MODELS; ++m) {
                if (step->active[m]) {
                    int32_t lx = (int32_t)step->logits[m];
                    uint32_t alx = (lx < 0) ? (uint32_t)(-lx) : (uint32_t)lx;
                    int32_t mag = (int32_t)(alx >> sh);
                    if (mag > 0) {
                        int32_t dw = ((err < 0) ^ (lx < 0)) ? -mag : mag;
                        int32_t nw = (int32_t)pr->w_int[step->mix_ctx][m] + dw;
                        if (nw < -256) nw = -256;
                        if (nw > 640)  nw = 640;
                        pr->w_int[step->mix_ctx][m] = (int16_t)nw;
                    }
                }
            }
        }
    }
    pr->total_bits++;
}

#endif /* FLEA_BYTE_PREDICTOR_H */
