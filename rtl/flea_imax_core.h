/*
 * flea_imax_core.h — Miniature Flea IMAX Bit-Exact Cycle-Accurate C99 RTL Model
 *
 * Pure ISO C99, zero external dependencies, zero floating-point, zero hardware multipliers.
 * Models exact registers, bit-widths, combinational paths, and synchronous clock edges of:
 *   1) hadamard16_downcast   : 16-channel int8 S_jungle 1-bit Hadamard matched filter (XOR/add only)
 *   2) l1_nogood_ring16      : 16-slot hardware ring buffer + deterministic L2 eviction wire
 *   3) belnap_visor          : 2-bit Belnap opcode (POP_NUL/ROLL/BOUNCE/BLIND_PROBE) + 1-bit polarity + Toggle-OFF=0
 *   4) plank_tap_1_3_5_12    : 12-stage Golomb dilated shift register {1, 3, 5, 12} + SeamPlank cast
 *   5) counterflow_bypass_d2 : 1-cycle synced backward "NOT-THE-ANSWER" baton wire (Delta >= h_detect + 1)
 *
 * Licensed under Apache-2.0. certifies_zero_unknowns = false.
 */
#ifndef FLEA_IMAX_CORE_H
#define FLEA_IMAX_CORE_H

#include <stdint.h>
#include <stddef.h>

/* 2-bit Belnap opcodes */
#define FLEA_OP_POP_NUL     0u  /* (1,1) BOTH: contradiction seam -> fail-closed null */
#define FLEA_OP_ROLL        1u  /* (1,0) TRUE: known safe interior -> transparent roll */
#define FLEA_OP_BOUNCE      2u  /* (0,1) FALSE: hard nogood wall -> reject / skip forward */
#define FLEA_OP_BLIND_PROBE 3u  /* (0,0) NEITHER: foveal blind spot -> 1-bit dart / frontier */

/*
 * Exact 16x16 Sylvester Hadamard sign bitmask (bit j of row r is 1 => -1, 0 => +1).
 * Notice: parity(r & j) gives exact H16[r][j] = (-1)^(popcount(r & j)) with ZERO ROM needed!
 */
static inline uint8_t flea_h16_sign_neg(uint8_t row, uint8_t col) {
    uint8_t x = (uint8_t)((row & 0x0Fu) & (col & 0x0Fu));
    x ^= (uint8_t)(x >> 2);
    x ^= (uint8_t)(x >> 1);
    return (uint8_t)(x & 1u); /* 0 => +1, 1 => -1 */
}

/*
 * Module 1: 1-cycle multiplier-free Hadamard-16 downcast matched filter.
 * Exact range: 16 * [-128, 127] = [-2048, +2032] -> fits cleanly in signed 12-bit (int16_t).
 */
static inline int16_t flea_hadamard16_dot(const int8_t s_jungle[16], uint8_t slot) {
    int16_t acc = 0;
    uint8_t j;
    for (j = 0u; j < 16u; ++j) {
        int16_t v = (int16_t)s_jungle[j];
        if (flea_h16_sign_neg(slot, j)) {
            acc = (int16_t)(acc - v);
        } else {
            acc = (int16_t)(acc + v);
        }
    }
    return acc;
}

/*
 * Module 1B: Bit-exact 16-channel superposed S_jungle encoder (int8 fixed-point, constant energy).
 * bits_mask: bit s == 1 => +1, bit s == 0 => -1 for slot s in 0..15.
 * Each output coordinate j in 0..15 is sum_s H16[s,j]*bit[s] * 4 -> exact int8 in [-64, +64].
 */
static inline void flea_hadamard16_encode(uint16_t bits_mask, int8_t out_jungle[16]) {
    uint8_t j, s;
    for (j = 0u; j < 16u; ++j) {
        int16_t sum = 0;
        for (s = 0u; s < 16u; ++s) {
            uint8_t b_neg = (uint8_t)(((bits_mask >> s) & 1u) ^ 1u); /* bit=1 -> +1 (0), bit=0 -> -1 (1) */
            uint8_t prod_neg = (uint8_t)(b_neg ^ flea_h16_sign_neg(s, j));
            sum = prod_neg ? (int16_t)(sum - 4) : (int16_t)(sum + 4);
        }
        out_jungle[j] = (int8_t)sum;
    }
}

/* Module 2: Combinational 2-bit Belnap visor + 1-bit Yamauchi polarity + Toggle-OFF=0 */
typedef struct {
    uint8_t opcode;            /* 2-bit: 00=POP_NUL, 01=ROLL, 10=BOUNCE, 11=BLIND_PROBE */
    uint8_t skip_forward_pass; /* 1-bit: pre-connection "NOT-THE-ANSWER" skip signal */
    uint8_t seek_frontier;     /* 1-bit: active under Polarity 1 when (0,0) or (1,1) */
} flea_visor_out_t;

static inline flea_visor_out_t flea_belnap_visor_comb(
    uint8_t enable,
    uint8_t in_known,
    uint8_t hits_nogood_l1,
    uint8_t hits_nogood_l2,
    uint8_t polarity_inv
) {
    flea_visor_out_t out;
    uint8_t k = (uint8_t)(in_known ? 1u : 0u);
    uint8_t n = (uint8_t)((hits_nogood_l1 || hits_nogood_l2) ? 1u : 0u);

    /* Exact Toggle-OFF = 0 hardware bypass */
    if (!enable) {
        out.opcode = FLEA_OP_ROLL;
        out.skip_forward_pass = 0u;
        out.seek_frontier = 0u;
        return out;
    }

    if (k && !n) {
        out.opcode = FLEA_OP_ROLL;
    } else if (!k && n) {
        out.opcode = FLEA_OP_BOUNCE;
    } else if (k && n) {
        out.opcode = FLEA_OP_POP_NUL;
    } else {
        out.opcode = FLEA_OP_BLIND_PROBE;
    }

    if (!polarity_inv) {
        /* Polarity 0 (Target Sprinter): skip hard nogoods (0,1) and contradictions (1,1) */
        out.skip_forward_pass = (uint8_t)((out.opcode == FLEA_OP_BOUNCE) || (out.opcode == FLEA_OP_POP_NUL));
        out.seek_frontier = 0u;
    } else {
        /* Polarity 1 (Inverted Frontier Hunter): skip BOTH known safe (1,0) AND nogoods (0,1)! */
        out.skip_forward_pass = (uint8_t)((out.opcode == FLEA_OP_ROLL) || (out.opcode == FLEA_OP_BOUNCE));
        out.seek_frontier = (uint8_t)((out.opcode == FLEA_OP_BLIND_PROBE) || (out.opcode == FLEA_OP_POP_NUL));
    }
    return out;
}

/* Full synchronous state of Miniature Flea IMAX tile */
typedef struct {
    /* L1 16-slot Hadamard nogood ring buffer */
    uint16_t l1_tag[16];     /* 16 x 16b = 256 flip-flops */
    uint16_t l1_valid_mask;  /* 16 flip-flops */
    uint8_t  ring_ptr;       /* 4 flip-flops (0..15) */

    /* Last-cycle L2 eviction bus */
    uint8_t  evict_valid;    /* 1 flip-flop */
    uint16_t evict_tag;      /* 16 flip-flops */

    /* M85 {1, 3, 5, 12} Golomb dilated shift register (12 x 16b tags + 12 valid bits) */
    uint16_t plank_sr_tag[12];
    uint16_t plank_sr_valid; /* bits 0..11 */
    uint8_t  seam_plank_cast;/* 1 flip-flop: fires on Step+1 surviving tap hitting adjacent nogood */

    /* Delta=2 1-cycle synced counter-flow backward baton latch */
    uint8_t  cf_sync_valid;  /* 1 flip-flop */
    uint16_t cf_sync_tag;    /* 16 flip-flops */
    uint8_t  cf_deliver_valid; /* 1 flip-flop (output to trailing runner) */
    uint16_t cf_deliver_tag;   /* 16 flip-flops */

    uint32_t cycle_count;
} flea_imax_state_t;

typedef struct {
    uint8_t  enable;
    uint8_t  write_l1_en;
    uint16_t write_l1_tag;
    uint8_t  plank_in_valid;
    uint16_t plank_in_tag;
    uint8_t  adj_nogood_hit; /* Step+1 probe adjacent-nogood trigger */
    uint8_t  lead_dead_pop;  /* Lead runner hit dead end this cycle */
    uint16_t lead_dead_tag;
} flea_imax_inputs_t;

typedef struct {
    uint8_t  tap1_valid, tap3_valid, tap5_valid, tap12_valid;
    uint16_t tap1_tag, tap3_tag, tap5_tag, tap12_tag;
    uint8_t  seam_plank_cast;
    uint8_t  cf_deliver_valid;
    uint16_t cf_deliver_tag;
    uint8_t  evict_valid;
    uint16_t evict_tag;
} flea_imax_outputs_t;

static inline void flea_imax_reset(flea_imax_state_t *st) {
    uint8_t i;
    for (i = 0u; i < 16u; ++i) st->l1_tag[i] = 0u;
    st->l1_valid_mask = 0u;
    st->ring_ptr = 0u;
    st->evict_valid = 0u;
    st->evict_tag = 0u;
    for (i = 0u; i < 12u; ++i) st->plank_sr_tag[i] = 0u;
    st->plank_sr_valid = 0u;
    st->seam_plank_cast = 0u;
    st->cf_sync_valid = 0u;
    st->cf_sync_tag = 0u;
    st->cf_deliver_valid = 0u;
    st->cf_deliver_tag = 0u;
    st->cycle_count = 0u;
}

/* Rising clock edge: exact non-blocking (Verilog <=) register update */
static inline flea_imax_outputs_t flea_imax_tick(flea_imax_state_t *st, const flea_imax_inputs_t *in) {
    flea_imax_state_t nxt = *st;
    flea_imax_outputs_t out;
    uint8_t i;

    nxt.cycle_count = st->cycle_count + 1u;

    if (!in->enable) {
        /* Toggle-OFF = 0: freeze all state, zero all control outputs */
        out.tap1_valid = out.tap3_valid = out.tap5_valid = out.tap12_valid = 0u;
        out.tap1_tag = out.tap3_tag = out.tap5_tag = out.tap12_tag = 0u;
        out.seam_plank_cast = 0u;
        out.cf_deliver_valid = 0u;
        out.cf_deliver_tag = 0u;
        out.evict_valid = 0u;
        out.evict_tag = 0u;
        return out;
    }

    /* 1) L1 16-slot ring write + deterministic L2 eviction */
    nxt.evict_valid = 0u;
    nxt.evict_tag = 0u;
    if (in->write_l1_en) {
        uint8_t dup = 0u;
        for (i = 0u; i < 16u; ++i) {
            if (((st->l1_valid_mask >> i) & 1u) && (st->l1_tag[i] == in->write_l1_tag)) {
                dup = 1u;
                break;
            }
        }
        if (!dup) {
            uint8_t p = st->ring_ptr & 0x0Fu;
            if ((st->l1_valid_mask >> p) & 1u) {
                nxt.evict_valid = 1u;
                nxt.evict_tag = st->l1_tag[p];
            }
            nxt.l1_tag[p] = in->write_l1_tag;
            nxt.l1_valid_mask = (uint16_t)(st->l1_valid_mask | (uint16_t)(1u << p));
            nxt.ring_ptr = (uint8_t)((p + 1u) & 0x0Fu);
        }
    }

    /* 2) {1, 3, 5, 12} Golomb dilated shift register + SeamPlank cast */
    for (i = 11u; i > 0u; --i) {
        nxt.plank_sr_tag[i] = st->plank_sr_tag[i - 1u];
    }
    nxt.plank_sr_tag[0] = in->plank_in_valid ? in->plank_in_tag : 0u;
    nxt.plank_sr_valid = (uint16_t)(((st->plank_sr_valid << 1) | (in->plank_in_valid ? 1u : 0u)) & 0x0FFFu);
    /* SeamPlank casts when Step+1 surviving tap (sr[0] before clock edge) hits an adjacent nogood */
    nxt.seam_plank_cast = (uint8_t)((st->plank_sr_valid & 1u) && in->adj_nogood_hit);

    /* 3) Delta=2 Counter-flow backward baton (1-cycle synced latch -> deliver next cycle) */
    nxt.cf_deliver_valid = st->cf_sync_valid;
    nxt.cf_deliver_tag   = st->cf_sync_tag;
    nxt.cf_sync_valid    = in->lead_dead_pop ? 1u : 0u;
    nxt.cf_sync_tag      = in->lead_dead_pop ? in->lead_dead_tag : 0u;

    *st = nxt;

    /* Combinational wire tap readouts from registered state */
    out.tap1_valid  = (uint8_t)((st->plank_sr_valid >> 0u) & 1u);
    out.tap3_valid  = (uint8_t)((st->plank_sr_valid >> 2u) & 1u);
    out.tap5_valid  = (uint8_t)((st->plank_sr_valid >> 4u) & 1u);
    out.tap12_valid = (uint8_t)((st->plank_sr_valid >> 11u) & 1u);
    out.tap1_tag    = st->plank_sr_tag[0];
    out.tap3_tag    = st->plank_sr_tag[2];
    out.tap5_tag    = st->plank_sr_tag[4];
    out.tap12_tag   = st->plank_sr_tag[11];
    out.seam_plank_cast  = st->seam_plank_cast;
    out.cf_deliver_valid = st->cf_deliver_valid;
    out.cf_deliver_tag   = st->cf_deliver_tag;
    out.evict_valid      = st->evict_valid;
    out.evict_tag        = st->evict_tag;
    return out;
}

/* Exact flip-flop count of the Miniature Flea IMAX tile */
static inline uint32_t flea_imax_flip_flop_bits(void) {
    /* L1 tags (16*16=256) + valid(16) + ptr(4) + evict(17) + plank_sr (12*16+12=204) + seam(1) + cf(34) */
    return 256u + 16u + 4u + 17u + 204u + 1u + 34u; /* = 532 flip-flops total! */
}

#endif /* FLEA_IMAX_CORE_H */
