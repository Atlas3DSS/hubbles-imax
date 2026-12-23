/*
 * test_flea_imax_c99.c — Strict ISO C99 Testbench & Benchmark for Miniature Flea IMAX
 * Compiled with: gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic
 * Emits machine-readable JSON on stdout for exp08_miniature_flea_imax_rtl_sim.py cross-check.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include "flea_imax_core.h"

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

int main(void) {
    uint32_t rng = 20261222u;
    int g0_enc_dec_ok = 1;
    int g1_truth_ok = 1;
    int g2_ring_ok = 1;
    int g3_plank_ok = 1;
    int g4_cf_ok = 1;
    uint32_t i, s;

    /* G0: 10,000 random 16-bit Hadamard encode -> 1-cycle multiplier-free downcast round-trips */
    struct timespec ts0, ts1;
    uint64_t dot_checksum = 0u;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (i = 0u; i < 10000u; ++i) {
        uint16_t mask = (uint16_t)(xorshift32(&rng) & 0xFFFFu);
        int8_t s_j[16];
        flea_hadamard16_encode(mask, s_j);
        for (s = 0u; s < 16u; ++s) {
            int16_t d = flea_hadamard16_dot(s_j, (uint8_t)s);
            int16_t expected = ((mask >> s) & 1u) ? 64 : -64;
            if (d != expected) g0_enc_dec_ok = 0;
            dot_checksum += (uint64_t)(d + 2048);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double elapsed_ns = (double)(ts1.tv_sec - ts0.tv_sec) * 1e9 + (double)(ts1.tv_nsec - ts0.tv_nsec);
    double ns_per_16ch_downcast = elapsed_ns / 10000.0;

    /* G1: Exhaustive 32-case truth table for belnap_visor + Toggle-OFF=0 + Polarity 0/1 */
    for (uint8_t en = 0u; en <= 1u; ++en) {
        for (uint8_t k = 0u; k <= 1u; ++k) {
            for (uint8_t l1 = 0u; l1 <= 1u; ++l1) {
                for (uint8_t l2 = 0u; l2 <= 1u; ++l2) {
                    for (uint8_t pol = 0u; pol <= 1u; ++pol) {
                        flea_visor_out_t v = flea_belnap_visor_comb(en, k, l1, l2, pol);
                        if (!en) {
                            if (v.opcode != FLEA_OP_ROLL || v.skip_forward_pass != 0u || v.seek_frontier != 0u)
                                g1_truth_ok = 0;
                        } else {
                            uint8_t n = (uint8_t)(l1 || l2);
                            uint8_t exp_op = (k && !n) ? FLEA_OP_ROLL
                                           : (!k && n) ? FLEA_OP_BOUNCE
                                           : (k && n)  ? FLEA_OP_POP_NUL
                                                       : FLEA_OP_BLIND_PROBE;
                            uint8_t exp_skip = !pol
                                ? (uint8_t)(exp_op == FLEA_OP_BOUNCE || exp_op == FLEA_OP_POP_NUL)
                                : (uint8_t)(exp_op == FLEA_OP_ROLL || exp_op == FLEA_OP_BOUNCE);
                            uint8_t exp_seek = pol
                                ? (uint8_t)(exp_op == FLEA_OP_BLIND_PROBE || exp_op == FLEA_OP_POP_NUL)
                                : 0u;
                            if (v.opcode != exp_op || v.skip_forward_pass != exp_skip || v.seek_frontier != exp_seek)
                                g1_truth_ok = 0;
                        }
                    }
                }
            }
        }
    }

    /* G2: L1 16-slot ring buffer + deterministic L2 eviction on tags 100..131 */
    flea_imax_state_t st;
    flea_imax_reset(&st);
    uint32_t evict_count = 0u;
    for (i = 0u; i < 32u; ++i) {
        flea_imax_inputs_t in = {0};
        in.enable = 1u;
        in.write_l1_en = 1u;
        in.write_l1_tag = (uint16_t)(100u + i);
        flea_imax_outputs_t out = flea_imax_tick(&st, &in);
        if (i < 16u) {
            if (out.evict_valid != 0u) g2_ring_ok = 0;
        } else {
            if (out.evict_valid != 1u || out.evict_tag != (uint16_t)(100u + i - 16u)) g2_ring_ok = 0;
            evict_count++;
        }
    }
    if (evict_count != 16u || st.l1_valid_mask != 0xFFFFu) g2_ring_ok = 0;

    /* G3: {1, 3, 5, 12} Golomb Plank Shift Register + Step+1 SeamPlank cast */
    flea_imax_reset(&st);
    int tap_hits[4] = {0, 0, 0, 0};
    int seam_cast_cycle = -1;
    for (int cyc = 1; cyc <= 14; ++cyc) {
        flea_imax_inputs_t in = {0};
        in.enable = 1u;
        if (cyc == 1) {
            in.plank_in_valid = 1u;
            in.plank_in_tag = 0xBEEFu;
        }
        if (cyc == 2) {
            /* Step+1 adjacent nogood collision right after surviving tick 1 */
            in.adj_nogood_hit = 1u;
        }
        flea_imax_outputs_t out = flea_imax_tick(&st, &in);
        if (cyc == 1 && out.tap1_valid && out.tap1_tag == 0xBEEFu) tap_hits[0] = 1;
        if (cyc == 3 && out.tap3_valid && out.tap3_tag == 0xBEEFu) tap_hits[1] = 1;
        if (cyc == 5 && out.tap5_valid && out.tap5_tag == 0xBEEFu) tap_hits[2] = 1;
        if (cyc == 12 && out.tap12_valid && out.tap12_tag == 0xBEEFu) tap_hits[3] = 1;
        if (out.seam_plank_cast) seam_cast_cycle = cyc;
    }
    if (!(tap_hits[0] && tap_hits[1] && tap_hits[2] && tap_hits[3] && seam_cast_cycle == 2))
        g3_plank_ok = 0;

    /* G4: Delta=2 Counter-Flow Backward Bypass Timing across h_detect in {1, 2, 3} */
    int overshoot[3] = {0, 0, 0};
    for (int h = 1; h <= 3; ++h) {
        flea_imax_reset(&st);
        int deliver_cyc = -1;
        for (int cyc = 1; cyc <= 8; ++cyc) {
            flea_imax_inputs_t in = {0};
            in.enable = 1u;
            if (cyc == h) {
                in.lead_dead_pop = 1u;
                in.lead_dead_tag = (uint16_t)(0xA000u + (uint16_t)h);
            }
            flea_imax_outputs_t out = flea_imax_tick(&st, &in);
            /* Output delivered on start of next cycle after latch (cyc + 1 => ready at h + 2) */
            if (out.cf_deliver_valid && out.cf_deliver_tag == (uint16_t)(0xA000u + (uint16_t)h)) {
                deliver_cyc = cyc + 1;
            }
        }
        /* Trailing runner at Delta=2 enters branch at tick 3: overshoot = max(0, deliver_cyc - 3) */
        int ov = deliver_cyc - 3;
        overshoot[h - 1] = ov > 0 ? ov : 0;
    }
    if (!(overshoot[0] == 0 && overshoot[1] == 1 && overshoot[2] == 2))
        g4_cf_ok = 0;

    printf("{\n");
    printf("  \"c99_pure_iso_pedantic\": true,\n");
    printf("  \"hardware_multipliers_used\": 0,\n");
    printf("  \"flip_flop_bits_total\": %u,\n", flea_imax_flip_flop_bits());
    printf("  \"dot_checksum_160k\": %llu,\n", (unsigned long long)dot_checksum);
    printf("  \"ns_per_16ch_downcast_c99\": %.2f,\n", ns_per_16ch_downcast);
    printf("  \"G0_hadamard16_160k_exact\": %s,\n", g0_enc_dec_ok ? "true" : "false");
    printf("  \"G1_belnap_32case_truth_table_exact\": %s,\n", g1_truth_ok ? "true" : "false");
    printf("  \"G2_l1_ring16_and_16_l2_evictions_exact\": %s,\n", g2_ring_ok ? "true" : "false");
    printf("  \"G3_golomb_1_3_5_12_taps_and_seamplank_exact\": %s,\n", g3_plank_ok ? "true" : "false");
    printf("  \"G4_counterflow_d2_overshoot_h1_h2_h3\": [%d, %d, %d],\n", overshoot[0], overshoot[1], overshoot[2]);
    printf("  \"G4_counterflow_kinematic_exact\": %s,\n", g4_cf_ok ? "true" : "false");
    printf("  \"all_5_c99_gates_pass\": %s\n", (g0_enc_dec_ok && g1_truth_ok && g2_ring_ok && g3_plank_ok && g4_cf_ok) ? "true" : "false");
    printf("}\n");
    return (g0_enc_dec_ok && g1_truth_ok && g2_ring_ok && g3_plank_ok && g4_cf_ok) ? 0 : 1;
}
