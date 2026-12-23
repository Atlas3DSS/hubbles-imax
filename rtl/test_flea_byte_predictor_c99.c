/*
 * test_flea_byte_predictor_c99.c — Zero-Multiplier Codec Runner, Ablation Suite & Float Control (S=0)
 *
 * Compiled with: gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -lm
 *   NOTE: `-lm` is used ONLY during one-time ROM initialization (stretch/squash/score LUTs) and in
 *   the honest A5 floating-point reference control (`run_float_mixer_control`). The actual A0..A4
 *   encode/decode functions (`flea_encode_arm`, `flea_decode_arm`) contain ZERO floating-point ops,
 *   ZERO hardware multiplies, and ZERO hardware divides — audited directly via `objdump -d`!
 *
 * Usage:
 *   ./test_flea_byte_predictor_c99 --synth <n_bytes>
 *   ./test_flea_byte_predictor_c99 --file <path> <max_bytes>
 *
 * Licensed under Apache-2.0. certifies_zero_unknowns = false.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "flea_byte_predictor.h"

/* One-time ROM builder (outside codec hot path) */
static void build_rom(flea_rom_t *rom) {
    for (int i = 0; i < 256; ++i) {
        double p = ((double)i + 0.5) / 256.0;
        double lx = log(p / (1.0 - p)) * 256.0;
        if (lx < -1536.0) lx = -1536.0;
        if (lx > 1536.0)  lx = 1536.0;
        rom->stretch_lut[i] = (int16_t)llround(lx);
    }
    for (int i = 0; i < 512; ++i) {
        /* Input index corresponds to logit_q8 = (i - 256) * 8 -> real logit = (i - 256) / 32.0 */
        double x = ((double)(i - 256)) / 32.0;
        double p = 1.0 / (1.0 + exp(-x));
        int pq12 = (int)llround(p * 4096.0);
        if (pq12 < 8) pq12 = 8;
        if (pq12 > 4087) pq12 = 4087;
        rom->squash_lut[i] = (uint16_t)pq12;
    }
    /* RLPS_LUT built with pure repeated addition (zero multiply) */
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint32_t step = r << 11; /* r * 2^11 */
        uint32_t acc = 0u;
        for (uint32_t p = 0u; p < 64u; ++p) {
            uint32_t val = acc >> 7; /* (r * 2^11 * p) / 128 */
            if (val > 65535u) val = 65535u;
            rom->rlps_lut[r][p] = (uint16_t)val;
            acc += step;
        }
    }
    for (int i = 0; i < 4096; ++i) {
        double p = (i < 1 ? 1.0 : (double)i) / 4096.0;
        rom->neglog2_q16[i] = (int32_t)llround(-log2(p) * 65536.0);
    }
}

/*
 * STRICT ZERO-MULTIPLIER ENCODE FUNCTION (noinline so objdump can audit its machine code!)
 */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static size_t flea_encode_arm(
    const flea_rom_t *rom,
    uint32_t arm_flags,
    const uint8_t *in_buf,
    uint32_t n_bytes,
    uint8_t *out_buf,
    size_t out_cap,
    uint64_t *out_l1_hits,
    uint64_t *out_l2_hits,
    uint64_t *out_hadamard_bounces,
    uint64_t *out_pop_nul,
    uint64_t *out_blind_probe
) {
    flea_predictor_t pr;
    flea_ac_t ac;
    if (!flea_predictor_alloc(&pr, arm_flags)) return 0u;
    flea_ac_enc_init(&ac, out_buf, out_cap);

    for (uint32_t i = 0u; i < n_bytes; ++i) {
        flea_begin_byte(&pr, in_buf, i);
        uint8_t byte_val = in_buf[i];
        uint8_t c0 = 1u;
        for (uint8_t bp = 0u; bp < 8u; ++bp) {
            flea_bit_step_t step;
            uint8_t bit = (uint8_t)((byte_val >> (7u - bp)) & 1u);
            flea_predict_bit_zeromul(&pr, rom, c0, bp, &step);
            flea_ac_encode_bit(&ac, rom, step.p_mix, bit);
            flea_update_bit_zeromul(&pr, &step, bit);
            c0 = (uint8_t)((c0 << 1) | bit);
        }
        flea_end_byte(&pr, byte_val, i);
    }

    size_t comp_len = flea_ac_enc_finish(&ac);
    if (out_l1_hits) *out_l1_hits = pr.l1_ring.l1_hits;
    if (out_l2_hits) *out_l2_hits = pr.l1_ring.l2_hits;
    if (out_hadamard_bounces) *out_hadamard_bounces = pr.l1_ring.hadamard_bounces;
    if (out_pop_nul) *out_pop_nul = pr.belnap_pop_nul_cnt;
    if (out_blind_probe) *out_blind_probe = pr.belnap_blind_probe_cnt;
    flea_predictor_free(&pr);
    return comp_len;
}

/*
 * STRICT ZERO-MULTIPLIER DECODE FUNCTION (noinline so objdump can audit its machine code!)
 */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static int flea_decode_arm(
    const flea_rom_t *rom,
    uint32_t arm_flags,
    uint8_t *comp_buf,
    size_t comp_len,
    uint8_t *dec_buf,
    uint32_t n_bytes
) {
    flea_predictor_t pr;
    flea_ac_t ac;
    if (!flea_predictor_alloc(&pr, arm_flags)) return 0;
    flea_ac_dec_init(&ac, comp_buf, comp_len);

    for (uint32_t i = 0u; i < n_bytes; ++i) {
        flea_begin_byte(&pr, dec_buf, i);
        uint8_t c0 = 1u;
        for (uint8_t bp = 0u; bp < 8u; ++bp) {
            flea_bit_step_t step;
            flea_predict_bit_zeromul(&pr, rom, c0, bp, &step);
            uint8_t bit = flea_ac_decode_bit(&ac, rom, step.p_mix);
            flea_update_bit_zeromul(&pr, &step, bit);
            c0 = (uint8_t)((c0 << 1) | bit);
        }
        dec_buf[i] = c0;
        flea_end_byte(&pr, c0, i);
    }

    flea_predictor_free(&pr);
    return 1;
}

/*
 * HONEST MULTIPLIER CONTROL (A5): exact same 11 models, but real floating-point logistic mixer
 * using hardware FMUL/FADD. Directly measures the S=0 gap vs zero-multiplier CSD shift mixing!
 */
static double run_float_mixer_control(const flea_rom_t *rom, const uint8_t *in_buf, uint32_t n_bytes, double *out_ms) {
    flea_predictor_t pr;
    double wf[FLEA_N_MIX_CTX][FLEA_N_MODELS];
    if (!flea_predictor_alloc(&pr, FLEA_ARM_CONTIG | FLEA_ARM_PLANKS | FLEA_ARM_L1MATCH | FLEA_ARM_BELNAP)) return 99.0;
    for (uint32_t c = 0u; c < FLEA_N_MIX_CTX; ++c) {
        for (uint32_t m = 0u; m < FLEA_N_MODELS; ++m) {
            wf[c][m] = (double)pr.w_int[c][m] / 256.0;
        }
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double total_bits = 0.0;

    for (uint32_t i = 0u; i < n_bytes; ++i) {
        flea_begin_byte(&pr, in_buf, i);
        uint8_t byte_val = in_buf[i];
        uint8_t c0 = 1u;
        for (uint8_t bp = 0u; bp < 8u; ++bp) {
            flea_bit_step_t step;
            uint8_t bit = (uint8_t)((byte_val >> (7u - bp)) & 1u);
            flea_predict_bit_zeromul(&pr, rom, c0, bp, &step);

            /* Override mixer with exact floating-point dot product + SGD logistic update */
            double logit = 0.0;
            for (uint32_t m = 0u; m < FLEA_N_MODELS; ++m) {
                if (step.active[m]) {
                    double xm = (double)step.logits[m] / 256.0;
                    logit += wf[step.mix_ctx][m] * xm;
                }
            }
            double p = 1.0 / (1.0 + exp(-logit));
            if (p < 1e-4) p = 1e-4;
            if (p > 1.0 - 1e-4) p = 1.0 - 1e-4;
            total_bits += -log2(bit ? p : (1.0 - p));

            double err = (bit ? 1.0 : 0.0) - p;
            for (uint32_t m = 0u; m < FLEA_N_MODELS; ++m) {
                if (step.active[m]) {
                    double xm = (double)step.logits[m] / 256.0;
                    wf[step.mix_ctx][m] += 0.012 * err * xm;
                    if (wf[step.mix_ctx][m] < -1.0) wf[step.mix_ctx][m] = -1.0;
                    if (wf[step.mix_ctx][m] >  2.5) wf[step.mix_ctx][m] =  2.5;
                    flea_bitstate_update(step.ptrs[m], bit, 0u);
                }
            }
            c0 = (uint8_t)((c0 << 1) | bit);
        }
        flea_end_byte(&pr, byte_val, i);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    *out_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1e3) + ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);
    flea_predictor_free(&pr);
    return total_bits / (double)n_bytes;
}

/* Deterministic structured XML-wiki + code + incompressible-noise synthetic generator */
static void generate_deterministic_corpus(uint8_t *buf, uint32_t n_bytes, uint32_t *out_noise_start) {
    static const char *titles[8] = {
        "Holographic_subspace", "Golomb_ruler_1_3_5_12", "Belnap_four_valued_logic",
        "Sakamoto_tetrahedron", "Minimum_description_length", "Frangible_cubemap_atlas",
        "Arithmetic_coding_Q_coder", "Counterflow_relay_search"
    };
    static const char *clauses[8] = {
        "projects orthogonal keys inside S_jungle without leaking through RMSNorm. ",
        "samples non-contiguous lags at steps 1, 3, 5, and 12 with zero multipliers. ",
        "halts fail-closed on (1,1) OP_POP_NUL contradiction seams between charts. ",
        "prebakes a 2-bit cell mask over a coarse LUT to isolate gradient cusps. ",
        "accepts a fracture strictly when bit savings exceed structural sidecar cost. ",
        "spills evicted 16-slot L1 ring entries into L2 monotonic nogood slabs. ",
        "encodes symbols via lookup-table shift renormalization with exact bijection. ",
        "passes dead residuals backward as NOT-THE-ANSWER batons across runners. "
    };

    uint32_t rng = 20261222u;
    uint32_t pos = 0u;
    uint32_t structured_end = (n_bytes * 7u) / 8u; /* 87.5% structured XML+prose, 12.5% pure PRNG noise wall */
    uint32_t page_id = 1000u;

    while (pos < structured_end) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        uint32_t t = rng & 7u;
        uint32_t c1 = (rng >> 3) & 7u;
        uint32_t c2 = (rng >> 6) & 7u;
        uint32_t c3 = (rng >> 9) & 7u;
        char tmp[512];
        int len = snprintf(
            tmp, sizeof(tmp),
            "<page><title>%s_%u</title><id>%u</id><text>[[%s]] %s%sSee also [[%s]]: %s</text></page>\n",
            titles[t], page_id & 31u, page_id, titles[t], clauses[c1], clauses[c2], titles[(t + 3u) & 7u], clauses[c3]
        );
        page_id++;
        for (int k = 0; k < len && pos < structured_end; ++k) {
            buf[pos++] = (uint8_t)tmp[k];
        }
    }
    *out_noise_start = pos;
    while (pos < n_bytes) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        buf[pos++] = (uint8_t)(rng & 0xFFu);
    }
}

static uint64_t fnv1a_64(const uint8_t *buf, uint32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    static flea_rom_t rom;
    build_rom(&rom);

    uint8_t *in_buf = NULL;
    uint32_t n_bytes = 0u;
    uint32_t noise_start = 0u;
    int is_synth = 0;

    if (argc >= 3 && strcmp(argv[1], "--synth") == 0) {
        is_synth = 1;
        n_bytes = (uint32_t)strtoul(argv[2], NULL, 10);
        in_buf = (uint8_t *)malloc(n_bytes);
        if (!in_buf) return 2;
        generate_deterministic_corpus(in_buf, n_bytes, &noise_start);
    } else if (argc >= 4 && strcmp(argv[1], "--file") == 0) {
        FILE *f = fopen(argv[2], "rb");
        if (!f) { fprintf(stderr, "Cannot open input file\n"); return 2; }
        uint32_t req = (uint32_t)strtoul(argv[3], NULL, 10);
        in_buf = (uint8_t *)malloc(req);
        if (!in_buf) { fclose(f); return 2; }
        n_bytes = (uint32_t)fread(in_buf, 1u, req, f);
        fclose(f);
        noise_start = n_bytes;
    } else {
        fprintf(stderr, "Usage: %s --synth <n_bytes> | --file <path> <max_bytes>\n", argv[0]);
        return 1;
    }

    size_t out_cap = (size_t)n_bytes + ((size_t)n_bytes / 4u) + 1024u;
    uint8_t *comp_buf = (uint8_t *)malloc(out_cap);
    uint8_t *dec_buf  = (uint8_t *)malloc(n_bytes);
    if (!comp_buf || !dec_buf) return 3;

    static const struct {
        const char *name;
        uint32_t    flags;
    } arms[5] = {
        { "A0_toggle_off_order0",          0u },
        { "A1_contiguous_ngrams_o0_o6",    FLEA_ARM_CONTIG },
        { "A2_plus_golomb_planks_1_3_5_12",FLEA_ARM_CONTIG | FLEA_ARM_PLANKS },
        { "A3_plus_l1_l2_hadamard_match",  FLEA_ARM_CONTIG | FLEA_ARM_PLANKS | FLEA_ARM_L1MATCH },
        { "A4_full_flea_belnap_zeromul",   FLEA_ARM_CONTIG | FLEA_ARM_PLANKS | FLEA_ARM_L1MATCH | FLEA_ARM_BELNAP }
    };

    uint64_t orig_hash = fnv1a_64(in_buf, n_bytes);
    printf("{\n");
    printf("  \"mode\": \"%s\",\n", is_synth ? "deterministic_synth_xml_plus_noise" : "external_file");
    printf("  \"n_bytes\": %u,\n", n_bytes);
    printf("  \"orig_fnv1a64\": \"%016llx\",\n", (unsigned long long)orig_hash);
    printf("  \"arms\": {\n");

    for (int a = 0; a < 5; ++a) {
        struct timespec t0, t1, t2;
        uint64_t l1h = 0u, l2h = 0u, hb = 0u, pn = 0u, bp = 0u;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        size_t comp_len = flea_encode_arm(
            &rom, arms[a].flags, in_buf, n_bytes, comp_buf, out_cap,
            &l1h, &l2h, &hb, &pn, &bp
        );
        clock_gettime(CLOCK_MONOTONIC, &t1);
        int dec_ok = flea_decode_arm(&rom, arms[a].flags, comp_buf, comp_len, dec_buf, n_bytes);
        clock_gettime(CLOCK_MONOTONIC, &t2);

        int exact_match = (dec_ok && memcmp(in_buf, dec_buf, n_bytes) == 0);
        double enc_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1e3) + ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);
        double dec_ms = ((double)(t2.tv_sec - t1.tv_sec) * 1e3) + ((double)(t2.tv_nsec - t1.tv_nsec) * 1e-6);
        double bpb = (8.0 * (double)comp_len) / (double)n_bytes;
        double mb_s = ((double)n_bytes / (1024.0 * 1024.0)) / (enc_ms / 1000.0);

        printf("    \"%s\": {\n", arms[a].name);
        printf("      \"compressed_bytes\": %zu,\n", comp_len);
        printf("      \"bpb\": %.5f,\n", bpb);
        printf("      \"roundtrip_bit_exact\": %s,\n", exact_match ? "true" : "false");
        printf("      \"enc_ms\": %.2f,\n", enc_ms);
        printf("      \"dec_ms\": %.2f,\n", dec_ms);
        printf("      \"enc_MB_per_s\": %.3f,\n", mb_s);
        printf("      \"l1_ring_hits\": %llu,\n", (unsigned long long)l1h);
        printf("      \"l2_spill_hits\": %llu,\n", (unsigned long long)l2h);
        printf("      \"hadamard_nogood_bounces\": %llu,\n", (unsigned long long)hb);
        printf("      \"belnap_pop_nul_conflicts\": %llu,\n", (unsigned long long)pn);
        printf("      \"belnap_blind_probes\": %llu\n", (unsigned long long)bp);
        printf("    },\n");
    }

    /* A5 honest multiplier control */
    double flt_ms = 0.0;
    double flt_bpb = run_float_mixer_control(&rom, in_buf, n_bytes, &flt_ms);
    printf("    \"A5_float_logistic_mixer_control\": {\n");
    printf("      \"ideal_bpb\": %.5f,\n", flt_bpb);
    printf("      \"ms\": %.2f,\n", flt_ms);
    printf("      \"uses_hardware_multipliers\": true\n");
    printf("    }\n");
    printf("  }");

    /* If synth mode, also prove Shannon incompressible-noise wall on the tail slice */
    if (is_synth && noise_start < n_bytes) {
        uint32_t noise_len = n_bytes - noise_start;
        size_t noise_comp = flea_encode_arm(
            &rom, FLEA_ARM_CONTIG | FLEA_ARM_PLANKS | FLEA_ARM_L1MATCH | FLEA_ARM_BELNAP,
            in_buf + noise_start, noise_len, comp_buf, out_cap,
            NULL, NULL, NULL, NULL, NULL
        );
        int noise_dec_ok = flea_decode_arm(
            &rom, FLEA_ARM_CONTIG | FLEA_ARM_PLANKS | FLEA_ARM_L1MATCH | FLEA_ARM_BELNAP,
            comp_buf, noise_comp, dec_buf, noise_len
        );
        int noise_exact = (noise_dec_ok && memcmp(in_buf + noise_start, dec_buf, noise_len) == 0);
        printf(",\n  \"shannon_incompressible_noise_wall\": {\n");
        printf("    \"noise_bytes\": %u,\n", noise_len);
        printf("    \"compressed_bytes\": %zu,\n", noise_comp);
        printf("    \"bpb\": %.5f,\n", (8.0 * (double)noise_comp) / (double)noise_len);
        printf("    \"roundtrip_bit_exact\": %s\n", noise_exact ? "true" : "false");
        printf("  }\n");
    } else {
        printf("\n");
    }
    printf("}\n");

    free(in_buf);
    free(comp_buf);
    free(dec_buf);
    return 0;
}
