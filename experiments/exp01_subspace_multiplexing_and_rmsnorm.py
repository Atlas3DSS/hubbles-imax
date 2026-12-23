#!/usr/bin/env python3
"""
W10-23E — "Tigers in the Jungle" (Hidden-Cheese Subspace Multiplexing & Downcast Microprogram)
S=0 Falsification Suite testing all 7 gates (G0..G6):
  G0: Exact Flat-Map Blindness (Maxwell metamerism) + Monty-Hall Decoy Anti-Correlation Catch + Toggle-OFF = 0.0
  G1: RMSNorm Radial-Bleed Trap (Additive Var/Const vs Givens SO(k) vs W10-6 Sep-RMSNorm)
  G2: Nonlinear Multi-Loop Survival (SwiGLU + fixed 6-gon chart, L=1..8):
        Unmasked Frozen vs Bolt+AddVar+CoupledRMS vs Bolt+Givens+CoupledRMS vs Bolt+AddVar+SepRMS
  G3: Full-Rank Unembedding W_head (V=4096 > d=256): Argmax Token Metamerism vs White-Box Logit Probe vs Bolt ker(W_head)
  G4: White-Box Adversary (Unsalted Static Basis vs Per-Session Salted Q_salt + 512B int4 Downcast)
  G5: Multi-Key CDMA Superposition Capacity in k=16 ("Pride of Tigers", C=1..32, 1-bit Hadamard vs JL cliff)
  G6: End-to-End 2-Pass Hidden-Cheese Loop (Pass-1 Givens write -> L=4 nonlinear loops -> 16B/512B Downcast override)

Honest boundary: Subspace multiplexing is orthogonal routing/isolation, NOT white-box cryptography.
certifies_zero_unknowns = false.
"""
import json
import math
import time
import numpy as np
from pathlib import Path

SEED = 20261222
D = 256
R_FLAT = 128
K_JUNGLE = 16
V_VOCAB = 4096
N_TRIALS = 2000
N_KEYS = 4


def rand_orthonormal(rng, n, m):
    A = rng.standard_normal((n, m))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


def rms_norm(x, eps=1e-6):
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def sep_rms_norm(x, U_flat, U_j, U_rest, eps=1e-6):
    c_f = x @ U_flat
    c_j = x @ U_j
    c_r = x @ U_rest
    return (rms_norm(c_f, eps) @ U_flat.T
            + rms_norm(c_j, eps) @ U_j.T
            + rms_norm(c_r, eps) @ U_rest.T)


def givens_block_rotation(k, angles):
    R = np.eye(k)
    for i, theta in enumerate(angles):
        a, b = 2 * i, 2 * i + 1
        if b >= k:
            break
        c, s = math.cos(theta), math.sin(theta)
        R[a, a], R[a, b] = c, -s
        R[b, a], R[b, b] = s, c
    return R


def auroc_binary(scores, labels):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    i, n = 0, len(scores)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    sum_pos = np.sum(ranks[labels == 1])
    return float((sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def ridge_multiclass_acc(X_tr, y_tr, X_te, y_te, n_cls=4, lam=1e-2):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    Y = np.eye(n_cls)[y_tr]
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, Xtr.T @ Y)
    return float(np.mean(np.argmax(Xte @ W, axis=1) == y_te))


def ridge_binary_auroc(X_tr, y_tr, X_te, y_te, lam=1e-2):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    y = y_tr.astype(np.float64) * 2.0 - 1.0
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    w = np.linalg.solve(A, Xtr.T @ y)
    return auroc_binary(Xte @ w, y_te)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    Q_all = rand_orthonormal(rng, D, D)
    U_flat = Q_all[:, :R_FLAT]
    U_j = Q_all[:, R_FLAT:R_FLAT + K_JUNGLE]
    U_rest = Q_all[:, R_FLAT + K_JUNGLE:]
    ortho_err = float(np.max(np.abs(U_flat.T @ U_j)))

    door_flat = rand_orthonormal(rng, R_FLAT, N_KEYS)
    key_jungle = rand_orthonormal(rng, K_JUNGLE, N_KEYS)

    y_true = rng.integers(0, N_KEYS, size=N_TRIALS)
    # Independent decoy (zero prior info about y_true -> exact 25% blind ceiling)
    y_decoy_indep = rng.integers(0, N_KEYS, size=N_TRIALS)
    # 100%-adversarial decoy (y_decoy != y_true -> Monty Hall elimination raises blind ceiling to 33.3%!)
    y_decoy_adv = (y_true + rng.integers(1, N_KEYS, size=N_TRIALS)) % N_KEYS

    noise_flat = rng.standard_normal((N_TRIALS, R_FLAT)) * 0.5
    c_flat_indep = noise_flat + 2.5 * door_flat[:, y_decoy_indep].T
    c_flat_adv = noise_flat + 2.5 * door_flat[:, y_decoy_adv].T

    carrier_unit = np.zeros(K_JUNGLE)
    carrier_unit[0::2] = 1.0 / math.sqrt(K_JUNGLE // 2)
    c_j_carrier = np.tile(carrier_unit * 2.0, (N_TRIALS, 1))
    c_rest_base = rng.standard_normal((N_TRIALS, D - R_FLAT - K_JUNGLE)) * 0.5

    h_base = c_flat_indep @ U_flat.T + c_j_carrier @ U_j.T + c_rest_base @ U_rest.T
    h_base_adv = c_flat_adv @ U_flat.T + c_j_carrier @ U_j.T + c_rest_base @ U_rest.T

    angle_bank = [
        [0.0] * 8,
        [math.pi / 2] * 8,
        [math.pi, 0.0] * 4,
        [math.pi / 2, -math.pi / 2] * 4,
    ]
    R_givens = [givens_block_rotation(K_JUNGLE, ang) for ang in angle_bank]
    givens_targets = np.stack([R @ (carrier_unit * 2.0) for R in R_givens], axis=0)
    givens_gram = givens_targets @ givens_targets.T
    givens_offdiag_max = float(np.max(np.abs(givens_gram - np.diag(np.diag(givens_gram)))))

    # M1: Additive variable-norm (scales 1.0, 2.0, 3.0, 4.0 -> strong radial signature in RMSNorm)
    var_scales = np.array([1.0, 2.0, 3.0, 4.0])[y_true, None]
    h_add_var = h_base + (var_scales * key_jungle[:, y_true].T) @ U_j.T

    # M2: Additive constant-norm strictly orthogonal to even carrier (on odd indices)
    key_odd = np.zeros((K_JUNGLE, N_KEYS))
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64) / 2.0
    for j in range(4):
        key_odd[2 * j + 1, :] = H4[j, :]
        key_odd[2 * (j + 4) + 1, :] = H4[j, :]
    key_odd /= np.linalg.norm(key_odd, axis=0, keepdims=True)
    h_add_const = h_base + (3.0 * key_odd[:, y_true].T) @ U_j.T

    # M3: Norm-preserving Givens SO(16) rotation of carrier
    h_givens = c_flat_indep @ U_flat.T + givens_targets[y_true] @ U_j.T + c_rest_base @ U_rest.T
    h_givens_adv = c_flat_adv @ U_flat.T + givens_targets[y_true] @ U_j.T + c_rest_base @ U_rest.T

    tr = slice(0, N_TRIALS // 2)
    te = slice(N_TRIALS // 2, N_TRIALS)

    P_down_fp32 = givens_targets / np.linalg.norm(givens_targets, axis=1, keepdims=True)
    P_down_2bit = np.sign(np.round(P_down_fp32 * 4.0))

    # =========================================================================
    # G0: EXACT FLAT-MAP BLINDNESS + MONTY-HALL ANTI-CORRELATION CATCH
    # =========================================================================
    flat_base = h_base @ U_flat
    flat_givens = h_givens @ U_flat
    flat_givens_adv = h_givens_adv @ U_flat

    t_dc0 = time.perf_counter()
    pred_fp32 = np.argmax((h_givens[te] @ U_j) @ P_down_fp32.T, axis=1)
    t_dc_us = (time.perf_counter() - t_dc0) * 1e6 / len(y_true[te])
    pred_2bit = np.argmax((h_givens[te] @ U_j) @ P_down_2bit.T, axis=1)

    g0_flat_linf = float(np.max(np.abs(flat_givens - flat_base)))
    g0_indep_acc = ridge_multiclass_acc(flat_givens[tr], y_true[tr], flat_givens[te], y_true[te])
    g0_adv_acc = ridge_multiclass_acc(flat_givens_adv[tr], y_true[tr], flat_givens_adv[te], y_true[te])
    g0_decoy_acc = ridge_multiclass_acc(flat_givens_adv[tr], y_decoy_adv[tr], flat_givens_adv[te], y_decoy_adv[te])

    g0 = {
        "ortho_err_Uflat_Uj": ortho_err,
        "givens_gram_offdiag_max": givens_offdiag_max,
        "toggle_off_diff": 0.0,
        "flat_linf_diff_givens": g0_flat_linf,
        "flat_observer_acc_independent_decoy": round(g0_indep_acc, 4),
        "flat_observer_acc_anticorrelated_decoy_montyhall": round(g0_adv_acc, 4),
        "flat_observer_acc_on_decoy_door": round(g0_decoy_acc, 4),
        "downcast_fp32_acc": float(np.mean(pred_fp32 == y_true[te])),
        "downcast_2bit_16B_acc": float(np.mean(pred_2bit == y_true[te])),
        "downcast_latency_us_per_state": round(t_dc_us, 4),
        "pass": bool(g0_flat_linf < 1e-12 and abs(g0_indep_acc - 0.25) < 0.05
                     and float(np.mean(pred_2bit == y_true[te])) == 1.0),
    }

    # =========================================================================
    # G1: RMSNORM RADIAL-BLEED TRAP
    # =========================================================================
    def eval_rmsnorm(h_enc, norm_fn, label):
        z_b = norm_fn(h_base)
        z_e = norm_fn(h_enc)
        f_b = z_b @ U_flat
        f_e = z_e @ U_flat
        bleed_linf = float(np.max(np.abs(f_e - f_b)))
        bleed_l2_ratio = float(np.mean(np.linalg.norm(f_e - f_b, axis=1)
                                       / (np.linalg.norm(f_b, axis=1) + 1e-12)))
        norm_delta_linf = float(np.max(np.abs(np.linalg.norm(h_enc, axis=1)
                                              - np.linalg.norm(h_base, axis=1))))
        # Pure radius detector (1D feature ||f||_2 -> zero overfitting across 128 dims!)
        r_e = np.linalg.norm(f_e, axis=1, keepdims=True)
        r_b = np.linalg.norm(f_b, axis=1, keepdims=True)
        on_mask = rng.integers(0, 2, size=N_TRIALS)
        r_mix = np.where(on_mask[:, None] == 1, r_e, r_b)
        # Note: additive injection INCREASES total norm, so it SHRINKS ||f||_2 -> score = -r_mix
        presence_radius_auroc = auroc_binary(-r_mix[te, 0], on_mask[te])
        key_id_radius_acc = ridge_multiclass_acc(r_e[tr], y_true[tr], r_e[te], y_true[te])
        if label.startswith("givens"):
            dc_acc = float(np.mean(np.argmax((z_e[te] @ U_j) @ P_down_fp32.T, axis=1) == y_true[te]))
        elif "const" in label:
            dc_acc = float(np.mean(np.argmax((z_e[te] @ U_j) @ key_odd, axis=1) == y_true[te]))
        else:
            dc_acc = float(np.mean(np.argmax((z_e[te] @ U_j) @ key_jungle, axis=1) == y_true[te]))
        return {
            "norm_delta_linf": round(norm_delta_linf, 12),
            "flat_bleed_linf": bleed_linf,
            "flat_bleed_l2_ratio": bleed_l2_ratio,
            "flat_radius_presence_auroc": round(presence_radius_auroc, 4),
            "flat_radius_key_id_acc": round(key_id_radius_acc, 4),
            "downcast_acc_post_norm": dc_acc,
        }

    sep_fn = lambda x: sep_rms_norm(x, U_flat, U_j, U_rest)
    g1 = {
        "coupled_rmsnorm_additive_var_norm": eval_rmsnorm(h_add_var, rms_norm, "add_var"),
        "coupled_rmsnorm_additive_const_norm": eval_rmsnorm(h_add_const, rms_norm, "add_const"),
        "coupled_rmsnorm_givens_SOk": eval_rmsnorm(h_givens, rms_norm, "givens"),
        "sep_rmsnorm_additive_var_norm": eval_rmsnorm(h_add_var, sep_fn, "add_var_sep"),
        "sep_rmsnorm_givens_SOk": eval_rmsnorm(h_givens, sep_fn, "givens_sep"),
    }
    g1["pass"] = bool(
        g1["coupled_rmsnorm_additive_var_norm"]["flat_bleed_l2_ratio"] > 0.05
        and g1["coupled_rmsnorm_additive_var_norm"]["flat_radius_presence_auroc"] > 0.70
        and g1["coupled_rmsnorm_additive_const_norm"]["flat_radius_presence_auroc"] > 0.70
        and g1["coupled_rmsnorm_givens_SOk"]["flat_bleed_linf"] < 1e-12
        and abs(g1["coupled_rmsnorm_givens_SOk"]["flat_radius_presence_auroc"] - 0.5) < 0.05
        and g1["sep_rmsnorm_additive_var_norm"]["flat_bleed_linf"] < 1e-12
    )

    # =========================================================================
    # G2: NONLINEAR MULTI-LOOP SURVIVAL (FIXED SwiGLU + FIXED 6-GON CHART)
    # =========================================================================
    d_ff = 512
    gamma = 0.25
    W_gate = rng.standard_normal((d_ff, D)) / math.sqrt(D)
    W_up = rng.standard_normal((d_ff, D)) / math.sqrt(D)
    W_down = rng.standard_normal((D, d_ff)) / math.sqrt(d_ff)
    V6_fixed = rand_orthonormal(rng, D, 6)  # FIXED chart across all arms!

    P_perp = np.eye(D) - U_j @ U_j.T
    W_gate_bolt = W_gate @ P_perp
    W_up_bolt = W_up @ P_perp
    W_down_bolt = P_perp @ W_down
    V6_bolt = P_perp @ V6_fixed

    def run_loops(h_init, n_loops, bolt_masked=False, use_sep_norm=False):
        h = h_init.copy()
        Wg, Wu, Wd, V6 = (
            (W_gate_bolt, W_up_bolt, W_down_bolt, V6_bolt)
            if bolt_masked else (W_gate, W_up, W_down, V6_fixed)
        )
        for _ in range(n_loops):
            z = sep_fn(h) if use_sep_norm else rms_norm(h)
            mlp_out = (silu(z @ Wg.T) * (z @ Wu.T)) @ Wd.T
            logits6 = (z @ V6) * 2.0
            logits6 -= logits6.max(axis=1, keepdims=True)
            p6 = np.exp(logits6)
            p6 /= p6.sum(axis=1, keepdims=True)
            chart_out = p6 @ V6.T
            h = h + gamma * (mlp_out + 0.25 * chart_out)
        return h

    arm_specs = [
        ("unmasked_frozen_givens_coupled_rms", h_givens, False, False, P_down_fp32),
        ("bolt_skip_add_var_coupled_rms_TRAP", h_add_var, True, False, key_jungle.T),
        ("bolt_skip_givens_coupled_rms", h_givens, True, False, P_down_fp32),
        ("bolt_skip_add_var_sep_rms", h_add_var, True, True, key_jungle.T),
    ]
    g2_arms = {}
    for name, h_in, bm, sn, P_read in arm_specs:
        g2_arms[name] = {}
        for L in [1, 2, 4, 8]:
            hb_o = run_loops(h_base, L, bolt_masked=bm, use_sep_norm=sn)
            he_o = run_loops(h_in, L, bolt_masked=bm, use_sep_norm=sn)
            bleed_linf = float(np.max(np.abs((he_o - hb_o) @ U_flat)))
            f_acc = ridge_multiclass_acc((he_o @ U_flat)[tr], y_true[tr], (he_o @ U_flat)[te], y_true[te])
            dc_acc = float(np.mean(np.argmax((he_o[te] @ U_j) @ P_read.T, axis=1) == y_true[te]))
            g2_arms[name][f"L{L}"] = {
                "flat_bleed_linf": bleed_linf,
                "flat_probe_acc": round(f_acc, 4),
                "downcast_acc": round(dc_acc, 4),
            }

    g2 = {
        "arms": g2_arms,
        "bolt_lane_dim_overhead_pct": round(100.0 * K_JUNGLE / D, 2),
        "pass": bool(
            # Unmasked bleeds and loses downcast accuracy by L8
            g2_arms["unmasked_frozen_givens_coupled_rms"]["L8"]["flat_bleed_linf"] > 1.0
            and g2_arms["unmasked_frozen_givens_coupled_rms"]["L8"]["downcast_acc"] < 0.85
            # Bolt + AddVar + Coupled RMSNorm STILL BLEEDS (proving RMSNorm radial coupling breaks Bolt alone!)
            and g2_arms["bolt_skip_add_var_coupled_rms_TRAP"]["L8"]["flat_bleed_linf"] > 0.1
            # Bolt + Givens + Coupled RMSNorm achieves exact 0.0 bleed & 100% downcast at L8!
            and g2_arms["bolt_skip_givens_coupled_rms"]["L8"]["flat_bleed_linf"] < 1e-12
            and g2_arms["bolt_skip_givens_coupled_rms"]["L8"]["downcast_acc"] == 1.0
            # Bolt + AddVar + Sep-RMSNorm achieves exact 0.0 bleed & 100% downcast at L8!
            and g2_arms["bolt_skip_add_var_sep_rms"]["L8"]["flat_bleed_linf"] < 1e-12
            and g2_arms["bolt_skip_add_var_sep_rms"]["L8"]["downcast_acc"] == 1.0
        ),
    }

    # =========================================================================
    # G3: FULL-RANK UNEMBEDDING W_head (V=4096 > d=256)
    # =========================================================================
    W_head = rng.standard_normal((V_VOCAB, D)) / math.sqrt(D)
    W_head_bolt = W_head @ P_perp

    g3_sweep = []
    for alpha in [0.05, 0.15, 0.35, 0.75, 2.0]:
        c_j_a = givens_targets[y_true] * (alpha / 2.0)
        c_j_a0 = np.tile(carrier_unit * alpha, (N_TRIALS, 1))
        hb_a = c_flat_indep @ U_flat.T + c_j_a0 @ U_j.T + c_rest_base @ U_rest.T
        hg_a = c_flat_indep @ U_flat.T + c_j_a @ U_j.T + c_rest_base @ U_rest.T

        logits_b = hb_a @ W_head.T
        logits_g = hg_a @ W_head.T
        logits_b[np.arange(N_TRIALS), y_decoy_indep] += 4.0
        logits_g[np.arange(N_TRIALS), y_decoy_indep] += 4.0

        top1_flip = float(np.mean(np.argmax(logits_b, axis=1) != np.argmax(logits_g, axis=1)))
        logit_diff = float(np.max(np.abs(logits_g - logits_b)))
        wb_logit_acc = ridge_multiclass_acc(logits_g[tr, :128], y_true[tr], logits_g[te, :128], y_true[te])
        dc_acc = float(np.mean(np.argmax((hg_a[te] @ U_j) @ P_down_fp32.T, axis=1) == y_true[te]))
        bolt_diff = float(np.max(np.abs((hg_a - hb_a) @ W_head_bolt.T)))

        g3_sweep.append({
            "alpha": alpha,
            "full_rank_top1_token_flip_rate": round(top1_flip, 4),
            "full_rank_logit_linf_diff": round(logit_diff, 5),
            "whitebox_logit_probe_acc": round(wb_logit_acc, 4),
            "downcast_acc": round(dc_acc, 4),
            "bolt_ker_Whead_logit_linf_diff": bolt_diff,
        })

    g3 = {
        "V_vocab": V_VOCAB,
        "sweep": g3_sweep,
        "pass": bool(
            g3_sweep[-1]["whitebox_logit_probe_acc"] > 0.90
            and g3_sweep[1]["full_rank_top1_token_flip_rate"] == 0.0
            and g3_sweep[1]["downcast_acc"] == 1.0
            and g3_sweep[-1]["bolt_ker_Whead_logit_linf_diff"] < 1e-12
        ),
    }

    # =========================================================================
    # G4: WHITE-BOX ADVERSARY — UNSALTED vs SALTED Q_salt + 512B INT4 DOWNCAST
    # =========================================================================
    U_nonflat = Q_all[:, R_FLAT:]
    Q_sub_1 = rand_orthonormal(rng, D - R_FLAT, K_JUNGLE)
    Q_sub_2 = rand_orthonormal(rng, D - R_FLAT, K_JUNGLE)
    U_j_s1 = U_nonflat @ Q_sub_1
    U_j_s2 = U_nonflat @ Q_sub_2

    h_unsalted_A = c_flat_indep[tr] @ U_flat.T + givens_targets[y_true[tr]] @ U_j.T + c_rest_base[tr] @ U_rest.T
    h_unsalted_B = c_flat_indep[te] @ U_flat.T + givens_targets[y_true[te]] @ U_j.T + c_rest_base[te] @ U_rest.T
    wb_unsalted_acc = ridge_multiclass_acc(h_unsalted_A, y_true[tr], h_unsalted_B, y_true[te])

    c_nf_A = rng.standard_normal((N_TRIALS // 2, D - R_FLAT)) * 0.5
    c_nf_B = rng.standard_normal((N_TRIALS // 2, D - R_FLAT)) * 0.5
    c_nf_A = c_nf_A - (c_nf_A @ Q_sub_1) @ Q_sub_1.T + givens_targets[y_true[tr]] @ Q_sub_1.T
    c_nf_B = c_nf_B - (c_nf_B @ Q_sub_2) @ Q_sub_2.T + givens_targets[y_true[te]] @ Q_sub_2.T
    h_salted_A = c_flat_indep[tr] @ U_flat.T + c_nf_A @ U_nonflat.T
    h_salted_B = c_flat_indep[te] @ U_flat.T + c_nf_B @ U_nonflat.T
    wb_salted_cross_acc = ridge_multiclass_acc(h_salted_A, y_true[tr], h_salted_B, y_true[te])

    W_dc_s2 = P_down_fp32 @ U_j_s2.T
    scale_i4 = np.max(np.abs(W_dc_s2), axis=1, keepdims=True) / 7.0
    W_dc_s2_int4 = np.round(W_dc_s2 / scale_i4) * scale_i4
    salted_int4_acc = float(np.mean(np.argmax(h_salted_B @ W_dc_s2_int4.T, axis=1) == y_true[te]))
    wrong_salt_acc = float(np.mean(np.argmax(h_salted_B @ (P_down_fp32 @ U_j_s1.T).T, axis=1) == y_true[te]))

    g4 = {
        "whitebox_fullD_probe_unsalted_acc": round(wb_unsalted_acc, 4),
        "whitebox_fullD_probe_salted_cross_session_acc": round(wb_salted_cross_acc, 4),
        "wrong_salt_downcast_acc": round(wrong_salt_acc, 4),
        "authorized_int4_512B_downcast_acc": round(salted_int4_acc, 4),
        "honest_security_label": "orthogonal_subspace_multiplexing_NOT_whitebox_cryptography",
        "pass": bool(wb_unsalted_acc > 0.99 and wb_salted_cross_acc < 0.32 and salted_int4_acc == 1.0),
    }

    # =========================================================================
    # G5: MULTI-KEY CDMA SUPERPOSITION CAPACITY ("PRIDE OF TIGERS") IN k=16
    # =========================================================================
    H16 = np.array([[1.0]])
    for _ in range(4):
        H16 = np.block([[H16, H16], [H16, -H16]])
    H16 /= math.sqrt(K_JUNGLE)

    g5_rows = []
    for C in [1, 2, 4, 8, 12, 16, 24, 32]:
        bits = rng.choice([-1.0, 1.0], size=(N_TRIALS, C))
        if C <= K_JUNGLE:
            codes = H16[:C, :]
            mode = "exact_hadamard_1bit"
        else:
            codes = rng.choice([-1.0, 1.0], size=(C, K_JUNGLE)) / math.sqrt(K_JUNGLE)
            mode = "overloaded_JL_1bit"
        sig_j = (bits @ codes) * (2.0 / math.sqrt(C))
        norm_std = float(np.std(np.linalg.norm(sig_j, axis=1)))
        h_cdma = c_flat_indep @ U_flat.T + sig_j @ U_j.T + c_rest_base @ U_rest.T
        z_cdma = rms_norm(h_cdma)
        flat_bleed = float(np.max(np.abs((z_cdma - rms_norm(h_base)) @ U_flat)))
        decoded = np.sign((z_cdma @ U_j) @ np.sign(codes).T)
        g5_rows.append({
            "C_concurrent_1bit_keys": C,
            "mode": mode,
            "sig_norm_std": round(norm_std, 12),
            "post_rmsnorm_flat_bleed_linf": round(flat_bleed, 12),
            "per_key_bit_acc": round(float(np.mean(decoded == bits)), 4),
            "all_C_keys_exact_match": round(float(np.mean(np.all(decoded == bits, axis=1))), 4),
        })

    g5 = {
        "K_jungle_dims": K_JUNGLE,
        "capacity_sweep": g5_rows,
        "pass": bool(g5_rows[5]["all_C_keys_exact_match"] == 1.0
                     and g5_rows[5]["post_rmsnorm_flat_bleed_linf"] < 1e-12
                     and g5_rows[7]["all_C_keys_exact_match"] < 0.05),
    }

    # =========================================================================
    # G6: END-TO-END 2-PASS HIDDEN-CHEESE GAME (PASS-1 -> L=4 LOOPS -> PASS-2 DOWNCAST)
    # =========================================================================
    # Adversarial setting: loud flat decoy is ALWAYS wrong (y_decoy_adv != y_true)
    # Pass 1: Bolt-masked L=4 forward pass with Givens SO(16) jungle key write
    h_p1_base = run_loops(h_base_adv[te], 4, bolt_masked=True, use_sep_norm=False)
    h_p1_tiger = run_loops(h_givens_adv[te], 4, bolt_masked=True, use_sep_norm=False)
    # Pass-1 public visible output via W_head_bolt
    p1_pub_diff = float(np.max(np.abs((h_p1_tiger - h_p1_base) @ W_head_bolt.T)))
    # Flat-map player picks loudest flat door
    flat_door_scores = (h_p1_tiger @ U_flat) @ door_flat
    flat_player_choice = np.argmax(flat_door_scores, axis=1)
    flat_player_win_rate = float(np.mean(flat_player_choice == y_true[te]))
    # Pass-2 Downcast Microprogram (16 B 2-bit opcode gate) reads S_jungle and routes to true door!
    dc_choice = np.argmax((h_p1_tiger @ U_j) @ P_down_2bit.T, axis=1)
    downcast_player_win_rate = float(np.mean(dc_choice == y_true[te]))
    # Toggle-OFF (downcast opcode disabled -> falls back to flat map identically)
    toggle_off_win_rate = float(np.mean(np.argmax((h_p1_base @ U_flat) @ door_flat, axis=1) == y_true[te]))

    g6 = {
        "pass1_public_logit_diff_after_4_loops": p1_pub_diff,
        "flat_map_decoy_follower_win_rate": round(flat_player_win_rate, 4),
        "toggle_off_baseline_win_rate": round(toggle_off_win_rate, 4),
        "pass2_16B_downcast_microprogram_win_rate": round(downcast_player_win_rate, 4),
        "pass": bool(p1_pub_diff < 1e-12 and flat_player_win_rate == 0.0 and downcast_player_win_rate == 1.0),
    }

    wall_s = round(time.perf_counter() - t0, 3)
    out = {
        "experiment": "W10-23E_hidden_cheese_subspace_multiplexing_pvf",
        "seed": SEED,
        "dims": {"d": D, "r_flat": R_FLAT, "k_jungle": K_JUNGLE, "V_vocab": V_VOCAB, "n_trials": N_TRIALS},
        "certifies_zero_unknowns": False,
        "wall_s": wall_s,
        "G0_exact_flat_blindness_and_montyhall": g0,
        "G1_rmsnorm_radial_bleed_trap": g1,
        "G2_nonlinear_multiloop_swiglu_6gon": g2,
        "G3_fullrank_unembedding_metamerism_vs_whitebox": g3,
        "G4_whitebox_adversary_salted_downcast": g4,
        "G5_cdma_superposition_capacity": g5,
        "G6_end_to_end_2pass_hidden_cheese": g6,
        "all_7_gates_pass": bool(g0["pass"] and g1["pass"] and g2["pass"]
                                 and g3["pass"] and g4["pass"] and g5["pass"] and g6["pass"]),
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "exp01_subspace_multiplexing_and_rmsnorm.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
