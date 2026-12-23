#!/usr/bin/env python3
"""
Strict S=0 repository verifier for Hubble's IMAX.
Checks:
  1. Optional --recompute: re-runs exp01..exp04 deterministically into results/
  2. Verifies every result JSON has certifies_zero_unknowns == False and core quantitative invariants
  3. Repo hygiene: zero /home/ path leaks, zero banned internal jargon tokens, zero __pycache__
  4. Optional --strict-sums: verifies every tracked artifact matches SHA256SUMS.txt byte-for-byte
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = [
    ("experiments/exp01_subspace_multiplexing_and_rmsnorm.py", "results/exp01_subspace_multiplexing_and_rmsnorm.json"),
    ("experiments/exp02_novelty_visor_and_1bit_darts.py", "results/exp02_novelty_visor_and_1bit_darts.json"),
    ("experiments/exp03_frangible_cubemap_mdl_codec.py", "results/exp03_frangible_cubemap_mdl_codec.json"),
    ("experiments/exp04_plinko_cascade_and_cmyk_bitmask.py", "results/exp04_plinko_cascade_and_cmyk_bitmask.json"),
    ("experiments/exp05_counterflow_nogood_relay.py", "results/exp05_counterflow_nogood_relay.json"),
    ("experiments/exp06_holographic_visor_relay_l1_l2.py", "results/exp06_holographic_visor_relay_l1_l2.json"),
    ("experiments/exp07_dosa_knee_dials_belnap.py", "results/exp07_dosa_knee_dials_belnap.json"),
    ("experiments/exp08_miniature_flea_imax_rtl_sim.py", "results/exp08_miniature_flea_imax_rtl_sim.json"),
    ("experiments/exp09_flea_zero_mul_byte_predictor.py", "results/exp09_flea_zero_mul_byte_predictor.json"),
    ("experiments/exp10_flea_image_visual.py", "results/exp10_flea_image_visual.json"),
    ("experiments/exp11_flea_photo_monkey_benchmark.py", "results/exp11_flea_photo_monkey_benchmark.json"),
    ("experiments/exp12_flea_hybrid_wht_and_reverse_gen.py", "results/exp12_flea_hybrid_wht_and_reverse_gen.json"),
    ("experiments/exp13_constrained_grammar_5tuple_tetrachromat.py", "results/exp13_constrained_grammar_5tuple_tetrachromat.json"),
    ("experiments/exp14_deartifact_cdf53_lifting_and_seam_heal.py", "results/exp14_deartifact_cdf53_lifting_and_seam_heal.json"),
    ("experiments/exp15_reflecting_belnap_multimodal_bridge.py", "results/exp15_reflecting_belnap_multimodal_bridge.json"),
    ("experiments/exp16_cattle_chute_prefill_sieve.py", "results/exp16_cattle_chute_prefill_sieve.json"),
    ("experiments/exp17_lwr_traffic_shockwave_and_cusum.py", "results/exp17_lwr_traffic_shockwave_and_cusum.json"),
    ("experiments/exp18_dicke_switch_differential_capture_trap.py", "results/exp18_dicke_switch_differential_capture_trap.json"),
    ("experiments/exp19_collapsible_cube_belnap_tlpq_unfolder.py", "results/exp19_collapsible_cube_belnap_tlpq_unfolder.json"),
    ("experiments/exp20_sorter_b_85321_exit_chute.py", "results/exp20_sorter_b_85321_exit_chute.json"),
    ("experiments/exp21_pluto_charon_cartographer_drafter_dyad.py", "results/exp21_pluto_charon_cartographer_drafter_dyad.json"),
]
BANNED_TOKENS = [
    "/home/",
    "walk the dogs",
    "4 dogs",
    "monkeyism",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hygiene():
    pycaches = [p for p in ROOT.rglob("__pycache__")]
    assert not pycaches, f"Found __pycache__: {pycaches}"
    leaks = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if ".git" in p.parts or p.name == "verify_hubbles_imax.py":
            continue
        if p.suffix in {".py", ".md", ".json", ".txt", ".csv", ".h", ".c", ".v"} or p.name in {"LICENSE", ".gitignore"}:
            txt = p.read_text(errors="ignore").lower()
            for tok in BANNED_TOKENS:
                if tok in txt:
                    leaks.append((str(p.relative_to(ROOT)), tok))
    assert not leaks, f"Hygiene leaks detected: {leaks}"


def verify_results():
    # exp01
    d1 = json.loads((ROOT / EXPERIMENTS[0][1]).read_text())
    assert d1["certifies_zero_unknowns"] is False
    assert d1["G0_exact_flat_blindness_and_montyhall"]["toggle_off_diff"] == 0.0
    assert d1["G0_exact_flat_blindness_and_montyhall"]["downcast_2bit_16B_acc"] == 1.0
    assert d1["G2_nonlinear_multiloop_swiglu_6gon"]["pass"] is True
    assert d1["G3_fullrank_unembedding_metamerism_vs_whitebox"]["pass"] is True
    assert d1["G4_whitebox_adversary_salted_downcast"]["pass"] is True
    assert d1["G5_cdma_superposition_capacity"]["pass"] is True

    # exp02
    d2 = json.loads((ROOT / EXPERIMENTS[1][1]).read_text())
    assert d2["certifies_zero_unknowns"] is False
    assert d2["G0_reverse_phengaris_transparency"]["pass"] is True
    assert d2["G1_partial_TF_bubble_pop_nul"]["pass"] is True
    assert d2["G3_monotonic_zero_damage_extension"]["sheaf_scoped_clean_interior_damage_rate"] == 0.0
    assert d2["G3_monotonic_zero_damage_extension"]["global_unsheaved_fresh_unicorns_op_roll_rate_TRAP"] < 0.25
    assert d2["G3_monotonic_zero_damage_extension"]["sheaf_scoped_fresh_unicorns_op_roll_rate"] > 0.90
    assert d2["G4_honest_wall1_linear_ceiling_vs_slabs"]["pass"] is True
    assert d2["G5_honest_wall2_unmapped_interior_poison_falsifier"]["pass"] is True

    # exp03
    d3 = json.loads((ROOT / EXPERIMENTS[2][1]).read_text())
    assert d3["certifies_zero_unknowns"] is False
    assert d3["gates"]["G0_zero_collateral_clean_faces"] is True
    assert d3["gates"]["G1_hole_pop_punctured_face2"] is True
    assert d3["gates"]["G4_anti_dust_mdl_refusal_face5"] is True
    assert d3["gates"]["G5_end_to_end_mdl_win_and_zero_miss"] is True
    assert d3["totals"]["total_silent_misses_of_6000"] == 0
    assert d3["totals"]["savings_vs_flat_pct"] > 10.0

    # exp04
    d4 = json.loads((ROOT / EXPERIMENTS[3][1]).read_text())
    assert d4["certifies_zero_unknowns"] is False
    assert d4["gates"]["all_5_gates_pass"] is True

    # exp05
    d5 = json.loads((ROOT / EXPERIMENTS[4][1]).read_text())
    assert d5["certifies_zero_unknowns"] is False
    assert d5["G0_toggle_off_exact"]["toggle_off_max_step_diff"] == 0
    assert d5["all_5_gates_pass"] is True

    # exp06
    d6 = json.loads((ROOT / EXPERIMENTS[5][1]).read_text())
    assert d6["certifies_zero_unknowns"] is False
    assert d6["G0_rmsnorm_zero_bleed_and_toggle_off"]["toggle_off_max_step_diff"] == 0
    assert d6["all_4_gates_pass"] is True

    # exp07
    d7 = json.loads((ROOT / EXPERIMENTS[6][1]).read_text())
    assert d7["certifies_zero_unknowns"] is False
    assert d7["gates"]["all_4_gates_pass"] is True

    # exp08
    d8 = json.loads((ROOT / EXPERIMENTS[7][1]).read_text())
    assert d8["certifies_zero_unknowns"] is False
    assert d8["all_gates_pass"] is True
    assert d8["c99_vs_numpy_bit_exact_parity"] is True
    assert d8["hardware_budget"]["hardware_multipliers"] == 0
    if d8["verilog_rtl_simulation"] is not None:
        assert d8["three_way_c99_numpy_verilog_bit_exact_parity"] is True
    if d8["yosys_synthesis"] is not None:
        assert d8["yosys_synthesis"]["exact_ff_match_c99_vs_yosys"] is True
        assert d8["yosys_synthesis"]["zero_hardware_multipliers_proven"] is True

    # exp09
    d9 = json.loads((ROOT / EXPERIMENTS[8][1]).read_text())
    assert d9["certifies_zero_unknowns"] is False
    assert d9["gates"]["all_5_gates_pass"] is True
    assert d9["binary_zero_mul_audit"]["zero_mul_div_float_proven"] is True

    # exp10
    d10 = json.loads((ROOT / EXPERIMENTS[9][1]).read_text())
    assert d10["certifies_zero_unknowns"] is False
    assert d10["gates"]["all_5_gates_pass"] is True
    assert d10["zeromul_lossless_2d_image_codec"]["A4_roundtrip_bit_exact"] is True

    # exp11
    d11 = json.loads((ROOT / EXPERIMENTS[10][1]).read_text())
    assert d11["certifies_zero_unknowns"] is False
    assert d11["gates"]["all_5_gates_pass"] is True
    assert d11["zeromul_lossless_loco_plus_exp09"]["A4_roundtrip_bit_exact"] is True

    # exp12
    d12 = json.loads((ROOT / EXPERIMENTS[11][1]).read_text())
    assert d12["certifies_zero_unknowns"] is False
    assert d12["gates"]["all_5_gates_pass"] is True
    assert d12["hybrid_flea_plus_zeromul_2bit_wht"]["exp09_residual_roundtrip_bit_exact"] is True
    assert d12["hybrid_flea_plus_zeromul_2bit_wht"]["hardware_multipliers_in_residual_codec"] == 0

    # exp13
    d13 = json.loads((ROOT / EXPERIMENTS[12][1]).read_text())
    assert d13["certifies_zero_unknowns"] is False
    assert d13["gates"]["all_6_gates_pass"] is True
    assert d13["G0_tetrachromat_h4_metamerism"]["h4_exact_integer_roundtrip_max_err"] == 0

    # exp14
    d14 = json.loads((ROOT / EXPERIMENTS[13][1]).read_text())
    assert d14["certifies_zero_unknowns"] is False
    assert d14["gates"]["all_5_gates_pass"] is True
    assert d14["compression_before_vs_after"]["hardware_multipliers"] == 0
    assert d14["compression_before_vs_after"]["exp09_roundtrip_bit_exact"] is True

    # exp15
    d15 = json.loads((ROOT / EXPERIMENTS[14][1]).read_text())
    assert d15["certifies_zero_unknowns"] is False
    assert d15["toggle_off_diff"] == 0.0
    assert d15["gates"]["all_5_gates_pass"] is True

    # exp16
    d16 = json.loads((ROOT / EXPERIMENTS[15][1]).read_text())
    assert d16["certifies_zero_unknowns"] is False
    assert d16["gates"]["all_5_gates_pass"] is True
    assert d16["verilog_vs_python_exact_parity"] is True
    if d16["verilog_rtl_simulation"] is not None:
        assert d16["verilog_rtl_simulation"]["nogood_escapes"] == 0
        assert d16["verilog_rtl_simulation"]["all_verilog_cases_exact"] is True
    if d16["yosys_synthesis"] is not None:
        assert d16["yosys_synthesis"]["hardware_multipliers"] == 0
        assert d16["yosys_synthesis"]["flip_flops"] == 0

    # exp17
    d17 = json.loads((ROOT / EXPERIMENTS[16][1]).read_text())
    assert d17["certifies_zero_unknowns"] is False
    assert d17["gates"]["all_5_gates_pass"] is True
    assert d17["verilog_vs_python_exact_parity"] is True
    assert d17["python_cusum_2000ticks"]["toggle_off_violations"] == 0
    assert d17["python_cusum_2000ticks"]["storm_false_mints"] == 0
    if d17["yosys_synthesis"] is not None:
        assert d17["yosys_synthesis"]["hardware_multipliers"] == 0
        assert d17["yosys_synthesis"]["flip_flops"] == 10

    # exp18
    d18 = json.loads((ROOT / EXPERIMENTS[17][1]).read_text())
    assert d18["certifies_zero_unknowns"] is False
    assert d18["gates"]["all_5_gates_pass"] is True
    assert d18["verilog_vs_python_exact_parity"] is True
    assert d18["python_dicke_2400ticks"]["toggle_off_viol"] == 0
    assert d18["G1_G2_dicke_dc_cancel_and_hysteresis"]["leaky_rc_dicke_switched_dc_bias_false_lock_rate"] == 0.0
    if d18["yosys_synthesis"] is not None:
        assert d18["yosys_synthesis"]["hardware_multipliers"] == 0
        assert d18["yosys_synthesis"]["flip_flops"] == 8

    # exp19
    d19 = json.loads((ROOT / EXPERIMENTS[18][1]).read_text())
    assert d19["certifies_zero_unknowns"] is False
    assert d19["gates"]["all_5_gates_pass"] is True
    assert d19["verilog_vs_python_exact_parity"] is True
    assert d19["python_rtl_2000ticks"]["toggle_off_viol"] == 0
    assert d19["python_rtl_2000ticks"]["safety_viol"] == 0
    if d19["yosys_synthesis"] is not None:
        assert d19["yosys_synthesis"]["hardware_multipliers"] == 0
        assert d19["yosys_synthesis"]["flip_flops"] == 6

    # exp20
    d20 = json.loads((ROOT / EXPERIMENTS[19][1]).read_text())
    assert d20["certifies_zero_unknowns"] is False
    assert d20["gates"]["all_5_gates_pass"] is True
    assert d20["deterministic_8regime_benchmark"]["B1_sorter_b_85321_page_fifo"]["sha256_exact"] is True
    assert d20["deterministic_8regime_benchmark"]["B1_sorter_b_85321_page_fifo"]["exp09_c99_delta_bytes"] < 0

    # exp21
    d21 = json.loads((ROOT / EXPERIMENTS[20][1]).read_text())
    assert d21["certifies_zero_unknowns"] is False
    assert d21["gates"]["all_7_gates_pass"] is True
    assert d21["variant_a_pluto_charon"]["verilog_vs_python_exact_parity"] is True
    assert d21["variant_b_cartographer_drafter"]["verilog_vs_python_exact_parity"] is True
    assert d21["variant_a_pluto_charon"]["python_rtl_2000ticks"]["toggle_off_viol"] == 0
    assert d21["variant_b_cartographer_drafter"]["python_rtl_2000ticks"]["toggle_off_viol"] == 0
    assert d21["variant_b_cartographer_drafter"]["python_rtl_2000ticks"]["dc_bias_false_lock"] == 0
    if d21["variant_a_pluto_charon"]["yosys_synthesis"] is not None:
        assert d21["variant_a_pluto_charon"]["yosys_synthesis"]["hardware_multipliers"] == 0
        assert d21["variant_a_pluto_charon"]["yosys_synthesis"]["flip_flops"] == 8
    if d21["variant_b_cartographer_drafter"]["yosys_synthesis"] is not None:
        assert d21["variant_b_cartographer_drafter"]["yosys_synthesis"]["hardware_multipliers"] == 0
        assert d21["variant_b_cartographer_drafter"]["yosys_synthesis"]["flip_flops"] == 32


def verify_strict_sums():
    sums_path = ROOT / "SHA256SUMS.txt"
    assert sums_path.exists(), "SHA256SUMS.txt missing"
    checked = 0
    listed = set()
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        p = ROOT / rel
        assert p.exists(), f"Missing hashed file: {rel}"
        actual = sha256_file(p)
        assert actual == expected, f"SHA mismatch on {rel}: {actual} != {expected}"
        listed.add(rel)
        checked += 1
    # Ensure zero unlisted repo files (excluding .git, .gitignore, SHA256SUMS.txt)
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts:
            continue
        rel = str(p.relative_to(ROOT))
        if rel in {"SHA256SUMS.txt", ".gitignore"}:
            continue
        assert rel in listed, f"Unlisted file not in SHA256SUMS.txt: {rel}"
    return checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--strict-sums", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        for script, _ in EXPERIMENTS:
            subprocess.run([sys.executable, "-B", str(ROOT / script)], check=True, stdout=subprocess.DEVNULL)

    verify_hygiene()
    verify_results()
    n_sums = verify_strict_sums() if args.strict_sums else 0
    print(f"VERIFY_HUBBLES_IMAX_OK | exp={len(EXPERIMENTS)}/{len(EXPERIMENTS)} | toggle_off=0.0 | certifies_zero_unknowns=false | strict_sums={n_sums}")


if __name__ == "__main__":
    main()
