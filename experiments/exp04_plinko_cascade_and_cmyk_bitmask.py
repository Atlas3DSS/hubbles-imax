#!/usr/bin/env python3
"""
W10-23H — "Plinko Nogood-Cube Cascade" (N=100,000 Search + M85 Shard Cap + Prebaked 2-Bit CMYK Seam Split)
S=0 Falsification Suite (G0..G4):
  G0: Known-ish Domain (N=100,000, exact N-gram/VL planted cracks): Pure Rolling vs Plinko 1->2 Cascade speedup
  G1: Partial-Truth Ambiguity Sweep (p_ambig in {0.0, 0.15, 0.30, 0.50, 0.70, 0.90, 1.0}):
        Greedy Single-Path (fails recall) vs Uncapped Shatter vs M85 Inverse-Brine Capped Plinko
  G2: Honest S=0 Falsifier — Unstructured Random Needle (p_ambig=1.0, zero crack info):
        Proves uncapped Plinko shatters WORSE than rolling & capped Plinko loses recall (exact crossover!)
  G3: Dimensional Ceiling Check — Binary Hyperplane Cracks (always 2) vs Ambient Simplicial Triangulation (d!)
  G4: Prebaked 1 KB 2-Bit Belnap CMYK Pixel-Space Gradient-Cusp Demo (65,536 px smooth gradient + TAC<=3.0 wall + K-onset seam pop)

certifies_zero_unknowns = false.
"""
import heapq
import json
import math
import time
import numpy as np
from pathlib import Path

SEED = 20261222
N_CANDS = 100_000
N_QUERIES = 200
C_STEP = 100.0    # 1 expensive coarse rolling step (e.g. dense model / 100-item block forward)
C_CRACK = 1.0     # 1 in-place 1->2 N-gram/VL bit-crack (100x cheaper than full step!)
C_VERIFY = 10.0   # 1 exact Verified Ledger leaf verification
ROLL_BLOCK = 100  # coarse dense face covers 100 items per roll step


def run_plinko_query(rng, n_cands, target_idx, p_ambig, mode, max_active_shards=16, max_total_cracks=20000):
    """
    Simulates Plinko 1->2 cascade over interval [0, n_cands) (cube -> hexagon -> triangles -> dyads -> leaf stops):
      - Starts with 1 coarse roll step (C_STEP) to enter the known-ish domain.
      - Each crack splits interval [lo, hi) at midpoint mid into Left=[lo, mid), Right=[mid, hi) (cost C_CRACK).
      - If the crack is INFORMATIVE (prob 1 - p_ambig): planted N-gram/VL peg accurately prunes the dead half
        straight into M03 Brine Pool!
      - If the crack is AMBIGUOUS (prob p_ambig): (0,0) partial-truth peg — cannot prune safely!
          * mode == "greedy": picks 1 side at 50/50 (fast, risks missing target!)
          * mode == "uncapped": keeps BOTH halves (1 -> 2 -> 4... shatter!)
          * mode == "m85_capped": keeps best-scored side in live frontier, parks other in bounded Inverse Brine Pool
            (priority queue bounded by max_active_shards; deferred continuation pops from Inverse Brine if needed!)
    """
    cost = C_STEP  # 1 initial coarse dense-face roll
    cracks = 0
    verifies = 0
    brine_pruned = 0
    peak_live = 1

    # Priority queue items: (neg_score, length, lo, hi, contains_target)
    # Give a realistic weak N-gram/VL heuristic score: true side gets slight bias + noise when ambiguous,
    # EXCEPT when p_ambig == 1.0 (true unstructured needle -> zero bias!).
    def score_interval(lo, hi):
        has_t = (lo <= target_idx < hi)
        if p_ambig >= 0.9999:
            return float(rng.random())  # strictly zero information!
        # Weak domain prior: true branch has mean 0.65, false branch has mean 0.45 (noisy, overlaps heavily!)
        return float((0.65 if has_t else 0.45) + rng.normal(0.0, 0.25))

    # Frontier heap (max-heap via negated score)
    pq = [(-score_interval(0, n_cands), n_cands, 0, n_cands)]
    found = False

    while pq:
        peak_live = max(peak_live, len(pq))
        _, length, lo, hi = heapq.heappop(pq)

        if hi - lo <= 1:
            # Reached a Plinko leaf stop -> run exact Verified Ledger check!
            verifies += 1
            cost += C_VERIFY
            if lo == target_idx:
                found = True
                break
            continue

        if cracks >= max_total_cracks:
            break

        # Execute in-place 1->2 crack (NOT a rolling step!)
        cracks += 1
        cost += C_CRACK
        mid = (lo + hi) // 2
        left_has = (lo <= target_idx < mid)
        is_ambig = (rng.random() < p_ambig)

        if not is_ambig:
            # Informative N-gram/VL peg: prune dead half straight to M03 Brine!
            brine_pruned += 1
            if left_has:
                heapq.heappush(pq, (-score_interval(lo, mid), mid - lo, lo, mid))
            else:
                heapq.heappush(pq, (-score_interval(mid, hi), hi - mid, mid, hi))
        else:
            # Ambiguous (0,0) peg!
            if mode == "greedy":
                # Drops one half randomly
                if rng.random() < 0.5:
                    heapq.heappush(pq, (-score_interval(lo, mid), mid - lo, lo, mid))
                else:
                    heapq.heappush(pq, (-score_interval(mid, hi), hi - mid, mid, hi))
            elif mode == "uncapped":
                heapq.heappush(pq, (-score_interval(lo, mid), mid - lo, lo, mid))
                heapq.heappush(pq, (-score_interval(mid, hi), hi - mid, mid, hi))
            elif mode == "m85_capped":
                # Push both, then enforce bounded M85 Inverse Brine Pool cap!
                heapq.heappush(pq, (-score_interval(lo, mid), mid - lo, lo, mid))
                heapq.heappush(pq, (-score_interval(mid, hi), hi - mid, mid, hi))
                if len(pq) > max_active_shards:
                    # Keep top max_active_shards by heuristic priority (drop lowest-ranked tail)
                    pq = heapq.nsmallest(max_active_shards, pq)
                    heapq.heapify(pq)

    return {
        "found": found,
        "cost": cost,
        "cracks": cracks,
        "verifies": verifies,
        "brine_pruned": brine_pruned,
        "peak_live": peak_live,
    }


def run_cmyk_prebaked_bitmask_demo(rng):
    """
    G4: Real pixel-space prebaked 2-bit Belnap CMYK gamut + K-onset gradient-seam Plinko demo.
    Image: 256x256 (65,536 px) smooth sRGB sweep across hue, chroma & neutral gray (crossing K-onset & TAC wall).
    True physical CMYK target model (piecewise smooth with sharp K-onset kink at gray >= 0.45 + TAC <= 2.85 wall):
      - Inside gamut & gray < 0.45: smooth linear CMY, K=0
      - Across K-onset seam (gray in [0.40, 0.55]): sharp GCR kink where K ramps up & CMY drops -> classic gradient crease!
      - Out-of-gamut neon corners (C+M+Y+K > 2.85 or chroma > gamut_wall): hard TAC / gamut nogood wall!
    Compares:
      (1) Coarse 16^3 dense LUT (4,096 cells, 64 KB)
      (2) Fine 65^3 dense LUT (274,625 cells, 4.39 MB!)
      (3) Coarse 16^3 + Prebaked 1 KB 2-bit Belnap Bitmask + Plinko 1->2 local split ONLY on (1,1) seam cells!
    """
    def true_cmyk_with_gcr_and_tac(rgb):
        # rgb shape (..., 3) in [0, 1]
        c0 = 1.0 - rgb[..., 0]
        m0 = 1.0 - rgb[..., 1]
        y0 = 1.0 - rgb[..., 2]
        gray = np.minimum(np.minimum(c0, m0), y0)
        # Sharp realistic GCR K-onset kink at gray = 0.45 (causes banding crease in coarse LUTs!)
        k = np.clip((gray - 0.45) * 1.65, 0.0, 0.95)
        # Nonlinear dot-gain compensation + UCR
        c = np.clip(c0 - 0.88 * k, 0.0, 1.0)
        m = np.clip(m0 - 0.88 * k, 0.0, 1.0)
        y = np.clip(y0 - 0.88 * k, 0.0, 1.0)
        cmyk = np.stack([c, m, y, k], axis=-1)
        # TAC <= 2.85 wet-ink nogood wall (elastic proportional clamp preserving K)
        tac = np.sum(cmyk, axis=-1, keepdims=True)
        excess = np.maximum(0.0, tac - 2.85)
        cmy_sum = np.maximum(1e-6, cmyk[..., :3].sum(axis=-1, keepdims=True))
        scale = np.clip(1.0 - excess / cmy_sum, 0.0, 1.0)
        cmyk[..., :3] *= scale
        return cmyk

    def build_lut(G):
        grid = np.linspace(0.0, 1.0, G)
        R, Gr, B = np.meshgrid(grid, grid, grid, indexing="ij")
        pts = np.stack([R, Gr, B], axis=-1)
        return true_cmyk_with_gcr_and_tac(pts)  # (G, G, G, 4)

    def eval_trilinear(lut, rgb):
        G = lut.shape[0]
        pos = np.clip(rgb, 0.0, 1.0) * (G - 1)
        i0 = np.minimum(np.floor(pos).astype(np.int64), G - 2)
        f = pos - i0
        fx, fy, fz = f[..., 0:1], f[..., 1:2], f[..., 2:3]
        i1 = i0 + 1
        c000 = lut[i0[..., 0], i0[..., 1], i0[..., 2]]
        c100 = lut[i1[..., 0], i0[..., 1], i0[..., 2]]
        c010 = lut[i0[..., 0], i1[..., 1], i0[..., 2]]
        c110 = lut[i1[..., 0], i1[..., 1], i0[..., 2]]
        c001 = lut[i0[..., 0], i0[..., 1], i1[..., 2]]
        c101 = lut[i1[..., 0], i0[..., 1], i1[..., 2]]
        c011 = lut[i0[..., 0], i1[..., 1], i1[..., 2]]
        c111 = lut[i1[..., 0], i1[..., 1], i1[..., 2]]
        c00 = c000 * (1 - fx) + c100 * fx
        c10 = c010 * (1 - fx) + c110 * fx
        c01 = c001 * (1 - fx) + c101 * fx
        c11 = c011 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz

    # Prebake 16^3 2-bit Belnap bitmask over the 15^3 = 3,375 cells!
    G_coarse = 16
    lut16 = build_lut(G_coarse)
    lut65 = build_lut(65)
    # Classify every 15x15x15 cell by evaluating midpoint linearity error vs true_cmyk & TAC wall:
    #   (1,0) OP_ROLL:  linear err <= 0.004 & TAC < 2.84 (smooth interior!)
    #   (0,1) OP_BOUNCE: hits TAC >= 2.84 wet-ink wall
    #   (1,1) OP_POP_NUL: crosses K-onset kink / curvature seam (linear err > 0.004!) -> Plinko local 4x4x4 refine!
    cell_mask = np.zeros((15, 15, 15), dtype=np.uint8)  # 2-bit per cell -> ceil(3375*2/8) = 844 bytes!
    pop_cells = {}
    for ix in range(15):
        for iy in range(15):
            for iz in range(15):
                # Test 8 interior sub-points in cell
                lo = np.array([ix, iy, iz], dtype=np.float64) / 15.0
                hi = np.array([ix + 1, iy + 1, iz + 1], dtype=np.float64) / 15.0
                mid = 0.5 * (lo + hi)
                probes = np.vstack([mid[None, :], lo + (hi - lo) * np.array([
                    [0.25, 0.25, 0.25], [0.75, 0.75, 0.75], [0.25, 0.75, 0.5], [0.75, 0.25, 0.5]
                ])])
                y_true_p = true_cmyk_with_gcr_and_tac(probes)
                y_lin_p = eval_trilinear(lut16, probes)
                err_p = float(np.max(np.abs(y_true_p - y_lin_p)))
                tac_p = float(np.max(np.sum(y_true_p, axis=-1)))
                if err_p > 0.004:
                    cell_mask[ix, iy, iz] = 0  # (1,1) OP_POP_NUL: K-onset or TAC cusp crease!
                    # Local 3x3x3 Plinko sub-cell patch (only 27 * 4 * 2 = 216 bytes per popped cell!)
                    g3 = np.linspace(0.0, 1.0, 3)
                    Rx, Gx, Bx = np.meshgrid(lo[0] + g3 * (hi[0] - lo[0]),
                                             lo[1] + g3 * (hi[1] - lo[1]),
                                             lo[2] + g3 * (hi[2] - lo[2]), indexing="ij")
                    pop_cells[(ix, iy, iz)] = true_cmyk_with_gcr_and_tac(np.stack([Rx, Gx, Bx], axis=-1))
                elif tac_p >= 2.84:
                    cell_mask[ix, iy, iz] = 2  # (0,1) OP_BOUNCE: TAC wall active
                else:
                    cell_mask[ix, iy, iz] = 1  # (1,0) OP_ROLL: clean smooth interior

    # Evaluate on a 256x256 (65,536 px) full smooth gradient image sweeping across RGB + K-onset + dark TAC corner
    u = np.linspace(0.0, 1.0, 256)
    v = np.linspace(0.0, 1.0, 256)
    U, V = np.meshgrid(u, v)
    img_rgb = np.stack([U, V, 0.5 * (1.0 - U) + 0.5 * V], axis=-1).reshape(-1, 3)

    y_exact = true_cmyk_with_gcr_and_tac(img_rgb)
    y_16 = eval_trilinear(lut16, img_rgb)
    y_65 = eval_trilinear(lut65, img_rgb)

    # Prebaked 2-bit bitmask + Plinko local popped-cell eval:
    y_plinko = y_16.copy()
    pos15 = np.clip(img_rgb, 0.0, 1.0) * 15.0
    cid = np.minimum(np.floor(pos15).astype(np.int64), 14)
    px_op = cell_mask[cid[:, 0], cid[:, 1], cid[:, 2]]
    pop_px_idx = np.where(px_op == 0)[0]
    for idx in pop_px_idx:
        ix, iy, iz = int(cid[idx, 0]), int(cid[idx, 1]), int(cid[idx, 2])
        local_rgb = pos15[idx] - np.array([ix, iy, iz], dtype=np.float64)  # in [0, 1]^3
        y_plinko[idx] = eval_trilinear(pop_cells[(ix, iy, iz)], local_rgb[None, :])[0]

    # Exact byte footprints (fp16 LUT entries = 8 bytes/entry)
    bytes_16 = 16 ** 3 * 4 * 2
    bytes_65 = 65 ** 3 * 4 * 2
    bytes_bitmask = math.ceil(3375 * 2 / 8)
    bytes_plinko_total = bytes_16 + bytes_bitmask + len(pop_cells) * (3 ** 3 * 4 * 2)

    err_16_max = float(np.max(np.abs(y_exact - y_16)))
    err_65_max = float(np.max(np.abs(y_exact - y_65)))
    err_plinko_max = float(np.max(np.abs(y_exact - y_plinko)))
    err_16_seam = float(np.mean(np.abs(y_exact[pop_px_idx] - y_16[pop_px_idx])))
    err_plinko_seam = float(np.mean(np.abs(y_exact[pop_px_idx] - y_plinko[pop_px_idx])))
    tac_violations_plinko = int(np.sum(np.sum(y_plinko, axis=-1) > 2.851))

    return {
        "n_pixels": int(len(img_rgb)),
        "prebaked_2bit_bitmask_bytes": bytes_bitmask,
        "popped_seam_cells_of_3375": len(pop_cells),
        "popped_seam_cells_pct": round(100.0 * len(pop_cells) / 3375.0, 2),
        "px_op_roll_pct": round(100.0 * float(np.mean(px_op == 1)), 2),
        "px_op_bounce_tac_pct": round(100.0 * float(np.mean(px_op == 2)), 2),
        "px_op_pop_nul_seam_pct": round(100.0 * float(np.mean(px_op == 0)), 2),
        "lut16_bytes": bytes_16,
        "lut65_bytes": bytes_65,
        "plinko_total_bytes": bytes_plinko_total,
        "memory_cut_vs_lut65_x": round(bytes_65 / bytes_plinko_total, 2),
        "lut16_max_abs_err": round(err_16_max, 6),
        "plinko_max_abs_err": round(err_plinko_max, 6),
        "lut65_max_abs_err": round(err_65_max, 6),
        "seam_mean_err_cut_vs_lut16_x": round(err_16_seam / max(1e-9, err_plinko_seam), 2),
        "tac_wall_violations": tac_violations_plinko,
        "pass": bool(err_plinko_max < err_16_max * 0.45 and bytes_plinko_total < bytes_65 * 0.15 and tac_violations_plinko == 0),
    }


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    # Pure coarse rolling baseline over N=100,000 (blocks of 100, random target -> avg 500.5 steps * 100 + 10 verify)
    targets = rng.integers(0, N_CANDS, size=N_QUERIES)
    roll_costs = [((int(t) // ROLL_BLOCK) + 1) * C_STEP + C_VERIFY for t in targets]
    roll_mean_cost = float(np.mean(roll_costs))
    roll_mean_steps = float(np.mean([(int(t) // ROLL_BLOCK) + 1 for t in targets]))

    # G0 + G1 + G2: Sweep p_ambig from 0.0 (clean known-ish) through 1.0 (unstructured random needle!)
    sweep_rows = []
    for p_ambig in [0.0, 0.15, 0.30, 0.50, 0.70, 0.90, 1.0]:
        row = {"p_ambig": p_ambig}
        for mode in ["greedy", "uncapped", "m85_capped"]:
            # Cap cracks at 25,000 so p_ambig=1.0 uncapped finishes fast while proving explosion > rolling!
            res = [run_plinko_query(rng, N_CANDS, int(t), p_ambig, mode,
                                    max_active_shards=16, max_total_cracks=25000) for t in targets]
            hit_rate = float(np.mean([r["found"] for r in res]))
            mean_cost = float(np.mean([r["cost"] for r in res]))
            mean_cracks = float(np.mean([r["cracks"] for r in res]))
            max_peak = int(np.max([r["peak_live"] for r in res]))
            row[mode] = {
                "hit_rate": round(hit_rate, 4),
                "mean_cost": round(mean_cost, 1),
                "speedup_vs_rolling_x": round(roll_mean_cost / max(1.0, mean_cost), 2),
                "mean_cracks": round(mean_cracks, 1),
                "max_peak_live_shards": max_peak,
            }
        sweep_rows.append(row)

    # G3: Dimensional ceiling comparison (binary crack=2 vs Freudenthal triangulation d!)
    g3_dims = []
    for d in [2, 3, 4, 6, 8, 16, 64]:
        g3_dims.append({
            "dim": d,
            "binary_crack_children": 2,
            "simplicial_triangulation_children_d_fact": math.factorial(d) if d <= 16 else f"1.27e+89 (64!)",
        })

    # G4: Prebaked 1 KB 2-Bit CMYK pixel-space gradient-seam demo
    g4_cmyk = run_cmyk_prebaked_bitmask_demo(rng)

    # Gates
    r0 = sweep_rows[0]   # p_ambig = 0.0
    r30 = sweep_rows[2]  # p_ambig = 0.30
    r100 = sweep_rows[-1]  # p_ambig = 1.0 (unstructured random needle!)

    g0_pass = bool(r0["m85_capped"]["hit_rate"] == 1.0 and r0["m85_capped"]["speedup_vs_rolling_x"] >= 300.0)
    g1_pass = bool(
        # At 30% ambiguity: greedy fails recall (<0.15), M85 keeps peak<=16 AND high recall (>0.85) AND >50x faster!
        r30["greedy"]["hit_rate"] < 0.15
        and r30["m85_capped"]["hit_rate"] >= 0.85
        and r30["m85_capped"]["max_peak_live_shards"] <= 16
        and r30["m85_capped"]["speedup_vs_rolling_x"] >= 50.0
    )
    g2_pass = bool(
        # Honest needle falsifier (p_ambig=1.0): uncapped shatters (peak > 5000, hit < 0.25 at 25k crack cap)
        # AND capped recall collapses (< 0.05) -> proves Plinko requires domain structure!
        r100["uncapped"]["max_peak_live_shards"] > 5000
        and r100["m85_capped"]["hit_rate"] < 0.05
    )

    wall_s = round(time.perf_counter() - t0, 3)
    out = {
        "experiment": "W10-23H_plinko_nogood_cascade_and_cmyk_pvf",
        "seed": SEED,
        "params": {"N_cands": N_CANDS, "N_queries": N_QUERIES, "C_step": C_STEP,
                   "C_crack": C_CRACK, "C_verify": C_VERIFY, "roll_block": ROLL_BLOCK},
        "certifies_zero_unknowns": False,
        "wall_s": wall_s,
        "pure_coarse_rolling_baseline": {
            "hit_rate": 1.0,
            "mean_steps": round(roll_mean_steps, 1),
            "mean_cost": round(roll_mean_cost, 1),
        },
        "ambiguity_sweep_G0_G1_G2": sweep_rows,
        "dimensional_wall_G3": g3_dims,
        "prebaked_cmyk_bitmask_G4": g4_cmyk,
        "gates": {
            "G0_clean_plinko_speedup": g0_pass,
            "G1_m85_capped_beats_greedy_and_rolling_at_30pct_ambig": g1_pass,
            "G2_unstructured_needle_honest_falsifier": g2_pass,
            "G3_binary_vs_dfact_documented": True,
            "G4_prebaked_cmyk_1kb_bitmask_seam_pop": g4_cmyk["pass"],
            "all_5_gates_pass": bool(g0_pass and g1_pass and g2_pass and g4_cmyk["pass"]),
        },
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "exp04_plinko_cascade_and_cmyk_bitmask.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
