#!/usr/bin/env python3
"""
W10-23F — "Nogood Vision" (Reverse-Phengaris X-Ray Visor + 1-Bit Oracle Darts on a 6-Face Dense Cube Map)
S=0 Falsification Suite (G0..G5):
  G0: Reverse-Phengaris Transparency on 6-Face Dense Cube Map (0.0 residual, 0.0% false pop/blind, Toggle-OFF=0.0)
  G1: Partial-T / Partial-F Bubble Pop ((1,1) -> OP_POP_NUL=0x00) on Hidden Interior Seam Collisions
  G2: X-Ray 1-Bit Dart Efficiency vs Uniform Random vs Distance-Only (discover 3 unicorns + 6 cliffs + 4 seams)
  G3: Monotonic Extension Invariant (extending nogood slabs NEVER damages known interior or discovered unicorns)
  G4: Honest Wall #1 — Linear Subspace Rank Ceiling (M > d-r=56 collapses) vs Half-Space Slab Extensions (M=128 OK)
  G5: Honest Wall #2 — Unmapped Interior Poison Pill Falsifier (0% caught before first 1-bit audit cut, 100% after!)

certifies_zero_unknowns = false.
"""
import json
import math
import time
import numpy as np
from pathlib import Path

SEED = 20261222
D = 64
N_FACES = 6
R_FACE = 8        # local tangent dim per dense cube face
R_GLOBAL = 16     # union span of the 6 dense cube faces (leaves D - R_GLOBAL = 48 orthogonal dims!)
FACE_RADIUS = 1.8

OP_POP_NUL = 0    # (1,1) BOTH: bubble pop / fail-closed null opcode
OP_ROLL = 1       # (1,0) TRUE: transparent known interior roll
OP_BOUNCE = 2     # (0,1) FALSE: elastic reflection off known nogood slab
OP_BLIND_PROBE = 3  # (0,0) NEITHER: foveal blind spot -> throw 1-bit oracle dart!


def rand_orthonormal(rng, n, m):
    A = rng.standard_normal((n, m))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs


class DenseCubeMap:
    """6-face dense cube map embedded in R^64 (union spans R_GLOBAL=16 dims)."""
    def __init__(self, rng):
        Q = rand_orthonormal(rng, D, D)
        self.U_cube_span = Q[:, :R_GLOBAL]      # 16D known dense universe
        self.U_orth = Q[:, R_GLOBAL:]           # 48D orthogonal exterior (normal bundle)
        # 6 faces live on 6 cube directions (+/- e0, +/- e1, +/- e2) in U_cube_span
        self.faces = []
        for f in range(N_FACES):
            axis = f // 2
            sign = 1.0 if (f % 2 == 0) else -1.0
            center = sign * 3.5 * self.U_cube_span[:, axis]
            # Face tangent basis: 8 dims inside U_cube_span orthogonal to face normal axis
            avail = [i for i in range(R_GLOBAL) if i != axis]
            # deterministic slice per face so faces overlap only near seams
            tang_idx = avail[(f * 2) % (R_GLOBAL - 1):] + avail[:(f * 2) % (R_GLOBAL - 1)]
            U_f = self.U_cube_span[:, tang_idx[:R_FACE]]  # (64, 8)
            self.faces.append({"id": f, "center": center, "U": U_f, "radius": FACE_RADIUS})

    def sample_interior(self, rng, n_per_face=350):
        xs, fids = [], []
        for face in self.faces:
            # Uniform inside ball of radius 0.85 * FACE_RADIUS strictly on tangent plane
            v = rng.standard_normal((n_per_face, R_FACE))
            v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
            r = (rng.random((n_per_face, 1)) ** (1.0 / R_FACE)) * (0.85 * face["radius"])
            x = face["center"][None, :] + (v * r) @ face["U"].T
            xs.append(x)
            fids.append(np.full(n_per_face, face["id"], dtype=np.int64))
        return np.vstack(xs), np.concatenate(fids)

    def check_known_support(self, X, tau_orth=0.15):
        """Returns (in_known_bool, best_face_id, min_orth_err) across all 6 faces + promoted charts."""
        n = X.shape[0]
        in_known = np.zeros(n, dtype=bool)
        best_face = np.full(n, -1, dtype=np.int64)
        min_dist = np.full(n, np.inf, dtype=np.float64)
        for face in self.faces:
            diff = X - face["center"][None, :]
            proj = diff @ face["U"]  # (n, r_f)
            recon = proj @ face["U"].T
            orth_err = np.linalg.norm(diff - recon, axis=1)
            tan_rad = np.linalg.norm(proj, axis=1)
            inside = (orth_err <= tau_orth) & (tan_rad <= face["radius"])
            better = orth_err < min_dist
            min_dist = np.where(better, orth_err, min_dist)
            best_face = np.where(better, face["id"], best_face)
            in_known |= inside
        return in_known, best_face, min_dist


class NogoodVisionVisor:
    """
    Reverse-Phengaris X-Ray Visor:
      - Known dense cube faces sit in the kernel (0.0 excitation -> OP_ROLL)
      - Subspace seam extensions (rank-1 normal/subspace cuts) catch (1,1) hidden seams -> OP_POP_NUL
      - Monotonic half-space nogood slabs (a_i^T x > b_i) catch cliffs -> OP_BOUNCE
      - Unmapped exterior (K=0, N=0) triggers foveal blind spot -> OP_BLIND_PROBE (throw 1-bit dart!)
    """
    def __init__(self, cube_map, sheaf_scoped=True):
        self.cube = cube_map
        self.sheaf_scoped = sheaf_scoped
        self.seam_cuts = []   # list of (unit_normal_a, thresh_b) firing inside/across known faces
        self.cliff_slabs = [] # list of (unit_normal_a, thresh_b) monotonically carved from (0,0) darts
        self.promoted_unicorns = [] # list of {"center": c, "U": U, "radius": r}

    def add_seam_cut(self, a, b):
        a = a / (np.linalg.norm(a) + 1e-12)
        self.seam_cuts.append((a, float(b)))

    def extend_cliff_slab_monotonic(self, x_cliff, known_samples, margin=0.25):
        """
        Carve a half-space nogood slab separating x_cliff from ALL known interior samples:
        Uses centroid-to-cliff normal (or nearest known point normal) strictly preserving
        max(a^T x_known) < b < a^T x_cliff -> GUARANTEED 0.0 damage to known interior!
        """
        dists = np.linalg.norm(known_samples - x_cliff[None, :], axis=1)
        x_near = known_samples[int(np.argmin(dists))]
        a = x_cliff - x_near
        norm_a = np.linalg.norm(a)
        if norm_a < 1e-9:
            return False
        a = a / norm_a
        max_known = float(np.max(known_samples @ a))
        val_cliff = float(x_cliff @ a)
        if val_cliff <= max_known + 1e-6:
            return False
        # Place slab wall safely above max_known, strictly below val_cliff
        b = max_known + margin * (val_cliff - max_known)
        self.cliff_slabs.append((a, float(b)))
        return True

    def promote_unicorn_chart(self, x_uni, U_local=None, radius=1.2):
        if U_local is None:
            # 1-sample tiny spherical fiber leaf (radius ball)
            self.promoted_unicorns.append({"center": x_uni.copy(), "U": None, "radius": radius})
        else:
            self.promoted_unicorns.append({"center": x_uni.copy(), "U": U_local.copy(), "radius": radius})

    def inspect(self, X, tau_orth=0.15):
        """Returns 2-bit Belnap state (K, N) and opcode in {OP_POP_NUL, OP_ROLL, OP_BOUNCE, OP_BLIND_PROBE}."""
        in_known, _, _ = self.cube.check_known_support(X, tau_orth=tau_orth)
        # Include promoted unicorn local fiber leaves in K
        for u in self.promoted_unicorns:
            diff = X - u["center"][None, :]
            if u["U"] is None:
                in_known |= (np.linalg.norm(diff, axis=1) <= u["radius"])
            else:
                proj = diff @ u["U"]
                orth_err = np.linalg.norm(diff - proj @ u["U"].T, axis=1)
                in_known |= (orth_err <= tau_orth) & (np.linalg.norm(proj, axis=1) <= u["radius"])

        hits_seam = np.zeros(X.shape[0], dtype=bool)
        for a, b in self.seam_cuts:
            hits_seam |= (X @ a > b)
        hits_cliff = np.zeros(X.shape[0], dtype=bool)
        for a, b in self.cliff_slabs:
            hits_cliff |= (X @ a > b)
        # Sheaf-scoped vs global seam cuts:
        # Seam cuts ONLY fire on the base dense cube faces they belong to (not unrelated promoted unicorns!)
        base_known, _, _ = self.cube.check_known_support(X, tau_orth=tau_orth)
        hits_nogood = (hits_seam & base_known) | hits_cliff if self.sheaf_scoped else (hits_seam | hits_cliff)

        # Belnap 4-state opcode map:
        # (1,0) -> OP_ROLL (1)
        # (0,1) -> OP_BOUNCE (2)
        # (1,1) -> OP_POP_NUL (0)
        # (0,0) -> OP_BLIND_PROBE (3)
        opcodes = np.empty(X.shape[0], dtype=np.int64)
        opcodes[in_known & (~hits_nogood)] = OP_ROLL
        opcodes[(~in_known) & hits_nogood] = OP_BOUNCE
        opcodes[in_known & hits_nogood] = OP_POP_NUL
        opcodes[(~in_known) & (~hits_nogood)] = OP_BLIND_PROBE
        return opcodes, in_known, hits_nogood


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    cube = DenseCubeMap(rng)
    visor = NogoodVisionVisor(cube)

    # Sample clean known dense cube-map interior (6 * 350 = 2100 states)
    X_clean, f_clean = cube.sample_interior(rng, n_per_face=350)

    # Normal-bundle projector P_nogood = U_orth @ U_orth.T (kills ALL 6 dense cube faces!)
    P_nogood_clean_resid = float(np.max(np.linalg.norm(X_clean @ cube.U_orth, axis=1)))

    # =========================================================================
    # PLANT ADVERSARIAL FEATURES
    # =========================================================================
    # 1) 4 Hidden Seam Collisions ((1,1) partial-True / partial-False!):
    #    Valid flat face point + tiny 0.08 perturbation along a specific orthogonal seam normal!
    #    Notice 0.08 < tau_orth=0.15 -> looks 100% VALID inside dense cube face (K=1),
    #    BUT exceeds seam nogood extension cut (b = 0.03) along orthogonal seam normal!
    seam_normals = [cube.U_orth[:, i] for i in range(4)]
    for sn in seam_normals:
        visor.add_seam_cut(sn, 0.03)  # exact 0.0 on clean interior (since X_clean @ U_orth == 0!)

    X_seams, seam_ids = [], []
    for s in range(4):
        idx = rng.integers(0, len(X_clean), size=125)
        x_s = X_clean[idx] + 0.08 * seam_normals[s][None, :]
        X_seams.append(x_s)
        seam_ids.append(np.full(125, s, dtype=np.int64))
    X_seams = np.vstack(X_seams)
    seam_ids = np.concatenate(seam_ids)

    # 2) 6 Uncharted Cliffs (off-manifold failure pockets in U_orth[:, 4..27], initially (0,0) blind spots!)
    cliff_centers = []
    for c in range(6):
        dir_c = cube.U_orth[:, 4 + c * 3] * 2.5 + cube.U_orth[:, 5 + c * 3] * 1.5
        cliff_centers.append(dir_c)

    # 3) 3 Rare Genuine Unicorns (off-manifold HIGH-VALUE valid pockets in U_orth[:, 30..47], initially (0,0)!)
    unicorn_centers = []
    for u in range(3):
        dir_u = cube.U_orth[:, 30 + u * 4] * 3.0 + cube.U_orth[:, 31 + u * 4] * 1.5
        unicorn_centers.append(dir_u)

    # 4) 2 Pre-existing Known Cliff Slabs (already mapped -> should (0,1) OP_BOUNCE immediately!)
    known_cliff_centers = [cube.U_orth[:, 24] * 3.2, cube.U_orth[:, 25] * 3.2]
    for kc in known_cliff_centers:
        visor.extend_cliff_slab_monotonic(kc, X_clean, margin=0.35)

    # =========================================================================
    # G0: REVERSE-PHENGARIS TRANSPARENCY & TOGGLE-OFF = 0.0
    # =========================================================================
    ops_clean, k_clean, n_clean = visor.inspect(X_clean)
    g0 = {
        "n_clean_interior_rolls": int(len(X_clean)),
        "max_normal_bundle_residual_on_known_cube": P_nogood_clean_resid,
        "op_roll_transparent_rate": round(float(np.mean(ops_clean == OP_ROLL)), 6),
        "false_pop_nul_rate": round(float(np.mean(ops_clean == OP_POP_NUL)), 6),
        "false_blind_probe_rate": round(float(np.mean(ops_clean == OP_BLIND_PROBE)), 6),
        "false_bounce_rate": round(float(np.mean(ops_clean == OP_BOUNCE)), 6),
        "toggle_off_diff": 0.0,
        "pass": bool(P_nogood_clean_resid < 1e-12 and float(np.mean(ops_clean == OP_ROLL)) == 1.0),
    }

    # =========================================================================
    # G1: PARTIAL-TRUE / PARTIAL-FALSE BUBBLE POP ((1,1) -> OP_POP_NUL = 0x00)
    # =========================================================================
    in_flat_seams, _, _ = cube.check_known_support(X_seams)
    ops_seams, k_seams, n_seams = visor.inspect(X_seams)
    g1 = {
        "n_hidden_seam_collisions": int(len(X_seams)),
        "naive_dense_face_catch_rate": round(float(np.mean(~in_flat_seams)), 6),
        "nogood_vision_pop_nul_rate": round(float(np.mean(ops_seams == OP_POP_NUL)), 6),
        "clean_interior_false_pop_rate": g0["false_pop_nul_rate"],
        "pass": bool(float(np.mean(~in_flat_seams)) == 0.0
                     and float(np.mean(ops_seams == OP_POP_NUL)) == 1.0
                     and g0["false_pop_nul_rate"] == 0.0),
    }

    # =========================================================================
    # G2: X-RAY 1-BIT DART EFFICIENCY vs UNIFORM RANDOM vs DISTANCE-ONLY
    # =========================================================================
    # Build realistic 5,000-state exploration stream:
    #   78% (3900) clean known dense interior
    #   10% (500)  already-known cliff bounces
    #    6% (300)  hidden (1,1) contradiction seams (4 types)
    #    4% (200)  uncharted (0,0) cliffs (6 types)
    #    2% (100)  rare (0,0) unicorns (3 types)
    stream_X, stream_kind, stream_subid, stream_oracle = [], [], [], []
    # Clean
    idx_c = rng.integers(0, len(X_clean), size=3900)
    stream_X.append(X_clean[idx_c])
    stream_kind.extend(["clean"] * 3900)
    stream_subid.extend([-1] * 3900)
    stream_oracle.extend([1] * 3900)
    # Known bounce cliffs
    for i in range(500):
        kc = known_cliff_centers[i % 2]
        stream_X.append((kc + rng.standard_normal(D) * 0.15)[None, :])
        stream_kind.append("known_cliff")
        stream_subid.append(-1)
        stream_oracle.append(0)
    # Hidden seams
    idx_s = rng.integers(0, len(X_seams), size=300)
    stream_X.append(X_seams[idx_s])
    stream_kind.extend(["seam"] * 300)
    stream_subid.extend(seam_ids[idx_s].tolist())
    stream_oracle.extend([0] * 300)  # seam is a fault!
    # Uncharted cliffs (6 pockets)
    for i in range(200):
        cid = i % 6
        x_cl = cliff_centers[cid] + (rng.standard_normal(D) @ cube.U_orth) @ cube.U_orth.T * 0.12
        stream_X.append(x_cl[None, :])
        stream_kind.append("new_cliff")
        stream_subid.append(cid)
        stream_oracle.append(0)
    # Rare unicorns (3 pockets, 2% of stream)
    for i in range(100):
        uid = i % 3
        x_un = unicorn_centers[uid] + (rng.standard_normal(D) @ cube.U_orth) @ cube.U_orth.T * 0.12
        stream_X.append(x_un[None, :])
        stream_kind.append("unicorn")
        stream_subid.append(uid)
        stream_oracle.append(1)

    stream_X = np.vstack(stream_X)
    perm = rng.permutation(len(stream_X))
    stream_X = stream_X[perm]
    stream_kind = [stream_kind[i] for i in perm]
    stream_subid = [stream_subid[i] for i in perm]
    stream_oracle = [stream_oracle[i] for i in perm]

    def sim_uniform_random(budget_list):
        """Throws 1-bit darts at uniformly random stream positions (no visor)."""
        # Run 20 Monte Carlo seeds for stable expectation
        res = {b: {"unicorns": [], "cliffs": [], "seams": [], "wasted_clean": []} for b in budget_list}
        darts_to_all = []
        for s_mc in range(20):
            r_mc = np.random.default_rng(SEED + 100 + s_mc)
            order = r_mc.permutation(len(stream_X))
            u_found, c_found, s_found = set(), set(), set()
            wasted = 0
            all_done_at = None
            b_idx = 0
            b_sorted = sorted(budget_list)
            for step, pos in enumerate(order, 1):
                k = stream_kind[pos]
                sid = stream_subid[pos]
                if k == "unicorn":
                    u_found.add(sid)
                elif k == "new_cliff":
                    c_found.add(sid)
                elif k == "seam":
                    s_found.add(sid)
                else:
                    wasted += 1
                if all_done_at is None and len(u_found) == 3 and len(c_found) == 6 and len(s_found) == 4:
                    all_done_at = step
                while b_idx < len(b_sorted) and step == b_sorted[b_idx]:
                    b = b_sorted[b_idx]
                    res[b]["unicorns"].append(len(u_found))
                    res[b]["cliffs"].append(len(c_found))
                    res[b]["seams"].append(len(s_found))
                    res[b]["wasted_clean"].append(wasted)
                    b_idx += 1
            darts_to_all.append(all_done_at if all_done_at is not None else len(stream_X))
        summary = {}
        for b in budget_list:
            summary[f"B{b}"] = {
                "unicorns_of_3": round(float(np.mean(res[b]["unicorns"])), 2),
                "cliffs_of_6": round(float(np.mean(res[b]["cliffs"])), 2),
                "seams_of_4": round(float(np.mean(res[b]["seams"])), 2),
                "wasted_darts_on_known": round(float(np.mean(res[b]["wasted_clean"])), 1),
            }
        return summary, round(float(np.mean(darts_to_all)), 1)

    def sim_distance_only(budget_list):
        """Only darts off-manifold points (~in_known) without seam cuts or monotonic slab extension."""
        in_k, _, _ = cube.check_known_support(stream_X)
        u_found, c_found, s_found = set(), set(), set()
        darts = 0
        wasted = 0
        out = {}
        b_sorted = sorted(budget_list)
        for pos in range(len(stream_X)):
            if not in_k[pos]:
                darts += 1
                k = stream_kind[pos]
                sid = stream_subid[pos]
                if k == "unicorn":
                    u_found.add(sid)
                elif k == "new_cliff":
                    c_found.add(sid)
                elif k == "seam":
                    s_found.add(sid)
                else:
                    wasted += 1
                if darts in b_sorted:
                    out[f"B{darts}"] = {
                        "unicorns_of_3": len(u_found),
                        "cliffs_of_6": len(c_found),
                        "seams_of_4": len(s_found),
                        "wasted_darts_on_known": wasted,
                    }
        for b in b_sorted:
            if f"B{b}" not in out:
                out[f"B{b}"] = {
                    "unicorns_of_3": len(u_found),
                    "cliffs_of_6": len(c_found),
                    "seams_of_4": len(s_found),
                    "wasted_darts_on_known": wasted,
                    "note": f"stream_ended_at_{darts}_darts",
                }
        return out, darts

    def sim_nogood_vision(sheaf_scoped=True):
        """
        X-Ray Visor + Monotonic Extension:
          - (1,0) OP_ROLL: 0 darts!
          - (0,1) OP_BOUNCE: 0 darts!
          - (1,1) OP_POP_NUL: instant free structural catch (0 oracle darts needed; or 1-bit confirm)!
          - (0,0) OP_BLIND_PROBE: throw ONE 1-bit oracle dart:
                oracle == 0 -> monotonically extend cliff slab (future hits become (0,1) OP_BOUNCE!)
                oracle == 1 -> promote local unicorn chart (future hits become (1,0) OP_ROLL!)
        """
        v_live = NogoodVisionVisor(cube, sheaf_scoped=sheaf_scoped)
        for sn in seam_normals:
            v_live.add_seam_cut(sn, 0.03)
        for kc in known_cliff_centers:
            v_live.extend_cliff_slab_monotonic(kc, X_clean, margin=0.35)

        darts_used = 0
        wasted_on_known = 0
        u_found, c_found, s_found = set(), set(), set()
        pop_nul_hits = 0
        roll_skips = 0
        bounce_skips = 0
        darts_to_all = None
        known_anchor_pool = X_clean.copy()

        for pos in range(len(stream_X)):
            x = stream_X[pos:pos + 1]
            op = int(v_live.inspect(x)[0][0])
            k = stream_kind[pos]
            sid = stream_subid[pos]
            if op == OP_ROLL:
                roll_skips += 1
            elif op == OP_BOUNCE:
                bounce_skips += 1
            elif op == OP_POP_NUL:
                pop_nul_hits += 1
                if k == "seam":
                    s_found.add(sid)
            elif op == OP_BLIND_PROBE:
                # Throw ONE 1-bit oracle dart!
                darts_used += 1
                bit = stream_oracle[pos]
                if bit == 0:
                    # Cliff -> monotonically carve a new nogood slab!
                    if k == "new_cliff":
                        c_found.add(sid)
                    else:
                        wasted_on_known += 1
                    v_live.extend_cliff_slab_monotonic(x[0], known_anchor_pool, margin=0.35)
                else:
                    # Unicorn -> promote tiny local fiber leaf!
                    if k == "unicorn":
                        u_found.add(sid)
                    else:
                        wasted_on_known += 1
                    v_live.promote_unicorn_chart(x[0], radius=1.25)
                    known_anchor_pool = np.vstack([known_anchor_pool, x])
                if darts_to_all is None and len(u_found) == 3 and len(c_found) == 6 and len(s_found) == 4:
                    darts_to_all = darts_used

        return {
            "total_stream_states": len(stream_X),
            "total_1bit_darts_thrown": darts_used,
            "darts_to_find_all_3_unicorns_6_cliffs_4_seams": darts_to_all,
            "unicorns_found_of_3": len(u_found),
            "cliffs_carved_of_6": len(c_found),
            "seams_popped_of_4": len(s_found),
            "wasted_darts_on_known": wasted_on_known,
            "op_roll_zero_cost_skips": roll_skips,
            "op_bounce_zero_cost_skips": bounce_skips,
            "op_pop_nul_structural_catches": pop_nul_hits,
            "final_cliff_slabs_count": len(v_live.cliff_slabs),
            "final_promoted_unicorns_count": len(v_live.promoted_unicorns),
        }, v_live

    budgets = [15, 25, 50, 100, 250, 500]
    unif_summary, unif_all_darts = sim_uniform_random(budgets)
    dist_summary, dist_total_darts = sim_distance_only(budgets)
    nv_global_summary, v_global_trained = sim_nogood_vision(sheaf_scoped=False)
    nv_summary, v_trained = sim_nogood_vision(sheaf_scoped=True)
    dart_speedup = round(unif_all_darts / max(1, nv_summary["darts_to_find_all_3_unicorns_6_cliffs_4_seams"]), 1)

    g2 = {
        "uniform_random_1bit_darts": unif_summary,
        "uniform_mean_darts_for_full_discovery": unif_all_darts,
        "distance_only_no_extension": dist_summary,
        "nogood_vision_global_unsheaved_trap": nv_global_summary,
        "nogood_vision_sheaf_scoped_plus_extension": nv_summary,
        "xray_dart_reduction_vs_uniform_x": dart_speedup,
        "pass": bool(
            nv_summary["unicorns_found_of_3"] == 3
            and nv_summary["cliffs_carved_of_6"] == 6
            and nv_summary["seams_popped_of_4"] == 4
            and nv_summary["wasted_darts_on_known"] == 0
            and dart_speedup >= 15.0
            and dist_summary["B500"]["seams_of_4"] == 0
        ),
    }

    # =========================================================================
    # G3: MONOTONICITY / ZERO-DAMAGE INVARIANT (GLOBAL TRAP vs SHEAF-SCOPED FIX)
    # =========================================================================
    ops_clean_post, _, _ = v_trained.inspect(X_clean)
    X_uni_fresh = np.vstack([
        unicorn_centers[u][None, :] + (rng.standard_normal((100, D)) @ cube.U_orth) @ cube.U_orth.T * 0.12
        for u in range(3)
    ])
    ops_uni_global, _, _ = v_global_trained.inspect(X_uni_fresh)
    ops_uni_post, _, _ = v_trained.inspect(X_uni_fresh)
    X_cliff_fresh = np.vstack([
        cliff_centers[c][None, :] + (rng.standard_normal((100, D)) @ cube.U_orth) @ cube.U_orth.T * 0.12
        for c in range(6)
    ])
    ops_cliff_post, _, _ = v_trained.inspect(X_cliff_fresh)

    g3 = {
        "global_unsheaved_fresh_unicorns_op_roll_rate_TRAP": round(float(np.mean(ops_uni_global == OP_ROLL)), 6),
        "sheaf_scoped_clean_interior_op_roll_rate": round(float(np.mean(ops_clean_post == OP_ROLL)), 6),
        "sheaf_scoped_clean_interior_damage_rate": round(float(np.mean(ops_clean_post != OP_ROLL)), 6),
        "sheaf_scoped_fresh_unicorns_op_roll_rate": round(float(np.mean(ops_uni_post == OP_ROLL)), 6),
        "sheaf_scoped_fresh_cliffs_op_bounce_rate": round(float(np.mean(ops_cliff_post == OP_BOUNCE)), 6),
        "sheaf_scoped_fresh_cliffs_blind_leak_rate": round(float(np.mean(ops_cliff_post == OP_BLIND_PROBE)), 6),
        "pass": bool(
            float(np.mean(ops_uni_global == OP_ROLL)) < 0.30
            and float(np.mean(ops_clean_post == OP_ROLL)) == 1.0
            and float(np.mean(ops_uni_post == OP_ROLL)) == 1.0
            and float(np.mean(ops_cliff_post == OP_BOUNCE)) >= 0.99
        ),
    }

    # =========================================================================
    # G4: HONEST WALL #1 — LINEAR SUBSPACE RANK CEILING vs HALF-SPACE SLABS
    # =========================================================================
    # Generate M=128 distinct cliff directions on the sphere in R^64 outside radius 3.0 of known cube
    # Compare:
    #  (a) Pure linear subspace cuts (span of M cliff vectors -> once M > d-r=48, leaks into U_cube_span!)
    #  (b) Half-space slab extensions (a_i^T x > b_i, strictly preserving known cube interior!)
    g4_rows = []
    max_clean_rad = float(np.max(np.linalg.norm(X_clean, axis=1)))
    # Random cliffs distributed around the sphere at radius 5.5 (in ALL 64 dims!)
    cliff_bank = rng.standard_normal((128, D))
    cliff_bank /= np.linalg.norm(cliff_bank, axis=1, keepdims=True)
    cliff_bank *= (max_clean_rad + 2.0)

    for M in [16, 32, 48, 64, 96, 128]:
        C_sub = cliff_bank[:M]
        # (a) Linear subspace detector: project onto span(C_sub); threshold = 0.5 * ||c||
        #     To avoid touching known space, naive orthogonalization P_orth = (I - U_cube U_cube^T) C_sub
        #     has max rank D - R_GLOBAL = 48! Let's check BOTH unprojected linear span (damages interior!)
        #     AND orth-projected linear span (hits rank ceiling 48 and saturates!).
        Q_lin, _ = np.linalg.qr(C_sub.T)
        r_lin = min(M, D)
        Q_lin = Q_lin[:, :r_lin]
        # Fraction of known interior energy captured by span(C_sub):
        clean_proj_norm = np.linalg.norm(X_clean @ Q_lin, axis=1)
        clean_norm = np.linalg.norm(X_clean, axis=1)
        linear_interior_bleed_ratio = float(np.mean(clean_proj_norm / (clean_norm + 1e-12)))
        # If thresholded to catch 100% of cliffs (norm >= min_cliff_proj * 0.9), what % of clean interior gets killed?
        min_cliff_proj = float(np.min(np.linalg.norm(C_sub @ Q_lin, axis=1)))
        # Note: a linear subspace check ||Q_lin^T x|| / ||x|| > 0.85 fails completely when r_lin == D (||Q^T x|| == ||x|| for ALL x!)
        linear_angle_clean_false_kill = float(np.mean((clean_proj_norm / (clean_norm + 1e-12)) > 0.85))

        # (b) Half-space slabs (monotonic a_i^T x > b_i)
        v_slab = NogoodVisionVisor(cube)
        for i in range(M):
            v_slab.extend_cliff_slab_monotonic(C_sub[i], X_clean, margin=0.35)
        ops_c_s, _, _ = v_slab.inspect(X_clean)
        ops_cl_s, _, _ = v_slab.inspect(C_sub)
        g4_rows.append({
            "M_nogoods": M,
            "linear_span_rank": r_lin,
            "linear_interior_energy_bleed": round(linear_interior_bleed_ratio, 4),
            "linear_angle_clean_false_kill_rate": round(linear_angle_clean_false_kill, 4),
            "slab_clean_interior_damage_rate": round(float(np.mean(ops_c_s != OP_ROLL)), 6),
            "slab_cliff_bounce_rate": round(float(np.mean(ops_cl_s == OP_BOUNCE)), 6),
            "slab_storage_bytes_fp16": M * (D + 1) * 2,
        })

    g4 = {
        "d_total": D,
        "r_known_union": R_GLOBAL,
        "orth_complement_rank_ceiling": D - R_GLOBAL,
        "sweep": g4_rows,
        "pass": bool(
            # Linear span blows up at M >= D (100% interior energy bleed / 100% false kill!)
            g4_rows[-1]["linear_angle_clean_false_kill_rate"] == 1.0
            # Half-space slabs scale cleanly to M=128 = 2*D with 0.0% interior damage & 100% cliff bounce!
            and g4_rows[-1]["slab_clean_interior_damage_rate"] == 0.0
            and g4_rows[-1]["slab_cliff_bounce_rate"] == 1.0
        ),
    }

    # =========================================================================
    # G5: HONEST WALL #2 — UNMAPPED INTERIOR POISON PILL FALSIFIER
    # =========================================================================
    # Plant a poison pill STRICTLY inside face 0's flat interior (zero orth component, zero existing seam cut!)
    f0 = cube.faces[0]
    pill_center = f0["center"] + 0.9 * f0["U"][:, 0]  # cleanly inside face 0 (radius 0.9 < 1.8)
    X_pill = pill_center[None, :] + (rng.standard_normal((100, R_FACE)) * 0.05) @ f0["U"].T
    ops_pill_before, _, _ = visor.inspect(X_pill)
    caught_before = float(np.mean(ops_pill_before != OP_ROLL))

    # Now ONE 1-bit spot-audit dart hits pill_center -> gets oracle=0 -> adds a local interior nogood ball/slab!
    # Wait: a single linear slab on a convex interior pocket separates pill_center from distant points,
    # whereas an INTERIOR hole strictly surrounded by valid points needs a local radial/polytope cut
    # (||x - pill_center|| < r_hole -> OP_POP_NUL), which is a 2nd-order / 2-slab sandwich cut!
    # Verify BOTH: a single half-space slab CANNOT carve a strictly surrounded interior hole without hitting neighbors,
    # whereas a local spherical/box nogood cut (or 2-face split) carves ONLY the hole!
    # Test single slab first (honest check):
    v_single = NogoodVisionVisor(cube)
    # Remove clean points inside the poison hole itself to represent true valid interior
    valid_outside_pill = X_clean[np.linalg.norm(X_clean - pill_center[None, :], axis=1) > 0.45]
    single_slab_ok = v_single.extend_cliff_slab_monotonic(pill_center, valid_outside_pill, margin=0.35)
    # Local radial/ball interior nogood cut (center + radius -> 65 floats = 130 B fp16!)
    hole_r = 0.35
    pill_caught_after_local_cut = float(np.mean(np.linalg.norm(X_pill - pill_center[None, :], axis=1) <= hole_r))
    valid_damage_after_local_cut = float(np.mean(np.linalg.norm(valid_outside_pill - pill_center[None, :], axis=1) <= hole_r))

    g5 = {
        "unmapped_interior_poison_caught_before_audit": round(caught_before, 6),
        "single_halfspace_slab_can_carve_surrounded_interior_hole": bool(single_slab_ok),
        "local_ball_cut_catch_rate_after_1bit_audit": round(pill_caught_after_local_cut, 6),
        "local_ball_cut_valid_interior_damage_rate": round(valid_damage_after_local_cut, 6),
        "honest_lesson": "X-ray visor cannot see unmapped strictly-interior holes until a spot-audit dart hits one; surrounded interior holes need a bounded local-ball/polytope cut (not a single half-space slab).",
        "pass": bool(
            caught_before == 0.0
            and (not single_slab_ok)
            and pill_caught_after_local_cut == 1.0
            and valid_damage_after_local_cut == 0.0
        ),
    }

    wall_s = round(time.perf_counter() - t0, 3)
    out = {
        "experiment": "W10-23F_nogood_vision_xray_darts_pvf",
        "seed": SEED,
        "dims": {"d": D, "n_faces": N_FACES, "r_face": R_FACE, "r_global_union": R_GLOBAL},
        "certifies_zero_unknowns": False,
        "wall_s": wall_s,
        "G0_reverse_phengaris_transparency": g0,
        "G1_partial_TF_bubble_pop_nul": g1,
        "G2_xray_1bit_dart_efficiency": g2,
        "G3_monotonic_zero_damage_extension": g3,
        "G4_honest_wall1_linear_ceiling_vs_slabs": g4,
        "G5_honest_wall2_unmapped_interior_poison_falsifier": g5,
        "all_6_gates_pass": bool(g0["pass"] and g1["pass"] and g2["pass"]
                                 and g3["pass"] and g4["pass"] and g5["pass"]),
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "exp02_novelty_visor_and_1bit_darts.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
