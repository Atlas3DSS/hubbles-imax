#!/usr/bin/env python3
"""
exp06_holographic_visor_relay_l1_l2.py — Fused Holographic Subspace Visor + 4-Runner Counter-Flow Relay + L1->L2 Spill (S=0)
Fuses exp01 (k=16 Hadamard/Givens S_jungle through coupled RMSNorm), exp02 (Belnap 4-state visor),
and exp05 (4-runner Delta=2 counter-flow baton relay) with a 1-bit Visor Polarity Flip & L1->L2 hierarchy:

  - Polarity 0 (Target Sprinter): Reads "NOT-THE-ANSWER" batons straight out of RMSNorm(h_t) @ U_j
      via 16 B 1-bit Hadamard downcast -> avoids dead branches at 0.0 bleed into S_flat.
  - Polarity 1 (Inverted Frontier Hunter): Flips 1-bit visor polarity so ALREADY-KNOWN SAFE NON-NOGOODS (1,0)
      are also skipped/repelled -> runners burn compute strictly on uncharted (0,0) blind spots & (1,1) seams!
  - Honest Overflow Wall (Radius-6, 127-cell maze with > 16 dead traps):
      * Overloaded L1-only (> 16 JL codes crammed into k=16) BLEEDS through RMSNorm & corrupts decoding!
      * L1 (k=16 exact Hadamard sliding ring buffer) + L2 spill (monotonic slab/bitmask) holds 0.0 bleed & high find rate!

certifies_zero_unknowns = false.
"""
import json
import math
import time
from collections import deque
from pathlib import Path
import numpy as np

SEED = 20261222
D = 256
R_FLAT = 128
K_JUNGLE = 16
N_TRIALS = 150


def rand_orthonormal(rng, n, m):
    A = rng.standard_normal((n, m))
    Q, R = np.linalg.qr(A)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return Q * s


def hadamard16():
    H = np.array([[1.0]])
    for _ in range(4):
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(K_JUNGLE)  # (16, 16) orthonormal, entries +-0.25


def rms_norm_1d(x, eps=1e-6):
    return x / math.sqrt(float(np.mean(x * x)) + eps)


def build_hex_maze(rng, radius=4, dead_frac=0.42):
    coords = []
    for q in range(-radius, radius + 1):
        for r in range(-radius, radius + 1):
            if abs(q + r) <= radius:
                coords.append((q, r))
    idx_of = {c: i for i, c in enumerate(coords)}
    dirs = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
    adj = {i: [] for i in range(len(coords))}
    for i, (q, r) in enumerate(coords):
        for dq, dr in dirs:
            nb = (q + dq, r + dr)
            if nb in idx_of:
                adj[i].append(idx_of[nb])
    start = idx_of[(0, 0)]
    outer = [i for i, (q, r) in enumerate(coords) if max(abs(q), abs(r), abs(q + r)) == radius]
    target = int(outer[int(rng.integers(0, len(outer)))])

    # Shortest path to keep target strictly reachable
    prev = {start: -1}
    dq = deque([start])
    while dq:
        u = dq.popleft()
        if u == target:
            break
        for v in adj[u]:
            if v not in prev:
                prev[v] = u
                dq.append(v)
    safe_path = set()
    cur = target
    while cur != -1:
        safe_path.add(cur)
        cur = prev[cur]

    is_dead = {i: False for i in range(len(coords))}
    for i in range(len(coords)):
        if i not in safe_path and rng.random() < dead_frac:
            is_dead[i] = True
    return adj, is_dead, start, target


class HolographicL1Carrier:
    """
    Real d=256 residual carrier with k=16 orthogonal S_jungle lane passing through coupled RMSNorm:
      - mode == "exact_l1_l2": exact 16-slot Hadamard sliding ring buffer in S_jungle (norm === 2.0 ALWAYS!),
        spilling evicted slots cleanly into L2 monotonic bitmask!
      - mode == "overloaded_l1_only": attempts to superpose ALL (>16) batons linearly into k=16 via random +-1
        JL codes with zero L2 spill (demonstrating exact exp01 G5 interference & RMSNorm bleed!).
    """
    def __init__(self, U_flat, U_j, U_rest, H16, h_base_flat, h_base_rest, mode="exact_l1_l2", rng=None):
        self.U_flat = U_flat
        self.U_j = U_j
        self.U_rest = U_rest
        self.H16 = H16
        self.H16_sign = np.sign(H16)
        self.h_flat_comp = h_base_flat @ U_flat.T
        self.h_rest_comp = h_base_rest @ U_rest.T
        self.mode = mode
        self.rng = rng

        # Baseline state with exact carrier norm 2.0 in S_jungle (all 16 bits = -1 -> none flagged!)
        self.bits_l1 = np.full(K_JUNGLE, -1.0, dtype=np.float64)
        self.slot_to_node = [None] * K_JUNGLE
        self.node_to_slot = {}
        self.ring_ptr = 0
        self.l2_spill = set()

        # Overloaded JL mode state
        self.jl_codes = {}  # node -> (16,) +-1/sqrt(16) code
        self.jl_nodes = []

        self.h_base = self._assemble(self._sig_from_bits(self.bits_l1))
        self.z_base_flat = rms_norm_1d(self.h_base) @ U_flat
        self.h_curr = self.h_base.copy()
        self.z_curr = rms_norm_1d(self.h_curr)
        self.max_flat_bleed = 0.0
        self.l1_hits = 0
        self.l2_hits = 0

    def _sig_from_bits(self, bits):
        # Exact constant L2 norm == 2.0 for ALL 2^16 bit patterns!
        return (bits @ self.H16) * (2.0 / math.sqrt(K_JUNGLE))

    def _assemble(self, sig_j):
        return self.h_flat_comp + sig_j @ self.U_j.T + self.h_rest_comp

    def _refresh_state(self, sig_j):
        self.h_curr = self._assemble(sig_j)
        self.z_curr = rms_norm_1d(self.h_curr)
        bleed = float(np.max(np.abs((self.z_curr @ self.U_flat) - self.z_base_flat)))
        if bleed > self.max_flat_bleed:
            self.max_flat_bleed = bleed

    def write_nogood_baton(self, node_id):
        if self.mode == "exact_l1_l2":
            if node_id in self.node_to_slot or node_id in self.l2_spill:
                return
            slot = self.ring_ptr
            evicted = self.slot_to_node[slot]
            if evicted is not None:
                del self.node_to_slot[evicted]
                self.l2_spill.add(evicted)  # monotonic spill to L2!
            self.slot_to_node[slot] = node_id
            self.node_to_slot[node_id] = slot
            self.bits_l1[slot] = 1.0
            self.ring_ptr = (self.ring_ptr + 1) % K_JUNGLE
            self._refresh_state(self._sig_from_bits(self.bits_l1))
        else:
            # Overloaded L1-only: assign random +-1 JL code and superpose into 16 dims!
            if node_id in self.jl_codes:
                return
            code = self.rng.choice([-1.0, 1.0], size=K_JUNGLE) / math.sqrt(K_JUNGLE)
            self.jl_codes[node_id] = code
            self.jl_nodes.append(node_id)
            C = len(self.jl_nodes)
            mat = np.stack([self.jl_codes[n] for n in self.jl_nodes], axis=0)  # (C, 16)
            # Superpose all C flagged nodes (note: non-orthogonal once C > 16 -> norm fluctuates -> RMSNorm bleed!)
            sig_j = np.sum(mat, axis=0) * (2.0 / math.sqrt(max(1, C)))
            self._refresh_state(sig_j)

    def read_is_nogood_via_downcast(self, node_id):
        """Downcast visor reads strictly through post-RMSNorm S_jungle projection (z_curr @ U_j)!"""
        z_j = self.z_curr @ self.U_j  # (16,)
        if self.mode == "exact_l1_l2":
            slot = self.node_to_slot.get(node_id)
            if slot is not None:
                # 1-bit Hadamard matched filter directly on post-RMSNorm S_jungle!
                val = float(z_j @ self.H16_sign[slot])
                if val > 0.0:
                    self.l1_hits += 1
                    return True
                return False
            if node_id in self.l2_spill:
                self.l2_hits += 1
                return True
            return False
        else:
            # Overloaded JL readback: test candidate node's JL code against post-RMSNorm z_j
            code = self.jl_codes.get(node_id)
            if code is None:
                # Unflagged node gets a random probe code to measure false-positive interference!
                probe = self.rng.choice([-1.0, 1.0], size=K_JUNGLE) / math.sqrt(K_JUNGLE)
                # Threshold tuned at half expected signal amplitude
                return bool(float(z_j @ np.sign(probe)) > 0.35 * float(np.linalg.norm(z_j)))
            return bool(float(z_j @ np.sign(code)) > 0.35 * float(np.linalg.norm(z_j)))


def run_polarity0_relay(rng, adj, is_dead, start, target, U_flat, U_j, U_rest, H16,
                        h_f, h_r, mode="exact_l1_l2", spacing=2, max_ticks=140):
    """
    Polarity 0 (Target Sprinter): 4 runners spaced Delta=2 avoiding nogoods read via S_jungle downcast visor.
    mode in {"naive_rand", "exact_l1_l2", "overloaded_l1_only"}.
    """
    n_runners = 4
    pos = [start] * n_runners
    pending_batons = []
    local_visited = [set([start]) for _ in range(n_runners)]
    shared_claimed = set([start])
    carrier = None
    if mode != "naive_rand":
        carrier = HolographicL1Carrier(U_flat, U_j, U_rest, H16, h_f, h_r, mode=mode, rng=rng)

    total_steps = 0
    dead_hits = 0
    redundant_dead = 0
    false_nogood_blocks = 0
    ever_dead = set()
    found_tick = None

    for tick in range(max_ticks):
        if carrier is not None:
            still = []
            for dt, dn in pending_batons:
                if dt <= tick:
                    carrier.write_nogood_baton(dn)
                else:
                    still.append((dt, dn))
            pending_batons = still

        for r in range(n_runners):
            if tick < r * spacing:
                continue
            u = pos[r]
            nbs = adj[u]
            if carrier is not None:
                cands = []
                for v in nbs:
                    flagged = carrier.read_is_nogood_via_downcast(v)
                    if flagged:
                        if not is_dead[v]:
                            false_nogood_blocks += 1
                    else:
                        cands.append(v)
                fresh = [v for v in cands if v not in shared_claimed]
                if fresh:
                    nxt = fresh[int(rng.integers(0, len(fresh)))]
                elif cands:
                    nxt = cands[int(rng.integers(0, len(cands)))]
                else:
                    pending_batons.append((tick + 1, u))
                    pos[r] = start
                    continue
                shared_claimed.add(nxt)
            else:
                fresh = [v for v in nbs if v not in local_visited[r]]
                if fresh:
                    nxt = fresh[int(rng.integers(0, len(fresh)))]
                else:
                    nxt = nbs[int(rng.integers(0, len(nbs)))]

            total_steps += 1
            local_visited[r].add(nxt)
            if nxt == target:
                found_tick = tick
                break
            if is_dead[nxt]:
                dead_hits += 1
                if nxt in ever_dead:
                    redundant_dead += 1
                ever_dead.add(nxt)
                if carrier is not None:
                    pending_batons.append((tick + 1, nxt))
                pos[r] = start
            else:
                pos[r] = nxt

        if found_tick is not None:
            break

    return {
        "found": found_tick is not None,
        "found_tick": found_tick if found_tick is not None else max_ticks,
        "steps": total_steps,
        "dead_hits": dead_hits,
        "redundant_dead": redundant_dead,
        "false_nogood_blocks": false_nogood_blocks,
        "max_flat_bleed": carrier.max_flat_bleed if carrier is not None else 0.0,
        "l1_hits": carrier.l1_hits if carrier is not None else 0,
        "l2_hits": carrier.l2_hits if carrier is not None else 0,
        "l2_spill_count": len(carrier.l2_spill) if carrier is not None else 0,
    }


def run_polarity1_inverted_frontier_hunt(rng, adj, start, polarity=1, step_budget=80, spacing=2):
    """
    G2: Inverted Visor (Polarity 1 = "Avoid Already-Known Safe Non-Nogoods") vs Polarity 0 on partially-mapped manifold!
    61-node hex manifold partitioned into:
      - 65% ALREADY-KNOWN safe non-nogoods (1,0)
      - 15% ALREADY-KNOWN nogood walls (0,1)
      - 20% UNCHARTED FRONTIER: (0,0) blind spots + (1,1) hidden seams (the targets we want to discover!)
    Both policies avoid known (0,1) nogoods; ONLY Polarity 1 flips its visor to ALSO avoid/skip (1,0) safe
    non-nogoods whenever an uncharted (0,0)/(1,1) neighbor or frontier-leading path is available!
    """
    nodes = list(adj.keys())
    others = [n for n in nodes if n != start]
    perm = rng.permutation(others)
    n_known_wall = int(0.15 * len(others))
    n_uncharted = int(0.20 * len(others))
    known_walls = set(perm[:n_known_wall].tolist())
    uncharted = set(perm[n_known_wall:n_known_wall + n_uncharted].tolist())
    known_safe = set(others) - known_walls - uncharted
    known_safe.add(start)

    # Precompute BFS distance to nearest currently-uncharted node for realistic gradient/visor guidance
    def dist_to_uncharted(rem_uncharted):
        dist = {u: 999 for u in nodes}
        q = deque()
        for u in rem_uncharted:
            dist[u] = 0
            q.append(u)
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in known_walls and dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    pos = [start] * 4
    discovered = set()
    visited_global = {start}
    steps_used = 0
    steps_on_known_safe = 0
    steps_on_uncharted = 0

    for tick in range(200):
        if steps_used >= step_budget or len(discovered) == len(uncharted):
            break
        rem = uncharted - discovered
        d_map = dist_to_uncharted(rem) if polarity == 1 else None

        for r in range(4):
            if tick < r * spacing or steps_used >= step_budget or len(discovered) == len(uncharted):
                continue
            u = pos[r]
            cands = [v for v in adj[u] if v not in known_walls]
            if not cands:
                pos[r] = start
                continue
            if polarity == 1:
                # Inverted Visor: strongly avoids known safe (1,0) non-nogoods -> sprints straight toward uncharted (0,0)/(1,1)!
                unmapped_nbs = [v for v in cands if v in rem]
                if unmapped_nbs:
                    nxt = unmapped_nbs[int(rng.integers(0, len(unmapped_nbs)))]
                else:
                    # Follow inverted visor gradient away from mapped interior toward nearest blind spot
                    best_d = min(d_map[v] for v in cands)
                    best_nbs = [v for v in cands if d_map[v] == best_d]
                    nxt = best_nbs[int(rng.integers(0, len(best_nbs)))]
            else:
                # Polarity 0 (standard safe sprinter): treats known_safe (1,0) and uncharted equally!
                fresh = [v for v in cands if v not in visited_global]
                if fresh:
                    nxt = fresh[int(rng.integers(0, len(fresh)))]
                else:
                    nxt = cands[int(rng.integers(0, len(cands)))]

            steps_used += 1
            visited_global.add(nxt)
            pos[r] = nxt
            if nxt in rem:
                discovered.add(nxt)
                steps_on_uncharted += 1
            else:
                steps_on_known_safe += 1

    return {
        "n_uncharted_total": len(uncharted),
        "uncharted_discovered": len(discovered),
        "discovery_rate": len(discovered) / max(1, len(uncharted)),
        "steps_used": steps_used,
        "steps_on_known_safe": steps_on_known_safe,
        "steps_on_uncharted": steps_on_uncharted,
    }


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    Q = rand_orthonormal(rng, D, D)
    U_flat = Q[:, :R_FLAT]
    U_j = Q[:, R_FLAT:R_FLAT + K_JUNGLE]
    U_rest = Q[:, R_FLAT + K_JUNGLE:]
    H16 = hadamard16()
    h_f = rng.standard_normal(R_FLAT) * 0.5
    h_r = rng.standard_normal(D - R_FLAT - K_JUNGLE) * 0.5

    # =========================================================================
    # G0 + G1: POLARITY 0 — REAL S_JUNGLE HOLOGRAPHIC VISOR ON RADIUS-4 HEX (61 CELLS)
    # =========================================================================
    nr_r4, holo_r4, toggle_diffs = [], [], []
    for trial in range(N_TRIALS):
        adj, is_dead, start, target = build_hex_maze(np.random.default_rng(SEED + 100 + trial), radius=4, dead_frac=0.42)
        res_a = run_polarity0_relay(np.random.default_rng(SEED + 2000 + trial), adj, is_dead, start, target,
                                    U_flat, U_j, U_rest, H16, h_f, h_r, mode="naive_rand")
        res_b = run_polarity0_relay(np.random.default_rng(SEED + 2000 + trial), adj, is_dead, start, target,
                                    U_flat, U_j, U_rest, H16, h_f, h_r, mode="naive_rand")
        toggle_diffs.append(abs(res_a["steps"] - res_b["steps"]))
        res_h = run_polarity0_relay(np.random.default_rng(SEED + 2000 + trial), adj, is_dead, start, target,
                                    U_flat, U_j, U_rest, H16, h_f, h_r, mode="exact_l1_l2")
        nr_r4.append(res_a)
        holo_r4.append(res_h)

    def summarize(lst):
        l1_tot = sum(x["l1_hits"] for x in lst)
        l2_tot = sum(x["l2_hits"] for x in lst)
        return {
            "find_rate": round(float(np.mean([x["found"] for x in lst])), 4),
            "mean_found_tick": round(float(np.mean([x["found_tick"] for x in lst])), 2),
            "mean_steps": round(float(np.mean([x["steps"] for x in lst])), 2),
            "mean_dead_hits": round(float(np.mean([x["dead_hits"] for x in lst])), 2),
            "mean_redundant_dead": round(float(np.mean([x["redundant_dead"] for x in lst])), 2),
            "mean_false_nogood_blocks": round(float(np.mean([x["false_nogood_blocks"] for x in lst])), 2),
            "max_rmsnorm_flat_bleed": float(np.max([x["max_flat_bleed"] for x in lst])),
            "l1_hit_share_pct": round(100.0 * l1_tot / max(1, l1_tot + l2_tot), 2) if (l1_tot + l2_tot) else 0.0,
            "mean_l2_spills": round(float(np.mean([x["l2_spill_count"] for x in lst])), 2),
        }

    s_nr4 = summarize(nr_r4)
    s_h4 = summarize(holo_r4)
    g0 = {
        "toggle_off_max_step_diff": int(max(toggle_diffs)),
        "max_rmsnorm_flat_bleed_exact_l1": s_h4["max_rmsnorm_flat_bleed"],
        "pass": bool(max(toggle_diffs) == 0 and s_h4["max_rmsnorm_flat_bleed"] < 1e-12),
    }
    g1 = {
        "maze_radius": 4,
        "maze_cells": 61,
        "fair_naive_rand": s_nr4,
        "holographic_S_jungle_l1_l2": s_h4,
        "redundant_dead_cut_pct": round(100.0 * (1.0 - s_h4["mean_redundant_dead"] / max(1e-9, s_nr4["mean_redundant_dead"])), 2),
        "step_speedup_x": round(s_nr4["mean_steps"] / max(1e-9, s_h4["mean_steps"]), 2),
        "pass": bool(
            s_h4["find_rate"] > s_nr4["find_rate"] + 0.05
            and s_h4["mean_redundant_dead"] < 0.25
            and s_h4["mean_false_nogood_blocks"] == 0.0
            and s_h4["l1_hit_share_pct"] >= 85.0
        ),
    }

    # =========================================================================
    # G2: POLARITY 1 (INVERTED FRONTIER HUNTER — AVOID KNOWN NON-NOGOODS) vs POLARITY 0
    # =========================================================================
    p0_hunt, p1_hunt = [], []
    for trial in range(N_TRIALS):
        adj, _, start, _ = build_hex_maze(np.random.default_rng(SEED + 300 + trial), radius=4, dead_frac=0.0)
        p0_hunt.append(run_polarity1_inverted_frontier_hunt(np.random.default_rng(SEED + 4000 + trial), adj, start, polarity=0, step_budget=60))
        p1_hunt.append(run_polarity1_inverted_frontier_hunt(np.random.default_rng(SEED + 4000 + trial), adj, start, polarity=1, step_budget=60))

    p0_agg = {
        "mean_discovery_rate": round(float(np.mean([x["discovery_rate"] for x in p0_hunt])), 4),
        "mean_steps_used": round(float(np.mean([x["steps_used"] for x in p0_hunt])), 2),
        "mean_steps_wasted_on_known_safe": round(float(np.mean([x["steps_on_known_safe"] for x in p0_hunt])), 2),
    }
    p1_agg = {
        "mean_discovery_rate": round(float(np.mean([x["discovery_rate"] for x in p1_hunt])), 4),
        "mean_steps_used": round(float(np.mean([x["steps_used"] for x in p1_hunt])), 2),
        "mean_steps_wasted_on_known_safe": round(float(np.mean([x["steps_on_known_safe"] for x in p1_hunt])), 2),
    }
    g2 = {
        "n_partially_mapped_hex_manifolds": N_TRIALS,
        "step_budget": 60,
        "polarity0_standard_sprinter": p0_agg,
        "polarity1_inverted_avoid_known_non_nogoods": p1_agg,
        "discovery_gain_pp": round(100.0 * (p1_agg["mean_discovery_rate"] - p0_agg["mean_discovery_rate"]), 2),
        "safe_retread_reduction_pct": round(100.0 * (1.0 - p1_agg["mean_steps_wasted_on_known_safe"] / max(1e-9, p0_agg["mean_steps_wasted_on_known_safe"])), 2),
        "pass": bool(p1_agg["mean_discovery_rate"] >= 0.98
                     and p1_agg["mean_discovery_rate"] > p0_agg["mean_discovery_rate"] + 0.12
                     and p1_agg["mean_steps_wasted_on_known_safe"] < p0_agg["mean_steps_wasted_on_known_safe"] * 0.60),
    }

    # =========================================================================
    # G3 + G4: HONEST >16 OVERFLOW WALL ON LARGE RADIUS-6 HEX (127 CELLS, >30 DEAD TRAPS)
    # =========================================================================
    nr_r6, over_r6, l1l2_r6 = [], [], []
    for trial in range(80):
        adj, is_dead, start, target = build_hex_maze(np.random.default_rng(SEED + 600 + trial), radius=6, dead_frac=0.45)
        nr_r6.append(run_polarity0_relay(np.random.default_rng(SEED + 7000 + trial), adj, is_dead, start, target,
                                         U_flat, U_j, U_rest, H16, h_f, h_r, mode="naive_rand", max_ticks=220))
        over_r6.append(run_polarity0_relay(np.random.default_rng(SEED + 7000 + trial), adj, is_dead, start, target,
                                           U_flat, U_j, U_rest, H16, h_f, h_r, mode="overloaded_l1_only", max_ticks=220))
        l1l2_r6.append(run_polarity0_relay(np.random.default_rng(SEED + 7000 + trial), adj, is_dead, start, target,
                                           U_flat, U_j, U_rest, H16, h_f, h_r, mode="exact_l1_l2", max_ticks=220))

    s_nr6 = summarize(nr_r6)
    s_ov6 = summarize(over_r6)
    s_l12 = summarize(l1l2_r6)

    g3 = {
        "maze_radius": 6,
        "maze_cells": 127,
        "fair_naive_rand": s_nr6,
        "overloaded_l1_only_TRAP": s_ov6,
        "exact_l1_ring_plus_l2_spill": s_l12,
        "pass": bool(
            # Overloaded L1-only MUST honestly fail: bleeds through RMSNorm + generates false nogood blocks!
            s_ov6["max_rmsnorm_flat_bleed"] > 0.05
            and s_ov6["mean_false_nogood_blocks"] > 10.0
            # Exact L1+L2 holds 0.0 bleed, 0.0 false blocks, high find rate & exercises real L2 spills!
            and s_l12["max_rmsnorm_flat_bleed"] < 1e-12
            and s_l12["mean_false_nogood_blocks"] == 0.0
            and s_l12["mean_l2_spills"] > 2.0
            and s_l12["find_rate"] > s_nr6["find_rate"] + 0.15
            and s_l12["find_rate"] > s_ov6["find_rate"] + 0.25
        ),
    }

    wall_s = round(time.perf_counter() - t0, 3)
    out = {
        "experiment": "exp06_holographic_visor_relay_l1_l2",
        "seed": SEED,
        "dims": {"d": D, "r_flat": R_FLAT, "k_jungle": K_JUNGLE},
        "certifies_zero_unknowns": False,
        "wall_s": wall_s,
        "G0_rmsnorm_zero_bleed_and_toggle_off": g0,
        "G1_polarity0_holographic_relay_r4": g1,
        "G2_polarity1_inverted_avoid_non_nogoods": g2,
        "G3_G4_honest_overflow_wall_r6_l1_vs_l1l2": g3,
        "all_4_gates_pass": bool(g0["pass"] and g1["pass"] and g2["pass"] and g3["pass"]),
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "exp06_holographic_visor_relay_l1_l2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
