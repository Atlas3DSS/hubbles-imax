# Hubble's IMAX

**Assume-nothing (`S=0`) laboratory for subspace-multiplexed, frangible-atlas, and primal-dual holographic projection architectures in small local models, codecs, and signal pipelines.**

> **Epistemic boundary:** Every experiment in this repository records `"certifies_zero_unknowns": false`, logs negative controls and failure walls alongside positive results, and starts from `S=0` (every claim is treated as unverified until it survives executable falsification).

---

## 1. Core Architecture Under Test (One-Block Synthesis)

Hubble's IMAX investigates five tightly linked mechanisms designed to extract higher effective intelligence and lower reconstruction distortion from compact local models (`4–9 MB` compressed cores up to `<= 4B` local trunks) without paying monolithic dense-weight or dense-LUT costs:

1. **Holographic Subspace Multiplexing (`exp01`):** Store orthogonal routing keys (`C <= k` simultaneous 1-bit Hadamard channels) inside an orthogonal subspace (`S_jungle ⊥ S_flat`) read back on the next pass by a `16–512 B` downcast microprogram. Requires **Bolt weight-masking + norm-preserving Givens $SO(k)$ rotation OR decoupled `Sep-RMSNorm`** — otherwise standard coupled `RMSNorm` and nonlinear `SwiGLU` layers leak across lanes.
2. **Orthogonal Novelty Visor & Targeted `1-Bit` Darts (`exp02`):** Invert mimicry by placing known dense charts inside the kernel (`P_perp = I - U U^T`) of a 4-state Belnap visor:
   - `(1,0) OP_ROLL`: known interior is transparent (`0.0` residual, `0` oracle darts).
   - `(0,1) OP_BOUNCE`: elastic bounce off monotonic half-space nogood slabs.
   - `(1,1) OP_POP_NUL (0x00)`: partial-True / partial-False contradiction seam (valid in flat projection, faulty in normal bundle) -> fail-closed halt.
   - `(0,0) OP_BLIND_PROBE`: foveal blind spot -> spend one `1-bit` oracle dart to either carve a monotonic nogood slab (cliff) or chart a tiny local fiber leaf (rare valid regime).
3. **Frangible ("Designed-to-Break") MDL Cube-Map Codec (`exp03`):** Start with compact flat dense cube faces and allow stressed faces to fracture deterministically along three surgeries — **Hole-Pop** (`F \ B(c,r)`), **Curvature Mitosis** (flat -> tilted polyhedral atlas), and **Sheaf Fission** (planted tear seam severing $g_{LR}$) — strictly gated by exact **Minimum Description Length (MDL)** bit savings (`ΔBits_saved > Cost_bits(break)`) plus a `1-bit` escape sidecar guaranteeing `0` silent decompression misses.
4. **In-Place Binary Crack Cascade & Prebaked Bitmask LUTs (`exp04`):** Replace $O(N)$ expensive rolling steps with $O(1)$ coarse rolls + $O(\log_2 N)$ cheap `1->2` in-place cracks seeded by `N-gram` / exact-ledger pegs and bounded by an active-shard cap (preventing combinatorial shatter). In pixel/color space (`RGB <-> CMYK`), prebake an `844 B` `2-bit` Belnap cell mask over a coarse `16^3` Sakamoto LUT to pop only the `~9%` sharp `K`-onset gradient-seam cells instead of bloating the whole LUT to `65^3`.
5. **Tempered-Glass Cut-and-Project Grids & Primal-Dual Stereo Mirrors (Open Research Track):** Seed a tiny (`16–64 B`) algebraic cleavage defect in `S_jungle` that unfolds into an `O(1)`-addressable grid at full scale (strictly isolated from rendered output to avoid 2D Nyquist checkerboards), and run two tiny concurrent `1–8 KB` projectors (**Primal Cube Map** + **Dual Holographic Mirror**) off **one** shared frozen trunk (`< 2%` extra compute) so their stereo parallax catches both localized spatial holes and global spectral/subspace defects.

---

## 2. Verified `S=0` Evidence Table (Analytical / Synthetic Harnesses)

All five baseline harnesses run deterministically on CPU in `< 30 s` total via `python3 -B verify_hubbles_imax.py --recompute --strict-sums`. These prove exact linear-algebraic, codec, and search laws **and expose concrete failure walls** before touching real LLM or audio-VAE weights (see [ROADMAP_MOLT_BOLT_AND_OPEN_TESTS.md](ROADMAP_MOLT_BOLT_AND_OPEN_TESTS.md)).

| Experiment | Positive Result Verified | Honest `S=0` Failure Laws & Walls Caught |
|---|---|---|
| [exp01_subspace_multiplexing_and_rmsnorm.py](experiments/exp01_subspace_multiplexing_and_rmsnorm.py) | `ortho_err = 2.68e-16`; `16 B` `2-bit` downcast **`100.0%`** in `0.23 µs`; `C=1..16` Hadamard CDMA keys **`100.0%` exact** at `0.0` RMSNorm bleed; **Bolt + Givens $SO(16)$** & **Bolt + Sep-RMSNorm** hold **`5e-15` bleed & `100%` downcast** through `L=8` `SwiGLU + 6-gon` loops; `Toggle-OFF = 0.0`. | (1) **Coupled `RMSNorm` trap:** additive norm changes leak (`AUROC=0.856`) AND **Bolt weight-masking alone STILL leaks `0.814`** across `L=8` loops without Givens or Sep-RMSNorm. (2) **Full-rank `W_head` (`V > d`)** leaks continuous logits (`99.3%`) despite `0.0%` greedy token flips. (3) **Monty Hall decoy leak:** `y_decoy != y_true` gives blind observers `33.7%` vs `25.9%`. (4) **Rank cliff:** `C > k` (`24/32`) collapses (`0.004 -> 0.000`). (5) **Not white-box cryptography.** |
| [exp02_novelty_visor_and_1bit_darts.py](experiments/exp02_novelty_visor_and_1bit_darts.py) | `1.41e-15` residual transparency on `2,100` dense cube rolls; **`100.0%`** `(1,1) OP_POP_NUL` on `500` hidden interior seams (naive flat `0.0%`); **`98.84%`** (`4,942/5,000`) stream states handled at `0` oracle darts (**`8.3×`** fewer `1-bit` darts than uniform random `414.9`); monotonic slabs scale to `M=128=2d` with `0.0%` interior damage. | (1) **Global un-sheaved cut trap:** infinite hyperplane cuts shredded **`88%`** of distant rare charts (`12.0%` survival -> fixed to **`96.33%`** by sheaf-scoping seam cuts to local face support). (2) **Linear rank ceiling:** pure linear cuts collapse at `M >= d-r` (`100%` clean false-kill at `M=64..128`); must graduate to half-space slabs. (3) **Unmapped interior poison pill:** **`0.0%`** caught before spot-audit, and surrounded holes require bounded local cutouts (`130 B`), not single half-space slabs. |
| [exp03_frangible_cubemap_mdl_codec.py](experiments/exp03_frangible_cubemap_mdl_codec.py) | End-to-end **`46,685 B`** vs `55,294 B` flat dense (**`-15.57%`**) and `57,276 B` ungated dust (**`-18.49%`**), **`16.45×`** vs raw `fp32`, **`0 / 6,000` silent misses** (`max_err <= 0.040 < 0.050`). Clean faces `0.0 B` delta; punctured face `34 B` hole catches **`100%`** forbidden probes; curved cap `-1,260 B` (`3.91×` tighter); step-cliff sheaf **`-7,383 B` (`-55.9%`, `36.2×` cleaner)**; noise face kept flat (`0.0 B`). | (1) **Global-PCA cliff swallowing:** when a step discontinuity exceeds tangent spread, global PCA absorbs the jump into `U_flat`, hiding it from orthogonal-residual detectors; tear detection must scan bimodal splits in full/top-PC space. (2) **Dust overfitting:** ungated `k=12` splitting worsens total MDL by `+16.1%` on unstructured noise and `+42%` on clean flat faces — MDL gating is mandatory. |
| [exp04_plinko_cascade_and_cmyk_bitmask.py](experiments/exp04_plinko_cascade_and_cmyk_bitmask.py) | Over `N=100,000` candidates: **`403.0×`** cost speedup at `p_ambig=0.0`; at `p_ambig=0.30` greedy collapses to `5.5%` recall while capped frontier (`<= 16` shards) holds **`94.5%` recall at `178.3×` speedup**. On `65,536`-px CMYK gradient: **`844 B`** `2-bit` bitmask pops only `9.16%` of cells (`K`-onset seam), cutting `65^3` LUT memory **`21.89×`** (`100.4 KB` vs `2.20 MB`) and seam error **`3.16×`** with `0` `TAC > 2.85` violations. | (1) **Unstructured needle crossover:** at `p_ambig=0.90`, uncapped Plinko drops to `0.79×` (slower than rolling); at `p_ambig=1.0`, uncapped shatters (`6,887` shards, `0.26×`) and capped recall collapses (`0.5%`). Plinko requires domain structure (`N-gram` / exact-ledger pegs). (2) **$d!$ triangulation wall:** ambient simplicial splitting explodes as $d!$ (`64! ≈ 1.27e89`); ambient splits must stay binary (`2` children). |
| [exp05_counterflow_nogood_relay.py](experiments/exp05_counterflow_nogood_relay.py) | 4 staggered runners (`Δ=2`: 1-step synced handoff + 1 separation) on 200 6-gon hex mazes: handing dead residuals backward as `"NOT-THE-ANSWER"` batons beats fair matched-random independent walkers (`98.0%` vs `91.5%` find rate, **`-99.80%`** redundant dead hits `49.55 -> 0.10`, **`1.67×`** fewer forward passes `165.7 -> 99.2`, **`1.61×`** faster ticks `43.9 -> 27.2`), `Toggle-OFF = 0`. | (1) **Low grid density (`n+1 < 4`):** full 4-way simultaneous fan-out requires out-degree `>= 4`; on 1D corridors (`out-degree=1`), blocking the forward path leaves `0` side exits and forces `OP_BOUNCE` backjumping. (2) **Detection-lag law (`Δ >= h_detect + 1`):** for 1-step sync, `h_detect=1` gives `0` overshoot at `Δ=2`, while `h_detect >= 2` overshoots by `h_detect - 1` steps unless `Δ` widens to `h_detect + 1` or `0-ULP` rollback restores the fork. |

---

## 3. Prior Art & Lineage

Nothing here was invented in a vacuum. Every major primitive connects directly to pre-2000 foundations (Kohonen & Oja 1976; Belnap 1977; Rissanen 1978; Sakamoto 1979; de Bruijn 1981; Blake & Zisserman 1987; Mumford & Shah 1989; Coifman & Wickerhauser 1992; Heanue, Bashaw & Hesselink 1994; Plate 1995), storage-industry optical/glass systems (InPhase / SanDisk, Microsoft Project Silica), and modern neural/LLM null-space and superposition work (Cheung et al. 2019; Schonsheck et al. 2019; Wortsman et al. 2020; Fang et al. 2024 AlphaEdit). See [PRIOR_ART_AND_ANCESTORS.md](PRIOR_ART_AND_ANCESTORS.md) and [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) for the complete lineage audit and explicit credit.

---

## 4. Reproduce & Verify

```sh
python3 -B verify_hubbles_imax.py --strict-sums          # verify pinned JSONs, gates, hygiene & SHA256SUMS.txt
python3 -B verify_hubbles_imax.py --recompute --strict-sums  # re-run all 4 experiments from scratch and verify
```

Zero external GPU or API dependencies are required for `exp01`–`exp05` (Python 3 + NumPy only). Real-model GPU validation (`Molt & Bolt` `8M–16M` MDL cores, `<= 4B` trunks, and `W11-01A` Phase-Plane Audio VAE) is tracked in [ROADMAP_MOLT_BOLT_AND_OPEN_TESTS.md](ROADMAP_MOLT_BOLT_AND_OPEN_TESTS.md).
