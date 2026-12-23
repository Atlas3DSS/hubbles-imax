# Research Roadmap: Real Local Models, Molt & Bolt, and Codecs (`S=0`)

`exp01`–`exp04` establish exact mathematical invariants and failure laws on controlled synthetic/analytical benchmarks (`certifies_zero_unknowns = false`). None of those synthetic passes prove end-to-end gains on real trained neural weights. Each stage below requires a pre-registered kill gate and `Toggle-OFF = 0.0` verification before promotion.

---

## Stage 1 — Real Small-Model Residual Multiplexing (`Molt & Bolt`, `8M–16M` MDL Cores & `<= 4B` Trunks)
- **Hypothesis:** Pairing a frozen `8M–16M` MDL-compressed core (or `0.8B–4B` local LLM trunk; `>= 27B` strictly frozen anchor) with a `1–8 KB` moving projector $P_t$ and a Bolt-isolated Givens / `Sep-RMSNorm` subspace lane (`k = 8..16`) improves domain accuracy and/or compression `bpb` over an unprojected baseline without degrading out-of-domain perplexity (`Toggle-OFF = 0.0`).
- **Required Falsifiers:**
  1. Compare **Bolt + Coupled RMSNorm** vs **Bolt + Givens $SO(k)$** vs **Bolt + `Sep-RMSNorm`** on real multi-layer Transformer blocks (`L >= 12`).
  2. Measure exact KV-cache cross-chart smear when moving $P_t \to P_{t+1}$ mid-sequence (with and without 2-timescale macro smoothing).
  3. Measure whether `k`-dim lane reservation hurts base `bpb` more than moving-projector routing saves (net MDL check).

## Stage 2 — Primal-Dual Stereo Mirrors on Real Audio & Visual Codecs
- **Stage 2A (Audio — Clean-Room Phase-Plane VAE):** Running two tiny concurrent projectors (**Primal Local Spatial/Time Cube Map** + **Dual Spectral/Holographic Phase-Plane Mirror**) off one shared `12M–24M` frozen trunk (`< 2%` extra compute) catches both localized transient/hole defects and 2D Nyquist periodic grids (`z_4fold`, `z_axial`) better than either branch alone. Target: Apache-2.0 Phase-Plane + `(x, x_dot)` Audio VAE (44.1 kHz, zero speech-band truncation, `<= 5%` band erasure, `>= 15x` Violin/Horn separation) and real ICC print-profile CMYK `33^3`/`65^3` gradient LUT compression.
- **Stage 2B (Vision / Concepts — Nested Concept Cube-Map + Procedural Bridge DiT):** Pair a compact Apache-2.0 dense concept core (`~100M–300M`, either clean-room trained or distilled strictly from Apache-2.0/MIT teachers — **never `CC BY-NC` such as `RAEv2`**) with:
  1. **On-the-fly procedural pixel-space scaffold** (`Ricci 1973` / `Hart 1996` SDFs, `Cook–Torrance 1982` BRDF, `Perlin 1985` / `Ulichney 1987` blue/Gabor noise) locking exact spatial layout;
  2. **Nested Local-Context Projector** (`1–32 KB` Plato's Projector / `Löwdin 1950` symmetric orthogonalization inside `P_global`, isolated via `exp01` Givens / `Sep-RMSNorm`);
  3. **Spatially varying `2-bit` Belnap residual bridge** (`4–8` Schrödinger-Bridge / Flow-Matching steps injecting literal noise strictly on organic texture zones, low noise on locked geometry) + `0.82 KB` INT4 `.ngflea` negative pruning + `W10-22E v2.1` native-1x residual lattice gate;
  4. **Optional Apache-2.0 `LeT` `vMF` `MixtureHead` fallback** (`Fisher 1953`; `Banerjee 2005`; `SihanXU/let` core only, excluding `CC BY-NC` `RAEv2`) using nogood-masked spherical mixtures after 2 pre-connection rejections.

## Stage 3 — Tempered-Glass Cut-and-Project Addressing + Exact Ledger Recall
- **Hypothesis:** Seeding an `O(1)`-byte lattice defect (`A2` hex / cut-and-project window) strictly inside the Bolt-isolated `S_jungle` lane produces deterministic `O(1)` tile addresses for `N-gram` / `Verified Ledger` lookup on expansion **while keeping `S_flat` pixel/audio Nyquist lattice metrics clean (`0.0` bleed)**.
- **Kill Criterion:** If `S_jungle` lattice seeds measurably leak into rendered output (tripping 2D residual lattice QA) or fail to beat standard hash/Rete indexing in wall latency + memory, discard the tempered-glass addressing path and keep standard `N-gram` + Rete indexing.

## Stage 4 — Plinko `1->2` Cascade, `DoSA`/`DoSA++` 4-State Knee Dials & Async Multi-Collar Execution
- **Hypothesis:** Attaching a tiny (`64–256 B`) conservative `"NOT-THE-ANSWER"` nogood guard (Bloom 1970 asymmetry + Kohonen 1976 novelty filter + monotonic half-space slabs) and selecting among the **4 Belnap `DoSA`/`DoSA++` presets (`exp07`: `[00]` Dense `N<=2K`, `[01]` `DoSA++` max-speed aligned, `[10]` `DoSA` lossless, `[11]` `BOTH` self-sensing exact dual-lane)** **before** each Molt/Bolt flat map, `LeT` `vMF` codebook, or long-context KV indexer lets queries skip provably wrong charts/keys in `~0.2 µs` while preserving `100%` recall under signed head cancellation.
- **Async Multi-Collar + Counterfactual Runners:** Because the Molt/Bolt collar slides across trunk depths with `k=1` leaf peeling (`Toggle-OFF = 0.0`) and `Sep-RMSNorm` isolation, concurrent lanes can execute different modalities (Text / Audio / Vision) alongside background counterfactual `(0,0)` runners (`exp05/06`) — **strictly enforcing read-only CoW KV-cache branching** so async counterfactual runners never mutate the waking KV stream until an explicit verified commit.
- **Kill Criterion:** Must achieve **`0.0%` false rejection** of true-answer charts on held-out queries (zero recall loss vs running all charts), `0` cross-lane KV corruption, AND net wall-latency reduction `>= 2×` on multi-chart / long-context routing (`N >= 8K`).
