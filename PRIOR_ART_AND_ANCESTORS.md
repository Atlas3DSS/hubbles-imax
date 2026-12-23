# Prior Art, First Finders, and Literature Audit (`S=0`)

This document enforces an explicit **assume-nothing (`S=0`) prior-art check**: before claiming novelty for any mechanism in `hubbles-imax`, we trace every component back to its earliest pre-2000 mathematical/physical ancestor, document industrial storage precedents (including SanDisk/InPhase and Microsoft Project Silica), survey modern AI/LLM attempts, and state strictly what remains untested or ununified.

---

## 1. Pre-2000 Foundational Ancestors (1990s Words or Older)

| Hubble's IMAX Concept | Earliest Prior-Art Ancestor(s) | Exact Classical Mechanism |
|---|---|---|
| **Holographic Subspace Storage & Angle-Multiplexed Moving Projector** | **D. Gabor (1948)**; **P. J. van Heerden (1963)** (*Applied Optics*, 2(4), 393–400); **J. F. Heanue, M. C. Bashaw & L. Hesselink (1994)** (*Science*, 265:749–752) | Volumetric 3D optical interference storing superposed data pages in one medium, retrieved independently by matching the reference beam angle/phase key. |
| **Orthogonal Subspace Multiplexing / Distributed Vector Storage** | **D. J. Willshaw et al. (1969)**; **P. Kanerva (1988)** (*Sparse Distributed Memory*); **T. A. Plate (1995)** (*IEEE TNN*, *Holographic Reduced Representations*) | Superposing compositional structures in fixed-width high-dimensional vectors via binding/orthogonal codes with graceful degradation up to the rank/interference ceiling. |
| **Reverse-Mimicry Novelty / Nogood Visor** (`Known = Kernel`, `P_perp = I - U U^T`) | **T. Kohonen & E. Oja (1976)** (*Biological Cybernetics*, 21(2):85–95, *"Fast adaptive formation of orthogonalizing filters and associative memory"*) | **Adaptive Novelty Filter:** projects familiar/known patterns to `0.0` via orthogonal complement `I - U U^T` so only unfamiliar anomalies produce nonzero output. |
| **4-State Contradiction / Blind-Spot Opcodes** (`ROLL / BOUNCE / POP_NUL / BLIND_PROBE`) | **N. D. Belnap (1977)** (*A Useful Four-Valued Logic*) | Exact bilattice separating `{True, False, Both (contradiction seam), Neither (uncharted blind spot)}`. |
| **Frangible ("Designed-to-Break") Dense Maps with Planted Tear Seams** | **A. Blake & A. Zisserman (1987)** (*Visual Reconstruction*, weak membrane & line processes); **D. Mumford & J. Shah (1989)** (*Comm. Pure Appl. Math.*, 42:577–685); **L. Ambrosio & V. M. Tortorelli (1990/1992)** | **Free-discontinuity variational problems:** piecewise-smooth interior regions allowed to break cleanly along explicit lower-dimensional crack sets `B`, penalized by `Length(B)` to prevent shattering into dust. |
| **MDL-Gated `1 -> 2` Adaptive Splitting over Dual Time-Frequency / Spatial-Spectral Tilings** | **J. Rissanen (1978)** (*Automatica*, MDL); **R. R. Coifman & M. V. Wickerhauser (1992)** (*IEEE Trans. Info. Theory*, 38(2):713–718, *Best Basis*) | Complete binary tree of orthonormal sub-bases pruned bottom-up by an additive entropy/bit cost in `O(N log N)` — keeping a `1 -> 2` split only when children strictly beat parent cost. |
| **Rolling Cube -> Faster In-Place Cracks -> Plinko Search Cascade** | **R. E. Gomory (1958)**; **J. E. Kelley (1960)** (cutting planes); **R. E. Moore (1966)** (interval branch-and-bound); **J. L. Bentley (1975)** (KD-trees); **H. Fuchs, Z. M. Kedem & B. F. Naylor (1980)** (BSP trees); **M. Padberg & G. Rinaldi (1991)** (Branch-and-Cut) | Coarse region elimination paired with cheap hyperplane/cutting-plane bisection and monotonic half-space carving. |
| **Cube -> Hexagon -> 6 Triangles & Prebaked CMYK Gamut LUTs** | **H. Freudenthal (1942)**; **H. S. M. Coxeter (1948)**; **T. Sakamoto (1979)** (U.S. Patent 4,275,413, 6-tetrahedra color-space interpolation) | Slicing the RGB cube along its neutral gray (`K`) diagonal yields a regular hexagon split into 6 exact tetrahedra — the gold standard of ICC print-color engines. |
| **Tempered-Glass Pre-Compressed Defect -> Addressable Tile Grid** | **N. G. de Bruijn (1981)** (Cut-and-Project quasicrystal tilings); **J. H. Conway & N. J. A. Sloane (1988)** (*Sphere Packings, Lattices and Groups*, `A2` hex lattices) | Projecting a compact regular lattice through a tilted window deterministically generates an infinite, bounded-tile grid at `O(1)` parameter storage. |
| **Piecewise Analytic Sheets Governed by Defects / Branch Cuts** | **A.-L. Cauchy (1825)**; **B. Riemann (1851)**; **K. Weierstrass (1876)**; **D. Gabor (1946)** | Meromorphic functions characterized by zeros/poles/branch cuts; spatial-frequency uncertainty motivating conjugate dual views. |
| **Pre-Connection `"NOT-THE-ANSWER"` Rejection & Counter-Flow 4-Runner Nogood Relay** | **B. H. Bloom (1970)**; **R. M. Tomasulo (1967)** / **J. L. Hennessy & D. A. Patterson (1990)**; **R. M. Stallman & G. J. Sussman (1977)**; **P. Cousot & R. Cousot (1977)**; **A. K. Mackworth (1977)**; **F. Glover (1986)** (Tabu Search); **M. Dorigo (1992)**; **J. P. Marques-Silva & K. A. Sakallah (1999)** (CDCL); **P. Viola & M. Jones (2001)** | Definite-negative rejection before heavy execution (`Bloom`), sound abstract-interpretation pruning (`Cousot`), pipeline hazard forwarding (`Tomasulo`), repulsive short-term memory (`Tabu`), and conflict-clause learning (`CDCL`) — enforcing `Delta >= h_detect + 1` to avoid trailing overshoot (`exp05`). |
| **Inverted Runner Visor (Skip Known Safe Space -> Hunt Frontiers) & Evaporating Repulsive Traces (`L1` Ring)** | **J. Schmidhuber (1991)** (curiosity / learning-progress exploration); **B. Yamauchi (1997)** (*IEEE CIRA*, *Frontier-Based Autonomous Exploration*); **I. A. Wagner, M. Lindenbaum & A. M. Bruckstein (1999)** (*IEEE TRA*, *Distributed Covering by Ant-Robots Using Evaporating Traces*); **E. J. H. Robinson et al. (2005)** (*Nature*, Pharaoh ant "no-entry" negative pheromone); **Grid-Cell VSA / Fractional Power Encoding** | Explicitly driving agents away from mapped safe interiors toward unknown `(0,0)` frontier boundaries (`Yamauchi 1997`), leaving short-lived repulsive marks so trailing agents diverge (`Wagner et al. 1999`; `Robinson et al. 2005`), and encoding hexagonal spatial navigation in holographic VSA vectors (`exp06`). |

---

## 2. Storage Industry & Optical Media Precedents (SanDisk, InPhase, Bell Labs, Microsoft)

The storage industry explored physical holographic and glass volumetric media aggressively for decades:

- **DARPA HDSS Consortium (1990s, IBM / Stanford):** Followed Heanue, Bashaw & Hesselink (1994) to engineer page-oriented angle- and phase-multiplexed digital holographic storage.
- **InPhase Technologies & SanDisk (late 1990s – 2010):** Spun out of Lucent / Bell Labs and backed by industrial partners including **SanDisk**, InPhase built photopolymer holographic disc drives (`Tapestry`) using blue-green lasers and angle-multiplexing. The hardware failed commercially around 2010 due to photopolymer shrinkage/thermal stability limits and the rapid cost collapse of NAND flash and magnetic drives — **not** because the linear-algebraic multiplexing math failed.
- **Microsoft Project Silica (2019 – 2026):** Replaced fragile photopolymers with **femtosecond laser-etched birefringent voxels inside quartz and borosilicate glass** (4.8–5 TB per coaster-sized glass plate, 10,000+ year archival rating, read via polarization-sensitive microscopy). Crucially, Project Silica intentionally avoids uncontrolled macroscopic glass cracking while using controlled sub-micron laser-induced nanostructures/optical grids.

**Lesson for neural models:** Physical optical holography suffered from polymer shrinkage, laser alignment tolerances, and write-cost economics. Inside digital neural activations and quantized weights, **there is no photopolymer shrinkage** — instead, the physical enemy is **nonlinear cross-lane bleed (`RMSNorm` + `SwiGLU` + full-rank `W_head`)**, which `exp01` isolates and falsifies directly.

---

## 3. Modern AI & LLM Prior Art (Has Anyone Tried This in Neural Nets / LLMs?)

**Yes — individual pieces have been tried and published across several strong lines of work:**

1. **Holographic Weight Superposition:**
   - **Cheung, Terekhov, Chen, Agrawal & Olshausen (2019)**, *"Superposition of Many Models into One"* (NeurIPS 2019): Explicitly used **orthogonal context keys** to store multiple neural models in superposition inside one shared parameter matrix, citing holographic associative memory.
   - **Wortsman et al. (2020)**, *"Supermasks in Superposition (SupSup)"*: Stored thousands of task-specific binary masks over a single frozen randomly initialized network and retrieved them via gradient-based superposition.
2. **Null-Space Weight Editing & Activation Steering in LLMs:**
   - **Ravfogel et al. (2020)**, *Iterative Nullspace Projection (INLP)*.
   - **Meng et al. (2022)**, *ROME / MEMIT*.
   - **Fang et al. (2024/2025)**, ***AlphaEdit*** (*ICLR Outstanding Paper*): Projects sequential LLM weight edits strictly into the **null space** of preserved-knowledge key covariances to prevent catastrophic forgetting.
   - **2024–2026 Activation-Space Geometry:** *Head-Masked Nullspace Steering (HMNS)*, *NullSteer*, *Angular Steering* (norm-independent activation rotation), and spread-spectrum/ECC latent memory proposals (*HDRAM* / hypertokens).
3. **Multi-Chart Manifold Atlas Compression:**
   - **Schonsheck, Chen & Lai (2019)**, *"Chart Auto-Encoders for Manifold Structured Data"*: Parameterizes latent spaces as overlapping local coordinate charts with transition maps to beat flat single-chart autoencoders on non-Euclidean topologies.
4. **Next-Embedding Prediction & Bridge/Procedural Diffusion:**
   - **Sihan Xu / SixAILab (2026)**, ***LeT: Large Embedding Transformer*** (`SihanXU/let`, core Apache-2.0; note bundled `RAEv2` encoder/decoder is **`CC BY-NC 4.0`** and must be excluded from Apache-2.0 builds): Predicts next continuous unit-sphere embeddings across modalities using a `$K$`-component von Mises–Fisher (`vMF`) directional mixture (**Fisher 1953**; **Bishop 1994**; **Banerjee et al. 2005**) with decoupled external readouts.
   - **Schrödinger (1931)**, **Doob (1957)**, **Anderson (1982)**, **Meng et al. (2022)** (*SDEdit*), and **Lipman et al. (2023)** (*Flow Matching*) paired with classical procedural graphics (**Turing 1952**, **Ricci 1973**, **Cook & Torrance 1982**, **Perlin 1985**, **Kajiya 1986**, **Ulichney 1987**, **Hart 1996**, **Worley 1996**): Residual/bridge diffusion over deterministic procedural scaffolds so neural capacity focuses strictly on organic high-entropy residuals rather than re-learning exact 3D geometry.
5. **Certified Upper-Bound Sparse Attention Indexing (`DoSA` / `DoSA++`):**
   - **Fanxu Meng, Taosong Fang & Zhixin Pan (Dots Studio, 2026)**, ***DoSA: Dots Sparse Attention*** (`arXiv:2610.13990`) & ***DoSA++: One Query, One Scan*** (`llm-sys/flash-indexer`), descending from **Land & Doig (1960)**, **Moore (1966)**, **Bloom (1970)**, and **Fagin (2001)** (*Threshold Algorithm*): Lossless certified upper-bound key rejection (`DoSA`) and single-scan multi-head query folding (`DoSA++`). `exp07` benchmarks all 4 Belnap presets (`NEITHER / DoSA / DoSA++ / BOTH`), demonstrating that running **BOTH** (`DoSA++` 1-scan tight seed + `DoSA` orthogonal residual bound) preserves `100.0%` lossless recall even under adversarial signed-head cancellation where `DoSA++`-only drops to `70%`.

---

## 4. What Appears Genuinely Ununified (Contestable Hypotheses of `hubbles-imax`)

Treating the whole 1948–2026 block at once reveals **three concrete integration gaps** that appear largely unexplored together in small local LLMs and codecs (all remain **contestable hypotheses** pending real-weight GPU falsification):

1. **Multi-Layer Nonlinear Residual Isolation for Activation Multiplexing (`exp01`):** Prior null-space steering methods typically assume single-layer linear approximations. `exp01` shows that even with exact weight-masked skip lanes (`Bolt`), **standard coupled `RMSNorm` still leaks `0.814` across 8 loops** unless paired with norm-preserving **Givens $SO(k)$ rotations** or decoupled **`Sep-RMSNorm`**.
2. **Unifying Kohonen's Novelty Filter + Belnap 4-State Opcodes + Mumford–Shah MDL Frangible Charts (`exp02` + `exp03`):** Combining transparent known-interior rolling (`0` compute), sheaf-scoped `(1,1) OP_POP_NUL` contradiction traps, MDL-gated hole/curvature/tear breaks, and exact `Verified Ledger` / `N-gram` recall so a tiny `5–9 MB` frozen MDL core + `< 8 KB` moving projector neither smears across discontinuities nor shatters into overfitting dust.
3. **Single-Trunk Primal-Dual Stereo Parallax (`Cube Map` + `Holographic Mirror`):** Running two tiny conjugate `1–8 KB` projectors concurrently off one frozen trunk (`< 2%` extra compute) so their mutual disagreement catches both localized spatial holes (where global holograms smear) and distributed spectral/subspace defects (where flat maps go blind).
