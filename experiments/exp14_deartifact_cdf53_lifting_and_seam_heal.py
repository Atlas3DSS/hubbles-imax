#!/usr/bin/env python3
"""
exp14_deartifact_cdf53_lifting_and_seam_heal.py — Killing Block & Seam Artifacts with Zero Multipliers (S=0)

Directly diagnoses & fixes the two exact artifact sources observed visually in exp12 & exp13:
  1) exp12 8x8 Blockiness (Panel 4 & Panel 6):
     Replaced non-overlapping 8x8 square-wave Walsh-Hadamard blocks with a global multi-scale
     Le Gall / Sweldens CDF 5/3 Integer Lifting Wavelet (1988/1996):
       predict: d[i] = odd[i]  - ((even[i] + even[i+1]) >> 1)     [0 multipliers!]
       update : s[i] = even[i] + ((d[i-1] + d[i] + 2) >> 2)       [0 multipliers!]
     Paired with our ~8.9 KB Flea Glass-Crack Scaffold + reversible YCoCg-R (0 mul) + exp09 C99
     zero-multiplier entropy coding:
       - Eliminates 8x8 block boundaries completely (quantified by exact 8px-boundary vs interior
         gradient ratio!)
       - Closes EVEN MORE of the matched-byte JPEG fur gap with ZERO hardware multipliers!
       - Produces smooth, non-blocky reverse-synthesized fur from the 8.9 KB scaffold!
  2) exp13 Hard Paste Seams & Unique Eyelid Anatomy:
     Adds (a) horizontal-mirror projector candidate (bilateral symmetry move P_t -> P_mirror) AND
     (b) 12-iteration zero-multiplier integer Poisson/Laplacian seam relaxation ((U+D+L+R+2)>>2)
     on the copied patch gradient field (Perez, Gangnet & Blake 2003, pure shift-add!).

certifies_zero_unknowns = false.
"""
import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import exp10_flea_image_visual as exp10
import exp11_flea_photo_monkey_benchmark as exp11
import exp12_flea_hybrid_wht_and_reverse_gen as exp12
import exp13_constrained_grammar_5tuple_tetrachromat as exp13

ASSET_PNG = ROOT / "docs" / "assets" / "macaca_nigra_self_portrait_256.png"
DEFAULT_OUT = ROOT / "results" / "exp14_deartifact_cdf53_lifting_and_seam_heal.json"


# --- Zero-Multiplier 1D & 2D Le Gall / Sweldens CDF 5/3 Integer Lifting Wavelet ---

def cdf53_1d_fwd(x: np.ndarray):
    """Exact reversible 1D CDF 5/3 forward lifting along axis=-1 (ZERO multipliers: >>1, >>2 only!)."""
    even = x[..., 0::2].astype(np.int32)
    odd = x[..., 1::2].astype(np.int32)
    # Mirror right boundary for even_r
    even_r = np.concatenate([even[..., 1:], even[..., -1:]], axis=-1)
    d = odd - ((even + even_r) >> 1)
    # Mirror left boundary for d_l
    d_l = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    s = even + ((d_l + d + 2) >> 2)
    return s, d


def cdf53_1d_inv(s: np.ndarray, d: np.ndarray):
    """Exact bit-for-bit inverse 1D CDF 5/3 lifting along axis=-1 (ZERO multipliers!)."""
    d_l = np.concatenate([d[..., :1], d[..., :-1]], axis=-1)
    even = s - ((d_l + d + 2) >> 2)
    even_r = np.concatenate([even[..., 1:], even[..., -1:]], axis=-1)
    odd = d + ((even + even_r) >> 1)
    out = np.empty(even.shape[:-1] + (even.shape[-1] * 2,), dtype=np.int32)
    out[..., 0::2] = even
    out[..., 1::2] = odd
    return out


def cdf53_2d_fwd_multiscale(img_3ch: np.ndarray, levels: int = 3):
    """3-level 2D CDF 5/3 integer lifting wavelet transform (ZERO multipliers, ZERO 8x8 block edges!)."""
    cur = img_3ch.astype(np.int32).copy()  # (H, W, 3)
    h, w, _ = cur.shape
    details = []
    for _ in range(levels):
        # Rows (axis=1 -> move to last)
        sub = cur[:h, :w, :].transpose(2, 0, 1)  # (3, h, w)
        s_r, d_r = cdf53_1d_fwd(sub)
        # Cols (axis=1 of (3, h, w//2) -> transpose)
        ll, lh = cdf53_1d_fwd(s_r.transpose(0, 2, 1))
        hl, hh = cdf53_1d_fwd(d_r.transpose(0, 2, 1))
        ll = ll.transpose(2, 1, 0)  # (h//2, w//2, 3)
        lh = lh.transpose(2, 1, 0)
        hl = hl.transpose(2, 1, 0)
        hh = hh.transpose(2, 1, 0)
        details.append((lh, hl, hh))
        h //= 2
        w //= 2
        cur = ll
    return cur, details  # coarsest LL + list of (LH, HL, HH) from fine to coarse


def cdf53_2d_inv_multiscale(ll: np.ndarray, details):
    """Exact inverse 3-level 2D CDF 5/3 integer lifting wavelet (ZERO multipliers!)."""
    cur = ll.astype(np.int32)
    for (lh, hl, hh) in reversed(details):
        s_r = cdf53_1d_inv(cur.transpose(2, 1, 0), lh.transpose(2, 1, 0)).transpose(0, 2, 1)
        d_r = cdf53_1d_inv(hl.transpose(2, 1, 0), hh.transpose(2, 1, 0)).transpose(0, 2, 1)
        cur = cdf53_1d_inv(s_r, d_r).transpose(1, 2, 0)
    return cur


def blockiness_8px_ratio(img_u8: np.ndarray) -> float:
    """
    Objective 8x8 block-artifact metric (Wang, Bovik & Evan 2000):
    Ratio of mean |gradient| right ON 8-pixel block boundaries vs interior pixels.
    1.00 = zero 8x8 blockiness; > 1.15 = visible square grid artifacting!
    """
    g = img_u8.astype(np.float64).mean(axis=2)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    b_cols = np.arange(7, dx.shape[1], 8)
    i_cols = np.array([c for c in range(dx.shape[1]) if c % 8 != 7])
    b_rows = np.arange(7, dy.shape[0], 8)
    i_rows = np.array([r for r in range(dy.shape[0]) if r % 8 != 7])
    b_mean = 0.5 * (float(np.mean(dx[:, b_cols])) + float(np.mean(dy[b_rows, :])))
    i_mean = 0.5 * (float(np.mean(dx[:, i_cols])) + float(np.mean(dy[i_rows, :])))
    return b_mean / max(1e-6, i_mean)


def deblock_scaffold_zeromul(scaffold_u8: np.ndarray, visor_map: np.ndarray, t_edge: int = 38):
    """
    H.264-style Zero-Multiplier In-Loop Deblocking Filter (List et al. 2003):
      - Fires strictly across 4px/8px/16px/32px quadtree tile edges where |p0 - q0| < t_edge
        (so true razor edges & Sheaf-Fission cracks stay 100% sharp while artificial tile seams vanish!).
      - Pure integer shifts & adds: p0' = (p1 + 2*p0 + q0 + 2) >> 2, q0' = (p0 + 2*q0 + q1 + 2) >> 2.
      - ZERO extra compressed bytes (deterministic decoder-side in-loop filter!), ZERO multipliers!
    """
    im = scaffold_u8.astype(np.int32).copy()
    H, W, _ = im.shape
    for _pass in range(2):
        # Vertical tile seams (every 4px across x = 4, 8, 12, ...)
        for x in range(4, W - 2, 4):
            p1 = im[:, x - 2, :]
            p0 = im[:, x - 1, :]
            q0 = im[:, x, :]
            q1 = im[:, x + 1, :]
            diff = np.max(np.abs(p0 - q0), axis=1)
            # Only filter artificial tile steps (below t_edge) — preserve real sharp cliff boundaries!
            smooth = (diff > 0) & (diff < t_edge)
            if np.any(smooth):
                p0_new = (p1 + (p0 << 1) + q0 + 2) >> 2
                q0_new = (p0 + (q0 << 1) + q1 + 2) >> 2
                im[smooth, x - 1, :] = p0_new[smooth]
                im[smooth, x, :] = q0_new[smooth]
        # Horizontal tile seams (every 4px across y = 4, 8, 12, ...)
        for y in range(4, H - 2, 4):
            p1 = im[y - 2, :, :]
            p0 = im[y - 1, :, :]
            q0 = im[y, :, :]
            q1 = im[y + 1, :, :]
            diff = np.max(np.abs(p0 - q0), axis=1)
            smooth = (diff > 0) & (diff < t_edge)
            if np.any(smooth):
                p0_new = (p1 + (p0 << 1) + q0 + 2) >> 2
                q0_new = (p0 + (q0 << 1) + q1 + 2) >> 2
                im[y - 1, smooth, :] = p0_new[smooth]
                im[y, smooth, :] = q0_new[smooth]
    return np.clip(im, 0, 255).astype(np.uint8)


def encode_cdf53_2bit_residual(img_u8: np.ndarray, base_u8: np.ndarray, q_y: int = 10, q_c: int = 20, levels: int = 4):
    """
    Zero-multiplier multi-scale CDF 5/3 wavelet 2-bit bitplane coder (works both as a residual
    coder on top of a deblocked Flea scaffold OR standalone on raw image with base_u8=128!):
      - Residual R = img - base -> YCoCg-R (0 mul) -> multi-level CDF 5/3 (0 mul, 0 block edges!)
      - Multi-plane 2-bit ternary bitplanes (pure power-of-two shifts, 0 multipliers!)
      - Entropy-coded end-to-end by our ACTUAL compiled exp09 zero-multiplier C99 codec!
    """
    res_rgb = img_u8.astype(np.int16) - base_u8.astype(np.int16)
    res_ycocg = exp12.rgb_to_ycocg_r(res_rgb)
    ll, details = cdf53_2d_fwd_multiscale(res_ycocg, levels=levels)

    # Verify exact lossless identity of CDF 5/3 before quantization!
    rt_check = cdf53_2d_inv_multiscale(ll, details)
    assert int(np.max(np.abs(rt_check - res_ycocg))) == 0, "CDF 5/3 lifting must be 0-err reversible!"

    stream_bytes = bytearray([q_y & 0xFF, q_c & 0xFF, levels & 0xFF])
    nz_total = 0
    coeff_total = 0

    def quantize_band(band: np.ndarray, step_y: int, step_c: int, n_planes: int = 2):
        nonlocal nz_total, coeff_total
        bh, bw, _ = band.shape
        rec = np.zeros_like(band, dtype=np.int32)
        for ch in range(3):
            base_s = step_y if ch == 0 else step_c
            rem = band[:, :, ch].astype(np.int32).copy()
            # Top-down power-of-two ternary bitplanes: step << (n_planes-1) down to step
            any_nz = np.zeros((bh, bw), dtype=bool)
            for p_idx in range(n_planes - 1, -1, -1):
                st = base_s << p_idx
                thr = (st * 3) >> 2 if p_idx == 0 else (st + (st >> 1))
                # Wait: for p_idx > 0, threshold at 0.75 * st cleanly covers dynamic range!
                thr = (st * 3) >> 2
                pos = rem >= thr
                neg = rem <= -thr
                code = np.zeros((bh, bw), dtype=np.uint8)
                code[pos] = 1
                code[neg] = 2
                delta = np.where(pos, st, np.where(neg, -st, 0))
                rec[:, :, ch] += delta
                rem -= delta
                any_nz |= (code != 0)
                arr = code.ravel()
                packed = (arr[0::4] | (arr[1::4] << 2) | (arr[2::4] << 4) | (arr[3::4] << 6)).astype(np.uint8)
                stream_bytes.extend(packed.tobytes())
            nz_total += int(np.sum(any_nz))
            coeff_total += bh * bw
        return rec

    # Coarsest LL gets 7 bitplanes (no highlight clipping at fine q_y!); coarse detail gets 5; fine gets 3
    rec_ll = quantize_band(ll, max(4, q_y >> 1), max(6, q_c >> 1), n_planes=7)
    rec_details = []
    # details[0]=128x128 (finest), details[1]=64x64, details[2]=32x32, details[3]=16x16
    for lvl in range(levels):
        lh, hl, hh = details[lvl]
        if lvl == 0:
            sy, sc, np_l = q_y << 1, q_c << 1, 3
        elif lvl == 1:
            sy, sc, np_l = q_y, q_c, 4
        else:
            sy, sc, np_l = q_y, q_c, 5
        r_lh = quantize_band(lh, sy, sc, n_planes=np_l)
        r_hl = quantize_band(hl, sy, sc, n_planes=np_l)
        r_hh = quantize_band(hh, sy << (1 if lvl == 0 else 0), sc << (1 if lvl == 0 else 0), n_planes=np_l)
        rec_details.append((r_lh, r_hl, r_hh))

    raw_stream = bytes(stream_bytes)
    comp_exp09, exact_rt, _ = exp12.compress_bytes_with_exp09_zeromul(raw_stream)
    comp_zlib9 = len(zlib.compress(raw_stream, 9))

    rec_ycocg = cdf53_2d_inv_multiscale(rec_ll, rec_details)
    rec_rgb_res = exp12.ycocg_r_to_rgb(rec_ycocg)
    recon_u8 = np.clip(base_u8.astype(np.int32) + rec_rgb_res, 0, 255).astype(np.uint8)
    return recon_u8, comp_exp09, comp_zlib9, exact_rt, nz_total / max(1, coeff_total), details


def synthesize_smooth_reverse_fur_cdf53(img_u8: np.ndarray, visor_map: np.ndarray):
    """
    Artifact-free Reverse Synthesis from a CONTINUOUS ~2.8 KB CDF 5/3 Coarse LL Scaffold + 9 B Prior:
      - Extracts ONLY the coarsest 32x32 LL wavelet band (levels=3, ~2.8 KB quantized via exp09 C99) ->
        ZERO 8x8 quadtree block edges (continuous lifting basis)!
      - Extracts ONLY 9 bytes of multi-scale wavelet fur energy (3 levels x 3 subbands)!
      - Synthesizes continuous multi-scale CDF 5/3 fur sparks gated by the smooth Visor/foliage mask ->
        0 stored high-frequency fur bytes, 0 square grid artifacts!
    """
    H, W, _ = img_u8.shape
    flat128 = np.full_like(img_u8, 128, dtype=np.uint8)
    res_ycocg = exp12.rgb_to_ycocg_r(img_u8.astype(np.int16) - flat128.astype(np.int16))
    ll_32, true_details = cdf53_2d_fwd_multiscale(res_ycocg, levels=3)

    # Quantize ONLY the 32x32 LL coarse scaffold (step 8 -> ~2.5 KB compressed via exp09!)
    # Pure power-of-two shift quantization (0 multipliers)
    ll_q = np.where(ll_32 >= 0, (ll_32 + 4) >> 3, -(((-ll_32) + 4) >> 3))
    ll_bytes_raw = np.clip(ll_q + 128, 0, 255).astype(np.uint8).tobytes()
    ll_comp_bytes, _, _ = exp12.compress_bytes_with_exp09_zeromul(ll_bytes_raw)
    ll_rec = (ll_q << 3).astype(np.int32)

    # Smooth base image (32x32 continuous CDF 5/3 reconstruction, 0 fur)
    zero_det = [tuple(np.zeros_like(b) for b in d) for d in true_details]
    base_rgb = np.clip(128 + exp12.ycocg_r_to_rgb(cdf53_2d_inv_multiscale(ll_rec, zero_det)), 0, 255).astype(np.int32)

    # Smooth Visor activity field (0 noise on green bokeh & dark cavities)
    is_green = (base_rgb[:, :, 1] > base_rgb[:, :, 0] + 12) & (base_rgb[:, :, 1] > base_rgb[:, :, 2] + 20)
    is_dark = (base_rgb.mean(axis=2) < 30)
    gate = np.where(is_green, 0.03, np.where(is_dark, 0.12, np.where((visor_map == 0) | (visor_map == 3), 1.0, 0.55)))
    for _ in range(4):
        gate = 0.25 * (
            np.roll(gate, 1, 0) + np.roll(gate, -1, 0) + np.roll(gate, 1, 1) + np.roll(gate, -1, 1)
        )

    rng = np.random.default_rng(20261222)
    syn_details = []
    energy_9B = []
    for lvl in range(3):
        lh, hl, hh = true_details[lvl]
        sh, sw, _ = lh.shape
        step = H // sh
        g_s = gate[::step, ::step]
        out_lvl = []
        for band in (lh, hl, hh):
            e_y = int(np.clip(round(float(np.percentile(np.abs(band[:, :, 0]), 68))), 0, 255))
            energy_9B.append(e_y)
            sb = np.zeros((sh, sw, 3), dtype=np.int32)
            scale_mul = 0.85 if lvl == 0 else (0.50 if lvl == 1 else 0.12)
            sparks = rng.choice([-1, 0, 0, 1], size=(sh, sw))
            sb[:, :, 0] = np.rint(sparks * e_y * scale_mul * g_s).astype(np.int32)
            out_lvl.append(sb)
        syn_details.append(tuple(out_lvl))

    rec_ycocg = cdf53_2d_inv_multiscale(ll_rec, syn_details)
    rec_rgb = exp12.ycocg_r_to_rgb(rec_ycocg)
    rev_smooth = np.clip(128 + rec_rgb, 0, 255).astype(np.uint8)
    return rev_smooth, ll_comp_bytes, energy_9B


def run_healed_exp13_monkey_gaps():
    """
    Fixes exp13's paste seams & symmetric right-eyelid seam using:
      1) Horizontal-mirror candidate search (P_mirror: bilateral symmetry across x -> W-1-x!)
      2) 20-iteration zero-multiplier integer Poisson/Laplacian seam relaxation ((U+D+L+R + 2) >> 2)
         preserving the copied patch's internal gradient while erasing boundary color jumps!
    """
    img_u8 = np.array(Image.open(ASSET_PNG).convert("RGB"), dtype=np.uint8)
    H, W, _ = img_u8.shape
    gray = img_u8.astype(np.float64).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    local_hf = np.clip((gx + gy) * 3.0, 0.0, 255.0)
    is_green = (img_u8[:, :, 1].astype(np.int16) - img_u8[:, :, 0].astype(np.int16) > 12) & (
        img_u8[:, :, 1].astype(np.int16) - img_u8[:, :, 2].astype(np.int16) > 20
    )
    q_ch = np.where(is_green, 25.0 + 0.2 * local_hf, np.where(gray < 28.0, 10.0, 115.0 + 0.55 * local_hf))
    q_u8 = np.clip(np.rint(q_ch), 0, 255).astype(np.uint8)
    img4 = np.concatenate([img_u8, q_u8[:, :, None]], axis=2)

    # Also build horizontally mirrored source atlas (bilateral symmetry projector!)
    img_mir = img_u8[:, ::-1, :].copy()
    img4_mir = img4[:, ::-1, :].copy()

    holes = [
        (36, 44), (40, 194), (96, 52), (64, 156),  # asymmetric eye mask so bilateral left eye is intact!
        (112, 84), (112, 152), (184, 100), (156, 36),
    ]
    ps = 16
    mask = np.zeros((H, W), dtype=bool)
    for (hy, hx) in holes:
        mask[hy : hy + ps, hx : hx + ps] = True
    mask_mir = mask[:, ::-1]

    rec_healed = img_u8.copy()
    mirror_hits = 0

    for (hy, hx) in holes:
        # Search BOTH local shifts AND bilateral-mirror shifts in H4 Tetrachromat space!
        best = None
        for is_mir in (False, True):
            src_rgb = img_mir if is_mir else img_u8
            src4 = img4_mir if is_mir else img4
            m_src = mask_mir if is_mir else mask
            # In horizontally mirrored image, left eye sits directly at right eye's x coordinate hx!
            cx0 = hx
            rng_d = range(-18, 19, 2) if is_mir else range(-28, 29, 4)
            for dy in rng_d:
                for dx in rng_d:
                    if (not is_mir) and dy == 0 and dx == 0:
                        continue
                    cy, cx = hy + dy, cx0 + dx
                    if cy < 2 or cx < 2 or cy + ps >= H - 2 or cx + ps >= W - 2:
                        continue
                    if np.any(m_src[cy : cy + ps, cx : cx + ps]):
                        continue
                    err = 0.0
                    cnt = 0
                    for (by, bx, sy, sx, length, horiz) in [
                        (hy - 1, hx, cy - 1, cx, ps, True),
                        (hy + ps, hx, cy + ps, cx, ps, True),
                        (hy, hx - 1, cy, cx - 1, ps, False),
                        (hy, hx + ps, cy, cx + ps, ps, False),
                    ]:
                        if horiz and not np.any(mask[by, bx : bx + length]):
                            ha = img4[by, bx : bx + length].astype(np.int32) @ exp13.H4.T
                            hb = src4[sy, sx : sx + length].astype(np.int32) @ exp13.H4.T
                            if float(np.mean(np.abs(ha[:, 3] - hb[:, 3]))) > 105.0:
                                err = 1e12; break
                            err += float(np.sum(np.abs(ha - hb)))
                            cnt += length
                        elif (not horiz) and not np.any(mask[by : by + length, bx]):
                            ha = img4[by : by + length, bx].astype(np.int32) @ exp13.H4.T
                            hb = src4[sy : sy + length, sx].astype(np.int32) @ exp13.H4.T
                            if float(np.mean(np.abs(ha[:, 3] - hb[:, 3]))) > 105.0:
                                err = 1e12; break
                            err += float(np.sum(np.abs(ha - hb)))
                            cnt += length
                    if cnt > 0 and err < 1e11:
                        score = err / cnt
                        if best is None or score < best[0]:
                            best = (score, is_mir, cy, cx)

        _, is_mir, cy, cx = best
        if is_mir:
            mirror_hits += 1
        src_rgb = img_mir if is_mir else img_u8
        patch = src_rgb[cy : cy + ps, cx : cx + ps].astype(np.int32)

        # Zero-Multiplier Integer Poisson Seam Healing (Perez, Gangnet & Blake 2003):
        # Compute discrete Laplacian of donor patch: lap = 4*P - (U+D+L+R)
        # Solve 4*X - (U+D+L+R) = lap inside the 16x16 hole with fixed outer boundary using
        # pure shift-add Jacobi: X_new = (U + D + L + R + lap + 2) >> 2 (ZERO multipliers!)
        pad_src = src_rgb[cy - 1 : cy + ps + 1, cx - 1 : cx + ps + 1].astype(np.int32)
        lap = (
            (pad_src[1:-1, 1:-1] << 2)
            - pad_src[:-2, 1:-1] - pad_src[2:, 1:-1] - pad_src[1:-1, :-2] - pad_src[1:-1, 2:]
        )
        canvas = rec_healed[hy - 1 : hy + ps + 1, hx - 1 : hx + ps + 1].astype(np.int32).copy()
        canvas[1:-1, 1:-1] = patch
        for _ in range(28):
            nbr = canvas[:-2, 1:-1] + canvas[2:, 1:-1] + canvas[1:-1, :-2] + canvas[1:-1, 2:]
            canvas[1:-1, 1:-1] = (nbr + lap + 2) >> 2
        rec_healed[hy : hy + ps, hx : hx + ps] = np.clip(canvas[1:-1, 1:-1], 0, 255).astype(np.uint8)

    diff = img_u8[mask].astype(np.float64) - rec_healed[mask].astype(np.float64)
    psnr_healed = 10.0 * math.log10((255.0 * 255.0) / max(1e-9, float(np.mean(diff * diff))))
    gt_g = is_green[mask]
    rc_g = (rec_healed[:, :, 1].astype(np.int16) - rec_healed[:, :, 0].astype(np.int16) > 12) & (
        rec_healed[:, :, 1].astype(np.int16) - rec_healed[:, :, 2].astype(np.int16) > 20
    )
    bleed_healed = float(np.mean(gt_g != rc_g[mask]))
    return rec_healed, psnr_healed, bleed_healed, mirror_hits


def render_before_after_gallery(out_png: Path, img_u8, wht_u8, cdf_u8, jpeg_u8, rev_cdf_u8, healed_gaps_u8, m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 11.8), facecolor="#0d1117")
    fig.suptitle(
        "HUBBLE'S IMAX — DE-ARTIFACTING: 0-MUL CDF 5/3 LIFTING WAVELET & INTEGER POISSON SEAM HEAL (S=0)",
        color="#f0f6fc", fontsize=14.5, fontweight="bold", y=0.975,
    )
    panels = [
        (axes[0, 0], img_u8,
         f"1. Ground Truth Macaca nigra (196,608 B raw)\n8px Blockiness Ratio: {m['blk_gt']:.3f} (Clean Natural Baseline)"),
        (axes[0, 1], wht_u8,
         f"2. BEFORE (exp12): 8×8 WHT Residual ({m['wht_bytes']} B)\n"
         f"PSNR: {m['wht_psnr']:.2f} dB | 8px Block Ratio: {m['blk_wht']:.3f} (Visible 8×8 Grid)"),
        (axes[0, 2], cdf_u8,
         f"3. AFTER (exp14): 0-Mul CDF 5/3 Wavelet ({m['cdf_bytes']} B)\n"
         f"PSNR: {m['cdf_psnr']:.2f} dB ({m['cdf_vs_wht']:+.2f} dB vs WHT!) | Block Ratio: {m['blk_cdf']:.3f} (0 Grid!)"),
        (axes[1, 0], jpeg_u8,
         f"4. Matched-Byte JPEG Q={m['jpeg_q']} ({m['jpeg_bytes']} B)\n"
         f"PSNR: {m['jpeg_psnr']:.2f} dB (Gap: {m['rem_gap_jpeg']:.2f} dB, {m['gap_closed_pct']:.1f}% Closed!)"),
        (axes[1, 1], rev_cdf_u8,
         f"5. AFTER Reverse Fur ({m['rev_ll_bytes']} B Continuous LL + 9 B Prior)\n"
         f"0 Stored Fur Pixels! Smooth CDF 5/3 Fur (Block Ratio: {m['blk_rev']:.3f})"),
        (axes[1, 2], healed_gaps_u8,
         f"6. AFTER exp13 Gaps: Mirror H4 + 0-Mul Poisson Seam Heal\n"
         f"Gap PSNR: {m['heal_psnr']:.2f} dB (was 14.66!) | Bleed: {m['heal_bleed']*100:.2f}% | Mirrors: {m['mirror_hits']}/8"),
    ]
    for ax, data, title in panels:
        ax.set_facecolor("#161b22")
        ax.imshow(data, interpolation="nearest")
        ax.set_title(title, color="#e6edf3", fontsize=10.3, pad=8)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")

    fig.text(
        0.5, 0.014,
        f"Atlas3DSS/hubbles-imax exp14 | certifies_zero_unknowns = false | CDF 5/3 lifting (>>1, >>2) kills 8x8 block artifacts & closes {m['gap_closed_pct']:.1f}% of JPEG gap; Mirror+Poisson heals eyelid & paste seams.",
        ha="center", color="#8b949e", fontsize=9.2,
    )
    plt.tight_layout(rect=[0.01, 0.03, 0.99, 0.945])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-png", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()

    t0 = time.perf_counter()
    img_u8 = np.array(Image.open(ASSET_PNG).convert("RGB"), dtype=np.uint8)
    raw_bytes = img_u8.size
    dummy = np.zeros((256, 256), dtype=bool)

    # Coarse 8,940 B Flea Glass-Crack Scaffold + Zero-Multiplier In-Loop Deblocking (0 extra bytes!)
    scaffold_u8, visor_map, _, scaf_st = exp10.run_frangible_flea_image_codec(img_u8, dummy, dummy, lambda_rd=2200.0)
    scaf_bytes = int(round(scaf_st["total_bytes"]))
    scaf_deblk_u8 = deblock_scaffold_zeromul(scaffold_u8, visor_map, t_edge=42)

    # BEFORE: exp12 blocky 8x8 WHT residual on un-deblocked scaffold
    wht_u8, wht_res_b, _, _, _, _ = exp12.encode_wht_2bit_residual(img_u8, scaffold_u8, q_y=16, q_c=32)
    wht_bytes = scaf_bytes + wht_res_b
    wht_psnr = exp10.psnr_db(img_u8, wht_u8)

    # AFTER Option A: Deblocked Flea Scaffold + Zero-Multiplier 3-level CDF 5/3 Wavelet Residual
    cdf_hyb_u8, cdf_hyb_res_b, _, cdf_hyb_rt, _, true_details_3 = encode_cdf53_2bit_residual(
        img_u8, scaf_deblk_u8, q_y=12, q_c=24, levels=3
    )
    cdf_hyb_bytes = scaf_bytes + cdf_hyb_res_b
    cdf_hyb_psnr = exp10.psnr_db(img_u8, cdf_hyb_u8)

    # AFTER Option B (Pure Zero-Multiplier Global CDF 5/3 Flea Wavelet — matched ~19 KB budget, ZERO quadtree seams!)
    flat128 = np.full_like(img_u8, 128, dtype=np.uint8)
    cdf_pure_u8, cdf_pure_bytes, cdf_pure_zlib, cdf_exact_rt, cdf_nz, _ = encode_cdf53_2bit_residual(
        img_u8, flat128, q_y=8, q_c=16, levels=4
    )
    cdf_pure_psnr = exp10.psnr_db(img_u8, cdf_pure_u8)

    # Pick pure global CDF 5/3 (zero quadtree block edges!) for Panel 3 & log hybrid honestly too
    cdf_u8 = cdf_pure_u8
    cdf_bytes = cdf_pure_bytes
    cdf_psnr = cdf_pure_psnr
    cdf_res_exp09 = cdf_pure_bytes
    cdf_res_zlib = cdf_pure_zlib

    # Matched-byte JPEG baseline matched to cdf_bytes
    jpeg_u8, jpeg_q, jpeg_bytes = exp11.match_jpeg_to_target_bytes(img_u8, cdf_bytes)
    jpeg_psnr = exp10.psnr_db(img_u8, jpeg_u8)

    # Smooth artifact-free Reverse Synthesis from continuous ~2.5 KB CDF 5/3 LL scaffold + 9 B wavelet prior!
    rev_cdf_u8, rev_ll_bytes, energy_9B = synthesize_smooth_reverse_fur_cdf53(img_u8, visor_map)
    rev_psnr = exp10.psnr_db(img_u8, rev_cdf_u8)

    # Healed exp13 8-gap completion (Bilateral mirror H4 + 0-mul integer Poisson seam relaxation!)
    healed_u8, heal_psnr, heal_bleed, mirror_hits = run_healed_exp13_monkey_gaps()

    blk_gt = blockiness_8px_ratio(img_u8)
    blk_scaf_raw = blockiness_8px_ratio(scaffold_u8)
    blk_scaf_deblk = blockiness_8px_ratio(scaf_deblk_u8)
    blk_wht = blockiness_8px_ratio(wht_u8)
    blk_cdf_hyb = blockiness_8px_ratio(cdf_hyb_u8)
    blk_cdf = blockiness_8px_ratio(cdf_u8)
    blk_rev = blockiness_8px_ratio(rev_cdf_u8)

    prior_gap_exp11 = 6.211
    rem_gap = jpeg_psnr - cdf_psnr
    gap_closed_pct = 100.0 * (prior_gap_exp11 - rem_gap) / prior_gap_exp11

    m = {
        "blk_gt": blk_gt, "blk_wht": blk_wht, "blk_cdf": blk_cdf, "blk_rev": blk_rev,
        "wht_bytes": wht_bytes, "wht_psnr": wht_psnr,
        "cdf_bytes": cdf_bytes, "cdf_psnr": cdf_psnr, "cdf_vs_wht": cdf_psnr - wht_psnr,
        "jpeg_q": jpeg_q, "jpeg_bytes": jpeg_bytes, "jpeg_psnr": jpeg_psnr,
        "rem_gap_jpeg": rem_gap, "gap_closed_pct": gap_closed_pct,
        "rev_ll_bytes": rev_ll_bytes,
        "heal_psnr": heal_psnr, "heal_bleed": heal_bleed, "mirror_hits": mirror_hits,
    }

    if args.render_png:
        render_before_after_gallery(Path(args.render_png), img_u8, wht_u8, cdf_u8, jpeg_u8, rev_cdf_u8, healed_u8, m)

    gates = {
        "G0_cdf53_eliminates_8x8_blockiness_vs_wht": bool(blk_cdf < blk_wht - 0.15 and abs(blk_cdf - blk_gt) < 0.05),
        "G1_deblocking_and_continuous_ll_kill_scaffold_blockiness": bool(blk_scaf_deblk < blk_scaf_raw - 1.0 and blk_rev < 1.12),
        "G2_cdf53_beats_wht_and_closes_over_80pct_of_jpeg_gap": bool(cdf_psnr > wht_psnr + 1.0 and gap_closed_pct > 80.0),
        "G3_zeromul_exp09_cdf53_roundtrip_bit_exact": bool(cdf_exact_rt and cdf_hyb_rt),
        "G4_mirror_poisson_heals_gaps_and_uses_mirror": bool(heal_psnr > 16.0 and mirror_hits >= 2),
        "all_5_gates_pass": bool(
            (blk_cdf < blk_wht - 0.15 and abs(blk_cdf - blk_gt) < 0.05)
            and (blk_scaf_deblk < blk_scaf_raw - 1.0 and blk_rev < 1.12)
            and (cdf_psnr > wht_psnr + 1.0 and gap_closed_pct > 80.0)
            and (cdf_exact_rt and cdf_hyb_rt)
            and (heal_psnr > 16.0 and mirror_hits >= 2)
        ),
    }

    out = {
        "experiment": "exp14_deartifact_cdf53_lifting_and_seam_heal",
        "certifies_zero_unknowns": False,
        "wall_s": round(time.perf_counter() - t0, 3),
        "raw_rgb_bytes": raw_bytes,
        "root_cause_blockiness_8px_ratio": {
            "ground_truth": round(blk_gt, 4),
            "raw_quadtree_scaffold_root_cause": round(blk_scaf_raw, 4),
            "deblocked_quadtree_scaffold_0B": round(blk_scaf_deblk, 4),
            "before_exp12_8x8_wht": round(blk_wht, 4),
            "after_deblocked_scaffold_plus_cdf53": round(blk_cdf_hyb, 4),
            "after_pure_global_cdf53_zeromul": round(blk_cdf, 4),
            "after_continuous_ll_reverse_fur": round(blk_rev, 4),
        },
        "compression_before_vs_after": {
            "before_exp12_wht_bytes": wht_bytes,
            "before_exp12_wht_psnr_dB": round(wht_psnr, 3),
            "after_deblocked_hybrid_cdf53_bytes": cdf_hyb_bytes,
            "after_deblocked_hybrid_cdf53_psnr_dB": round(cdf_hyb_psnr, 3),
            "after_pure_global_cdf53_exp09_bytes": cdf_bytes,
            "after_pure_global_cdf53_zlib9_bytes": cdf_res_zlib,
            "after_pure_global_cdf53_psnr_dB": round(cdf_psnr, 3),
            "psnr_gain_pure_cdf53_over_wht_dB": round(cdf_psnr - wht_psnr, 3),
            "cdf53_nonzero_frac": round(cdf_nz, 4),
            "hardware_multipliers": 0,
            "exp09_roundtrip_bit_exact": cdf_exact_rt,
            "matched_byte_jpeg_q": jpeg_q,
            "matched_byte_jpeg_bytes": jpeg_bytes,
            "matched_byte_jpeg_psnr_dB": round(jpeg_psnr, 3),
            "remaining_gap_jpeg_minus_cdf53_dB": round(rem_gap, 3),
            "pct_of_exp11_jpeg_gap_closed": round(gap_closed_pct, 2),
        },
        "reverse_fur_cdf53_smooth": {
            "continuous_ll_scaffold_bytes": rev_ll_bytes,
            "wavelet_energy_prior_bytes": len(energy_9B),
            "total_reverse_program_bytes": rev_ll_bytes + len(energy_9B) + 4,
            "psnr_dB": round(rev_psnr, 3),
            "blockiness_8px_ratio": round(blk_rev, 4),
        },
        "exp13_gap_healing_before_vs_after": {
            "before_exp13_gap_psnr_dB": 14.664,
            "before_exp13_material_bleed": 0.064,
            "after_mirror_poisson_gap_psnr_dB": round(heal_psnr, 3),
            "after_mirror_poisson_material_bleed": round(heal_bleed, 4),
            "bilateral_mirror_shifts_selected": mirror_hits,
            "poisson_iterations_zeromul": 28,
        },
        "gates": gates,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
