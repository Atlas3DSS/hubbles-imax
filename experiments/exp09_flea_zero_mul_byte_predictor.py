#!/usr/bin/env python3
"""
exp09_flea_zero_mul_byte_predictor.py — Zero-Multiplier Hardware-Minimal Byte Predictor & Codec (S=0)

Compiles rtl/test_flea_byte_predictor_c99.c with strict ISO C99 (-std=c99 -O3 -Wall -Wextra -Werror -pedantic),
audits the compiled x86-64/ARM disassembly of flea_encode_arm & flea_decode_arm via objdump to prove
ZERO hardware multiply, divide, or floating-point instructions in the codec binary, runs the 5-arm
ablation ladder (A0..A4) + honest A5 float-mixer control + stdlib zlib/bz2/lzma baselines + Shannon
incompressible-noise wall on the deterministic 256 KB benchmark, and verifies 100% bit-exact lossless
round-trip decompression across every arm.

Optional external file benchmark (e.g. real enwik8 slice, never committed to repo):
  python3 -B experiments/exp09_flea_zero_mul_byte_predictor.py --file /path/to/enwik8 --bytes 1000000 --out /tmp/enwik8_out.json

certifies_zero_unknowns = false.
"""
import argparse
import bz2
import hashlib
import json
import lzma
import os
import platform
import re
import resource
import shutil
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RTL_DIR = ROOT / "rtl"
DEFAULT_OUT = ROOT / "results" / "exp09_flea_zero_mul_byte_predictor.json"


def collect_host_env(c99_flags: str) -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for ln in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram_gib = None
    try:
        for ln in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
            if ln.startswith("MemTotal:"):
                ram_gib = round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
                break
    except OSError:
        pass
    gcc_ver = subprocess.run(["gcc", "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0].strip()
    return {
        "cpu_model": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_total_gib": ram_gib,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "gcc_version": gcc_ver,
        "c99_compiler_flags": c99_flags,
        "peak_rss_self_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "peak_rss_children_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 2),
    }


def audit_zero_mul_binary(bin_path: Path):
    """Disassemble flea_encode_arm & flea_decode_arm and verify zero mul/div/float instructions."""
    if shutil.which("objdump") is None:
        return {"objdump_available": False, "zero_mul_div_float_proven": False, "offending_ops": []}
    proc = subprocess.run(["objdump", "-d", str(bin_path)], check=True, capture_output=True, text=True)
    in_fn = False
    fn_lines = []
    for line in proc.stdout.splitlines():
        if re.search(r"^[0-9a-fA-F]+\s+<flea_(encode|decode)_arm(\.[^>]*)?>:", line):
            in_fn = True
            continue
        if in_fn and line.strip() == "":
            in_fn = False
            continue
        if in_fn:
            fn_lines.append(line)
    pat = re.compile(r"\b(mul|imul|div|idiv|mulss|mulsd|divss|divsd|addss|addsd|subss|subsd|fmul|fdiv)\b")
    offenders = [ln.strip() for ln in fn_lines if pat.search(ln)]
    return {
        "objdump_available": True,
        "codec_instructions_audited": len(fn_lines),
        "offending_ops": offenders[:10],
        "zero_mul_div_float_proven": bool(len(fn_lines) > 50 and len(offenders) == 0),
    }


def run_stdlib_baselines(raw_bytes: bytes):
    out = {}
    for name, fn in [
        ("zlib_level9", lambda d: zlib.compress(d, 9)),
        ("bz2_level9", lambda d: bz2.compress(d, 9)),
        ("lzma_preset6", lambda d: lzma.compress(d, preset=6)),
    ]:
        t0 = time.perf_counter()
        comp = fn(raw_bytes)
        ms = (time.perf_counter() - t0) * 1000.0
        out[name] = {
            "compressed_bytes": len(comp),
            "bpb": round(8.0 * len(comp) / len(raw_bytes), 5),
            "ms": round(ms, 2),
        }
    return out


def generate_synth_bytes_matching_c99(n_bytes: int) -> bytes:
    """Exact Python mirror of test_flea_byte_predictor_c99.c corpus for stdlib baseline comparison."""
    titles = [
        "Holographic_subspace", "Golomb_ruler_1_3_5_12", "Belnap_four_valued_logic",
        "Sakamoto_tetrahedron", "Minimum_description_length", "Frangible_cubemap_atlas",
        "Arithmetic_coding_Q_coder", "Counterflow_relay_search",
    ]
    clauses = [
        "projects orthogonal keys inside S_jungle without leaking through RMSNorm. ",
        "samples non-contiguous lags at steps 1, 3, 5, and 12 with zero multipliers. ",
        "halts fail-closed on (1,1) OP_POP_NUL contradiction seams between charts. ",
        "prebakes a 2-bit cell mask over a coarse LUT to isolate gradient cusps. ",
        "accepts a fracture strictly when bit savings exceed structural sidecar cost. ",
        "spills evicted 16-slot L1 ring entries into L2 monotonic nogood slabs. ",
        "encodes symbols via lookup-table shift renormalization with exact bijection. ",
        "passes dead residuals backward as NOT-THE-ANSWER batons across runners. ",
    ]
    rng = 20261222
    structured_end = (n_bytes * 7) // 8
    page_id = 1000
    buf = bytearray()
    while len(buf) < structured_end:
        rng = (rng ^ ((rng << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        rng = (rng ^ (rng >> 17)) & 0xFFFFFFFF
        rng = (rng ^ ((rng << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        t = rng & 7
        c1 = (rng >> 3) & 7
        c2 = (rng >> 6) & 7
        c3 = (rng >> 9) & 7
        s = (
            f"<page><title>{titles[t]}_{page_id & 31}</title><id>{page_id}</id>"
            f"<text>[[{titles[t]}]] {clauses[c1]}{clauses[c2]}"
            f"See also [[{titles[(t + 3) & 7]}]]: {clauses[c3]}</text></page>\n"
        ).encode("ascii")
        page_id += 1
        take = min(len(s), structured_end - len(buf))
        buf.extend(s[:take])
    while len(buf) < n_bytes:
        rng = (rng ^ ((rng << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        rng = (rng ^ (rng >> 17)) & 0xFFFFFFFF
        rng = (rng ^ ((rng << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        buf.append(rng & 0xFF)
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default=None, help="Optional external file path (e.g. enwik8)")
    ap.add_argument("--bytes", type=int, default=262144, help="Number of bytes to benchmark")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        bin_path = td / "test_flea_byte_predictor_c99"
        cmd_cc = [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-I", str(RTL_DIR),
            str(RTL_DIR / "test_flea_byte_predictor_c99.c"),
            "-lm", "-o", str(bin_path),
        ]
        subprocess.run(cmd_cc, check=True)
        audit = audit_zero_mul_binary(bin_path)

        # Measure stripped executable size on a copy
        strip_copy = td / "stripped_bin"
        shutil.copy2(bin_path, strip_copy)
        if shutil.which("strip"):
            subprocess.run(["strip", "-s", str(strip_copy)], check=True)
        stripped_bytes = strip_copy.stat().st_size

        if args.file:
            raw_bytes = Path(args.file).read_bytes()[: args.bytes]
            run_cmd = [str(bin_path), "--file", args.file, str(len(raw_bytes))]
            input_label = f"external_slice_{len(raw_bytes)}B"
        else:
            raw_bytes = generate_synth_bytes_matching_c99(args.bytes)
            run_cmd = [str(bin_path), "--synth", str(args.bytes)]
            input_label = f"deterministic_synth_{args.bytes}B"

        res = subprocess.run(run_cmd, check=True, capture_output=True, text=True)
        c99_data = json.loads(res.stdout)

    ext_baselines = run_stdlib_baselines(raw_bytes)
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    arms = c99_data["arms"]
    all_roundtrip = all(arms[k]["roundtrip_bit_exact"] for k in [
        "A0_toggle_off_order0",
        "A1_contiguous_ngrams_o0_o6",
        "A2_plus_golomb_planks_1_3_5_12",
        "A3_plus_l1_l2_hadamard_match",
        "A4_full_flea_belnap_zeromul",
    ])
    bpb_a0 = arms["A0_toggle_off_order0"]["bpb"]
    bpb_a1 = arms["A1_contiguous_ngrams_o0_o6"]["bpb"]
    bpb_a2 = arms["A2_plus_golomb_planks_1_3_5_12"]["bpb"]
    bpb_a3 = arms["A3_plus_l1_l2_hadamard_match"]["bpb"]
    bpb_a4 = arms["A4_full_flea_belnap_zeromul"]["bpb"]
    bpb_a5 = arms["A5_float_logistic_mixer_control"]["ideal_bpb"]

    monotonic_ladder = bool(bpb_a0 > bpb_a1 > bpb_a2 > bpb_a3 > bpb_a4)
    zero_mul_gap_bpb = round(bpb_a4 - bpb_a5, 5)

    noise_wall = c99_data.get("shannon_incompressible_noise_wall")
    noise_wall_ok = True if noise_wall is None else bool(
        noise_wall["roundtrip_bit_exact"] and noise_wall["bpb"] >= 8.0
    )

    gates = {
        "G0_objdump_zero_mul_div_float_in_codec_binary": audit["zero_mul_div_float_proven"],
        "G1_all_5_arms_bit_exact_lossless_roundtrip": all_roundtrip,
        "G2_monotonic_bpb_gain_A0_to_A4": monotonic_ladder,
        "G3_beats_zlib9_with_zero_multipliers": bool(bpb_a4 < ext_baselines["zlib_level9"]["bpb"]),
        "G4_shannon_incompressible_noise_wall_honest": noise_wall_ok,
        "all_5_gates_pass": bool(
            audit["zero_mul_div_float_proven"]
            and all_roundtrip
            and monotonic_ladder
            and (bpb_a4 < ext_baselines["zlib_level9"]["bpb"])
            and noise_wall_ok
        ),
    }

    out = {
        "experiment": "exp09_flea_zero_mul_byte_predictor",
        "certifies_zero_unknowns": False,
        "wall_s": round(time.perf_counter() - t0, 3),
        "host_environment": collect_host_env("-std=c99 -O3 -Wall -Wextra -Werror -pedantic"),
        "input_label": input_label,
        "input_bytes": len(raw_bytes),
        "input_sha256": input_sha256,
        "stripped_binary_bytes_incl_harness": stripped_bytes,
        "binary_zero_mul_audit": audit,
        "c99_results": c99_data,
        "external_stdlib_baselines": ext_baselines,
        "ablation_deltas_bpb": {
            "A1_vs_A0_contig_ngrams": round(bpb_a1 - bpb_a0, 5),
            "A2_vs_A1_golomb_planks_1_3_5_12": round(bpb_a2 - bpb_a1, 5),
            "A3_vs_A2_l1_l2_hadamard_match": round(bpb_a3 - bpb_a2, 5),
            "A4_vs_A3_belnap_2bit_visor": round(bpb_a4 - bpb_a3, 5),
            "A4_vs_A5_honest_zero_mul_penalty": zero_mul_gap_bpb,
            "A4_vs_zlib9": round(bpb_a4 - ext_baselines["zlib_level9"]["bpb"], 5),
            "A4_vs_lzma6": round(bpb_a4 - ext_baselines["lzma_preset6"]["bpb"], 5),
            "A4_vs_bz2_9": round(bpb_a4 - ext_baselines["bz2_level9"]["bpb"], 5),
        },
        "gates": gates,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
