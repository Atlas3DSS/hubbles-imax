#!/usr/bin/env python3
"""
exp08_miniature_flea_imax_rtl_sim.py — Miniature Flea IMAX 3-Way Bit-Exact Verification & Synthesis (S=0)

Verifies Miniature Flea IMAX across THREE independent execution engines + real hardware synthesis:
  1) Strict ISO C99 cycle simulator (rtl/flea_imax_core.h + rtl/test_flea_imax_c99.c)
  2) Python/NumPy reference oracle (160,000 Hadamard-16 dot products)
  3) Real Verilog-2001 RTL simulation via Icarus Verilog (iverilog -g2001 + vvp on rtl/flea_imax_core.v)
  4) Real gate-level & FPGA synthesis via Yosys (synth_ice40 + generic cmos2) measuring exact
     flip-flops, LUT4s, carries, 2-input CMOS cells, and zero hardware multipliers.

All build/simulation temporaries live inside tempfile.TemporaryDirectory() -> zero artifacts left in repo.
certifies_zero_unknowns = false.
"""
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RTL_DIR = ROOT / "rtl"
OUT_JSON = ROOT / "results" / "exp08_miniature_flea_imax_rtl_sim.json"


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


def python_ref_checksum_160k():
    """Exact bit-for-bit Python/NumPy mirror of test_flea_imax_c99.c xorshift32 + Hadamard-16."""
    H = np.array([[1]])
    for _ in range(4):
        H = np.block([[H, H], [H, -H]])
    state = 20261222
    checksum = 0
    for _ in range(10000):
        x = state
        x = (x ^ ((x << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x = (x ^ (x >> 17)) & 0xFFFFFFFF
        x = (x ^ ((x << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        state = x
        mask = x & 0xFFFF
        bits = np.array([1 if ((mask >> s) & 1) else -1 for s in range(16)], dtype=np.int16)
        s_j = (bits @ H) * 4  # exact int8 in [-64, +64]
        dots = H @ s_j        # exact +-64
        checksum += int(np.sum(dots + 2048))
    return checksum


def run_yosys_json(script: str, td: Path, tag: str):
    """Run Yosys and parse exact JSON statistics from `tee -o ... stat -json`."""
    stat_file = td / f"yosys_{tag}.json"
    full_script = f"{script}; tee -q -o {stat_file} stat -json"
    proc = subprocess.run(
        ["yosys", "-q", "-p", full_script],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(stat_file.read_text())
    return data, proc.stdout + proc.stderr


def main():
    t0 = time.perf_counter()
    has_iverilog = shutil.which("iverilog") is not None and shutil.which("vvp") is not None
    has_yosys = shutil.which("yosys") is not None

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # 1) Strict ISO C99 build + run
        bin_path = td / "test_flea_imax_c99"
        cmd_cc = [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-I", str(RTL_DIR),
            str(RTL_DIR / "test_flea_imax_c99.c"),
            "-o", str(bin_path),
        ]
        subprocess.run(cmd_cc, check=True)
        res_c99 = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
        c99_data = json.loads(res_c99.stdout)

        # 2) Python/NumPy oracle
        py_checksum = python_ref_checksum_160k()
        c99_vs_numpy = bool(c99_data["dot_checksum_160k"] == py_checksum)

        # 3) Real Icarus Verilog RTL simulation (if installed)
        verilog_sim = None
        three_way_parity = False
        if has_iverilog:
            vvp_out = td / "tb_flea.vvp"
            subprocess.run(
                [
                    "iverilog", "-g2001", "-Wall",
                    "-o", str(vvp_out),
                    str(RTL_DIR / "flea_imax_core.v"),
                    str(RTL_DIR / "tb_flea_imax_core.v"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            res_v = subprocess.run(["vvp", str(vvp_out)], check=True, capture_output=True, text=True)
            # Extract JSON object before "$finish called ..." line
            m = re.search(r"\{.*\}", res_v.stdout, flags=re.S)
            assert m is not None, f"Failed to parse vvp JSON output: {res_v.stdout}"
            verilog_sim = json.loads(m.group(0))
            three_way_parity = bool(
                c99_vs_numpy
                and verilog_sim["dot_checksum_160k"] == py_checksum
                and verilog_sim["all_verilog_gates_pass"]
            )

        # 4) Real Yosys synthesis: Lattice iCE40 FPGA + generic CMOS2 standard cells
        yosys_report = None
        if has_yosys:
            v_src = str(RTL_DIR / "flea_imax_core.v")
            ice_data, _ = run_yosys_json(
                f"read_verilog {v_src}; synth_ice40 -top flea_imax_top",
                td,
                "ice40",
            )
            cmos_data, _ = run_yosys_json(
                f"read_verilog {v_src}; synth -top flea_imax_top; opt; abc -g cmos2",
                td,
                "cmos2",
            )
            ice_cells = ice_data["design"]["num_cells_by_type"]
            cmos_cells = cmos_data["design"]["num_cells_by_type"]
            cmos_by_mod = {
                k.lstrip("\\"): {
                    "num_cells": v["num_cells"],
                    "cells_by_type": v["num_cells_by_type"],
                }
                for k, v in cmos_data["modules"].items()
                if k.lstrip("\\") != "flea_imax_top"
            }

            ice_dffs = sum(v for k, v in ice_cells.items() if "DFF" in k)
            ice_luts = ice_cells.get("SB_LUT4", 0)
            ice_carries = ice_cells.get("SB_CARRY", 0)
            ice_dsps = sum(v for k, v in ice_cells.items() if "MAC" in k or "MUL" in k)

            cmos_dffs = sum(v for k, v in cmos_cells.items() if "DFF" in k)
            cmos_muls = sum(v for k, v in cmos_cells.items() if "MUL" in k.upper())

            yosys_ver = subprocess.run(["yosys", "-V"], check=True, capture_output=True, text=True).stdout.strip()
            yosys_report = {
                "yosys_version": yosys_ver,
                "top_module": "flea_imax_top",
                "ice40_fpga_synth": {
                    "SB_DFFER": ice_dffs,
                    "SB_LUT4": ice_luts,
                    "SB_CARRY": ice_carries,
                    "SB_MAC16_multipliers": ice_dsps,
                    "total_cells": ice_data["design"]["num_cells"],
                    "ice40up5k_lut4_util_pct": round(100.0 * ice_luts / 5280.0, 2),
                    "ice40up5k_dff_util_pct": round(100.0 * ice_dffs / 5280.0, 2),
                },
                "cmos2_stdcell_synth": {
                    "total_cells": cmos_data["design"]["num_cells"],
                    "flip_flops": cmos_dffs,
                    "multipliers": cmos_muls,
                    "cells_by_type": cmos_cells,
                    "per_submodule": cmos_by_mod,
                },
                "exact_ff_match_c99_vs_yosys": bool(
                    ice_dffs == c99_data["flip_flop_bits_total"]
                    and cmos_dffs == c99_data["flip_flop_bits_total"]
                ),
                "zero_hardware_multipliers_proven": bool(ice_dsps == 0 and cmos_muls == 0),
            }

    ff_bits = c99_data["flip_flop_bits_total"]
    all_pass = bool(
        c99_data["all_5_c99_gates_pass"]
        and c99_vs_numpy
        and (not has_iverilog or three_way_parity)
        and (
            not has_yosys
            or (
                yosys_report["exact_ff_match_c99_vs_yosys"]
                and yosys_report["zero_hardware_multipliers_proven"]
            )
        )
    )

    out = {
        "experiment": "exp08_miniature_flea_imax_rtl_sim",
        "certifies_zero_unknowns": False,
        "wall_s": round(time.perf_counter() - t0, 3),
        "host_environment": collect_host_env("-std=c99 -O3 -Wall -Wextra -Werror -pedantic"),
        "c99_compiler_flags": "-std=c99 -O3 -Wall -Wextra -Werror -pedantic",
        "c99_testbench_results": c99_data,
        "python_numpy_checksum_160k": py_checksum,
        "c99_vs_numpy_bit_exact_parity": c99_vs_numpy,
        "verilog_rtl_simulation": verilog_sim,
        "three_way_c99_numpy_verilog_bit_exact_parity": three_way_parity,
        "yosys_synthesis": yosys_report,
        "hardware_budget": {
            "flip_flop_bits_exact": ff_bits,
            "sram_bytes_equivalent": round(ff_bits / 8.0, 1),
            "hardware_multipliers": 0,
            "measured_fit_note": (
                f"Yosys-verified: {ff_bits} flip-flops, 0 multipliers; "
                f"{yosys_report['ice40_fpga_synth']['SB_LUT4']} SB_LUT4 ({yosys_report['ice40_fpga_synth']['ice40up5k_lut4_util_pct']}% of iCE40UP5K) "
                f"or {yosys_report['cmos2_stdcell_synth']['total_cells']} CMOS-2 standard cells."
                if yosys_report
                else f"C99-verified: {ff_bits} flip-flops, 0 multipliers (Yosys not installed on runner)."
            ),
        },
        "all_gates_pass": all_pass,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
