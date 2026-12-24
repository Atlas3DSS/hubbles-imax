"""Shared T2 pure-stdlib and lazy-NumPy helpers for Hubble's IMAX experiments."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
from pathlib import Path


def collect_host_env(c99_flags: str) -> dict:
    """Collect host CPU, RAM, OS, Python, GCC, and peak RSS metadata (pure stdlib)."""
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
    gcc_ver = subprocess.run(
        ["gcc", "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0].strip()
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


def rand_orthonormal(rng, n: int, m: int):
    """Draw a deterministic sign-canonical Haar-like n x m orthonormal matrix via QR."""
    import numpy as np

    A = rng.standard_normal((n, m))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs
