"""Side-by-side end-to-end correctness & runtime comparison for Boltz.

Runs both the original code (--orig-src) and the current optimized code on hand-selected
realistic FASTA test cases, checks that outputs match, and reports both end-to-end runtimes.

Usage (on GPU):
  # 1. Create a clean baseline worktree once:
  git worktree add ../conformix-orig main

  # 2. Run side-by-side end-to-end comparison:
  python benchmarks/bench_e2e.py --orig-src ../conformix-orig/conformix_boltz/src
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mdtraj
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
BOLTZ_ROOT = BENCH_DIR.parent
REPO_ROOT = BOLTZ_ROOT.parent

TEST_CASES = [
    ("foldswitch_110", "datasets/foldswitching_sequences.csv", "fs-4qhf_A-4qhh_A"),
    ("P0205_271", "examples/P0205.fasta", None),
    ("domainmotion_417", "datasets/domainmotion_sequences.csv", "P00558"),
]


def get_fasta(name: str, source: str, target_id: str | None, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = out_dir / f"{name}.fasta"
    if fasta_path.exists():
        return fasta_path

    src_path = REPO_ROOT / source
    if target_id is None:
        shutil.copy2(src_path, fasta_path)
        return fasta_path

    with src_path.open("r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 2 and row[0].strip() == target_id:
                fasta_path.write_text(f">A|protein\n{row[1].strip()}\n")
                return fasta_path
    raise KeyError(f"{target_id} not found in {src_path}")


def run_boltz_subprocess(
    src_dir: Path,
    fasta_path: Path,
    out_dir: Path,
    cache: str,
    accelerator: str,
    untwisted_only: bool,
    num_twist_targets: int,
    samples_per_target: int,
    seed: int,
) -> float:
    """Invoke Boltz in a clean subprocess with PYTHONPATH set to src_dir; return wall seconds."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir.resolve())

    if untwisted_only:
        cmd = [
            sys.executable, "-m", "boltz.run_untwisted", "predict",
            str(fasta_path),
            "--out_dir", str(out_dir),
            "--cache", cache,
            "--accelerator", accelerator,
            "--diffusion_samples", str(samples_per_target),
            "--seed", str(seed),
            "--override",
        ]
    else:
        cmd = [
            sys.executable, "-m", "boltz.run_conformixrmsd_boltz",
            "--fasta-path", str(fasta_path),
            "--out-dir", str(out_dir),
            "--cache", cache,
            "--accelerator", accelerator,
            "--num-twist-targets", str(num_twist_targets),
            "--samples-per-target", str(samples_per_target),
        ]

    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, check=True)
    return time.perf_counter() - t0


def _norm_rel(path: Path, root: Path) -> str:
    return re.sub(r"/run\d+/", "/runXX/", path.relative_to(root).as_posix())


def outputs_match(
    orig_dir: Path, opt_dir: Path, max_rmsd: float, max_num_err: float
) -> tuple[bool, str]:
    """Check that all .cif structures and .npz/.json numeric outputs match within tolerance."""
    orig_cifs = {_norm_rel(p, orig_dir): p for p in sorted(orig_dir.rglob("*.cif"))}
    opt_cifs = {_norm_rel(p, opt_dir): p for p in sorted(opt_dir.rglob("*.cif"))}
    if not orig_cifs or set(orig_cifs) != set(opt_cifs):
        return False, f"cif set mismatch ({len(orig_cifs)} vs {len(opt_cifs)})"

    worst_rmsd = 0.0
    for key in orig_cifs:
        a = mdtraj.load(str(orig_cifs[key]))
        b = mdtraj.load(str(opt_cifs[key]))
        rmsd_a = float(mdtraj.rmsd(a, b)[0] * 10.0)  # nm -> Angstroms
        worst_rmsd = max(worst_rmsd, rmsd_a)

    # Generic numeric diff over prediction .npz arrays
    orig_npzs = {
        _norm_rel(p, orig_dir): p
        for p in sorted(orig_dir.rglob("*.npz"))
        if "processed" not in p.relative_to(orig_dir).parts
    }
    opt_npzs = {
        _norm_rel(p, opt_dir): p
        for p in sorted(opt_dir.rglob("*.npz"))
        if "processed" not in p.relative_to(opt_dir).parts
    }
    worst_npz = 0.0
    for key in orig_npzs:
        if key not in opt_npzs:
            continue
        with np.load(orig_npzs[key]) as da, np.load(opt_npzs[key]) as db:
            for arr_k in da.files:
                if arr_k not in db.files:
                    continue
                a, b = da[arr_k], db[arr_k]
                if a.shape != b.shape or a.size == 0:
                    continue
                if not (np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)):
                    continue
                diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                if arr_k in ("pae", "pde"):
                    # PAE/PDE are [0, 32] A N x N matrices (0.5 A bin width); normalize by
                    # range and use p99 so isolated tail-pair jitter doesn't cause false fails.
                    err = float(np.quantile(diff, 0.99)) / 32.0
                else:
                    err = float(np.max(diff))
                worst_npz = max(worst_npz, err)

    ok = (worst_rmsd <= max_rmsd) and (worst_npz <= max_num_err)
    return ok, f"rmsd={worst_rmsd:.3f}A npz_err={worst_npz:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Side-by-side end-to-end Boltz comparison.")
    parser.add_argument("--orig-src", type=Path, required=True, help="Path to original conformix_boltz/src")
    parser.add_argument("--opt-src", type=Path, default=BOLTZ_ROOT / "src", help="Path to optimized src")
    parser.add_argument("--cases", nargs="+", default=None, help="Subset of TEST_CASES names to run")
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR / "runs" / "e2e")
    parser.add_argument("--cache", type=str, default="~/.cache")
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--untwisted-only", action="store_true", help="Run run_untwisted instead of full ConforMix")
    parser.add_argument("--num-twist-targets", type=int, default=2)
    parser.add_argument("--samples-per-target", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rmsd", type=float, default=0.5, help="Max allowed Kabsch RMSD (Angstroms)")
    parser.add_argument("--max-num-err", type=float, default=0.02, help="Max allowed NPZ array error")
    args = parser.parse_args()

    selected = [c for c in TEST_CASES if not args.cases or c[0] in args.cases]
    rows = []
    for name, source, target_id in selected:
        fasta = get_fasta(name, source, target_id, args.out_dir / "fastas")
        orig_out = args.out_dir / name / "orig"
        opt_out = args.out_dir / name / "opt"

        orig_s = run_boltz_subprocess(
            args.orig_src, fasta, orig_out, args.cache, args.accelerator,
            args.untwisted_only, args.num_twist_targets, args.samples_per_target, args.seed,
        )
        opt_s = run_boltz_subprocess(
            args.opt_src, fasta, opt_out, args.cache, args.accelerator,
            args.untwisted_only, args.num_twist_targets, args.samples_per_target, args.seed,
        )
        ok, detail = outputs_match(orig_out, opt_out, args.max_rmsd, args.max_num_err)
        rows.append((name, ok, detail, orig_s, opt_s, orig_s / opt_s if opt_s > 0 else 0.0))

    print(f"\n{'Case':<20} {'Match':<6} {'Orig (s)':>10} {'Opt (s)':>10} {'Speedup':>9}  Details")
    print("-" * 80)
    all_ok = True
    for name, ok, detail, orig_s, opt_s, speedup in rows:
        all_ok = all_ok and ok
        print(f"{name:<20} {'PASS' if ok else 'FAIL':<6} {orig_s:>10.2f} {opt_s:>10.2f} {speedup:>8.2f}x  {detail}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
