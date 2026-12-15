"""Side-by-side correctness & runtime comparison for Boltz helper functions and layers.

Compares original vs. optimized implementations on hand-selected realistic inputs,
verifies outputs match (torch.allclose), and prints both runtimes and speedup.

Usage:
  # Quick local sanity check on CPU (compares current code against itself):
  python benchmarks/bench_helpers.py --device cpu --small

  # Compare against an original baseline checkout (e.g. a git worktree):
  python benchmarks/bench_helpers.py --orig-src ../conformix-orig/conformix_boltz/src --device cuda

  # Or drop an optimized replacement directly into OPTIMIZED_OVERRIDES below and run:
  python benchmarks/bench_helpers.py --device cuda
"""

from __future__ import annotations

import argparse
import importlib
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

# Optional: map a test name below to your optimized callable or nn.Module class directly.
# Example: OPTIMIZED_OVERRIDES = {"weighted_rigid_align": my_fast_rigid_align}
OPTIMIZED_OVERRIDES: dict[str, Any] = {}


def load_symbol(src_dir: Path | None, module_name: str, attr_name: str) -> Any:
    """Import `module_name.attr_name`, optionally from a separate original source tree."""
    if src_dir is None:
        return getattr(importlib.import_module(module_name), attr_name)

    # Temporarily swap boltz modules so we can import the original copy cleanly
    saved_modules = {k: v for k, v in sys.modules.items() if k == "boltz" or k.startswith("boltz.")}
    for k in saved_modules:
        del sys.modules[k]
    sys.path.insert(0, str(src_dir.resolve()))
    try:
        return getattr(importlib.import_module(module_name), attr_name)
    finally:
        sys.path.pop(0)
        for k in list(sys.modules):
            if k == "boltz" or k.startswith("boltz."):
                del sys.modules[k]
        sys.modules.update(saved_modules)


def time_call(fn: Callable[[], Any], device: torch.device, warmup: int, repeats: int) -> float:
    """Return median runtime in milliseconds (CUDA events on GPU, perf_counter on CPU)."""
    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(repeats):
        if use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(start.elapsed_time(end)))
        else:
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms)


def compare_pair(
    name: str,
    orig_call: Callable[[], torch.Tensor],
    opt_call: Callable[[], torch.Tensor],
    device: torch.device,
    atol: float,
    rtol: float,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """Run both functions, check outputs match, and measure median runtime for each."""
    out_orig = orig_call()
    out_opt = opt_call()

    max_err = float((out_orig.detach().float() - out_opt.detach().float()).abs().max().item())
    matched = bool(torch.allclose(out_orig.detach().float(), out_opt.detach().float(), atol=atol, rtol=rtol))

    orig_ms = time_call(orig_call, device, warmup=warmup, repeats=repeats)
    opt_ms = time_call(opt_call, device, warmup=warmup, repeats=repeats)
    speedup = orig_ms / opt_ms if opt_ms > 0 else 0.0

    return {
        "name": name,
        "matched": matched,
        "max_err": max_err,
        "orig_ms": orig_ms,
        "opt_ms": opt_ms,
        "speedup": speedup,
    }


def make_pair_modules(
    test_name: str,
    orig_src: Path | None,
    module_name: str,
    class_name: str,
    init_kwargs: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, nn.Module]:
    """Instantiate original and optimized nn.Modules with identical weights."""
    orig_cls = load_symbol(orig_src, module_name, class_name)
    opt_cls = OPTIMIZED_OVERRIDES.get(test_name) or load_symbol(None, module_name, class_name)

    torch.manual_seed(0)
    orig_mod = orig_cls(**init_kwargs).to(device).eval()
    opt_mod = opt_cls(**init_kwargs).to(device).eval()
    opt_mod.load_state_dict(orig_mod.state_dict())
    return orig_mod, opt_mod


def run_all_cases(
    orig_src: Path | None,
    device: torch.device,
    small: bool,
    atol: float,
    rtol: float,
    warmup: int,
    repeats: int,
) -> list[dict[str, Any]]:
    """Hand-selected realistic test cases for Boltz's core helper functions & layers."""
    torch.manual_seed(42)

    # Realistic Boltz-1 sizes on GPU vs. small sizes for quick CPU sanity checks
    n_tokens = 32 if small else 256
    n_atoms = 128 if small else 2048
    n_msa = 16 if small else 64
    token_s = 64 if small else 384
    token_z = 32 if small else 128
    msa_s = 32 if small else 64
    batch_diff = 3

    rows: list[dict[str, Any]] = []

    # 1. weighted_rigid_align (no-grad, as in reverse diffusion)
    orig_align = load_symbol(orig_src, "boltz.model.loss.diffusion", "weighted_rigid_align")
    opt_align = OPTIMIZED_OVERRIDES.get("weighted_rigid_align") or load_symbol(
        None, "boltz.model.loss.diffusion", "weighted_rigid_align"
    )
    a_coords = torch.randn(batch_diff, n_atoms, 3, device=device) * 10.0
    b_coords = a_coords + torch.randn_like(a_coords) * 1.5
    a_mask = torch.ones(batch_diff, n_atoms, device=device)
    rows.append(
        compare_pair(
            "weighted_rigid_align (no_grad)",
            lambda: orig_align(a_coords, b_coords, a_mask, a_mask, keep_gradients=False),
            lambda: opt_align(a_coords, b_coords, a_mask, a_mask, keep_gradients=False),
            device, atol, rtol, warmup, repeats,
        )
    )

    # 2. weighted_rigid_align + backward (as in ConforMix twisted guidance)
    def _align_grad(fn):
        x = a_coords.detach().clone().requires_grad_(True)
        aligned = fn(x, b_coords, a_mask, a_mask, keep_gradients=True)
        loss = ((aligned - b_coords) ** 2).sum()
        return torch.autograd.grad(loss, x)[0]

    rows.append(
        compare_pair(
            "weighted_rigid_align (grad)",
            lambda: _align_grad(orig_align),
            lambda: _align_grad(opt_align),
            device, atol=max(atol, 1e-3), rtol=max(rtol, 1e-3), warmup=warmup, repeats=repeats,
        )
    )

    # 3. smooth_lddt_loss
    orig_lddt = load_symbol(orig_src, "boltz.model.loss.diffusion", "smooth_lddt_loss")
    opt_lddt = OPTIMIZED_OVERRIDES.get("smooth_lddt_loss") or load_symbol(
        None, "boltz.model.loss.diffusion", "smooth_lddt_loss"
    )
    n_lddt = 64 if small else 512
    pred_c = torch.randn(1, n_lddt, 3, device=device) * 10.0
    true_c = pred_c + torch.randn_like(pred_c)
    is_nuc = torch.zeros(1, n_lddt, device=device)
    c_mask = torch.ones(1, n_lddt, device=device)
    rows.append(
        compare_pair(
            "smooth_lddt_loss",
            lambda: orig_lddt(pred_c, true_c, is_nuc, c_mask, multiplicity=1),
            lambda: opt_lddt(pred_c, true_c, is_nuc, c_mask, multiplicity=1),
            device, atol, rtol, warmup, repeats,
        )
    )

    # 4. TriangleMultiplicationOutgoing (Pairformer bottleneck)
    orig_tri_m, opt_tri_m = make_pair_modules(
        "TriangleMultiplicationOutgoing",
        orig_src,
        "boltz.model.layers.triangular_mult",
        "TriangleMultiplicationOutgoing",
        {"dim": token_z},
        device,
    )
    z = torch.randn(1, n_tokens, n_tokens, token_z, device=device)
    pair_mask = torch.ones(1, n_tokens, n_tokens, device=device)
    with torch.no_grad():
        rows.append(
            compare_pair(
                "TriangleMultiplicationOutgoing",
                lambda: orig_tri_m(z, pair_mask),
                lambda: opt_tri_m(z, pair_mask),
                device, atol, rtol, warmup, repeats,
            )
        )

    # 5. TriangleAttentionStartingNode (Pairformer bottleneck)
    orig_tri_a, opt_tri_a = make_pair_modules(
        "TriangleAttentionStartingNode",
        orig_src,
        "boltz.model.layers.triangular_attention.attention",
        "TriangleAttentionStartingNode",
        {"c_in": token_z, "c_hidden": 32, "no_heads": 4},
        device,
    )
    with torch.no_grad():
        rows.append(
            compare_pair(
                "TriangleAttentionStartingNode",
                lambda: orig_tri_a(z, pair_mask),
                lambda: opt_tri_a(z, pair_mask),
                device, atol, rtol, warmup, repeats,
            )
        )

    # 6. AttentionPairBias (Pairformer & Diffusion transformer)
    orig_apb, opt_apb = make_pair_modules(
        "AttentionPairBias",
        orig_src,
        "boltz.model.layers.attention",
        "AttentionPairBias",
        {"c_s": token_s, "c_z": token_z, "num_heads": 8},
        device,
    )
    s = torch.randn(1, n_tokens, token_s, device=device)
    s_mask = torch.ones(1, n_tokens, device=device)
    with torch.no_grad():
        rows.append(
            compare_pair(
                "AttentionPairBias",
                lambda: orig_apb(s, z, s_mask),
                lambda: opt_apb(s, z, s_mask),
                device, atol, rtol, warmup, repeats,
            )
        )

    # 7. OuterProductMean (MSA module)
    orig_opm, opt_opm = make_pair_modules(
        "OuterProductMean",
        orig_src,
        "boltz.model.layers.outer_product_mean",
        "OuterProductMean",
        {"c_in": msa_s, "c_hidden": 32, "c_out": token_z},
        device,
    )
    m = torch.randn(1, n_msa, n_tokens, msa_s, device=device)
    m_mask = torch.ones(1, n_msa, n_tokens, device=device)
    with torch.no_grad():
        rows.append(
            compare_pair(
                "OuterProductMean",
                lambda: orig_opm(m, m_mask),
                lambda: opt_opm(m, m_mask),
                device, atol, rtol, warmup, repeats,
            )
        )

    # 8. smc_utils.normalize_weights
    orig_norm_w = load_symbol(orig_src, "boltz.model.sampling.smc_utils", "normalize_weights")
    opt_norm_w = OPTIMIZED_OVERRIDES.get("normalize_weights") or load_symbol(
        None, "boltz.model.sampling.smc_utils", "normalize_weights"
    )
    log_w = torch.randn(64, device=device) * 20.0
    rows.append(
        compare_pair(
            "smc_utils.normalize_weights",
            lambda: orig_norm_w(log_w, dim=0),
            lambda: opt_norm_w(log_w, dim=0),
            device, atol, rtol, warmup, repeats,
        )
    )

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Side-by-side helper correctness & runtime check.")
    parser.add_argument("--orig-src", type=Path, default=None, help="Path to original conformix_boltz/src")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--small", action="store_true", help="Use smaller tensor shapes (for CPU runs)")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = run_all_cases(args.orig_src, device, args.small, args.atol, args.rtol, args.warmup, args.repeats)

    print(f"\nDevice: {device} | Orig src: {args.orig_src or '(same as current)'}\n")
    print(f"{'Helper / Layer':<34} {'Match':<6} {'Max Err':>10} {'Orig (ms)':>10} {'Opt (ms)':>10} {'Speedup':>9}")
    print("-" * 85)
    all_ok = True
    for r in rows:
        status = "PASS" if r["matched"] else "FAIL"
        all_ok = all_ok and r["matched"]
        print(
            f"{r['name']:<34} {status:<6} {r['max_err']:>10.2e} "
            f"{r['orig_ms']:>10.2f} {r['opt_ms']:>10.2f} {r['speedup']:>8.2f}x"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
