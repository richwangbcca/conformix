# Side-by-Side Correctness & Runtime Benchmarks

Two self-contained scripts that run the **original** and **optimized** Boltz code side-by-side on hand-selected test cases, verify their outputs match, and report both runtimes and speedup.

## Setup (One-Time)

Keep an unmodified checkout of the baseline commit in a sibling `git worktree` so both scripts can import/run the original code directly:

```bash
git worktree add ../conformix-orig main
```

When you're done, clean it up with:

```bash
git worktree remove ../conformix-orig
```

---

## 1. Helper Functions & Layers (`bench_helpers.py`)

Runs original vs. optimized implementations on identical inputs (and identical `state_dict()` weights for `nn.Module`s), checks `torch.allclose`, and times both with CUDA events on GPU (`time.perf_counter` on CPU). Exits non-zero if any check fails.

### Included Test Cases
- `weighted_rigid_align` (`no_grad` and `keep_gradients=True` + backward)
- `smooth_lddt_loss`
- `TriangleMultiplicationOutgoing`
- `TriangleAttentionStartingNode`
- `AttentionPairBias`
- `OuterProductMean`
- `smc_utils.normalize_weights`

Default GPU shapes match Boltz-1 (`N=256` tokens, `2048` atoms, `token_s=384`, `token_z=128`, `msa_s=64`). Pass `--small` for quick CPU runs (`N=32`, `128` atoms).

### Usage

```bash
cd conformix_boltz

# Quick CPU sanity check (compares current code against itself):
python benchmarks/bench_helpers.py --device cpu --small

# GPU side-by-side comparison against the baseline worktree:
python benchmarks/bench_helpers.py --orig-src ../conformix-orig/conformix_boltz/src --device cuda

# Relax tolerances when validating bf16 / torch.compile / fused-kernel changes:
python benchmarks/bench_helpers.py --orig-src ../conformix-orig/conformix_boltz/src \
    --device cuda --atol 1e-2 --rtol 1e-2 --warmup 5 --repeats 20
```

You can also test a single experimental function without a worktree by adding it to `OPTIMIZED_OVERRIDES` at the top of `bench_helpers.py`:

```python
OPTIMIZED_OVERRIDES = {
    "weighted_rigid_align": my_fast_rigid_align,
}
```

### Example Output

```text
Helper / Layer                     Match     Max Err  Orig (ms)   Opt (ms)   Speedup
-------------------------------------------------------------------------------------
weighted_rigid_align (no_grad)     PASS     0.00e+00       0.07       0.07     1.04x
TriangleMultiplicationOutgoing     PASS     0.00e+00       0.25       0.36     0.68x
```

---

## 2. End-to-End Comparison (`bench_e2e.py`)

Runs both the original (`--orig-src`) and optimized (`--opt-src`, defaults to `./src`) code in isolated subprocesses on hand-selected proteins, verifies all `.cif` structures (Kabsch RMSD via `mdtraj.rmsd`) and `.npz` arrays match within tolerance, and prints both end-to-end wall times and speedup. Exits non-zero if any case fails.

### Included Test Cases (`TEST_CASES`)
- `foldswitch_110` — 110 aa (`datasets/foldswitching_sequences.csv`)
- `P0205_271` — 271 aa (`examples/P0205.fasta`)
- `domainmotion_417` — 417 aa (`datasets/domainmotion_sequences.csv`)

### Usage

```bash
cd conformix_boltz

# Full ConforMix-RMSD end-to-end comparison on GPU:
python benchmarks/bench_e2e.py --orig-src ../conformix-orig/conformix_boltz/src --accelerator gpu

# Run a single case or untwisted Boltz-1 only:
python benchmarks/bench_e2e.py --orig-src ../conformix-orig/conformix_boltz/src \
    --cases foldswitch_110 P0205_271 --untwisted-only --accelerator gpu

# Customize sampling count, tolerances, or model cache path:
python benchmarks/bench_e2e.py --orig-src ../conformix-orig/conformix_boltz/src \
    --num-twist-targets 3 --samples-per-target 2 --max-rmsd 0.5 --max-num-err 0.02 --cache ~/.cache
```

### Adding Test Cases
- **Helper test**: add another `compare_pair(...)` block in `run_all_cases()` inside `bench_helpers.py`.
- **End-to-end protein**: append a `(name, source_path, target_id_or_None)` tuple to `TEST_CASES` at the top of `bench_e2e.py`.
