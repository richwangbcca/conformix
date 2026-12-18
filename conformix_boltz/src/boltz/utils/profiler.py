"""Lightweight, env-var-gated stage profiler for Boltz / ConforMix.

Enable by setting ``BOLTZ_PROFILE=1`` (optional ``BOLTZ_PROFILE_JSON=path.json``):

    BOLTZ_PROFILE=1 python -m boltz.run_untwisted predict ...
    BOLTZ_PROFILE=1 python -m boltz.run_conformixrmsd_boltz ...

Zero dependencies at import time so it can be imported on line 1 of CLI
entrypoints to capture Python module import overhead as well.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import json
import os
import sys
import time
from typing import Iterator

_PROCESS_START: float = time.perf_counter()
_MAIN_PID: int = os.getpid()


def is_enabled() -> bool:
    val = os.environ.get("BOLTZ_PROFILE", "").strip().lower()
    return val not in ("", "0", "false", "no")


def is_detailed() -> bool:
    val = os.environ.get("BOLTZ_PROFILE", "").strip().lower()
    return val in ("2", "detailed", "verbose", "all")


_ENABLED: bool = is_enabled()
_DETAILED: bool = is_detailed()


def _sync_cuda_if_ready() -> None:
    torch = sys.modules.get("torch")
    if torch is None:
        return
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available() and cuda.is_initialized():
        cuda.synchronize()


class _StageProfiler:
    def __init__(self) -> None:
        # Preserve first-seen insertion order for clean tree printing.
        # Key: tuple of stage names representing call path.
        self.stats: dict[tuple[str, ...], list[float]] = {}
        # Stack entries: [path_tuple, start_time, accumulated_direct_child_time]
        self._stack: list[list] = []
        self._import_ctx_open: bool = False
        self._reported: bool = False

    def push(self, name: str, sync_cuda: bool = True) -> None:
        if sync_cuda:
            _sync_cuda_if_ready()
        parent_path: tuple[str, ...] = self._stack[-1][0] if self._stack else ()
        path = (*parent_path, name)
        if path not in self.stats:
            # [calls, total_s, self_s]
            self.stats[path] = [0, 0.0, 0.0]
        self._stack.append([path, time.perf_counter(), 0.0])

    def pop(self, sync_cuda: bool = True) -> None:
        if not self._stack:
            return
        if sync_cuda:
            _sync_cuda_if_ready()
        end = time.perf_counter()
        path, start, child_s = self._stack.pop()
        elapsed = max(0.0, end - start)
        self_s = max(0.0, elapsed - child_s)
        entry = self.stats[path]
        entry[0] += 1
        entry[1] += elapsed
        entry[2] += self_s
        if self._stack:
            self._stack[-1][2] += elapsed

    def begin_imports(self) -> None:
        if not self._import_ctx_open:
            self._import_ctx_open = True
            self.push("imports", sync_cuda=False)

    def end_imports(self) -> None:
        if self._import_ctx_open:
            self._import_ctx_open = False
            self.pop(sync_cuda=False)

    def format_report(self) -> tuple[str, dict]:
        _sync_cuda_if_ready()
        total_wall = max(1e-9, time.perf_counter() - _PROCESS_START)

        root_total = sum(
            vals[1] for path, vals in self.stats.items() if len(path) == 1
        )
        unaccounted = max(0.0, total_wall - root_total)

        lines = [
            "",
            "=" * 96,
            f"BOLTZ STAGE PROFILE  (total wall: {total_wall:.2f} s)",
            "=" * 96,
            f"{'Stage':<48} {'Calls':>6} {'Total (s)':>10} {'Self (s)':>10} {'Avg (ms)':>10} {'% Wall':>7}",
            "-" * 96,
        ]

        json_rows = []
        for path, (calls, total_s, self_s) in self.stats.items():
            depth = len(path) - 1
            label = ("  " * depth) + path[-1]
            if len(label) > 48:
                label = label[:45] + "..."
            avg_ms = (total_s * 1000.0 / calls) if calls else 0.0
            pct = 100.0 * total_s / total_wall
            lines.append(
                f"{label:<48} {int(calls):>6d} {total_s:>10.3f} {self_s:>10.3f} {avg_ms:>10.2f} {pct:>6.1f}%"
            )
            json_rows.append(
                {
                    "path": "/".join(path),
                    "calls": int(calls),
                    "total_s": round(total_s, 6),
                    "self_s": round(self_s, 6),
                    "avg_ms": round(avg_ms, 4),
                    "pct_wall": round(pct, 2),
                }
            )

        unacc_pct = 100.0 * unaccounted / total_wall
        lines.append("-" * 96)
        lines.append(
            f"{'[unaccounted / python overhead]':<48} {'-':>6} {unaccounted:>10.3f} {unaccounted:>10.3f} {'-':>10} {unacc_pct:>6.1f}%"
        )
        lines.append("=" * 96)
        lines.append("")

        payload = {
            "total_wall_s": round(total_wall, 6),
            "unaccounted_s": round(unaccounted, 6),
            "stages": json_rows,
        }
        return "\n".join(lines), payload

    def report(self) -> None:
        if self._reported or os.getpid() != _MAIN_PID:
            return
        self._reported = True
        # Close any unclosed stages (e.g. if exiting early due to exception)
        while self._stack:
            self.pop(sync_cuda=False)
        if not self.stats:
            return
        text, payload = self.format_report()
        print(text, file=sys.stdout, flush=True)
        json_path = os.environ.get("BOLTZ_PROFILE_JSON", "").strip()
        if json_path:
            try:
                with open(json_path, "w") as f:
                    json.dump(payload, f, indent=2)
            except OSError as exc:
                print(
                    f"[BOLTZ_PROFILE] Warning: failed to write {json_path}: {exc}",
                    file=sys.stderr,
                )


_PROFILER = _StageProfiler()


@contextmanager
def _noop() -> Iterator[None]:
    yield


@contextmanager
def _active_stage(name: str, sync_cuda: bool = True) -> Iterator[None]:
    _PROFILER.push(name, sync_cuda=sync_cuda)
    try:
        yield
    finally:
        _PROFILER.pop(sync_cuda=sync_cuda)


def time_stage(name: str, sync_cuda: bool = True, detailed: bool = False):
    """Context manager that times a named stage when ``BOLTZ_PROFILE=1``.

    Stages marked ``detailed=True`` are only recorded when ``BOLTZ_PROFILE=2``
    (or ``detailed``) to avoid extra CUDA syncs inside tight inner loops.
    """
    if not _ENABLED or (detailed and not _DETAILED):
        return _noop()
    return _active_stage(name, sync_cuda=sync_cuda)


def begin_imports(module_name: str) -> None:
    if _ENABLED and module_name == "__main__":
        _PROFILER.begin_imports()


def end_imports(module_name: str) -> None:
    if _ENABLED and module_name == "__main__":
        _PROFILER.end_imports()


def print_report() -> None:
    if _ENABLED:
        _PROFILER.report()


if _ENABLED:
    atexit.register(_PROFILER.report)
