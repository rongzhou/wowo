"""The data: a byte-level corpus of Python code (prepare_data.py builds it), training windows, and the fixed
validation windows with the byte classes and position groups the results are reported on.

Training: the windows of optimizer step s are drawn by numpy's default_rng([seed, s]) alone, so they depend on
nothing but the seed and the step (runs are paired step by step; resuming is exact).
Validation: window i is val[o_i : o_i + T + 1] for n offsets spread evenly over the validation bytes.
Byte classes (of the byte a position predicts): ident_rep (identifier characters after the first, where the
identifier already occurred earlier in the window), ident_new (the same, first occurrence), close (closing brackets).
Python keywords and `self` are not identifiers here.
"""
import keyword
import os
import re
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(os.environ.get("WOWO_DATA", Path(__file__).resolve().parents[1] / "data"))
IDENT = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*")
SKIP = {k.encode() for k in keyword.kwlist} | {b"self"}
CLASSES = ("ident_rep", "ident_new", "close")


def open_data(data_dir=DATA_DIR):
    """(train, val): read-only uint8 memmaps of train.bin, val.bin."""
    d = Path(data_dir)
    if not (d / "train.bin").exists():
        raise SystemExit(f"no corpus in {d}: run prepare_data.py (or set WOWO_DATA)")
    return (np.memmap(d / "train.bin", dtype=np.uint8, mode="r"), np.memmap(d / "val.bin", dtype=np.uint8, mode="r"))


def step_windows(train, seed, step, n, T):
    """The n training windows [n, T + 1] (uint8) of optimizer step `step`."""
    rng = np.random.default_rng([seed, step])
    offs = np.sort(rng.integers(0, len(train) - T - 1, size=n))
    return np.stack([np.asarray(train[o:o + T + 1]) for o in offs])


def val_windows(val, T, n):
    """(windows [n, T + 1] uint8, byte-class masks {class: [n, T] bool})."""
    offs = np.linspace(0, len(val) - T - 2, n).astype(np.int64)
    w = np.stack([np.asarray(val[o:o + T + 1]) for o in offs])
    masks = {k: np.zeros((n, T), bool) for k in CLASSES}
    for i, row in enumerate(w):
        b = row.tobytes()
        seen = set()
        for mt in IDENT.finditer(b):
            s, e, tok = mt.start(), mt.end(), mt.group()
            if tok in SKIP:
                continue
            key = "ident_rep" if tok in seen else "ident_new"
            lo, hi = max(s + 1, 1), min(e, T + 1)  # byte k is the target of position k - 1
            if hi > lo:
                masks[key][i, lo - 1:hi - 1] = True
            seen.add(tok)
        masks["close"][i] = np.isin(row[1:], np.frombuffer(b")]}", np.uint8))
    return w, masks


def position_groups(T, C):
    """{group: [T] bool} over positions, for LastKV's chunk structure (C the chunk)."""
    t = np.arange(T)
    return {
        "first_chunk": t < C,  # no history yet: LastKV changes nothing here
        "old_history": t >= 2 * C,  # chunks 2.. : the older history is the last layer's
        "last_quarter": t >= T - T // 4,
        "chunk_head": (t % C) < 64,  # the first 64 positions of every chunk
    }


class Batches:
    """Training batches on the GPU: get(step) -> [n, T + 1] long tensor; the next step is loaded on a background
    thread while the current one trains."""

    def __init__(self, train, seed, n, T, device="cuda"):
        import concurrent.futures as cf
        self.train, self.seed, self.n, self.T, self.device = train, seed, n, T, device
        self.pool = cf.ThreadPoolExecutor(1)
        self.pending = {}

    def _load(self, step):
        return torch.from_numpy(step_windows(self.train, self.seed, step, self.n, self.T)).pin_memory()

    def get(self, step):
        fut = self.pending.pop(step, None)
        w = fut.result() if fut is not None else self._load(step)
        self.pending[step + 1] = self.pool.submit(self._load, step + 1)
        return w.to(self.device, non_blocking=True).long()
