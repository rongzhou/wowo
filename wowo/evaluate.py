"""Validation: next-byte NLL at every position of fixed windows, and its summaries in bits per byte (all bytes, the
byte classes, the position groups)."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES, position_groups, val_windows

LN2 = math.log(2)


class ValSet:
    def __init__(self, val, T, n, C):
        w, masks = val_windows(val, T, n)
        self.windows = torch.from_numpy(w).long()
        self.masks = masks
        self.groups = position_groups(T, C)
        self.T, self.n = T, n


@torch.no_grad()
def nll_matrix(model, vs, B, n=None, device="cuda"):
    """[n, T] float32 next-byte NLL in nats, under bf16 autocast (as in training)."""
    n = n or vs.n
    out = np.zeros((n, vs.T), np.float32)
    for i in range(0, n, B):
        w = vs.windows[i:i + B].to(device)
        if len(w) < B:  # keep the compiled shapes: pad with the first windows, drop their rows
            w = torch.cat((w, vs.windows[:B - len(w)].to(device)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(w[:, :-1])
        nll = F.cross_entropy(lg.float().flatten(0, 1), w[:, 1:].flatten(), reduction="none").view(B, -1)
        k = min(B, n - i)
        out[i:i + k] = nll[:k].cpu().numpy()
    return out


def summarize(nll, vs):
    """Bits per byte: all, every byte class, every position group, and the byte counts of the classes."""
    n = nll.shape[0]
    res = {"all": float(nll.mean() / LN2)}
    for k in CLASSES:
        m = vs.masks[k][:n]
        res[k] = float(nll[m].mean() / LN2) if m.any() else None
        res[f"n_{k}"] = int(m.sum())
    for g, m in vs.groups.items():
        res[g] = float(nll[:, m].mean() / LN2)
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}
