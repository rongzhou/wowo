"""LastKV with the last layer's K/V kept in place (history_kernel.py): the same function as lastkv.LastKV with
common.strict_attention, faster and leaner on the GPU (Loom, WoWo; bf16, chunks a multiple of 128).

lastkv.LastKV concatenates, for every layer and chunk, the source's older chunks, the blended previous chunk and the
layer's own chunk (a copy of the whole history per layer and chunk), and autograd then sums the source's K/V
gradients chunk by chunk. Here the source's K/V live in one buffer per position, every reader reads them where they
are, and their gradients are summed in place in fp32 (history_kernel.py explains the ordering).
"""
import torch

from ..common import f32
from .history_kernel import HistBuffers, hist_attention, inject


class InPlaceLastKV:
    def __init__(self, blend_logits, source, buffers, dc):
        self.source, self.buf, self.dc = source, buffers, dc
        self.alpha = torch.sigmoid(f32(blend_logits))
        if torch.is_grad_enabled():
            buffers.start()  # the gradient sums of the previous micro-batch were taken

    def start_chunk(self, ci, c0):
        self.ci, self.c0 = ci, c0
        if ci == 0:
            self.prev, self.src_prev = {}, None

    def __call__(self, i, q, k, v):
        if i == self.source:
            k, v = inject(k, v, self.buf, self.c0)
            o = hist_attention(q, k, v, None, self.src_prev, None, self.buf, self.c0, self.dc, False)
            self.src_prev = (k, v)
        else:
            o = hist_attention(q, k, v, self.prev.get(i), self.src_prev, self.alpha[i], self.buf, self.c0, self.dc,
                               self.ci > 0)
            self.prev[i] = (k, v)
        return o


def buffers(cache, B, n, T, Dq, Dv, device):
    """The model's history buffers for this shape (allocated once, reused across micro-batches)."""
    key = (B, T, str(device))
    if key not in cache:
        cache[key] = HistBuffers(B, n, T, Dq, Dv, device, torch.bfloat16)
    return cache[key]
