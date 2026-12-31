"""Building blocks shared by every model: RMSNorm, RoPE, SwiGLU, initialized linear layers, the two attentions.

Shapes: B batch, T positions, n heads of width d = D / n. Every weight is drawn N(0, init_std) unless said otherwise.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

EPS = 1e-6


def f32(x):
    """x in at least float32 (statistics are taken in fp32; float64 stays float64, for the tests)."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def rms(x, eps=EPS):
    """x / sqrt(mean(x^2) + eps) over the last dimension, the statistic in fp32, the result in x's dtype."""
    f = f32(x)
    return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return rms(x) * self.weight.to(x.dtype)


def linear(i, o, std, bias=False):
    """A linear layer, weight N(0, std), bias (if any) zero."""
    m = nn.Linear(i, o, bias=bias)
    with torch.no_grad():
        m.weight.normal_(0.0, std)
        if bias:
            m.bias.zero_()
    return m


def gate(i, o, std, opening):
    """A linear layer whose sigmoid is a gate: weight N(0, std) (zero if std is None), bias logit(opening), so the
    gate starts open by `opening`."""
    m = nn.Linear(i, o)
    with torch.no_grad():
        if std is None:
            m.weight.zero_()
        else:
            m.weight.normal_(0.0, std)
        m.bias.fill_(math.log(opening / (1 - opening)))
    return m


def fused(h, mods):
    """[m(h) for m in mods] computed as one matrix product (the weights are concatenated at use, the parameters stay
    separate). Only a speed-up: the same function as calling each module."""
    w = torch.cat([m.weight for m in mods])
    b = None
    if any(m.bias is not None for m in mods):
        b = torch.cat([m.bias if m.bias is not None else m.weight.new_zeros(m.weight.shape[0]) for m in mods])
    return F.linear(h, w, b).split([m.weight.shape[0] for m in mods], -1)


class SwiGLU(nn.Module):
    """W_down (silu(W_gate h) * W_up h). W_gate and W_up are one matrix W_gu (rows gate | up)."""

    def __init__(self, D, hidden, out, std, split_init=False):
        super().__init__()
        self.W_gu = nn.Linear(D, 2 * hidden, bias=False)
        with torch.no_grad():
            if split_init:  # the Transformer++ draws the two halves one after the other
                self.W_gu.weight[:hidden].normal_(0.0, std)
                self.W_gu.weight[hidden:].normal_(0.0, std)
            else:
                self.W_gu.weight.normal_(0.0, std)
        self.W_down = linear(hidden, out, std)

    def forward(self, h):
        return self.finish(self.W_gu(h))

    def finish(self, gu):
        """The rest of forward, from W_gu h."""
        a, u = gu.chunk(2, -1)
        return self.W_down(F.silu(a) * u)


# ------------------------------------------------------------------------------------------------ RoPE

def rope_table(T, d, theta, device=None, dtype=torch.float32):
    """(cos, sin) [T, d / 2] for rotating d-wide vectors (computed in float64, returned in dtype)."""
    freq = theta ** (-torch.arange(0, d, 2, device=device, dtype=torch.float64) / d)
    angle = torch.arange(T, device=device, dtype=torch.float64)[:, None] * freq
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rope(x, cos, sin):
    """Rotary position embedding of x [B, T, heads, d], the two halves of d paired; cos, sin [T, d / 2]."""
    c, s = cos[None, :, None], sin[None, :, None]
    x1, x2 = f32(x).chunk(2, -1)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), -1).to(x.dtype)


# ------------------------------------------------------------------------------------------------ attention
# q [B, n, C, *] holds the queries of the C positions c0 .. c0 + C - 1; K, V [B, n, c0 + C, *] the keys and values
# of positions 0 .. c0 + C - 1. Both return o [B, C, n, d_v].

def causal_attention(q, K, V, c0):
    """The Transformer++'s attention: position t attends to every s <= t (scale 1 / sqrt(d))."""
    C = q.shape[2]
    o = F.scaled_dot_product_attention(q, K, V, attn_mask=None if c0 == 0 else causal_lower_right(C, K.shape[2]),
                                       is_causal=c0 == 0)
    return o.transpose(1, 2)


def strict_attention(q, K, V, c0):
    """Loom's and WoWo's attention: position t attends to every s < t (strictly earlier; the scale is in q). Position
    0 has nothing to attend to and gets 0 (its own value reaches it by the bypass instead). Attending to s <= t - 1 is
    the causal attention over the keys without the last one. The values are padded to the key width (the fused
    kernel wants one head width; the result is the same)."""
    C, dv = q.shape[2], V.shape[-1]
    if dv < q.shape[-1]:
        V = F.pad(V, (0, q.shape[-1] - dv))
    if c0 == 0:
        o = F.scaled_dot_product_attention(q[:, :, 1:], K[:, :, :-1], V[:, :, :-1], is_causal=True, scale=1.0)
        o = torch.cat((torch.zeros_like(o[:, :, :1]), o), 2)
    else:
        o = F.scaled_dot_product_attention(q, K[:, :, :-1], V[:, :, :-1],
                                           attn_mask=causal_lower_right(C, K.shape[2] - 1), scale=1.0)
    return o[..., :dv].transpose(1, 2)
