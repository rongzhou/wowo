"""LoomFormer ("Loom"; arXiv 2611.30634), reimplemented here from the paper's description, for comparison.

Loom gives every position two things: the usual residual vector x [D] and a small matrix memory M [R, d]
(memory.py). The attention's queries, keys and values are not projections of x: they are reads of M, by probes
computed from x. The heads' outputs and an extra FFN are written back into M, while x is updated as usual.

  state       (x [B, T, D], M [B, T, R, d])
  embedding   x = E[byte];  M = sum_j key_j(x) c_j^T,  c = W_e x / divisor (n contents of d)
  layer       h = RMSNorm_1(x)
              probes  p = 0.1 sigmoid(W_rg h + b) RMSNorm(W_r2 gelu(W_r1 h) + b)
                        + (1.1 / 0.99) sigmoid(W_rs h + b) q_bar
                      (a dynamic and a static part; 4 arms of n probes each: q, k, v and the bypass o)
              u = p^T MNorm(MShift(M))                                                      [4n, d]
              q = [c_qk u_q ; RoPE(W_qr h)] / sqrt(d),   k = [c_qk u_k ; RoPE(W_kr h)],   v = c_vo u_v
                      (per head: d numbers read from M plus an r-wide RoPE tail that carries the position)
              o_t = c_vo u_o(t) + sum_{s < t} softmax_s(q_t . k_s) v_s    (strictly earlier positions; the bypass
                                                                          brings position t's own information)
              x = x + W_o o;   h2 = RMSNorm_2(x);   x = x + FFN_x(h2)
              M = M + sum_j key^a_j(h) RMSNorm(o_j)^T + sum_j key^f_j(h2) FFN_M(h2)_j^T   (not in the last layer)
  output      logits = W_head RMSNorm(x)

A write key: key_j(h) = sigmoid(W_g h + b)_j RMSNorm(W_2 gelu(W_1 h) + b)_j  (one R-vector per writer j).
The gates start at the paper's openings (G_* below); the last layer has no writes and a wider FFN_x, so that every
layer's parameters are used. With LastKV (lastkv.py) the same rule applies to these keys and values.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import EPS, RMSNorm, SwiGLU, f32, fused, gate, linear, rms, rope, rope_table, strict_attention
from .lastkv import Stack
from .memory import memory_read, write

READ_EPS = 1e-4  # RMSNorm eps of the probe directions
PORT_SCALE = 0.1  # the dynamic probe's scale
STATIC_SCALE = 1.1 / 0.99  # the static probe's gate is STATIC_SCALE sigmoid(.), 1 at init
G_READ, G_STATIC, G_WRITE, G_SHIFT = 0.05, 0.99 / 1.1, 0.1, 0.5  # initial gate openings
EMB_DIVISOR = 0.0016052833  # the embedding write's divisor at D = 1200, scaled by sqrt(D / 1200)
ROPE_THETA = 10000.0  # base of the RoPE tail


@dataclass
class LoomConfig:
    vocab: int = 256
    D: int = 512
    n: int = 8  # heads, d = D / n
    L: int = 16
    R: int = 16  # rows of M (2 n)
    d_r: int = 64  # width of the probe and key MLPs
    rope_r: int = 16  # RoPE tail of a query / key head (d / 4)
    ffn: int = 1162  # FFN_x; with ffn_m and ffn_last: the parameters of the Transformer++ (tests/test_models.py)
    ffn_m: int = 481  # FFN_M (0.94 D)
    ffn_last: int = 1807  # the last layer's FFN_x (ffn 3904 / 2510)
    init_std: float = 0.006
    chunk: int = 1024
    lastkv: bool = False


class Writer(nn.Module):
    """The write keys of n writers: sigmoid(W_g h + b)_j RMSNorm(W_2 gelu(W_1 h) + b)_j, [B, T, n, R]."""

    def __init__(self, c, std):
        super().__init__()
        self.n, self.R = c.n, c.R
        self.W_1 = linear(c.D, c.d_r, std)
        self.W_2 = linear(c.d_r, c.n * c.R, std, bias=True)
        self.W_g = gate(c.D, c.n, std, G_WRITE)

    def forward(self, h):
        return self.finish(self.W_1(h), self.W_g(h))

    def finish(self, a1, ag):
        """From W_1 h and W_g h."""
        a = self.W_2(F.gelu(a1, approximate="tanh")).unflatten(-1, (self.n, self.R))
        return rms(a, EPS) * torch.sigmoid(ag)[..., None].to(a.dtype)


class Layer(nn.Module):
    def __init__(self, c, last):
        super().__init__()
        D, n, d, R, s = c.D, c.n, c.D // c.n, c.R, c.init_std
        self.n, self.d, self.R, self.r, self.last = n, d, R, c.rope_r, last
        A = 4 * n  # probes: the arms q, k, v, o of n heads each (arm-major)
        self.ln_1, self.ln_2 = RMSNorm(D), RMSNorm(D)
        self.W_sg = gate(D, R, None, G_SHIFT)  # MShift gate: weight zero, z = 0.5 at init
        self.W_r1 = linear(D, c.d_r, s)
        self.W_r2 = linear(c.d_r, A * R, s, bias=True)
        with torch.no_grad():  # the value arm's dynamic probes start as copies of the bypass arm's
            w = self.W_r2.weight.view(A, R, c.d_r)
            w[2 * n:3 * n] = w[3 * n:]
        self.W_rg = gate(D, A, None, G_READ)  # dynamic probe gate, weight zero
        self.W_rs = gate(D, A, None, G_STATIC)  # static probe gate, weight zero
        q_bar = torch.zeros(A, R)
        q_bar[2 * n:3 * n].normal_(0.0, R ** -0.5)  # only the value arm has a static probe at init
        self.q_bar = nn.Parameter(q_bar)
        self.c_qk, self.c_vo = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
        self.W_qr, self.W_kr = linear(D, n * c.rope_r, s), linear(D, n * c.rope_r, s)  # the RoPE tails
        self.W_o = linear(D, D, s)
        self.ffn_x = SwiGLU(D, c.ffn_last if last else c.ffn, D, s)
        if not last:
            self.w_attn = Writer(c, s)  # keys of the n attention-head writers
            self.ffn_m = SwiGLU(D, c.ffn_m, D, s)
            self.w_ffn = Writer(c, s)  # keys of the n FFN_M writers

    def before(self, state, pos, carry):
        (x, M), (cos, sin) = state, pos
        n, R = self.n, self.R
        h = self.ln_1(x)
        mods = [self.W_sg, self.W_r1, self.W_rg, self.W_rs, self.W_qr, self.W_kr]
        if not self.last:
            mods += [self.w_attn.W_1, self.w_attn.W_g]
        a_sg, a_r1, a_rg, a_rs, a_qr, a_kr, *a_w = fused(h, mods)
        ka = self.w_attn.finish(*a_w) if not self.last else None
        # the probes: a dynamic direction (scaled by a gate) plus a static probe (scaled by another gate)
        dirs = rms(self.W_r2(F.gelu(a_r1, approximate="tanh")).unflatten(-1, (-1, R)), READ_EPS)
        p = (PORT_SCALE * torch.sigmoid(a_rg)[..., None].to(dirs.dtype) * dirs
             + STATIC_SCALE * torch.sigmoid(a_rs)[..., None].to(dirs.dtype) * self.q_bar.to(dirs.dtype))
        z = torch.sigmoid(f32(a_sg)).to(M.dtype)  # MShift gate per row
        u = memory_read(M, carry.get("M_last"), z, p)  # [B, C, 4n, d]
        carry["M_last"] = M[:, -1:]  # MShift of the next chunk's first position reads this
        u_q, u_k, u_v, u_o = u.split(n, 2)
        c_qk, c_vo = self.c_qk.to(u.dtype), self.c_vo.to(u.dtype)
        qr = rope(a_qr.unflatten(-1, (n, self.r)), cos, sin).to(u.dtype)
        kr = rope(a_kr.unflatten(-1, (n, self.r)), cos, sin).to(u.dtype)
        q = torch.cat((u_q * c_qk, qr), -1) / math.sqrt(self.d)
        k = torch.cat((u_k * c_qk, kr), -1)
        return q.transpose(1, 2), k.transpose(1, 2), (u_v * c_vo).transpose(1, 2), (ka, u_o * c_vo)

    def after(self, state, o, saved, next_read):
        (x, M), (ka, bypass) = state, saved
        o = bypass + o
        x = x + self.W_o(o.flatten(-2))
        h2 = self.ln_2(x)
        if self.last:
            return x + self.ffn_x(h2), M
        gx, gm, a1, ag = fused(h2, [self.ffn_x.W_gu, self.ffn_m.W_gu, self.w_ffn.W_1, self.w_ffn.W_g])
        x = x + self.ffn_x.finish(gx)
        # the two writes (2n writers) as one batched product: M + [key^a; key^f]^T [RMSNorm(o); FFN_M(h2)]
        kf, cf = self.w_ffn.finish(a1, ag), self.ffn_m.finish(gm).unflatten(-1, (self.n, self.d))
        keys = torch.cat((ka, kf), -2).flatten(0, 1)  # [B C, 2n, R]
        contents = torch.cat((rms(o, EPS), cf.to(o.dtype)), -2).flatten(0, 1).to(keys.dtype)  # [B C, 2n, d]
        M = torch.baddbmm(M.flatten(0, 1).to(keys.dtype), keys.transpose(1, 2), contents).view(M.shape)
        return x, M


class Loom(Stack):
    attention = staticmethod(strict_attention)

    def __init__(self, c: LoomConfig):
        super().__init__()
        self.c = c
        s = c.init_std
        self.emb = nn.Embedding(c.vocab, c.D)
        nn.init.normal_(self.emb.weight, 0.0, s)
        self.W_e = linear(c.D, c.D, s)  # the embedding write's contents
        self.w_emb = Writer(c, s)  # and its keys
        self.divisor = EMB_DIVISOR * math.sqrt(c.D / 1200)
        self.layers = nn.ModuleList(Layer(c, l == c.L - 1) for l in range(c.L))
        self.norm = RMSNorm(c.D)
        self.head = linear(c.D, c.vocab, s)
        self.blend = nn.Parameter(torch.zeros(c.L, c.n))  # LastKV's blend logits (unused without LastKV)

    def rope(self, T, device, dtype):
        return rope_table(T, self.c.rope_r, ROPE_THETA, device, dtype)

    def embed(self, tok):
        x = self.emb(tok)
        content = (f32(self.W_e(x)) / self.divisor).to(x.dtype).unflatten(-1, (self.c.n, -1))
        return x, write(self.w_emb(x), content)

    def next_read(self, i):
        return None

    def output(self, state):
        return self.head(self.norm(state[0]))
