"""WoWo ("without W_o"): Loom's matrix memory as the only state of a position, with LastKV.

Loom (loom.py) keeps two things per position, a residual vector x and a matrix memory M. WoWo keeps only M
[R, d]. Everything a layer needs is read out of M, and everything it produces is written into M:

  state       M [B, T, R, d]   (R = 24 rows of d = 64 numbers per position; plus x, a read of M kept for speed)
  embedding   e = RMSNorm(E[byte]);  M = write(K_e, kappa_e(e), e)        (e as n contents of d)
  layer       x = S_in^T M                       (n static probes read the layer's input vector, n d = D numbers)
              h = RMSNorm_1(x)
              probes, MShift, MNorm, reads and the attention as in Loom:
                u = p^T MNorm(MShift(M)),   q = [c_qk u_q ; RoPE(W_qr h)] / sqrt(d),   k = [c_qk u_k ; RoPE(W_kr h)]
                v = c_vo u_v,   o_t = c_vo u_o(t) + sum_{s < t} softmax_s(q_t . k_s) v_s
              M = M + write(K_a, kappa_a(h), o)        head j's output o_j is written as it is: there is no W_o
              h2 = RMSNorm_2(S_mid^T M)
              M = M + write(K_f, kappa_f(h2), FFN(h2))  (one SwiGLU, its D outputs written as n contents of d)
  output      logits = W_head RMSNorm(S_out^T M)

  write(K, kappa, c) = sum_j (K_j + kappa_j) c_j^T: writer j adds its content c_j [d] to the rows with weights
  K_j + kappa_j [R], a learned static key plus a dynamic key from the writer's input,
  kappa_j = sigmoid(W_g h + b)_j RMSNorm(W_2 gelu(W_1 h) + b)_j.

What goes away against Loom: the vector stream x and its W_o, the second FFN that wrote into M, and the special last
layer; every layer is the same. Static probes and keys start N(0, 1 / R) (rows of length about 1). The read probes
and the gates start as Loom's. On the GPU, each write and the static read after it are one kernel (memory.py).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import EPS, RMSNorm, SwiGLU, f32, fused, gate, linear, rms, rope, rope_table, strict_attention
from .lastkv import Stack
from .loom import G_READ, G_SHIFT, G_STATIC, G_WRITE, PORT_SCALE, READ_EPS, ROPE_THETA, STATIC_SCALE
from .memory import memory_read, static_read, write_and_read


@dataclass
class WoWoConfig:
    vocab: int = 256
    D: int = 512
    n: int = 8  # heads, d = D / n
    L: int = 16
    R: int = 24  # rows of M (3 n)
    d_r: int = 96  # width of the probe and key MLPs (n R / 2)
    rope_r: int = 16  # RoPE tail of a query / key head (d / 4)
    ffn: int = 1754  # the most parameters not above the Transformer++'s (tests/test_models.py)
    init_std: float = 0.006
    chunk: int = 1024
    lastkv: bool = True


def static(n, R):
    """n static probes or keys [n, R], N(0, 1 / R)."""
    return nn.Parameter(torch.randn(n, R) * R ** -0.5)


class Keys(nn.Module):
    """The keys of n writers: a static K [n, R] and a dynamic
    kappa(h) = sigmoid(W_g h + b) RMSNorm(W_2 gelu(W_1 h) + b)."""

    def __init__(self, c, std):
        super().__init__()
        self.n, self.R = c.n, c.R
        self.K = static(c.n, c.R)
        self.W_1 = linear(c.D, c.d_r, std)
        self.W_2 = linear(c.d_r, c.n * c.R, std, bias=True)
        self.W_g = gate(c.D, c.n, std, G_WRITE)

    def forward(self, h):
        return self.dynamic(self.W_1(h), self.W_g(h))

    def dynamic(self, a1, ag):
        """kappa [B, T, n, R] from W_1 h and W_g h."""
        a = self.W_2(F.gelu(a1, approximate="tanh")).unflatten(-1, (self.n, self.R))
        return rms(a, EPS) * torch.sigmoid(ag)[..., None].to(a.dtype)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, n, d, R, s = c.D, c.n, c.D // c.n, c.R, c.init_std
        self.n, self.d, self.R, self.r = n, d, R, c.rope_r
        A = 4 * n  # read probes: the arms q, k, v, o of n heads each (arm-major)
        self.S_in, self.S_mid = static(n, R), static(n, R)  # static probes reading h and h2
        self.ln_1, self.ln_2 = RMSNorm(D), RMSNorm(D)
        self.W_sg = gate(D, R, None, G_SHIFT)  # MShift gate: weight zero, z = 0.5 at init
        # the read probes, as Loom's
        self.W_r1 = linear(D, c.d_r, s)
        self.W_r2 = linear(c.d_r, A * R, s, bias=True)
        with torch.no_grad():  # the value arm's dynamic probes start as copies of the bypass arm's
            w = self.W_r2.weight.view(A, R, c.d_r)
            w[2 * n:3 * n] = w[3 * n:]
        self.W_rg = gate(D, A, None, G_READ)
        self.W_rs = gate(D, A, None, G_STATIC)
        q_bar = torch.zeros(A, R)
        q_bar[2 * n:3 * n].normal_(0.0, R ** -0.5)  # only the value arm has a static probe at init
        self.q_bar = nn.Parameter(q_bar)
        self.c_qk, self.c_vo = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
        self.W_qr, self.W_kr = linear(D, n * c.rope_r, s), linear(D, n * c.rope_r, s)  # the RoPE tails
        self.k_attn = Keys(c, s)  # the n heads' write keys
        self.ffn = SwiGLU(D, c.ffn, D, s)
        self.k_ffn = Keys(c, s)  # the write keys of the FFN's n contents

    def before(self, state, pos, carry):
        (x, M), (cos, sin) = state, pos  # x = S_in^T M, read by the write before this layer
        n, R = self.n, self.R
        h = self.ln_1(x)
        a_sg, a_r1, a_rg, a_rs, a_qr, a_kr, a_1, a_g = fused(
            h, [self.W_sg, self.W_r1, self.W_rg, self.W_rs, self.W_qr, self.W_kr, self.k_attn.W_1, self.k_attn.W_g])
        ka = self.k_attn.dynamic(a_1, a_g)
        dirs = rms(self.W_r2(F.gelu(a_r1, approximate="tanh")).unflatten(-1, (-1, R)), READ_EPS)
        p = (PORT_SCALE * torch.sigmoid(a_rg)[..., None].to(dirs.dtype) * dirs
             + STATIC_SCALE * torch.sigmoid(a_rs)[..., None].to(dirs.dtype) * self.q_bar.to(dirs.dtype))
        z = torch.sigmoid(f32(a_sg)).to(M.dtype)
        u = memory_read(M, carry.get("M_last"), z, p)  # [B, C, 4n, d]
        carry["M_last"] = M[:, -1:]
        u_q, u_k, u_v, u_o = u.split(n, 2)
        c_qk, c_vo = self.c_qk.to(u.dtype), self.c_vo.to(u.dtype)
        qr = rope(a_qr.unflatten(-1, (n, self.r)), cos, sin).to(u.dtype)
        kr = rope(a_kr.unflatten(-1, (n, self.r)), cos, sin).to(u.dtype)
        q = torch.cat((u_q * c_qk, qr), -1) / math.sqrt(self.d)
        k = torch.cat((u_k * c_qk, kr), -1)
        return q.transpose(1, 2), k.transpose(1, 2), (u_v * c_vo).transpose(1, 2), (ka, u_o * c_vo)

    def after(self, state, o, saved, next_read):
        (x, M), (ka, bypass) = state, saved
        o = bypass + o  # [B, C, n, d]: head j's output is writer j's content
        M, u = write_and_read(M, self.k_attn.K, ka, o, self.S_mid)  # u = S_mid^T M
        h2 = self.ln_2(u.flatten(-2))
        gu, a_1, a_g = fused(h2, [self.ffn.W_gu, self.k_ffn.W_1, self.k_ffn.W_g])
        f = self.ffn.finish(gu).unflatten(-1, (self.n, self.d))
        M, u = write_and_read(M, self.k_ffn.K, self.k_ffn.dynamic(a_1, a_g), f, next_read)  # u: the next layer's x
        return u.flatten(-2), M


class WoWo(Stack):
    attention = staticmethod(strict_attention)

    def __init__(self, c: WoWoConfig):
        super().__init__()
        self.c = c
        s = c.init_std
        self.emb = nn.Embedding(c.vocab, c.D)
        nn.init.normal_(self.emb.weight, 0.0, s)
        self.ln_e = RMSNorm(c.D)
        self.k_emb = Keys(c, s)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.L))
        self.S_out = static(c.n, c.R)  # the output's static probes
        self.norm = RMSNorm(c.D)
        self.head = linear(c.D, c.vocab, s)
        self.blend = nn.Parameter(torch.zeros(c.L, c.n))  # LastKV's blend logits

    def rope(self, T, device, dtype):
        return rope_table(T, self.c.rope_r, ROPE_THETA, device, dtype)

    def embed(self, tok):
        e = self.ln_e(self.emb(tok))
        kappa = self.k_emb(e)
        c = e.unflatten(-1, (self.c.n, -1))
        M = torch.einsum("btjr,btjd->btrd", kappa + self.k_emb.K.to(kappa.dtype), c.to(kappa.dtype))
        return static_read(self.layers[0].S_in, M), M

    def next_read(self, i):
        """The static probes of the reader after layer i: the next layer's S_in, or the output's S_out."""
        return self.layers[i + 1].S_in if i + 1 < len(self.layers) else self.S_out

    def output(self, state):
        return self.head(self.norm(state[0]))
