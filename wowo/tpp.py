"""Transformer++: the standard modern decoder (pre-norm, RMSNorm, RoPE, SwiGLU, no biases), the baseline.

  state       x [B, T, D]: one vector per position (the residual stream)
  embedding   x = E[byte]
  layer       h = RMSNorm_1(x);  q, k, v = RoPE(W_q h), RoPE(W_k h), W_v h      (n heads of d = D / n)
              o_t = sum_{s <= t} softmax_s(q_t . k_s / sqrt(d)) v_s
              x = x + W_o o;  x = x + FFN(RMSNorm_2(x))                         (SwiGLU)
  output      logits = W_head RMSNorm(x)

With LastKV (lastkv.py) the layers attend to the last layer's K/V for the older history.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .common import RMSNorm, SwiGLU, causal_attention, linear, rope, rope_table
from .lastkv import Stack


@dataclass
class TPPConfig:
    vocab: int = 256
    D: int = 512
    n: int = 8  # heads, d = D / n
    L: int = 16
    ffn: int = 1365  # int(8 D / 3)
    init_std: float = 0.006
    rope_theta: float = 1e6
    chunk: int = 1024  # LastKV's chunk C
    lastkv: bool = False


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, s = c.D, c.init_std
        self.n, self.d = c.n, D // c.n
        self.ln_1, self.ln_2 = RMSNorm(D), RMSNorm(D)
        self.W_qkv = nn.Linear(D, 3 * D, bias=False)  # W_q, W_k, W_v as one matrix (rows q | k | v)
        with torch.no_grad():
            for w in self.W_qkv.weight.split(D):
                w.normal_(0.0, s)
        self.W_o = linear(D, D, s)
        self.ffn = SwiGLU(D, c.ffn, D, s, split_init=True)

    def before(self, state, pos, carry):
        (x,), (cos, sin) = state, pos
        q, k, v = self.W_qkv(self.ln_1(x)).unflatten(-1, (3, self.n, self.d)).unbind(2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None  # [B, n, T, d]

    def after(self, state, o, saved, next_read):
        (x,) = state
        x = x + self.W_o(o.flatten(-2))
        return (x + self.ffn(self.ln_2(x)),)


class TransformerPP(Stack):
    attention = staticmethod(causal_attention)

    def __init__(self, c: TPPConfig):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.D)
        nn.init.normal_(self.emb.weight, 0.0, c.init_std)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.L))
        self.norm = RMSNorm(c.D)
        self.head = linear(c.D, c.vocab, c.init_std)
        self.blend = nn.Parameter(torch.zeros(c.L, c.n))  # LastKV's blend logits (a = 0.5 at init; unused without)

    def rope(self, T, device, dtype):
        return rope_table(T, self.c.D // self.c.n, self.c.rope_theta, device, dtype)

    def embed(self, tok):
        return (self.emb(tok),)

    def next_read(self, i):
        return None

    def output(self, state):
        return self.head(self.norm(state[0]))
