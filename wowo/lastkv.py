"""The layer loop, with or without LastKV (Cai et al., "Last Layer Key-Value Cache is All You Need").

Every model here is a stack of L layers, each of the form

    q, k, v, saved = layer.before(state, ...)     # everything before the attention
    o = attention(q, k, v)                        # the only place where positions meet
    state = layer.after(state, o, saved, ...)     # everything after it

and differs from the others only in what `state` is and what `before` / `after` do (tpp.py, loom.py, wowo.py). This
file runs the loop. Without LastKV, every layer attends to its own keys and values over the whole window. With
LastKV, a layer keeps its own K/V only for the recent past and reads the last layer's K/V for everything older:

  the sequence is cut into chunks of C positions; in chunk c, layer i attends to
    chunk c          its own K/V                                           (causal)
    chunk c - 1      (1 - a_i) * its own K/V + a_i * the last layer's       (all visible; a_i = sigmoid(logit),
                                                                            one learned logit per layer and head)
    chunks <= c - 2  the last layer's K/V                                  (all visible)
  and the last layer attends to its own K/V everywhere.

So after T positions, inference keeps T positions of K/V (the last layer's) plus one chunk per other layer:
T + (L - 1) C instead of L T. Because the last layer's K/V of chunk c - 1 are needed by every layer in chunk c, the
chunks run one after another through all layers; gradients flow through the shared K/V across chunks (nothing is
truncated). Keys are stored after RoPE, at their absolute positions.
"""
import torch
import torch.nn as nn

from .common import f32, strict_attention


class Own:
    """No LastKV: layer i attends to its own keys and values (the standard model)."""

    def __init__(self, attend):
        self.attend = attend

    def start_chunk(self, ci, c0):
        self.c0 = c0
        if ci == 0:
            self.cache = {}  # layer -> its own K/V of every chunk so far

    def __call__(self, i, q, k, v):
        Ks, Vs = self.cache.setdefault(i, ([], []))
        Ks.append(k)
        Vs.append(v)
        K, V = (k, v) if len(Ks) == 1 else (torch.cat(Ks, 2), torch.cat(Vs, 2))
        return self.attend(q, K, V, self.c0)


class LastKV:
    """The LastKV history (reference implementation; kernels/history.py is the same function, faster on the GPU)."""

    def __init__(self, attend, blend_logits, source):
        self.attend, self.source = attend, source
        self.alpha = torch.sigmoid(f32(blend_logits))  # [L, heads]

    def start_chunk(self, ci, c0):
        self.ci, self.c0 = ci, c0
        if ci == 0:
            self.hist = ([], [])  # the source's K/V of the finished chunks
            self.prev = {}  # layer -> its own K/V of the previous chunk

    def __call__(self, i, q, k, v):
        ci, (Ks, Vs) = self.ci, self.hist
        if ci == 0:  # nothing older than this chunk
            K, V = k, v
        elif i == self.source:  # the source reads its own K/V everywhere
            K, V = torch.cat((*Ks, k), 2), torch.cat((*Vs, v), 2)
        else:
            a = self.alpha[i].to(k.dtype)[None, :, None, None]
            pk, pv = self.prev[i]
            bk = pk + a * (Ks[ci - 1] - pk)  # (1 - a) own + a source, for chunk c - 1
            bv = pv + a * (Vs[ci - 1] - pv)
            K, V = torch.cat((*Ks[:ci - 1], bk, k), 2), torch.cat((*Vs[:ci - 1], bv, v), 2)
        if i == self.source:
            Ks.append(k)
            Vs.append(v)
        self.prev[i] = (k, v)
        return self.attend(q, K, V, self.c0)


def run(model, state, rope, history, chunk):
    """Runs model's layers over state (a tuple of [B, T, ...] tensors), chunk by chunk (or the whole window at once
    when chunk is None); history: Own or LastKV (or the fast version). rope: (cos, sin) [T, *]. Returns the final
    state."""
    T = state[0].shape[1]
    C = chunk or T
    assert T % C == 0, "the window must be a whole number of chunks"
    carry = [{} for _ in model.layers]  # what a layer passes from one chunk to the next (Loom, WoWo: MShift)
    outs = []
    for ci, c0 in enumerate(range(0, T, C)):
        s = tuple(t[:, c0:c0 + C] for t in state)
        pos = tuple(r[c0:c0 + C] for r in rope)
        history.start_chunk(ci, c0)
        for i, layer in enumerate(model.layers):
            q, k, v, saved = layer.before(s, pos, carry[i])
            o = history(i, q, k, v)
            s = layer.after(s, o, saved, model.next_read(i))
        outs.append(s)
    return tuple(torch.cat(t, 1) for t in zip(*outs))


class Stack(nn.Module):
    """forward() of every model: embed, run the layers (with LastKV if c.lastkv), output."""

    def forward(self, tok):
        """tok [B, T] bytes -> logits [B, T, vocab] (position t predicts byte t + 1)."""
        T = tok.shape[1]
        dt = torch.float64 if self.emb.weight.dtype == torch.float64 else torch.float32
        rope = self.rope(T, tok.device, dt)
        state = self.embed(tok)
        attend, inplace = self.attention, False
        if self.attention is strict_attention and _kernels(state[0]):  # Loom, WoWo on the GPU
            from .kernels.attention import strict_attention_triton
            d = self.c.D // self.c.n
            attend = lambda q, K, V, c0: strict_attention_triton(q, K, V, c0, d)
            inplace = self.c.lastkv and min(self.c.chunk, T) % 128 == 0
        if not self.c.lastkv:
            return self.output(run(self, state, rope, Own(attend), None))
        if inplace:
            from .kernels.history import InPlaceLastKV, buffers
            c, d = self.c, self.c.D // self.c.n
            cache = self.__dict__.setdefault("_kv_history", {})  # not a module attribute: no state_dict entry
            buf = buffers(cache, tok.shape[0], c.n, T, d + c.rope_r, d, tok.device)
            history = InPlaceLastKV(self.blend, c.L - 1, buf, d)
        else:
            history = LastKV(attend, self.blend, self.c.L - 1)
        return self.output(run(self, state, rope, history, min(self.c.chunk, T)))

    def compile_layers(self):
        """torch.compile every layer's before and after (the kernels stay outside the compiled graphs: each is a graph
        break, and the code after it is compiled once per layer, hence the larger recompile limit)."""
        import torch._dynamo.config as dc
        name = "recompile_limit" if hasattr(dc, "recompile_limit") else "cache_size_limit"
        setattr(dc, name, max(getattr(dc, name), 8 * len(self.layers)))
        for layer in self.layers:
            layer.before = torch.compile(layer.before, dynamic=False)
            layer.after = torch.compile(layer.after, dynamic=False)
        return self


def _kernels(x):
    """The Triton kernels apply: a CUDA tensor under bf16 autocast, kernels not switched off."""
    from .memory import FAST
    return (FAST["on"] and x.is_cuda and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16)
