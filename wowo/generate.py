"""Generation one byte at a time, with the K/V cache LastKV allows (or the full one without LastKV).

    dec = Decoder(model, max_T=8192, batch=1)
    logits = dec.step(tok)          # tok [B] the byte at the next position -> logits [B, vocab] for the one after

Position t needs, from the past, only what attention reads (the K/V cache) and, in Loom and WoWo, the previous
position's matrix M (MShift). The cache is what lastkv.py's rule reads, kept as compactly as the rule allows:

  without LastKV   every layer: its own K/V of every position                         L T positions
  with LastKV      the last layer: its own K/V of every position                      T
                   every other layer: its own K/V of the current chunk (up to C), and   + (L - 1) (C to 2 C)
                   the previous chunk's K/V already blended, (1 - a) own + a last layer's

When a chunk is complete each lower layer's own K/V of it is blended with the last layer's K/V of the same positions and
becomes the previous chunk; the one before it is dropped (the last layer's copy is what older chunks read). The
logits equal the whole-window forward (tests/test_generate.py). The cache is allocated once, for max_T.
"""
import torch

from .common import f32


class Decoder:
    def __init__(self, model, max_T, batch=1):
        self.m, self.c = model, model.c
        c, p = self.c, next(model.parameters())
        dev, self.B, self.max_T = p.device, batch, max_T
        self.lastkv, self.C, self.src = c.lastkv, min(c.chunk, max_T), c.L - 1
        d = c.D // c.n
        dk = d if not hasattr(c, "rope_r") else d + c.rope_r  # Loom / WoWo keys: d read from M plus the RoPE tail
        dt = p.dtype if p.dtype == torch.float64 else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        self.dtype = dt
        cos, sin = model.rope(max_T, dev, torch.float64 if dt == torch.float64 else torch.float32)
        self.rope = (cos, sin)

        def buf(T, w):
            return torch.zeros(batch, c.n, T, w, device=dev, dtype=dt)
        if self.lastkv:
            self.K = {self.src: buf(max_T, dk)}
            self.V = {self.src: buf(max_T, d)}
            for i in range(c.L - 1):  # current chunk, and the blended previous chunk
                self.K[i], self.V[i] = buf(self.C, dk), buf(self.C, d)
            self.Kp = {i: buf(self.C, dk) for i in range(c.L - 1)}
            self.Vp = {i: buf(self.C, d) for i in range(c.L - 1)}
            self.alpha = torch.sigmoid(f32(model.blend.detach())).to(dt)  # [L, n]
        else:
            self.K = {i: buf(max_T, dk) for i in range(c.L)}
            self.V = {i: buf(max_T, d) for i in range(c.L)}
            self.Kp = self.Vp = {}
        self.carry = [{} for _ in model.layers]
        self.t = 0

    def cache_bytes(self):
        """Bytes allocated for the K/V cache (for max_T positions)."""
        return sum(t.numel() * t.element_size() for d in (self.K, self.V, self.Kp, self.Vp) for t in d.values())

    def cache_numbers_held(self):
        """K/V numbers held at the current position (what the cache must keep, however it is allocated)."""
        t, C = self.t, self.C
        per = lambda i: self.K[i].shape[-1] + self.V[i].shape[-1]
        if not self.lastkv:
            return sum(self.B * self.c.n * t * per(i) for i in self.K)
        cur, prev = t % C, (C if t >= C else 0)  # the current chunk so far; the blended previous chunk
        lower = sum(self.B * self.c.n * (cur + prev) * per(i) for i in range(self.c.L - 1))
        return lower + self.B * self.c.n * t * per(self.src)

    def _boundary(self):
        """Chunk c - 1 is complete: each lower layer's own K/V of it, blended with the last layer's, becomes the
        previous chunk."""
        t, C, s = self.t, self.C, self.src
        for i in range(self.c.L - 1):
            a = self.alpha[i][None, :, None, None]
            self.Kp[i] = self.K[i] + a * (self.K[s][:, :, t - C:t] - self.K[i])
            self.Vp[i] = self.V[i] + a * (self.V[s][:, :, t - C:t] - self.V[i])

    def _segments(self, i, k, v):
        """Stores position t's k, v [B, n, 1, *] and returns the K/V segments position t reads, in order (views of
        the cache: nothing is copied)."""
        t, C = self.t, self.C
        if not self.lastkv or i == self.src:
            self.K[i][:, :, t:t + 1], self.V[i][:, :, t:t + 1] = k, v
            return [(self.K[i][:, :, :t + 1], self.V[i][:, :, :t + 1])]
        j, c0, s = t % C, t - t % C, self.src
        self.K[i][:, :, j:j + 1], self.V[i][:, :, j:j + 1] = k, v
        segs = [(self.K[s][:, :, :c0 - C], self.V[s][:, :, :c0 - C])] if c0 > C else []
        if c0 > 0:
            segs.append((self.Kp[i], self.Vp[i]))
        return segs + [(self.K[i][:, :, :j + 1], self.V[i][:, :, :j + 1])]

    def _attend(self, i, q, k, v):
        """Attention of position t (q [B, n, 1, dk]) over its segments: the scores of every segment, one softmax over
        all of them (at least float32), the weighted values summed. The Transformer++ attends to s <= t with the scale
        1 / sqrt(d); Loom and WoWo to s < t, the scale in q, and position 0 gets 0."""
        segs = self._segments(i, k, v)
        strict = self.m.attention.__name__ == "strict_attention"
        if strict:  # drop position t itself (the last entry of the last segment)
            K, V = segs[-1]
            segs = [x for x in segs[:-1] if x[0].shape[2]] + ([(K[:, :, :-1], V[:, :, :-1])] if K.shape[2] > 1 else [])
            if not segs:
                return torch.zeros(q.shape[0], 1, q.shape[1], V.shape[-1], device=q.device, dtype=V.dtype)
        scale = 1.0 if strict else q.shape[-1] ** -0.5
        st = torch.promote_types(q.dtype, torch.float32)
        scores = torch.cat([(q @ K.transpose(-1, -2)).to(st) for K, _ in segs], -1) * scale  # [B, n, 1, t + 1]
        p = scores.softmax(-1).to(q.dtype)
        o, at = 0, 0
        for K, V in segs:
            o = o + p[..., at:at + K.shape[2]] @ V
            at += K.shape[2]
        return o.transpose(1, 2)  # [B, 1, n, dv]

    @torch.no_grad()
    def step(self, tok):
        """tok [B] long: the byte at position t. Returns the logits [B, vocab] of position t (predicting t + 1)."""
        assert self.t < self.max_T
        m, t = self.m, self.t
        state = m.embed(tok[:, None])
        pos = tuple(r[t:t + 1] for r in self.rope)
        for i, layer in enumerate(m.layers):
            q, k, v, saved = layer.before(state, pos, self.carry[i])
            dt = self.dtype
            o = self._attend(i, q.to(dt), k.to(dt), v.to(dt))
            state = layer.after(state, o, saved, m.next_read(i))
        self.t += 1
        if self.lastkv and self.t % self.C == 0:  # the chunk is complete: blend it now, its own copy is free
            self._boundary()
        return m.output(state)[:, -1]
