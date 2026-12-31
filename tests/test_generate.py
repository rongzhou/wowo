"""Generation one byte at a time (wowo/generate.py) against the whole-window forward (CPU, float64): the same logits
at every position, for all five architectures, and the K/V it holds equal to wowo.kv_cache's count."""
import pytest
import torch

import wowo
from wowo.generate import Decoder
from test_models import T, _float64, small  # noqa: F401  (_float64: the autouse fixture)

ARCHS = ["tpp", "tpp_lastkv", "loom", "loom_lastkv", "wowo"]


@pytest.mark.parametrize("arch", ARCHS)
def test_decode_matches_forward(arch):
    m = small(arch).eval()
    tok = torch.randint(0, 256, (2, T))
    with torch.no_grad():
        full = m(tok)
    dec = Decoder(m, max_T=T, batch=2)
    step = torch.stack([dec.step(tok[:, t]) for t in range(T)], 1)
    torch.testing.assert_close(step, full, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("arch", ARCHS)
def test_cache_held(arch):
    """At a chunk boundary the decoder holds the count of wowo.kv_cache, T + (L - 1) C positions with LastKV (L T
    without), and never more than the peak T + 2 (L - 1) C; here at the test's small sizes."""
    m = small(arch).eval()
    c = m.c
    d = c.D // c.n
    width = 2 * c.D if arch.startswith("tpp") else c.n * (2 * d + c.rope_r)
    count = lambda t, k=1: (t + k * (c.L - 1) * c.chunk if c.lastkv else c.L * t) * width
    dec = Decoder(m, max_T=T, batch=1)
    held = []
    for t in range(T):
        dec.step(torch.tensor([t % 256]))
        held.append(dec.cache_numbers_held())
    for t in range(c.chunk, T + 1, c.chunk):
        assert held[t - 1] == count(t), t
    assert max(held) <= count(T, 2)
