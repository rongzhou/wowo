"""Structural properties of the five architectures (CPU, float64): the parameter budget, causality, what LastKV
changes and what it does not, and gradients reaching every parameter."""
import dataclasses

import pytest
import torch

import wowo

SMALL = {  # small shapes for fast tests: 4 chunks of 32
    "tpp": dict(ffn=96), "tpp_lastkv": dict(ffn=96),
    "loom": dict(R=8, d_r=16, rope_r=4, ffn=96, ffn_m=48, ffn_last=112),
    "loom_lastkv": dict(R=8, d_r=16, rope_r=4, ffn=96, ffn_m=48, ffn_last=112),
    "wowo": dict(R=12, d_r=24, rope_r=4, ffn=96),
}
COMMON = dict(D=64, n=4, L=3, chunk=32, init_std=0.02)
T = 128


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def small(arch, seed=0, **kw):
    torch.manual_seed(seed)
    m = wowo.build(arch, **{**COMMON, **SMALL[arch], **kw})
    with torch.no_grad():  # move the zero-initialized gates and the blend logits so that every path matters
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
        m.blend.normal_(0.0, 1.0)
    return m


def test_parameter_budget():
    """Every model has at most the Transformer++'s parameters, and the FFN widths are the largest that keep it so."""
    def count(arch, **kw):
        with torch.device("meta"):
            return wowo.n_params(wowo.build(arch, **kw))
    tpp = count("tpp")
    assert tpp == 50_602_496 and count("tpp_lastkv") == tpp
    assert count("loom") == count("loom_lastkv") == 50_585_496
    assert count("wowo") == 50_580_712
    f = wowo.LoomConfig.ffn + 1
    assert count("loom", ffn=f, ffn_last=round(f * 3904 / 2510)) > tpp
    assert count("wowo", ffn=wowo.WoWoConfig.ffn + 1) > tpp


@pytest.mark.parametrize("arch", list(SMALL))
def test_causal(arch):
    """The logits at t do not depend on bytes after t (also across chunks)."""
    m = small(arch)
    tok = torch.randint(0, 256, (1, T), generator=torch.Generator().manual_seed(1))
    lg = m(tok)
    for t in (5, 40, 70):
        tok2 = tok.clone()
        tok2[0, t + 1:] = torch.randint(0, 256, (T - t - 1,), generator=torch.Generator().manual_seed(t))
        lg2 = m(tok2)
        assert torch.allclose(lg[0, :t + 1], lg2[0, :t + 1], rtol=0, atol=1e-12)
        assert not torch.allclose(lg[0, t + 1:], lg2[0, t + 1:])


@pytest.mark.parametrize("base", ["tpp", "loom"])
def test_lastkv_changes_only_the_history(base):
    """With the same weights, LastKV gives the same first chunk (no history yet) and different later chunks."""
    a, b = small(base), small(base + "_lastkv")
    b.load_state_dict(a.state_dict())
    tok = torch.randint(0, 256, (2, T), generator=torch.Generator().manual_seed(1))
    la, lb = a(tok), b(tok)
    C = COMMON["chunk"]
    assert torch.allclose(la[:, :C], lb[:, :C], rtol=0, atol=1e-12)
    for c in range(1, T // C):
        assert not torch.allclose(la[:, c * C:(c + 1) * C], lb[:, c * C:(c + 1) * C], atol=1e-6)


@pytest.mark.parametrize("base", ["tpp", "loom", "wowo"])
def test_chunk_engine_without_lastkv(base):
    """Run chunk by chunk with every layer reading its own K/V, a model equals the whole-window run: the chunking
    itself (and Loom's / WoWo's MShift across the chunk boundary) changes nothing."""
    from wowo.lastkv import Own, run
    m = small(base)
    tok = torch.randint(0, 256, (2, T), generator=torch.Generator().manual_seed(3))
    rope = m.rope(T, tok.device, torch.float64)
    whole = m.output(run(m, m.embed(tok), rope, Own(m.attention), None))
    chunked = m.output(run(m, m.embed(tok), rope, Own(m.attention), COMMON["chunk"]))
    assert torch.allclose(whole, chunked, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("arch", list(SMALL))
def test_every_parameter_learns(arch):
    m = small(arch)
    tok = torch.randint(0, 256, (2, T + 1), generator=torch.Generator().manual_seed(1))
    torch.nn.functional.cross_entropy(m(tok[:, :-1]).flatten(0, 1), tok[:, 1:].flatten()).backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().max() == 0]
    assert dead == ([] if m.c.lastkv else ["blend"])


def test_wowo_layers_are_identical():
    """Every WoWo layer has the same parameters (shapes); Loom's last layer is different."""
    m = wowo.build("wowo", **COMMON, **SMALL["wowo"])
    shapes = [[(n, p.shape) for n, p in l.named_parameters()] for l in m.layers]
    assert all(s == shapes[0] for s in shapes)
    l = wowo.build("loom", **COMMON, **SMALL["loom"])
    assert sum(p.numel() for p in l.layers[-1].parameters()) != sum(p.numel() for p in l.layers[0].parameters())


def test_kv_numbers():
    """The K/V numbers stored per position and the positions kept (wowo.kv_cache)."""
    T, C, L = 8192, 1024, 16
    assert wowo.kv_cache("tpp", T) == L * T * 2 * 512
    assert wowo.kv_cache("tpp_lastkv", T) == (T + (L - 1) * C) * 2 * 512
    assert wowo.kv_cache("loom", T) == L * T * 8 * (64 + 16 + 64)
    assert wowo.kv_cache("wowo", T) == (T + (L - 1) * C) * 8 * (64 + 16 + 64)
    assert wowo.kv_cache("wowo", T, peak=True) == (T + 2 * (L - 1) * C) * 8 * (64 + 16 + 64)
