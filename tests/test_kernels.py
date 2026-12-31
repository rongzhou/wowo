"""The Triton kernels (wowo/kernels) against their plain PyTorch references: outputs and every gradient, each kernel
in bf16 against the reference in float64; and the whole models (Loom, WoWo, with and without LastKV) with the
kernels against the same models without them, both under bf16 autocast and both compared with fp32: the kernels must
be as close to fp32 as the plain path is. GPU only."""
import copy

import pytest
import torch
import torch.nn.functional as F

import wowo
from wowo import memory
from wowo.common import EPS, strict_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def _fp32_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(old)


def rel_max(a, b):
    return ((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def tview(B, T, H, D, s=1.0):
    """A transposed view [B, H, T, D] of [B, T, H, D], as the layers make q, k, v."""
    return (torch.randn(B, T, H, D, device="cuda") * s).bfloat16().transpose(1, 2)


@pytest.mark.parametrize("B,H,Tq,c0", [(2, 8, 256, 0), (1, 8, 200, 0), (2, 8, 128, 384), (1, 4, 100, 37),
                                       (1, 8, 1024, 2048)])
def test_attention(B, H, Tq, c0):
    from wowo.kernels.attention import strict_attention_triton
    torch.manual_seed(0)
    dc, dr, dv = 64, 16, 64
    q = tview(B, Tq, H, dc + dr, 0.5).requires_grad_()
    k = tview(B, c0 + Tq, H, dc + dr).requires_grad_()
    v = torch.randn(B, H, c0 + Tq, dv, device="cuda").bfloat16().requires_grad_()
    do = torch.randn(B, Tq, H, dv, device="cuda").bfloat16()
    o = strict_attention_triton(q, k, v, c0, dc)
    g = torch.autograd.grad(o, (q, k, v), do)
    f = [t.detach().double().requires_grad_() for t in (q, k, v)]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        o6 = strict_attention(*f, c0)
    g6 = torch.autograd.grad(o6, f, do.double())
    for a, b in [(o, o6)] + list(zip(g, g6)):
        assert rel_max(a, b) < 2e-2


@pytest.mark.parametrize("B,C,edge,offset,R", [(2, 64, False, 0, 16), (2, 64, True, 64, 16), (2, 1024, True, 1024, 16),
                                               (2, 64, True, 64, 24), (1, 48, False, 0, 24), (2, 1024, True, 1024, 24)])
def test_memory_read(B, C, edge, offset, R):
    from wowo.kernels.mread import mread
    torch.manual_seed(0)
    A, d = 32, 64
    Mall = (torch.randn(B, offset + C + 8, R, d, device="cuda") * 3).bfloat16()
    M = Mall[:, offset:offset + C].detach().requires_grad_()  # a strided slice, as in the chunk loop
    Mb = Mall[:, offset - 1:offset].clone().detach().requires_grad_() if edge else None
    z = torch.rand(B, C, R, device="cuda").bfloat16().requires_grad_()
    p = (torch.randn(B, C, A, R, device="cuda") * 0.3).bfloat16().requires_grad_()
    du = torch.randn(B, C, A, d, device="cuda").bfloat16()
    ins = [t for t in (M, Mb, z, p) if t is not None]
    u = mread(M, Mb, z, p, EPS)
    g = torch.autograd.grad(u, ins, du)
    f = [t.detach().double().requires_grad_() for t in ins]
    u6 = memory.memory_read(f[0], f[1] if edge else None, f[-2], f[-1])  # float64: the reference path
    g6 = torch.autograd.grad(u6, f, du.double())
    for a, b in [(u, u6)] + list(zip(g, g6)):
        assert rel_max(a, b) < 2e-2


@pytest.mark.parametrize("has_g", [True, False])
@pytest.mark.parametrize("B,C,offset", [(2, 64, 0), (1, 1024, 1024)])
def test_write_and_read(has_g, B, C, offset):
    from wowo.kernels.mwrite import mwrite
    torch.manual_seed(0)
    R, d, n = 24, 64, 8
    M = torch.randn(B, offset + C + 16, R, d, device="cuda").bfloat16()[:, offset:offset + C].detach().requires_grad_()
    K = torch.randn(n, R, device="cuda", requires_grad=True)
    S = torch.randn(n, R, device="cuda", requires_grad=True)
    kappa = (torch.randn(B, C, n, R, device="cuda") * 0.3).bfloat16().requires_grad_()
    c = torch.randn(B, C, n, d, device="cuda").bfloat16().requires_grad_()
    ins = [M, K, kappa, c, S]
    dM, dU = torch.randn(B, C, R, d, device="cuda").bfloat16(), torch.randn(B, C, n, d, device="cuda").bfloat16()
    M1, U = mwrite(M, K, c, kappa, S)
    outs, gouts = ([M1, U], [dM, dU]) if has_g else ([U], [dU])
    g = torch.autograd.grad(outs, ins, gouts)
    f = [t.detach().double().requires_grad_() for t in ins]
    M6, U6 = memory.write_and_read(*f)
    g6 = torch.autograd.grad([M6, U6] if has_g else [U6], f, [t.double() for t in gouts])
    for a, b in list(zip([M1, U], [M6, U6])) + list(zip(g, g6)):
        assert rel_max(a, b) < 2e-2


@pytest.mark.parametrize("ci,source", [(0, False), (1, False), (2, False), (3, True)])
def test_history(ci, source):
    """The in-place history attention against assembling the keys (history, blended previous chunk, own chunk)."""
    from wowo.kernels.history_kernel import HistBuffers, hist_attention
    torch.manual_seed(ci)
    B, H, C, dc, dr, dv = 2, 8, 256, 64, 16, 64
    Dq, c0, T = dc + dr, ci * C, (ci + 2) * C
    buf = HistBuffers(B, H, T, Dq, dv, "cuda", torch.bfloat16)
    buf.start()
    hk, hv = torch.randn(B, H, c0, Dq, device="cuda").bfloat16(), torch.randn(B, H, c0, dv, device="cuda").bfloat16()
    buf.KH[:, :, :c0], buf.VH[:, :, :c0] = hk, hv
    q = tview(B, C, H, Dq, 0.5).requires_grad_()
    k, v = tview(B, C, H, Dq).requires_grad_(), tview(B, C, H, dv).requires_grad_()
    pk, pv = tview(B, C, H, Dq).requires_grad_(), tview(B, C, H, dv).requires_grad_()
    a = torch.rand(H, device="cuda").requires_grad_()
    blend = ci > 0 and not source
    sp = (hk[:, :, c0 - C:].clone(), hv[:, :, c0 - C:].clone()) if ci > 0 else None
    do = torch.randn(B, C, H, dv, device="cuda").bfloat16()
    o = hist_attention(q, k, v, (pk, pv), sp, a, buf, c0, dc, blend)
    ins = [q, k, v] + ([pk, pv, a] if blend else [])
    g = list(torch.autograd.grad(o, ins, do)) + [buf.dKH[:, :, :c0].clone(), buf.dVH[:, :, :c0].clone()]
    f = lambda t: t.detach().double().requires_grad_()
    qf, kf, vf, pkf, pvf, af, hkf, hvf = (f(t) for t in (q, k, v, pk, pv, a, hk, hv))
    if blend:
        a4 = af[None, :, None, None]
        K = torch.cat((hkf[:, :, :c0 - C], pkf + a4 * (hkf[:, :, c0 - C:] - pkf), kf), 2)
        V = torch.cat((hvf[:, :, :c0 - C], pvf + a4 * (hvf[:, :, c0 - C:] - pvf), vf), 2)
    else:
        K, V = torch.cat((hkf, kf), 2), torch.cat((hvf, vf), 2)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        o6 = strict_attention(qf, K, V, c0)
    insf = [qf, kf, vf] + ([pkf, pvf, af] if blend else [])
    g6 = torch.autograd.grad(o6, insf + [hkf, hvf], do.double(), allow_unused=True)
    assert rel_max(o, o6) < 2e-2
    for a_, b_ in zip(g, g6):
        if b_ is not None and b_.numel():  # the first chunk has no history
            assert rel_max(a_, b_) < 2e-2


def _run(m, tok, fast, bf16):
    memory.FAST["on"] = fast
    try:
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            lg = m(tok[:, :-1])
        F.cross_entropy(lg.float().flatten(0, 1), tok[:, 1:].flatten()).backward()
        return lg.float().detach(), {n: p.grad.float().clone() for n, p in m.named_parameters() if p.grad is not None}
    finally:
        memory.FAST["on"] = True


@pytest.mark.parametrize("arch", ["loom", "loom_lastkv", "wowo", "wowo_no_lastkv"])
def test_model_fast_path(arch):
    """A paper-shaped model (3 layers, chunks of 128): bf16 with the kernels is as close to fp32 as bf16 without."""
    torch.manual_seed(0)
    name, extra = ("wowo", dict(lastkv=False)) if arch == "wowo_no_lastkv" else (arch, {})
    m = wowo.build(name, L=3, chunk=128, **extra).cuda()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
        m.blend.normal_(0.0, 1.0)
    tok = torch.randint(0, 256, (2, 4 * 128 + 1), device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    _run(m, tok, True, True)  # twice: the history buffers are reused, the second backward must not see the first's
    lk, gk = _run(m, tok, True, True)
    lt, gt = _run(m, tok, False, True)
    lf, gf = _run(copy.deepcopy(m), tok, False, False)
    rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
    assert rel(lk, lf) < 1.5 * rel(lt, lf) + 1e-3
    for n in gf:
        ok = rel(gk[n], gf[n]) < 1.5 * rel(gt[n], gf[n]) + 2e-2
        if not ok and gf[n].numel() <= 16:  # scalars (c_qk, c_vo): sums over every position and head of terms
            # that partly cancel, so bf16 rounding in a different accumulation order moves them by percents (c_vo:
            # 1-2% with either kernel group alone or with none, up to 4% with both, varying from run to run with the
            # atomics). Judged on the scale of their layer's gradients (rms), or on their own size within 5%; a
            # wrong term would be off by far more.
            pre = n.split(".")[:2]
            scale = torch.cat([v.flatten() for k, v in gf.items() if k.split(".")[:2] == pre]).pow(2).mean().sqrt()
            ok = ((gk[n] - gf[n]).abs().max() < 2.5 * (gt[n] - gf[n]).abs().max() + 5e-2 * scale
                  or rel(gk[n], gf[n]) < 2.5 * rel(gt[n], gf[n]) + 5e-2)
        assert ok, (n, rel(gk[n], gf[n]), rel(gt[n], gf[n]))
