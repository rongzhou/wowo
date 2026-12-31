"""The models equal the code that trained the paper's runs: golden.json holds, for a small model of every
architecture (float64, 4 chunks, so every LastKV path), values computed by that code from the same seed. The weights
are drawn by the constructors here (the same draws in the same order), perturbed by the same noise, and the
logits, the loss and the gradients must agree to rounding."""
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import wowo

GOLDEN = json.loads((Path(__file__).parent / "golden.json").read_text())


@pytest.mark.parametrize("arch", list(GOLDEN["archs"]))
def test_matches_training_code(arch):
    g = GOLDEN["archs"][arch]
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        m = wowo.build(arch, **GOLDEN["common"], **g["overrides"])
        gen = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.02 * torch.randn(p.shape, generator=gen))
            m.blend.copy_(torch.randn(m.blend.shape, generator=gen))
        tok = torch.randint(0, 256, (2, GOLDEN["T"] + 1), generator=torch.Generator().manual_seed(2))
        lg = m(tok[:, :-1])
        loss = F.cross_entropy(lg.flatten(0, 1), tok[:, 1:].flatten())
        loss.backward()
        gsq = sum(p.grad.pow(2).sum() for p in m.parameters() if p.grad is not None)
    finally:
        torch.set_default_dtype(old)
    close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))
    assert close(loss.item(), g["loss"]) and close(lg.sum().item(), g["logit_sum"])
    assert close(lg.pow(2).sum().item(), g["logit_sq"]) and close(gsq.item(), g["grad_sq"])
    for t, ref in zip((0, 31, 32, 64, 127), g["logits_t"]):
        assert torch.allclose(lg[0, t, :4], torch.tensor(ref, dtype=torch.float64), rtol=1e-9, atol=1e-12)
