"""WoWo and the models it is compared with: Transformer++, Transformer++ with LastKV, Loom, Loom with LastKV."""
from .loom import Loom, LoomConfig
from .tpp import TPPConfig, TransformerPP
from .wowo import WoWo, WoWoConfig

# the five architectures of the paper, at the paper's size (about 50.6M parameters each)
ARCHS = {
    "tpp": (TransformerPP, TPPConfig, dict(lastkv=False)),
    "tpp_lastkv": (TransformerPP, TPPConfig, dict(lastkv=True)),
    "loom": (Loom, LoomConfig, dict(lastkv=False)),
    "loom_lastkv": (Loom, LoomConfig, dict(lastkv=True)),
    "wowo": (WoWo, WoWoConfig, dict(lastkv=True)),
}


def config(arch, **overrides):
    _, cls, base = ARCHS[arch]
    return cls(**{**base, **overrides})


def build(arch, **overrides):
    """The model of an architecture name (ARCHS), its config fields overridden by keyword."""
    model_cls = ARCHS[arch][0]
    return model_cls(config(arch, **overrides))


def n_params(model):
    """Parameters, without LastKV's blend logits (L n numbers; counted apart as they exist only with LastKV)."""
    return sum(p.numel() for name, p in model.named_parameters() if name != "blend")


def kv_cache(arch, T, peak=False):
    """Numbers kept in the K/V cache after T positions at inference, for an architecture of ARCHS at its paper size.
    A position of a layer stores n keys and n values: 2 D numbers in the Transformer++, n (d + r + d) in Loom and WoWo
    (a key is d numbers read from M plus the r-wide RoPE tail). Without LastKV every layer keeps T positions. With
    LastKV the last layer keeps T and every other layer its own previous chunk: T + (L - 1) C at a chunk boundary
    (T a multiple of C; the paper's count). Between boundaries a layer also holds its own K/V of the current, partial
    chunk; peak=True gives the bound T + 2 (L - 1) C."""
    c = config(arch)
    d = c.D // c.n
    width = 2 * c.D if arch.startswith("tpp") else c.n * (2 * d + c.rope_r)
    if not c.lastkv:
        return c.L * T * width
    return (T + (2 if peak else 1) * (c.L - 1) * min(c.chunk, T)) * width
