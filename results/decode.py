"""Inference measurements (GPU): the K/V cache each architecture allocates for one sequence, measured (the
bytes requested from the CUDA allocator) and checked against the count, and the time of one generation step at
position 8192 - 128 (wowo/generate.py, eager PyTorch in bf16, no CUDA graphs: a reference decoder, not a tuned one). Paper sizes, random
weights (neither the memory nor the time depends on them); for the timing the cache is filled with zeros and the
position set directly, which changes no shape. Writes results/decode.json.

    python results/decode.py
"""
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import wowo  # noqa: E402
from wowo.generate import Decoder  # noqa: E402

ARCHS = ["tpp", "tpp_lastkv", "loom", "loom_lastkv", "wowo"]
CONTEXTS = [8192, 32768, 131072]
BATCHES = [1, 16]
T_TIME, WARM, STEPS = 8192, 16, 64


def main():
    dev = torch.device("cuda")
    out = {"method": __doc__.split("\n\n")[0].replace("\n", " "), "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "cache_mb": {}, "step_ms": {}}
    for arch in ARCHS:
        torch.manual_seed(0)
        m = wowo.build(arch).to(dev, torch.bfloat16).eval()
        out["cache_mb"][arch] = {}
        for T in CONTEXTS:
            torch.cuda.synchronize()
            req = lambda: torch.cuda.memory_stats()["requested_bytes.all.current"]
            before = req()
            dec = Decoder(m, max_T=T, batch=1)
            rope = sum(r.numel() * r.element_size() for r in dec.rope)  # the decoder's RoPE tables, not K/V
            measured = req() - before - rope
            assert 0 <= measured - dec.cache_bytes() <= 256, (arch, T, measured, dec.cache_bytes())  # + the blend a
            out["cache_mb"][arch][T] = round(dec.cache_bytes() / 2**20, 1)
            del dec
        out["step_ms"][arch] = {}
        for B in BATCHES:
            dec = Decoder(m, max_T=T_TIME, batch=B)
            dec.t = T_TIME - 128
            tok = torch.zeros(B, dtype=torch.long, device=dev)
            for _ in range(WARM):
                dec.step(tok)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(STEPS):
                dec.step(tok)
            torch.cuda.synchronize()
            out["step_ms"][arch][B] = round((time.perf_counter() - t0) / STEPS * 1e3, 2)
            del dec
        print(arch, out["cache_mb"][arch], out["step_ms"][arch], flush=True)
        del m
        torch.cuda.empty_cache()
    path = pathlib.Path(__file__).with_name("decode.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("written", path)


if __name__ == "__main__":
    main()
