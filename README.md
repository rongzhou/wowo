# WoWo

**A Transformer without W<sub>o</sub>, whose only state is a small matrix per position.** [中文](README_cn.md)

[LoomFormer](https://arxiv.org/abs/2611.30634) (Loom attention) gives every position a small matrix memory M next to its
residual vector x. Layers read their queries, keys and values out of M with probes and write their outputs into M
with keys. WoWo keeps only M:

- the vector a layer works on is a fixed read of M (learned probes that do not depend on the input);
- each attention head writes its output into M as it is, with its own key, so the output projection W<sub>o</sub>
  is not needed ("WoWo" is "w/o W<sub>o</sub>");
- one FFN reads M and writes into M, and every layer is the same.

With [LastKV](https://github.com/Zefan-Cai/LastKV), every layer reads the last layer's keys and values for older
context. On bytes of Python source code, at 50.6M parameters and 5000 training steps:

| | bits per byte | K/V cache after 8192 bytes | s / step (RTX 4090) |
|---|---:|---:|---:|
| Transformer++ | 0.6838 | 134.2M numbers | 0.92 |
| Transformer++ + LastKV | 0.6785 | 24.1M | 1.10 |
| LoomFormer | 0.5752 | 151.0M | 1.28 |
| LoomFormer + LastKV | 0.5720 | 27.1M | 1.52 |
| **WoWo** (with LastKV) | **0.5579** | 27.1M | 1.51 |

The page [rongzhou.github.io/wowo](https://rongzhou.github.io/wowo/) (built from `site/`) explains the idea step
by step and shows the curves. The paper is `paper/wowo.pdf`,
with its source in `paper/`. Limits: one size, one data set and one seed; 5000 of 15,258 scheduled steps; repeats of
the same run differ by up to 0.003 bits per byte, so smaller differences are not established.

## Layout

```
wowo/            the models
  tpp.py           Transformer++ (the baseline)
  loom.py          LoomFormer, reimplemented from its paper
  wowo.py          WoWo
  lastkv.py        the layer loop, with or without LastKV (shared by all three)
  memory.py        reading and writing the matrix M (LoomFormer and WoWo)
  common.py        RMSNorm, RoPE, SwiGLU, the two attentions
  kernels/         optional Triton kernels for the GPU (the same functions, faster)
  generate.py      generation byte by byte, with the K/V cache LastKV allows
  data.py, evaluate.py
train.py         training, as in the paper
prepare_data.py  builds the corpus (downloads codeparrot-clean, checks SHA-256)
tests/           CPU tests (equality with the research code, LastKV, causality, generation) and GPU tests (kernels)
results/         run records (runs/), per-window validation (windows/), speed.json, decode.json; analyze.py,
                 figures.py, decode.py
site/            the web page (build.py builds it); media/ holds the two videos
video/           the 98-second video: wowo.html draws each frame from data.js (data.py writes it from results/),
                 capture.mjs renders it with headless Chrome and ffmpeg: node video/capture.mjs video out.mp4
                 (Chinese: PAGE='wowo.html?lang=cn')
paper/           the paper (build.py prepares its numbers, tables and figures)
```

Each model is a stack of layers of the form `before` (everything up to the attention) → attention →
`after` (everything after it), so the three files `tpp.py`, `loom.py` and `wowo.py` can be read side by side.

## Use

Python 3.10+, PyTorch 2.5+ (the Triton kernels need a CUDA GPU; without them the PyTorch path is used).

```bash
pip install -e ".[data]"
```

```bash
python prepare_data.py
```

Downloads about 1.1 GB and writes `data/train.bin` (4.0 GB) and `data/val.bin` (20 MB); set `WOWO_DATA` to put
them elsewhere.

```bash
python train.py --arch wowo --out runs/wowo
```

Trains WoWo for 5000 steps (2.1 h on an RTX 4090; `--arch` is one of `tpp`, `tpp_lastkv`, `loom`,
`loom_lastkv`, `wowo`; the Transformer++ runs used `--micro_B 4`, which changes memory, not results). Ctrl-C
writes a checkpoint; the same command resumes.

```python
import torch, wowo
model = wowo.build("wowo")                      # 50,580,712 parameters
logits = model(torch.randint(0, 256, (1, 8192)))
print(wowo.kv_cache("wowo", 8192))              # 27131904 numbers

from wowo.generate import Decoder                # one byte at a time
dec = Decoder(model.eval(), max_T=8192)
next_logits = dec.step(torch.tensor([ord("d")]))
```

```bash
pytest
```

The GPU tests are skipped without CUDA. `python results/decode.py` measures the decoder's K/V cache and step time
on the GPU (`results/decode.json`).

```bash
python results/analyze.py && python results/figures.py && python site/build.py && python paper/build.py
```

Rebuilds the tables, the figures, the page and the paper from the run records. `paper/build.py` uses headless
Chrome or Chromium for the figures, and [tectonic](https://tectonic-typesetting.github.io) for the PDF.

## Cite

```bibtex
@misc{zhou2026wowo,
  title  = {WoWo: a Transformer without W_o, whose only state is a small matrix per position},
  author = {Zhou, Rong},
  year   = {2026}
}
```

LoomFormer: Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan, *Rewirable Circuits in Transformers with Loom Attention*,
arXiv:2611.30634. LastKV: Zefan Cai et al., *Last Layer Key-Value Cache is All You Need*.

## Contact

All of this ran on one RTX 4090. If you can offer GPU resources to take it further (longer training, larger models,
more seeds), or know of a related research position, I would be very grateful to hear from you:
rongzhou2025@gmail.com.

MIT license. Rong Zhou, rongzhou2025@gmail.com.
