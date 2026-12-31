# WoWo

**没有 W<sub>o</sub>、每个位置只带一个小矩阵的 Transformer。** [English](README.md)

[LoomFormer](https://arxiv.org/abs/2611.30634)（Loom 注意力）在每个位置的残差向量 x 旁边加了一个小矩阵记忆 M。
每层用探针从 M 中读出查询、键和值，再用键把输出写入 M。WoWo 只保留 M：

- 层所处理的向量是对 M 的固定读出（学习得到、但不依赖输入的探针）；
- 每个注意力头把自己的输出原样、用自己的键写入 M，因此不需要输出投影 W<sub>o</sub>（“WoWo”即“w/o W<sub>o</sub>”）；
- 一个 FFN 读 M、写入 M，每一层都相同。

配合 [LastKV](https://github.com/Zefan-Cai/LastKV)，每层对较早的上下文都读最后一层的键和值。
在 Python 源代码的字节上，5060 万参数、训练 5000 步：

| | 每字节比特 | 8192 字节后的 K/V 缓存 | 秒 / 步（RTX 4090） |
|---|---:|---:|---:|
| Transformer++ | 0.6838 | 134.2M 个数 | 0.92 |
| Transformer++ + LastKV | 0.6785 | 24.1M | 1.10 |
| LoomFormer | 0.5752 | 151.0M | 1.28 |
| LoomFormer + LastKV | 0.5720 | 27.1M | 1.52 |
| **WoWo**（带 LastKV） | **0.5579** | 27.1M | 1.51 |

网页 [rongzhou.github.io/wowo](https://rongzhou.github.io/wowo/index_cn.html)（由 `site/` 生成）逐步解释这个想法并给出曲线。论文是 `paper/wowo.pdf`（英文），源文件在 `paper/`。
局限：只有一个规模、一个数据集、一个种子；计划 15,258 步只跑了 5000 步；同一运行的重跑之间相差可达 0.003 比特每字节，
更小的差别不能算确立。

## 目录

```
wowo/            模型
  tpp.py           Transformer++（基准）
  loom.py          LoomFormer，按其论文重新实现
  wowo.py          WoWo
  lastkv.py        层循环，带或不带 LastKV（三者共用）
  memory.py        矩阵 M 的读和写（LoomFormer 和 WoWo）
  common.py        RMSNorm、RoPE、SwiGLU、两种注意力
  kernels/         可选的 GPU Triton 内核（函数相同，更快）
  generate.py      逐字节生成，K/V 缓存只保留 LastKV 需要的部分
  data.py, evaluate.py
train.py         训练，与论文相同
prepare_data.py  构建语料（下载 codeparrot-clean，校验 SHA-256）
tests/           CPU 测试（与研究代码一致、LastKV、因果性、生成）和 GPU 测试（内核）
results/         运行记录（runs/）、逐窗口验证（windows/）、speed.json、decode.json；analyze.py、
                 figures.py、decode.py
site/            网页（由 build.py 生成）；media/ 里是两段视频
video/           98 秒的视频：wowo.html 按 data.js 逐帧绘制（data.py 从 results/ 生成 data.js），
                 capture.mjs 用 headless Chrome 和 ffmpeg 渲染：node video/capture.mjs video out.mp4
                 （中文版：PAGE='wowo.html?lang=cn'）
paper/           论文（build.py 准备其中的数字、表格和图）
```

每个模型都是若干层的堆叠，每层的形式是 `before`（注意力之前的一切）→ 注意力 → `after`（之后的一切），
所以 `tpp.py`、`loom.py`、`wowo.py` 三个文件可以对照阅读。

## 使用

Python 3.10+，PyTorch 2.5+（Triton 内核需要 CUDA GPU；没有时走 PyTorch 路径）。

```bash
pip install -e ".[data]"
```

```bash
python prepare_data.py
```

下载约 1.1 GB，写出 `data/train.bin`（4.0 GB）和 `data/val.bin`（20 MB）；设置 `WOWO_DATA` 可放到别处。

```bash
python train.py --arch wowo --out runs/wowo
```

训练 WoWo 5000 步（RTX 4090 上 2.1 小时；`--arch` 可选 `tpp`、`tpp_lastkv`、`loom`、`loom_lastkv`、`wowo`；
Transformer++ 的运行用了 `--micro_B 4`，它只影响显存，不影响结果）。Ctrl-C 会写检查点，再运行同一命令即可继续。

```python
import torch, wowo
model = wowo.build("wowo")                      # 50,580,712 个参数
logits = model(torch.randint(0, 256, (1, 8192)))
print(wowo.kv_cache("wowo", 8192))              # 27131904 个数

from wowo.generate import Decoder                # 逐字节生成
dec = Decoder(model.eval(), max_T=8192)
next_logits = dec.step(torch.tensor([ord("d")]))
```

```bash
pytest
```

没有 CUDA 时跳过 GPU 测试。`python results/decode.py` 在 GPU 上实测解码器的 K/V 缓存和每步时间（`results/decode.json`）。

```bash
python results/analyze.py && python results/figures.py && python site/build.py && python paper/build.py
```

从运行记录重新生成表格、图、网页和论文。`paper/build.py` 用无头 Chrome 或 Chromium 转换图，
用 [tectonic](https://tectonic-typesetting.github.io) 生成 PDF。

## 引用

```bibtex
@misc{zhou2026wowo,
  title  = {WoWo: a Transformer without W_o, whose only state is a small matrix per position},
  author = {Zhou, Rong},
  year   = {2026}
}
```

LoomFormer：Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan，*Rewirable Circuits in Transformers with Loom Attention*，
arXiv:2611.30634。LastKV：Zefan Cai 等，*Last Layer Key-Value Cache is All You Need*。

## 联系

这里的全部实验都在一块 RTX 4090 上完成。如果您愿意提供 GPU 资源支持进一步的研究（更长的训练、更大的模型、更多的种子），
或者有相关的工作机会，不胜感激，欢迎来信：rongzhou2025@gmail.com。

MIT 许可。Rong Zhou，rongzhou2025@gmail.com。
