"""Builds the web page (index.html in English, index_cn.html in Chinese) from the results and the figures.

  python results/analyze.py && python results/figures.py && python site/build.py

Every number on the page is read from results/summary.json; the charts are the SVGs of site/figures, inlined so
that they follow the page's light / dark theme and show their hover tips. The page needs no network.
"""
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "results"))
import analyze  # noqa: E402

REPO = "https://github.com/rongzhou/wowo"
S = json.loads((ROOT / "results" / "summary.json").read_text())
M = S["main"]
P = {(p["a"], p["b"], p["step"]): p for p in S["paired"]}
ORDER = ["tpp", "tpp_lastkv", "loom", "loom_lastkv", "wowo"]


def fig(name, lang="en"):
    p = HERE / "figures" / (f"{name}_cn.svg" if lang == "cn" and (HERE / "figures" / f"{name}_cn.svg").exists()
                             else f"{name}.svg")
    return p.read_text()


def f4(x):
    return f"{x:.4f}"


def signed(x, k=4):
    return f"{x:+.{k}f}".replace("-", "−")


def ci(p):
    return f"{signed(p['mean'])} [{signed(p['lo'])}, {signed(p['hi'])}]"


def millions(n):
    return f"{n / 1e6:.1f}M"


DEC_MB = json.loads((ROOT / "results" / "decode.json").read_text())["cache_mb"]
N = dict(
    wowo=f4(M["wowo"]["bpb"]), tpp=f4(M["tpp"]["bpb"]), lkv=f4(M["loom_lastkv"]["bpb"]), loom=f4(M["loom"]["bpb"]),
    tpp_lkv=f4(M["tpp_lastkv"]["bpb"]),
    kv_tpp=millions(M["tpp"]["kv_numbers"]), kv_wowo=millions(M["wowo"]["kv_numbers"]),
    kv_ratio=f"{M['tpp']['kv_numbers'] / M['wowo']['kv_numbers']:.1f}",
    kv_peak=millions(M["wowo"]["kv_numbers_peak"]),
    dec_short=f"{DEC_MB['tpp']['8192'] / DEC_MB['wowo']['8192']:.1f}",
    dec_long=f"{DEC_MB['tpp']['131072'] / DEC_MB['wowo']['131072']:.1f}",
    dec_short_less=f"{1 - DEC_MB['wowo']['8192'] / DEC_MB['tpp']['8192']:.0%}",
    dec_long_less=f"{1 - DEC_MB['wowo']['131072'] / DEC_MB['tpp']['131072']:.0%}",
    kv_less=f"{1 - M['wowo']['kv_numbers'] / M['tpp']['kv_numbers']:.0%}",
    params=f"{M['wowo']['params'] / 1e6:.2f}M", params_tpp=f"{M['tpp']['params'] / 1e6:.2f}M",
    d_lkv=ci(P[("wowo", "loom_lastkv", 5000)]), d_tpp=ci(P[("wowo", "tpp", 5000)]),
    d_lkv_mean=f'{-P[("wowo", "loom_lastkv", 5000)]["mean"]:.3f}', d_lkv_2000=f'{-P[("wowo", "loom_lastkv", 2000)]["mean"]:.3f}',
    win_lkv=P[("wowo", "loom_lastkv", 5000)]["windows_a_better"],
    aa_tpp=signed(P[("tpp_repeat", "tpp", 5000)]["mean"]), aa_tpp_2000=signed(S["repeats"]["tpp"]["step_2000"]["mean"]),
    aa_wowo=signed(P[("wowo_repeat", "wowo", 2000)]["mean"]),
    d_loom_lkv=signed(P[("loom_lastkv", "loom", 5000)]["mean"]), d_tpp_lkv=signed(P[("tpp_lastkv", "tpp", 5000)]["mean"]),
    d_onestream=signed(P[("wowo", "onestream", 5000)]["mean"]),
    t_tpp=f"{S['equal_time']['tpp']['seconds'] / 3600:.2f}",
    et_wowo=f4(S["equal_time"]["tpp"]["bpb"]["wowo"]), et_tpp=f4(S["equal_time"]["tpp"]["bpb"]["tpp"]),
    h_wowo=f"{M['wowo']['hours_5000']:.1f}", h_tpp=f"{M['tpp']['hours_5000']:.2f}",
    s_wowo=f"{M['wowo']['sec_per_step']:.2f}", s_tpp=f"{M['tpp']['sec_per_step']:.2f}",
    s_lkv=f"{M['loom_lastkv']['sec_per_step']:.2f}",
)

CODE = {
    "tpp": """# x [T, 512]: one vector per position
def layer(x):
    h = norm_1(x)
    q, k, v = W_q(h), W_k(h), W_v(h)  # 8 heads of 64
    o = attention(rope(q), rope(k), v)
    x = x + W_o(o.flatten())  # W_o mixes the heads
    x = x + ffn(norm_2(x))
    return x""",
    "loom": """# x [T, 512] and M [T, 16, 64]
def layer(x, M):
    h = norm_1(x)
    u = probes(h) @ mnorm(mshift(M))  # read M
    q, k, v, bypass = u.split(8)      # 4 x 8 reads
    o = bypass + attention([q, rope(W_qr(h))],
                           [k, rope(W_kr(h))], v)
    x = x + W_o(o.flatten())
    h2 = norm_2(x)
    x = x + ffn_x(h2)
    M = M + keys_a(h).T @ rmsnorm(o) \\
          + keys_f(h2).T @ ffn_m(h2)  # write M
    return x, M""",
    "wowo": """# M [T, 24, 64] only
def layer(M):
    h = norm_1(S_in.T @ M)  # x: a fixed read of M
    u = probes(h) @ mnorm(mshift(M))  # read M
    q, k, v, bypass = u.split(8)      # 4 x 8 reads
    o = bypass + attention([q, rope(W_qr(h))],
                           [k, rope(W_kr(h))], v)
    M = M + keys_a(h).T @ o  # each head writes its
                             # 64 numbers: no W_o
    h2 = norm_2(S_mid.T @ M)
    M = M + keys_f(h2).T @ ffn(h2).view(8, 64)
    return M""",
}

ROWS = {"tpp": ("Transformer++", "tpp.py"), "tpp_lastkv": ("Transformer++ + LastKV", "tpp.py"),
        "loom": ("LoomFormer", "loom.py"), "loom_lastkv": ("LoomFormer + LastKV", "loom.py"),
        "wowo": ("WoWo", "wowo.py")}


def results_table(lang):
    h = {"en": ["", "parameters", "bits per byte", "first chunk", "K/V cache, 8192 bytes", "s / step",
                "5000 steps"],
         "cn": ["", "参数量", "每字节比特", "第一块", "8192 字节后的 K/V 缓存", "秒 / 步", "5000 步"]}[lang]
    rows = []
    for a in ORDER:
        m = M[a]
        cls = ' class="ours"' if a == "wowo" else ""
        rows.append(f"<tr{cls}><th scope=row>{ROWS[a][0]}</th><td>{m['params']:,}</td><td>{m['bpb']:.4f}</td>"
                    f"<td>{m['first_chunk']:.4f}</td><td>{millions(m['kv_numbers'])}</td>"
                    f"<td>{m['sec_per_step']:.2f}</td><td>{m['hours_5000']:.2f} h</td></tr>")
    head = "".join(f"<th scope=col>{x}</th>" for x in h)
    return f'<div class=scroll><table class=results><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def variants_table(lang):
    names = {
        "onestream": ("x kept as 8 extra rows of M, no W_o, initialized to equal LoomFormer (WoWo's predecessor)",
                      "x 作为 M 的 8 个附加行，没有 W_o，初始化为与 LoomFormer 相等（WoWo 的前身）"),
        "onestream_wo": ("the same with W_o kept", "同上，但保留 W_o"),
        "wowo_port_keys": ("read probes built like the write keys (static + dynamic)", "读探针改成写键的形式（静态 + 动态）"),
        "wowo_merged_keys": ("one key per writer (static and dynamic merged)", "每个写者一个键（静态与动态合并）"),
        "wowo_partial_rotary": ("RoPE inside the content reads, no RoPE tails (11% less K/V)",
                                "把 RoPE 放进内容读出，去掉 RoPE 尾（K/V 少 11%）"),
        "wowo_sliding": ("LastKV's sliding_1c chunk rule instead of the blend", "用 LastKV 的 sliding_1c 块规则代替混合"),
    }
    h = {"en": ["variant of WoWo", "step", "variant − WoWo (bits per byte)"],
         "cn": ["WoWo 的变体", "步数", "变体 − WoWo（每字节比特）"]}[lang]
    rows = []
    for k, v in S["variants"].items():
        rows.append(f"<tr><td>{names[k][0 if lang == 'en' else 1]}</td><td>{v['step']:,}</td>"
                    f"<td>{signed(v['diff'])}</td></tr>")
    head = "".join(f"<th scope=col>{x}</th>" for x in h)
    return f'<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


DEC = json.loads((ROOT / "results" / "decode.json").read_text())  # results/decode.py


def decode_table(lang):
    """The K/V cache the released decoder allocates, and the time of one step (results/decode.json)."""
    mb, ms = DEC["cache_mb"], DEC["step_ms"]
    h = {"en": ["", "K/V, 8192 bytes", "32768", "131072", "ms / step, batch 1", "batch 16"],
         "cn": ["", "K/V，8192 字节", "32768", "131072", "毫秒 / 步，批 1", "批 16"]}[lang]
    rows = []
    for a in ORDER:
        cls = ' class="ours"' if a == "wowo" else ""
        rows.append(f"<tr{cls}><th scope=row>{ROWS[a][0]}</th>"
                    + "".join(f"<td>{mb[a][T]:,.1f} MB</td>" for T in ("8192", "32768", "131072"))
                    + "".join(f"<td>{ms[a][B]:.1f}</td>" for B in ("1", "16")) + "</tr>")
    head = "".join(f"<th scope=col>{x}</th>" for x in h)
    return (f'<div class=scroll><table class=results><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody>'
            '</table></div>')


def curve_table(lang):
    """The table view of the validation curves (every 500 steps)."""
    runs = {a: dict(analyze.eval_curve(a)) for a in ORDER}
    steps = [s for s in range(500, 5001, 500)]
    head = "<th scope=col>" + ("step" if lang == "en" else "步数") + "</th>" + "".join(
        f"<th scope=col>{ROWS[a][0]}</th>" for a in ORDER)
    body = "".join("<tr><th scope=row>" + f"{s:,}" + "</th>" + "".join(f"<td>{runs[a][s]:.4f}</td>" for a in ORDER)
                   + "</tr>" for s in steps)
    summary = "Table of the curves (64 windows)" if lang == "en" else "曲线数据表（64 个窗口）"
    return (f"<details><summary>{summary}</summary><div class=scroll><table><thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table></div></details>")


def code_compare(lang):
    t = {"en": ("Transformer++", "LoomFormer", "WoWo"), "cn": ("Transformer++", "LoomFormer", "WoWo")}[lang]
    cols = []
    for k, name in zip(("tpp", "loom", "wowo"), t):
        cols.append(f'<figure class=code><figcaption>{name} <a href="{REPO}/blob/main/wowo/{ROWS[k][1]}">'
                    f'wowo/{ROWS[k][1]}</a></figcaption><pre><code>{html.escape(CODE[k])}</code></pre></figure>')
    return '<div class=codes>' + "".join(cols) + "</div>"


EN = """
<header>
  <p class=kicker>Byte-level language modeling · 50M parameters</p>
  <h1>WoWo: a Transformer without W<sub>o</sub>, whose only state is a small matrix per position</h1>
  <p class=byline>Rong Zhou · December 2026</p>
  <nav class=links><a href="wowo.pdf">Paper (PDF)</a><a href="{REPO}">Code</a><a href="index_cn.html" lang=zh>中文</a></nav>
</header>

<section class=tiles aria-label="Main results">
  <div class=tile><p class=label>Validation bits per byte, step 5000</p><p class=value>{wowo}</p>
    <p class=delta>Transformer++ {tpp} · LoomFormer + LastKV {lkv}</p></div>
  <div class=tile><p class=label>K/V cache after 8192 bytes</p><p class=value>{kv_ratio}× smaller</p>
    <p class=delta>{kv_wowo} numbers against {kv_tpp}</p></div>
  <div class=tile><p class=label>At the Transformer++'s full training time ({t_tpp} h)</p><p class=value>{et_wowo}</p>
    <p class=delta>Transformer++ {et_tpp}</p></div>
</section>

<figure class=video>
  <video controls playsinline preload=none poster="media/wowo_en.jpg" src="media/wowo_en.mp4"
    aria-label="WoWo explained in 98 seconds"></video>
  <p class=caption>WoWo in 98 seconds, without sound. Every number in it comes from the results below.
  <a href="media/wowo_en.mp4" download>MP4</a> · <a href="media/wowo_cn.mp4" download>中文版</a></p>
</figure>

<section>
<h2>In one paragraph</h2>
<p>A Transformer carries one vector per position from layer to layer. <a href="#ref-loom">LoomFormer</a> adds a second
state: a small matrix per position that every layer reads with <em>probes</em> and writes with <em>keys</em>, and
from which the attention takes its queries, keys and values. WoWo keeps only the matrix. The vector a layer works on
becomes a fixed read of the matrix, and each attention head writes its output into the matrix as it is, with its own
key, so the output projection W<sub>o</sub> is not needed ("WoWo" is "w/o W<sub>o</sub>"). Every layer is the same.
With <a href="#ref-lastkv">LastKV</a>, which keeps old K/V only from the last layer, WoWo trained on Python source
code reaches {wowo} bits per byte at 5000 steps against {tpp} for a Transformer++ with the same number of
parameters, while keeping {kv_ratio}× fewer K/V numbers.</p>
</section>

<section>
<h2>The idea, step by step</h2>
<h3>1. What a layer carries</h3>
<p>In a Transformer++ (the usual modern Transformer: RMSNorm, rotary positions, a SwiGLU feed-forward block) each
position carries a vector x of 512 numbers, the <em>residual stream</em>. A layer reads x, lets the position look at
earlier positions (attention), and adds what it found back into x. The attention has 8 heads, each producing 64
numbers; the output projection W<sub>o</sub>, a 512 × 512 matrix, mixes them into one 512-vector that is added to x.
Then the feed-forward block (FFN) reads x and adds its output.</p>
<h3>2. LoomFormer: a small matrix next to the vector</h3>
<p>LoomFormer gives every position a second state, a matrix M of 16 rows of 64 numbers. Two operations work on it:</p>
<ul>
  <li><strong>Read with a probe.</strong> A probe is one weight per row; the read is the weighted sum of the rows,
  64 numbers. A layer computes probes from x and reads its attention's queries, keys and values out of M.</li>
  <li><strong>Write with a key.</strong> A key is also one weight per row; writing 64 numbers c adds c to every row,
  scaled by that row's weight. Each attention head and each part of an extra FFN writes into M with its own key.</li>
</ul>
<p>LoomFormer keeps x as well, with W<sub>o</sub>, and a second FFN that only writes into M.</p>
<h3>3. WoWo: only the matrix</h3>
<p>If everything can be read from M and written into M, x does not need to be a state of its own. WoWo makes
M 24 rows of 64 and keeps nothing else:</p>
<ul>
  <li>The vector a layer works on is a fixed read of M: 8 learned probes that do not depend on the input (static
  probes) read 8 × 64 = 512 numbers.</li>
  <li>Head j's output, 64 numbers, is written into M with key j. Where the heads' results land is decided by the
  keys, so the job W<sub>o</sub> did (placing each head's result where later readers find it) is done by the
  write. There is no W<sub>o</sub>; its 262,144 weights go to a wider FFN, keeping the total equal to the
  Transformer++'s.</li>
  <li>One FFN reads another fixed read of M and writes its 512 outputs as 8 contents of 64.</li>
  <li>Every key is a learned static part plus a part computed from the input; every layer is identical, the last
  one included.</li>
</ul>
{layers}
<p class=caption>One layer of each architecture. Orange: the vector x; blue: the matrix M. Solid arrows read,
dashed arrows write (add). In WoWo nothing but M passes from layer to layer.</p>

<h3>4. LastKV: keep old K/V from one layer only</h3>
<p>To generate text, a Transformer keeps every layer's keys and values (K/V) of every earlier position: the
<em>K/V cache</em>, usually the largest memory cost of long contexts. LastKV cuts the sequence into chunks (here
1024 bytes). Within the current chunk and the one before it each layer uses its own K/V; for older chunks every layer
uses the last layer's. In the chunk before the current one a layer mixes its own K/V with the last layer's, with a
learned weight α per head. Only the last layer then needs to keep K/V for the whole context.</p>
{lastkv}
<p class=caption>What is kept for 16 layers (5 chunks shown).</p>
<p>After 8192 bytes, 16 layers keep 16 × 8192 positions of K/V without LastKV and 8192 + 15 × 1024 with it, 5.6×
fewer. WoWo's K/V per position and layer is 1152 numbers (8 heads; keys of 64 content numbers plus a 16-number
rotary part, values of 64), slightly wider than the Transformer++'s 1024, so its cache is {kv_ratio}× smaller
than the Transformer++'s: {kv_wowo} numbers against {kv_tpp}. (Just before a chunk boundary every layer holds two
full chunks, so the cache peaks at {kv_peak}.)</p>
<h3>The same rule from another side</h3>
<p>The author arrived at nearly the same rule independently, shortly before LastKV was released (December 2026), in
a study of LoomFormer whose notes and runs are dated 29 November 2026. LastKV starts from memory: keep one layer's
K/V for old context. The starting point there was information: to predict the next byte, a position may need
everything already worked out about earlier bytes, including what their higher layers concluded. In a Transformer,
layer 5 sees earlier positions only as layer 5 saw them, never what layer 15 made of them. Letting every layer read
the finished state of earlier chunks, and its own K/V only within the current chunk, gives LastKV's rule. The extreme
version runs the layers on a slant (layer 5 of one chunk together with layer 6 of the chunk before it), so that every
earlier chunk is read at the highest layer already finished. It uses everything available at each moment, but took
about 1.4× LoomFormer's training time, and at that scale neither version clearly improved the loss. Reading the top layer's
K/V from every layer goes back at least to <a href="#ref-lckv">LCKV</a>, and reading earlier positions' higher
layers to the <a href="#ref-feedback">Feedback Transformer</a>. Seen from the two sides, saving K/V and using what
higher layers computed are the same rule.</p>
</section>

<section>
<h2>The three layers in code</h2>
<p>Sketches of one layer, shortened from the implementations linked above each (the shapes are per position:
T positions, 512 = 8 heads × 64). In LoomFormer and WoWo the attention looks only at earlier positions and the position's
own value comes in through the bypass, a fourth read of M.</p>
{code}
</section>

<section>
<h2>Results</h2>
<p>All five models have 50.6M parameters (16 layers, width 512, 8 heads) and were trained the same way: next-byte
prediction on Python source code (codeparrot-clean, about 4 GB of bytes), windows of 8192 bytes, 131,072 bytes per
step, the same seed and the same batches, AdamW with learning rate 10<sup>−3</sup> and a cosine schedule over 15,258
steps, stopped at step 5000 (655M bytes). Validation is on 512 fixed windows of held-out files; bits per byte is
the cross-entropy in bits per predicted byte.</p>
{table}
<p class=caption>Validation bits per byte at step 5000 (512 windows), on all bytes and on the first chunk (bytes
0–1023, where LastKV's rule does not apply yet). The K/V cache is counted in numbers. Seconds per step: one RTX 4090, this
repository's train.py.</p>
<figure>{curves_step}{curve_table}</figure>
<p class=caption>Validation bits per byte during training (the first 64 of the 512 windows, every 250 steps).</p>
<figure>{curves_time}</figure>
<p class=caption>The same curves against training time. WoWo takes 1.6× as long per step as the Transformer++
({s_wowo} s against {s_tpp} s) and as fast as LoomFormer + LastKV ({s_lkv} s); at the time the Transformer++ needs for
5000 steps WoWo has made 3000 and is ahead by 0.10 bits per byte.</p>
<figure>{kv}</figure>
<p class=caption>Quality against the size of the K/V cache.</p>

<h3>How sure are these differences?</h3>
<p>Paired over the 512 validation windows (mean and 95% bootstrap interval): WoWo − LoomFormer + LastKV {d_lkv}, better on
{win_lkv} of 512 windows; WoWo − Transformer++ {d_tpp}. The interval only says how the difference varies over
windows. Training noise is larger: a repeat of the Transformer++ run with the same seed and batches, differing
only by non-deterministic GPU arithmetic, ends {aa_tpp} away (and was {aa_tpp_2000} away at step 2000); a repeat of
WoWo was {aa_wowo} away at step 2000. Differences of a few thousandths are therefore not established:
LastKV against no LastKV ({d_loom_lkv} on LoomFormer, {d_tpp_lkv} on the Transformer++) means LastKV costs nothing here,
not that it helps. WoWo's lead over LoomFormer + LastKV is five times the repeat's distance.</p>

<h3>At inference</h3>
<p><code>wowo/generate.py</code> generates one byte at a time and keeps only what LastKV needs: the last layer's K/V
of every position, and in every other layer its own K/V of the current and the previous chunk (the previous one
already blended). Its output equals the whole-window model's. Below, the cache it allocates for one sequence in
bf16 (measured on the GPU, with room for LastKV's peak just before a chunk boundary) and the time of one step.</p>
{decode}
<p class=caption>The models were trained on 8192-byte windows, so the longer contexts measure memory, not quality.
WoWo's cache is {dec_short}× smaller than the Transformer++'s at 8192 bytes and {dec_long}× at 131072. The decoder
is plain PyTorch and limited by the number of small GPU operations, not by the cache (batch 16 takes about as long
as batch 1), so WoWo's slower step reflects its many small operations per layer; a fused decoder would merge them.</p>
</section>

<section>
<h2>What did not help</h2>
<p>Variants of WoWo, each changing one thing (validation on 64 windows, against WoWo at the same step; positive is
worse). The runs stopped at step 2000 were stopped because they were clearly behind or offered nothing. These
variants exist only in the research code, not in this repository.</p>
{variants}
<p>WoWo's predecessor, which kept x as 8 extra rows of M and was initialized to equal LoomFormer, ends {d_onestream}
from WoWo (WoWo is behind by about the distance between two repeats): the same quality with more parts. Keeping
W<sub>o</sub> in it was clearly worse. LastKV's other chunk rule, sliding_1c, helps the first 32 bytes of a chunk
and costs about 0.002 bits per byte everywhere else:</p>
<figure>{chunk}</figure>
<p class=caption>sliding_1c − blend by position in the chunk, chunks 1–7 of every window, step 2000 (512 windows;
bars: ±2 standard errors over windows).</p>
</section>

<section>
<h2>Limits</h2>
<ul>
  <li>One size (50M parameters), one data set (Python code, bytes), one seed. The repeats measure GPU
  non-determinism, not seed variance.</li>
  <li>5000 of 15,258 scheduled steps: the learning rate is still at 78% of its peak, and nothing was annealed.
  WoWo's lead over LoomFormer + LastKV shrinks during training (from {d_lkv_2000} bits per byte at step 2000 to
  {d_lkv_mean} at step 5000, 512 windows).</li>
  <li>WoWo takes 1.6× as long per step as the Transformer++ in this implementation (Triton kernels for the reads
  and writes of M); at equal time it is still ahead.</li>
  <li>The K/V cache was measured in this repository's reference decoder, not in a generation server, and that
  decoder's speed is not tuned; the training-time memory is in results/speed.json.</li>
  <li>No hyperparameters were tuned for any of the models; LoomFormer's settings were kept.</li>
</ul>
</section>

<section>
<h2>Reproduce</h2>
<pre><code>pip install -e .[data]
# download codeparrot-clean (about 1.1 GB) and check the SHA-256 of the result
python prepare_data.py
# WoWo: 5000 steps, {h_wowo} h on an RTX 4090
python train.py --arch wowo --out runs/wowo
# the Transformer++ baseline: {h_tpp} h
python train.py --arch tpp --micro_B 4 --out runs/tpp
# the tables, figures and this page
python results/analyze.py
python results/figures.py
python site/build.py</code></pre>
<p>The run records of every model on this page are in results/runs; the tests (tests/) check that the five
architectures give the same logits and gradients as the research code that trained these runs, that LastKV
changes only what it should, and that the Triton kernels match the PyTorch reference. Loaded into this code, the
step-5000 checkpoints give the logged validation numbers to within 0.00002 bits per byte.</p>
</section>

<section>
<h2>References</h2>
<ol class=refs>
  <li id=ref-loom>Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan. <em>Rewirable Circuits in Transformers with Loom
  Attention</em> (LoomFormer). arXiv:2611.30634, 2026.</li>
  <li id=ref-lastkv>Zefan Cai et al. <em>Last Layer Key-Value Cache is All You Need</em> (LastKV). 2026.
  <a href="https://github.com/Zefan-Cai/LastKV">github.com/Zefan-Cai/LastKV</a></li>
  <li id=ref-lckv>Haoyi Wu, Kewei Tu. <em>Layer-Condensed KV Cache for Efficient Inference of Large Language
  Models</em> (LCKV). ACL 2024. <a href="https://arxiv.org/abs/2405.10637">arXiv:2405.10637</a></li>
  <li id=ref-feedback>Angela Fan, Thibaut Lavril, Edouard Grave, Armand Joulin, Sainbayar Sukhbaatar.
  <em>Addressing Some Limitations of Transformers with Feedback Memory</em>. 2020.
  <a href="https://arxiv.org/abs/2002.09402">arXiv:2002.09402</a></li>
</ol>
<pre class=bib><code>@misc{{zhou2026wowo,
  title  = {{WoWo: a Transformer without W_o, whose only state is a small matrix per position}},
  author = {{Zhou, Rong}},
  year   = {{2026}},
  url    = {{{REPO}}}
}}</code></pre>
</section>
<section>
<h2>Get in touch</h2>
<p>All of this ran on one RTX 4090. If you can offer GPU resources to take it further (longer training, larger
models, more seeds), or know of a related research position, I would be very grateful to hear from you:
<a href="mailto:rongzhou2025@gmail.com">rongzhou2025@gmail.com</a>.</p>
</section>
<footer><p>Rong Zhou · <a href="mailto:rongzhou2025@gmail.com">rongzhou2025@gmail.com</a> · code under the MIT
license</p></footer>
"""

CN = """
<header>
  <p class=kicker>字节级语言建模 · 5000 万参数</p>
  <h1>WoWo：没有 W<sub>o</sub>、每个位置只带一个小矩阵的 Transformer</h1>
  <p class=byline>Rong Zhou · 2026 年 12 月</p>
  <nav class=links><a href="wowo.pdf">论文（PDF，英文）</a><a href="{REPO}">代码</a><a href="index.html" lang=en>English</a></nav>
</header>

<section class=tiles aria-label="主要结果">
  <div class=tile><p class=label>第 5000 步的验证每字节比特</p><p class=value>{wowo}</p>
    <p class=delta>Transformer++ {tpp} · LoomFormer + LastKV {lkv}</p></div>
  <div class=tile><p class=label>8192 字节后的 K/V 缓存</p><p class=value>少 {kv_less}</p>
    <p class=delta>{kv_wowo} 个数，对 {kv_tpp}</p></div>
  <div class=tile><p class=label>在 Transformer++ 训练完的时间点（{t_tpp} 小时）</p><p class=value>{et_wowo}</p>
    <p class=delta>Transformer++ {et_tpp}</p></div>
</section>

<figure class=video>
  <video controls playsinline preload=none poster="media/wowo_cn.jpg" src="media/wowo_cn.mp4"
    aria-label="98 秒讲清 WoWo"></video>
  <p class=caption>98 秒讲清 WoWo（无声）。视频里的数字都来自下面的结果。
  <a href="media/wowo_cn.mp4" download>MP4</a> · <a href="media/wowo_en.mp4" download>English</a></p>
</figure>

<section>
<h2>一段话说明</h2>
<p>Transformer 在层与层之间为每个位置传递一个向量。<a href="#ref-loom">LoomFormer</a> 增加了第二种状态：每个位置一个小矩阵，
每层用<em>探针</em>读它、用<em>键</em>写它，注意力的查询、键和值都从这个矩阵里读出。WoWo 只保留这个矩阵：
层所处理的向量变成对矩阵的一次固定读出；每个注意力头把自己的输出原样、用自己的键写进矩阵，
因此不再需要输出投影 W<sub>o</sub>（“WoWo”即“w/o W<sub>o</sub>”，没有 W<sub>o</sub>）。每一层完全相同。
配合只保留最后一层旧 K/V 的 <a href="#ref-lastkv">LastKV</a>，WoWo 在 Python 源代码上训练 5000 步达到每字节 {wowo} 比特，
参数量相同的 Transformer++ 是 {tpp}，而 WoWo 保存的 K/V 数量少 {kv_less}。</p>
</section>

<section>
<h2>逐步说明</h2>
<h3>1. 层之间传递什么</h3>
<p>Transformer++（常用的现代 Transformer：RMSNorm、旋转位置编码、SwiGLU 前馈块）中每个位置带一个 512 维向量 x，
即<em>残差流</em>。每层读 x，让该位置查看更早的位置（注意力），再把得到的结果加回 x。注意力有 8 个头，每个头输出 64 个数；
输出投影 W<sub>o</sub>（512 × 512 的矩阵）把它们混合成一个 512 维向量加到 x 上。然后前馈块（FFN）读 x 并加上它的输出。</p>
<h3>2. LoomFormer：向量旁边再放一个小矩阵</h3>
<p>LoomFormer 给每个位置第二种状态：矩阵 M，16 行、每行 64 个数。对它有两种操作：</p>
<ul>
  <li><strong>用探针读。</strong>探针是每行一个权重；读出是各行的加权和，64 个数。每层由 x 算出探针，从 M 中读出注意力的查询、键和值。</li>
  <li><strong>用键写。</strong>键也是每行一个权重；写入 64 个数 c，就是把 c 按该行的权重加到每一行上。
  每个注意力头、以及另一个 FFN 的每一部分，都用自己的键写入 M。</li>
</ul>
<p>LoomFormer 同时保留 x 和 W<sub>o</sub>，还有第二个只写入 M 的 FFN。</p>
<h3>3. WoWo：只留矩阵</h3>
<p>如果所有东西都能从 M 读出、写入 M，x 就不必单独作为一种状态。WoWo 把 M 设为 24 行、每行 64 个数，此外什么也不保留：</p>
<ul>
  <li>层所处理的向量是对 M 的固定读出：8 个学习得到、但不依赖输入的探针（静态探针）读出 8 × 64 = 512 个数。</li>
  <li>第 j 个头的输出（64 个数）用第 j 个键写入 M。各头的结果落在哪里由键决定，所以 W<sub>o</sub> 原来的作用
  （把每个头的结果放到后面的读者能找到的地方）由写入完成。没有 W<sub>o</sub>；它的 262,144 个权重给了更宽的 FFN，
  使总参数量与 Transformer++ 相同。</li>
  <li>一个 FFN 读 M 的另一次固定读出，把 512 个输出作为 8 份 64 个数写入。</li>
  <li>每个键都是一个学习得到的静态部分加上一个由输入算出的部分；每一层都相同，包括最后一层。</li>
</ul>
{layers}
<p class=caption>三种架构的一层。橙色：向量 x；蓝色：矩阵 M。实线箭头是读，虚线箭头是写（加）。WoWo 中层与层之间只传递 M。</p>

<h3>4. LastKV：旧的 K/V 只保留一层</h3>
<p>生成文本时，Transformer 要保存每一层对每个更早位置的键和值（K/V），即 <em>K/V 缓存</em>，这通常是长上下文最大的内存开销。
LastKV 把序列切成块（这里是 1024 字节）。在当前块和前一块内，每层用自己的 K/V；更早的块，每层都用最后一层的 K/V。
在前一块中，每层把自己的 K/V 和最后一层的按每个头一个学习得到的权重 α 混合。这样只有最后一层需要保存整个上下文的 K/V。</p>
{lastkv}
<p class=caption>16 层时保存的内容（画出 5 块）。</p>
<p>8192 字节之后，16 层不用 LastKV 时保存 16 × 8192 个位置的 K/V，用 LastKV 时保存 8192 + 15 × 1024 个，少 82%。
WoWo 每个位置每层的 K/V 是 1152 个数（8 个头；键是 64 个内容数加 16 个旋转位置数，值是 64 个数），
比 Transformer++ 的 1024 略宽，所以它的缓存比 Transformer++ 少 {kv_less}：{kv_wowo} 个数，对 {kv_tpp}。
（在块边界之前，每层持有两个完整的块，所以缓存最多 {kv_peak}。）</p>
<h3>从另一边得到的同一规则</h3>
<p>作者在 LastKV 发布（2026 年 12 月）之前不久，独立得到了几乎相同的规则：那是一项 LoomFormer 研究，笔记和运行记录的日期是
2026 年 11 月 29 日。LastKV 的出发点是显存：旧的上下文只保留一层的 K/V。那里的出发点是信息：预测下一个字节，可能需要关于更早字节
已经算出的一切，包括它们的高层得出的结论。而在 Transformer 里，第 5 层看到的更早位置只是它们在第 5 层的样子，看不到第 15 层对它们的加工。
让每一层读更早各块加工完的状态、只在当前块内用本层的 K/V，就得到 LastKV 的规则。极端版本把各层斜着推进（一块的第 5 层与前一块的第 6 层同时算），
使每个更早的块都按已经算完的最高层读取。它在每一刻都用足了能用的信息，但训练时间约是 LoomFormer 的 1.4 倍；在那个规模上，两个版本都没有明显降低损失。
让每一层读顶层 K/V 至少可以追溯到 <a href="#ref-lckv">LCKV</a>，读更早位置的高层则可以追溯到
<a href="#ref-feedback">Feedback Transformer</a>。从这两边看，节省 K/V 和利用高层已算出的信息是同一条规则。</p>
</section>

<section>
<h2>三种层的代码</h2>
<p>一层的示意代码，由各自上方链接的实现缩写而来（形状按位置给出：T 个位置，512 = 8 个头 × 64）。
LoomFormer 和 WoWo 的注意力只看更早的位置，该位置自身的值通过旁路（对 M 的第四次读出）进入。</p>
{code}
</section>

<section>
<h2>结果</h2>
<p>五个模型都是 5060 万参数（16 层、宽 512、8 个头），训练方式相同：在 Python 源代码（codeparrot-clean，约 4 GB 字节）上
预测下一个字节，窗口 8192 字节，每步 131,072 字节，相同的种子和相同的批次，AdamW，学习率 10<sup>−3</sup>，
余弦调度共 15,258 步，在第 5000 步停止（6.55 亿字节）。验证在保留文件的 512 个固定窗口上进行；
每字节比特是每个被预测字节的交叉熵（以比特计）。</p>
{table}
<p class=caption>第 5000 步的验证每字节比特（512 个窗口），全部字节以及第一块（第 0–1023 字节，LastKV 的规则在这里还不起作用）。
K/V 缓存按数的个数计。每步秒数：一块 RTX 4090，本仓库的 train.py。</p>
<figure>{curves_step}{curve_table}</figure>
<p class=caption>训练过程中的验证每字节比特（512 个窗口中的前 64 个，每 250 步一次）。</p>
<figure>{curves_time}</figure>
<p class=caption>同样的曲线，横轴为训练时间。WoWo 每步的时间是 Transformer++ 的 1.6 倍（{s_wowo} 秒对 {s_tpp} 秒），
与 LoomFormer + LastKV 一样快（{s_lkv} 秒）；在 Transformer++ 跑完 5000 步的时间点，WoWo 跑了 3000 步，领先 0.10 比特每字节。</p>
<figure>{kv}</figure>
<p class=caption>质量与 K/V 缓存大小。</p>

<h3>这些差别有多可靠？</h3>
<p>在 512 个验证窗口上配对（均值与 95% bootstrap 区间）：WoWo − LoomFormer + LastKV {d_lkv}，在 512 个窗口中的 {win_lkv} 个上更好；
WoWo − Transformer++ {d_tpp}。这个区间只说明差别在不同窗口之间如何变化。训练本身的噪声更大：
用相同种子和批次重跑 Transformer++，只有 GPU 运算的不确定性不同，最终相差 {aa_tpp}（第 2000 步时相差 {aa_tpp_2000}）；
重跑 WoWo 在第 2000 步相差 {aa_wowo}。因此几千分之一的差别不能算确立：LastKV 与不用 LastKV 之差
（LoomFormer 上 {d_loom_lkv}，Transformer++ 上 {d_tpp_lkv}）说明 LastKV 在这里没有代价，而不是说它有帮助。
WoWo 对 LoomFormer + LastKV 的领先是重跑差距的五倍。</p>

<h3>推理时</h3>
<p><code>wowo/generate.py</code> 逐字节生成，只保留 LastKV 需要的部分：最后一层每个位置的 K/V，其他每层自己在当前块和上一块的
K/V（上一块已经混合好）。它的输出与整窗模型相同。下表是它为一条序列分配的 bf16 缓存（在 GPU 上实测，包含块边界前 LastKV 的峰值）
和生成一步的时间。</p>
{decode}
<p class=caption>模型只在 8192 字节的窗口上训练过，所以更长的上下文只衡量显存，不衡量质量。8192 字节时 WoWo 的缓存比
Transformer++ 少 {dec_short_less}，131072 字节时少 {dec_long_less}。这个解码器是普通 PyTorch，速度受限于 GPU 小操作的个数而不是缓存
（批 16 与批 1 几乎一样快），所以 WoWo 每步较慢反映的是它每层的小操作多；融合后的解码器可以把它们合并。</p>
</section>

<section>
<h2>没有帮助的改动</h2>
<p>WoWo 的变体，每个只改一处（在 64 个窗口上验证，与同一步的 WoWo 相比；正数表示更差）。在第 2000 步停下的，
是因为明显落后或没有收益。这些变体只在研究代码里，不在本仓库中。</p>
{variants}
<p>WoWo 的前身把 x 作为 M 的 8 个附加行、初始化为与 LoomFormer 相等，最终与 WoWo 相差 {d_onestream}（WoWo 落后的量与两次重跑之间的差距相当）：
质量相同，部件更多。在它上面保留 W<sub>o</sub> 明显更差。LastKV 的另一种块规则 sliding_1c 改善了每块的前 32 个字节，
在其余位置多花约 0.002 比特每字节：</p>
<figure>{chunk}</figure>
<p class=caption>sliding_1c − 混合，按块内位置，每个窗口的第 1–7 块，第 2000 步（512 个窗口；竖线：窗口间 ±2 个标准误）。</p>
</section>

<section>
<h2>局限</h2>
<ul>
  <li>只有一个规模（5000 万参数）、一个数据集（Python 代码，字节级）、一个种子。重跑测的是 GPU 的不确定性，不是种子的方差。</li>
  <li>计划 15,258 步只跑了 5000 步：学习率仍在峰值的 78%，没有退火。WoWo 对 LoomFormer + LastKV 的领先在训练中缩小
  （512 个窗口：第 2000 步 {d_lkv_2000}，第 5000 步 {d_lkv_mean} 比特每字节）。</li>
  <li>在本实现中（M 的读写用 Triton 内核）WoWo 每步的时间是 Transformer++ 的 1.6 倍；按相同时间比较仍然领先。</li>
  <li>K/V 缓存是在本仓库的参考解码器中实测的，不是在生成服务中，这个解码器的速度也没有调优；训练时的显存在 results/speed.json 中。</li>
  <li>所有模型都没有调超参数；LoomFormer 的设置保持不变。</li>
</ul>
</section>

<section>
<h2>复现</h2>
<pre><code>pip install -e .[data]
# 下载 codeparrot-clean（约 1.1 GB），校验结果的 SHA-256
python prepare_data.py
# WoWo：5000 步，RTX 4090 上 {h_wowo} 小时
python train.py --arch wowo --out runs/wowo
# Transformer++ 基准：{h_tpp} 小时
python train.py --arch tpp --micro_B 4 --out runs/tpp
# 表格、图和本页
python results/analyze.py
python results/figures.py
python site/build.py</code></pre>
<p>本页每个模型的运行记录在 results/runs 中；测试（tests/）检查五种架构的 logits 和梯度与训练这些运行的研究代码一致、
LastKV 只改变它应改变的部分、Triton 内核与 PyTorch 参考实现一致。第 5000 步的检查点载入本代码后，
验证结果与记录相差不超过 0.00002 比特每字节。</p>
</section>

<section>
<h2>参考文献</h2>
<ol class=refs>
  <li id=ref-loom>Da Xiao, Qingye Meng, Shengping Li, Xingyuan Yuan. <em>Rewirable Circuits in Transformers with Loom
  Attention</em>（LoomFormer）. arXiv:2611.30634, 2026.</li>
  <li id=ref-lastkv>Zefan Cai 等. <em>Last Layer Key-Value Cache is All You Need</em>（LastKV）. 2026.
  <a href="https://github.com/Zefan-Cai/LastKV">github.com/Zefan-Cai/LastKV</a></li>
  <li id=ref-lckv>Haoyi Wu, Kewei Tu. <em>Layer-Condensed KV Cache for Efficient Inference of Large Language
  Models</em>（LCKV）. ACL 2024. <a href="https://arxiv.org/abs/2405.10637">arXiv:2405.10637</a></li>
  <li id=ref-feedback>Angela Fan, Thibaut Lavril, Edouard Grave, Armand Joulin, Sainbayar Sukhbaatar.
  <em>Addressing Some Limitations of Transformers with Feedback Memory</em>. 2020.
  <a href="https://arxiv.org/abs/2002.09402">arXiv:2002.09402</a></li>
</ol>
<pre class=bib><code>@misc{{zhou2026wowo,
  title  = {{WoWo: a Transformer without W_o, whose only state is a small matrix per position}},
  author = {{Zhou, Rong}},
  year   = {{2026}},
  url    = {{{REPO}}}
}}</code></pre>
</section>
<section>
<h2>联系</h2>
<p>这里的全部实验都在一块 RTX 4090 上完成。如果您愿意提供 GPU 资源支持进一步的研究（更长的训练、更大的模型、更多的种子），
或者有相关的工作机会，不胜感激，欢迎来信：<a href="mailto:rongzhou2025@gmail.com">rongzhou2025@gmail.com</a>。</p>
</section>
<footer><p>Rong Zhou · <a href="mailto:rongzhou2025@gmail.com">rongzhou2025@gmail.com</a> · 代码采用 MIT 许可</p></footer>
"""

CSS = """
:root{color-scheme:light;--bg:#ffffff;--text:#191919;--text2:#666666;--rule:#e6e6e6;--panel:#f6f6f6;--accent:#1b64be;
--ours:#eef5fe}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;--bg:#191919;--text:#efefef;
--text2:#9c9c9c;--rule:#333333;--panel:#222222;--accent:#6aabf1;--ours:#1d2a3a}}
:root[data-theme=dark]{color-scheme:dark;--bg:#191919;--text:#efefef;--text2:#9c9c9c;--rule:#333333;--panel:#222222;
--accent:#6aabf1;--ours:#1d2a3a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:17px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,
"Noto Sans","PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:780px;margin:0 auto;padding:40px 20px 80px}
h1{font-size:2rem;line-height:1.25;margin:.2em 0 .4em;letter-spacing:-.01em}
h2{font-size:1.4rem;margin:2.2em 0 .6em;padding-top:.6em;border-top:1px solid var(--rule)}
h3{font-size:1.1rem;margin:1.6em 0 .4em}
a{color:var(--accent)}
.kicker{color:var(--text2);margin:0;font-size:.95rem}
.byline{color:var(--text2);margin:0}
.links{display:flex;gap:18px;margin-top:14px;flex-wrap:wrap}
.links a{font-weight:600;text-decoration:none;border:1px solid var(--rule);border-radius:6px;padding:4px 12px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:34px 0 10px}
@media (max-width:640px){.tiles{grid-template-columns:1fr}}
.tile{background:var(--panel);border-radius:8px;padding:14px 16px}
.tile p{margin:0}.tile .label{font-size:.85rem;color:var(--text2)}
.tile .value{font-size:1.7rem;font-weight:600;margin:4px 0}.tile .delta{font-size:.85rem;color:var(--text2)}
figure{margin:24px 0 6px}figure svg{width:100%;height:auto;display:block}
figure video{width:100%;height:auto;display:block;border-radius:8px;background:#000;aspect-ratio:16/9}
section>svg{width:100%;height:auto;display:block;margin:20px 0 6px}
.wide{width:min(1000px,100vw - 40px);position:relative;left:50%;transform:translateX(-50%)}
.caption{color:var(--text2);font-size:.9rem;margin-top:4px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:16px 0 4px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--rule);text-align:right}td{white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}
thead th{color:var(--text2);font-weight:600;vertical-align:bottom}
tr.ours{background:var(--ours)}tr.ours th{font-weight:700}
details{margin:8px 0}summary{cursor:pointer;color:var(--text2);font-size:.9rem}
pre{background:var(--panel);border-radius:8px;padding:12px 14px;overflow-x:auto;font-size:.8rem;line-height:1.5}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.codes{display:grid;grid-template-columns:1fr;gap:14px;margin:20px 0}
.codes figure{margin:0;display:flex;flex-direction:column}
.codes figcaption{font-weight:600;font-size:.9rem;margin-bottom:4px}
.codes figcaption a{font-weight:400;font-size:.8rem;margin-left:6px}
.codes pre{font-size:.8rem;margin:0;flex:1}
@media (min-width:1180px){.codes{grid-template-columns:repeat(3,1fr);width:1140px;position:relative;left:50%;
transform:translateX(-50%)}.codes pre{font-size:.7rem}}
.refs li{margin-bottom:8px}.bib{font-size:.75rem}
footer{margin-top:50px;color:var(--text2);font-size:.9rem;border-top:1px solid var(--rule)}
#tip{position:fixed;pointer-events:none;background:var(--bg);color:var(--text);border:1px solid var(--rule);
border-radius:6px;padding:6px 9px;font-size:.8rem;max-width:340px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;
z-index:10}
.theme{position:fixed;top:12px;right:12px;background:var(--panel);color:var(--text);border:1px solid var(--rule);
border-radius:6px;padding:4px 10px;font:inherit;font-size:.85rem;cursor:pointer}
"""

JS = """
const tip = document.getElementById('tip');
document.addEventListener('mousemove', e => {
  const t = e.target.closest('[data-tip]');
  if (!t) { tip.style.display = 'none'; return; }
  tip.textContent = t.getAttribute('data-tip');
  tip.style.display = 'block';
  const w = tip.offsetWidth, x = e.clientX + 14 + w > innerWidth ? e.clientX - w - 14 : e.clientX + 14;
  tip.style.left = x + 'px'; tip.style.top = (e.clientY + 14) + 'px';
});
const btn = document.querySelector('.theme'), root = document.documentElement;
const dark = () => root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
btn.addEventListener('click', () => { root.dataset.theme = dark() ? 'light' : 'dark'; });
"""


def page(lang):
    t = EN if lang == "en" else CN
    # the figures' ids (clip paths) must be unique within the page
    figs = dict(layers=f'<div class=wide>{fig("layers", lang)}</div>', lastkv=f'<div class=wide>{fig("lastkv", lang)}</div>',
                curves_step=fig("curves_step", lang), curves_time=fig("curves_time", lang), kv=fig("kv_vs_bpb", lang),
                chunk=fig("chunk_position", lang))
    body = t.format(REPO=REPO, table=results_table(lang), variants=variants_table(lang), code=code_compare(lang),
                    decode=decode_table(lang),
                    curve_table=curve_table(lang), **figs, **N)
    title = ("WoWo: a Transformer without W_o, whose only state is a small matrix per position" if lang == "en"
             else "WoWo：没有 W_o、每个位置只带一个小矩阵的 Transformer")
    desc = (f"WoWo reaches {N['wowo']} bits per byte against {N['tpp']} for a Transformer++ of the same size, with a "
            f"{N['kv_ratio']}x smaller K/V cache." if lang == "en" else
            f"WoWo 每字节 {N['wowo']} 比特，同规模 Transformer++ 为 {N['tpp']}，K/V 缓存少 {N['kv_less']}。")
    toggle = "Light / dark" if lang == "en" else "浅色 / 深色"
    return (f'<!DOCTYPE html>\n<html lang="{"en" if lang == "en" else "zh-CN"}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>'
            f'<meta name="description" content="{html.escape(desc)}"><style>{CSS}</style></head><body>'
            f'<button class=theme type=button>{toggle}</button><main>{body}</main><div id=tip role=tooltip></div>'
            f'<script>{JS}</script></body></html>\n')


def main():
    for lang, name in (("en", "index.html"), ("cn", "index_cn.html")):
        out = page(lang)
        assert not re.search(r"\{[a-z_]+\}", out.split("<style>")[0] + out.split("</style>")[1].split("<script>")[0]), \
            "unfilled placeholder"
        (HERE / name).write_text(out)
    pdf = ROOT / "paper" / "wowo.pdf"
    if pdf.exists():
        (HERE / "wowo.pdf").write_bytes(pdf.read_bytes())
    print("site written")


if __name__ == "__main__":
    main()
