"""The paper's and the web page's charts as SVG, from the run records (no plotting library needed).

  python results/figures.py        writes site/figures/*.svg (light and dark, hover tips) and paper/figures/*.svg
                                   (light, static; paper/Makefile turns them into PDF)

Colors: the five architectures take the first five slots of a validated categorical palette, in a fixed order
(adjacent pairs pass the colorblind-separation checks); text is never in a series color.
"""
import html
import json
import math
from pathlib import Path

import analyze as A

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["wowo", "loom_lastkv", "loom", "tpp_lastkv", "tpp"]  # slot order = identity, never rank
LIGHT = dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6", axis="#bdbdbd",
             series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
DARK = dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#333333", axis="#5a5a5a",
            series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"])
WORDS = {
    "en": dict(time="training time (hours, one RTX 4090)", step="training step", bpb="validation bits per byte",
               done="Transformer++ done ({t:.2f} h, 5000 steps)", tip_step="step {s:,}: ", tip_time="{name}: {y:.4f} at "
               "{x:.2f} h (step {s:,})", kv="K/V cache after 8192 bytes (million numbers, log scale)",
               bpb5000="validation bits per byte (step 5000)",
               tip_kv="{name}: {bpb:.4f} bits per byte; K/V cache {kv:.1f}M numbers; {params:,} parameters",
               pos="position in the chunk (bytes)", diff="sliding_1c − blend (bits per byte)",
               tip_pos="bytes {a}–{b} of chunks 1–7: {m:+.4f} ± {e:.4f}",
               a_step="Validation bits per byte against training steps",
               a_time="Validation bits per byte against training time",
               a_kv="Validation bits per byte against the size of the K/V cache",
               a_pos="The change from LastKV's sliding_1c rule, by position in the chunk"),
    "cn": dict(time="训练时间（小时，一块 RTX 4090）", step="训练步数", bpb="验证每字节比特",
               done="Transformer++ 训练完（{t:.2f} 小时，5000 步）", tip_step="第 {s:,} 步：",
               tip_time="{name}：{y:.4f}，{x:.2f} 小时（第 {s:,} 步）", kv="8192 字节后的 K/V 缓存（百万个数，对数刻度）",
               bpb5000="验证每字节比特（第 5000 步）",
               tip_kv="{name}：每字节 {bpb:.4f} 比特；K/V 缓存 {kv:.1f}M 个数；{params:,} 个参数",
               pos="块内位置（字节）", diff="sliding_1c − 混合（每字节比特）",
               tip_pos="第 1–7 块的第 {a}–{b} 字节：{m:+.4f} ± {e:.4f}",
               a_step="验证每字节比特与训练步数", a_time="验证每字节比特与训练时间", a_kv="验证每字节比特与 K/V 缓存大小",
               a_pos="LastKV 的 sliding_1c 规则带来的变化，按块内位置"),
}
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def style(site):
    def block(p):
        v = "".join(f"--s{i + 1}:{c};" for i, c in enumerate(p["series"]))
        return (f"--surface:{p['surface']};--text:{p['text']};--text2:{p['text2']};--grid:{p['grid']};"
                f"--axis:{p['axis']};{v}")
    css = f"svg{{{block(LIGHT)}font-family:{FONT};}}"
    if site:
        css += (f"@media (prefers-color-scheme: dark){{:root:where(:not([data-theme=light])) svg{{{block(DARK)}}}}}"
                f":root[data-theme=dark] svg{{{block(DARK)}}}")
    css += ("text{fill:var(--text);font-size:12px}.t2{fill:var(--text2)}.grid{stroke:var(--grid);stroke-width:1}"
            ".axis{stroke:var(--axis);stroke-width:1}.bg{fill:var(--surface)}"
            ".line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
            ".hit{fill:transparent}.hit:hover{fill:var(--text);fill-opacity:.06}"
            + "".join(f".c{i + 1}{{stroke:var(--s{i + 1})}}.f{i + 1}{{fill:var(--s{i + 1})}}" for i in range(5)))
    return f"<style>{css}</style>"


def ticks(lo, hi, n=5):
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step - 1e-9) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


class Chart:
    def __init__(self, w, h, x0, x1, y0, y1, pad=(48, 22, 46, 58), logx=False):
        self.w, self.h, self.x0, self.x1, self.y0, self.y1, self.logx = w, h, x0, x1, y0, y1, logx
        self.l, self.r, self.t, self.b = pad[3], w - pad[1], pad[0], h - pad[2]
        self.parts = []

    def X(self, x):
        f = (math.log(x) - math.log(self.x0)) / (math.log(self.x1) - math.log(self.x0)) if self.logx else \
            (x - self.x0) / (self.x1 - self.x0)
        return self.l + f * (self.r - self.l)

    def Y(self, y):
        return self.b - (y - self.y0) / (self.y1 - self.y0) * (self.b - self.t)

    def axes(self, xticks, yticks, xlabel, ylabel, xfmt=str, yfmt=str):
        p = self.parts
        p.append(f'<rect class="bg" width="{self.w}" height="{self.h}"/>')
        for y in yticks:
            p.append(f'<line class="grid" x1="{self.l}" x2="{self.r}" y1="{self.Y(y):.1f}" y2="{self.Y(y):.1f}"/>')
            p.append(f'<text class="t2" x="{self.l - 6}" y="{self.Y(y) + 4:.1f}" text-anchor="end">{yfmt(y)}</text>')
        p.append(f'<line class="axis" x1="{self.l}" x2="{self.r}" y1="{self.b}" y2="{self.b}"/>')
        for x in xticks:
            p.append(f'<line class="axis" x1="{self.X(x):.1f}" x2="{self.X(x):.1f}" y1="{self.b}" y2="{self.b + 4}"/>')
            p.append(f'<text class="t2" x="{self.X(x):.1f}" y="{self.b + 17}" text-anchor="middle">{xfmt(x)}</text>')
        p.append(f'<text class="t2" x="{(self.l + self.r) / 2:.1f}" y="{self.h - 8}" text-anchor="middle">'
                 f'{xlabel}</text>')
        p.append(f'<text class="t2" transform="translate(14 {(self.t + self.b) / 2:.1f}) rotate(-90)" '
                 f'text-anchor="middle">{ylabel}</text>')

    def legend(self, items, y=16):
        """Line keys with names in a row from the plot's left edge, wrapping to a second row if needed."""
        x = self.l
        for slot, name in items:
            if x + 24 + 6.5 * len(name) > self.w - 8:
                x, y = self.l, y + 18
            self.parts.append(f'<line class="line c{slot}" x1="{x}" x2="{x + 16}" y1="{y}" y2="{y}"/>')
            self.parts.append(f'<text x="{x + 21}" y="{y + 4}">{name}</text>')
            x += 40 + 6.5 * len(name)

    def svg(self, site, label):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                f'aria-label="{html.escape(label)}">{style(site)}' + "".join(self.parts) + "</svg>")


def end_labels(ch, ends, min_gap=15):
    """Labels at the right ends of lines, spread apart with leader lines where the ends are close."""
    ys = [ch.Y(v) for _, v, _ in ends]
    order = sorted(range(len(ends)), key=lambda i: ys[i])
    placed = []
    for i in order:
        y = ys[i]
        if placed and y - placed[-1][1] < min_gap:
            y = placed[-1][1] + min_gap
        placed.append((i, y))
    shift = max(0, placed[-1][1] - (ch.b - 4)) if placed else 0
    for i, y in placed:
        name, v, slot = ends[i]
        y -= shift
        x = ch.r + 6
        ch.parts.append(f'<line class="axis" x1="{ch.r + 1}" x2="{x - 1}" y1="{ys[i]:.1f}" y2="{y:.1f}"/>')
        ch.parts.append(f'<text x="{x + 2}" y="{y + 4:.1f}">{name} {v:.3f}</text>')


def curves(site, by_time, lang="en"):
    w = WORDS[lang]
    speed = {k: v["sec_per_step"] for k, v in json.loads((A.HERE / "speed.json").read_text())["archs"].items()}
    data = {a: [(s * speed[a] / 3600 if by_time else s, v) for s, v in A.eval_curve(a) if s >= 500] for a in ORDER}
    x1 = max(x for d in data.values() for x, _ in d) if by_time else 5000
    # the paper's version is narrower (its text larger once fitted to the page width), its legend in two rows
    ch = Chart(720 if site else 600, 420 if site else 380, 0 if by_time else 500, 2.2 if by_time else 5000, 0.48,
               0.92, pad=(48 if site else 64, 24 if by_time else (200 if site else 180), 46, 58))
    xt = [0, 0.5, 1, 1.5, 2] if by_time else [500, 1000, 2000, 3000, 4000, 5000]
    ch.axes(xt, ticks(0.5, 0.9, 4), w["time"] if by_time else w["step"], w["bpb"],
            xfmt=(lambda x: f"{x:g}") if by_time else (lambda x: f"{x:,}"), yfmt=lambda y: f"{y:.2f}")
    ch.parts.append(f'<clipPath id="plot{int(by_time)}"><rect x="{ch.l}" y="{ch.t}" width="{ch.r - ch.l}" '
                    f'height="{ch.b - ch.t}"/></clipPath>')
    for slot, a in enumerate(ORDER, 1):
        pts = " ".join(f"{ch.X(x):.1f},{ch.Y(y):.1f}" for x, y in data[a])
        ch.parts.append(f'<polyline class="line c{slot}" clip-path="url(#plot{int(by_time)})" points="{pts}"/>')
        x, y = data[a][-1]
        ch.parts.append(f'<circle class="f{slot}" cx="{ch.X(x):.1f}" cy="{ch.Y(y):.1f}" r="4" '
                        f'style="stroke:var(--surface);stroke-width:2"/>')
    ch.legend([(i + 1, A.LABEL[a]) for i, a in enumerate(ORDER)])
    if by_time:  # the equal-time reference: when the Transformer++ has finished its 5000 steps
        t = speed["tpp"] * 5000 / 3600
        ch.parts.append(f'<line x1="{ch.X(t):.1f}" x2="{ch.X(t):.1f}" y1="{ch.t}" y2="{ch.b}" '
                        f'style="stroke:var(--text2);stroke-width:1.5;stroke-dasharray:6 4"/>')
        ch.parts.append(f'<text class="t2" x="{ch.X(t) + 6:.1f}" y="{ch.t + 14}">'
                        + w["done"].format(t=t) + '</text>')
    else:
        end_labels(ch, [(A.LABEL[a], data[a][-1][1], i + 1) for i, a in enumerate(ORDER)])
    if site:  # hover: one column per evaluation step with every architecture's value
        steps = [s for s, _ in A.eval_curve("wowo") if s >= 500]
        if not by_time:
            for k, s in enumerate(steps):
                lo = ch.X((steps[k - 1] + s) / 2) if k else ch.l
                hi = ch.X((s + steps[k + 1]) / 2) if k + 1 < len(steps) else ch.r
                tip = w["tip_step"].format(s=s) + ("; " if lang == "en" else "；").join(
                    f"{A.LABEL[a]} {dict(A.eval_curve(a))[s]:.4f}" for a in ORDER if s in dict(A.eval_curve(a)))
                ch.parts.append(f'<rect class="hit" x="{lo:.1f}" y="{ch.t}" width="{hi - lo:.1f}" '
                                f'height="{ch.b - ch.t}" data-tip="{html.escape(tip)}"/>')
        else:
            for slot, a in enumerate(ORDER, 1):
                for (x, y), (s, _) in zip(data[a], [e for e in A.eval_curve(a) if e[0] >= 500]):
                    ch.parts.append(f'<circle class="hit" cx="{ch.X(x):.1f}" cy="{ch.Y(y):.1f}" r="7" data-tip="'
                                    + html.escape(w["tip_time"].format(name=A.LABEL[a], y=y, x=x, s=s)) + '"/>')
    return ch.svg(site, w["a_time"] if by_time else w["a_step"])


def kv_scatter(site, lang="en"):
    w = WORDS[lang]
    s = json.loads((A.HERE / "summary.json").read_text())["main"]
    ch = Chart(720, 380, 15, 220, 0.53, 0.70, pad=(24, 24, 46, 58), logx=True)
    ch.axes([20, 50, 100, 200], ticks(0.54, 0.70, 4), w["kv"], w["bpb5000"], xfmt=lambda x: f"{x:g}M", yfmt=lambda y: f"{y:.2f}")
    place = {"wowo": (10, 4, "start"), "loom_lastkv": (10, -6, "start"), "loom": (-10, -6, "end"),
             "tpp_lastkv": (10, 16, "start"), "tpp": (-10, 16, "end")}
    for a in ORDER:
        m = s[a]
        x, y = ch.X(m["kv_numbers"] / 1e6), ch.Y(m["bpb"])
        dx, dy, anchor = place[a]
        ch.parts.append(f'<circle class="f1" cx="{x:.1f}" cy="{y:.1f}" r="5" style="stroke:var(--surface);'
                        f'stroke-width:2"/>')
        ch.parts.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">{A.LABEL[a]}</text>')
        if site:
            tip = w["tip_kv"].format(name=A.LABEL[a], bpb=m["bpb"], kv=m["kv_numbers"] / 1e6, params=m["params"])
            ch.parts.append(f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="12" data-tip="{html.escape(tip)}"/>')
    return ch.svg(site, w["a_kv"])


def chunk_position(site, lang="en"):
    w = WORDS[lang]
    cp = json.loads((A.HERE / "summary.json").read_text())["chunk_position"]
    bins = cp["bins"]
    ch = Chart(720 if site else 600, 300 if site else 280, 0, 1024, -0.008, 0.006, pad=(24, 24, 46, 64))
    ch.axes([0, 128, 256, 512, 768, 1024], [-0.008, -0.004, 0, 0.004], w["pos"], w["diff"], yfmt=lambda y: f"{y:+.3f}" if y else "0")
    for (a, b), m, se in zip(zip(bins[:-1], bins[1:]), cp["sliding_minus_blend"], cp["se"]):
        x0, x1, xm, y = ch.X(a) + 3, ch.X(b) - 3, ch.X((a + b) / 2), ch.Y(m)
        ch.parts.append(f'<line class="line c1" x1="{x0:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        ch.parts.append(f'<line style="stroke:var(--text2);stroke-width:1" x1="{xm:.1f}" x2="{xm:.1f}" '
                        f'y1="{ch.Y(m - 2 * se):.1f}" y2="{ch.Y(m + 2 * se):.1f}"/>')
        ch.parts.append(f'<circle class="f1" cx="{xm:.1f}" cy="{y:.1f}" r="4" style="stroke:var(--surface);'
                        f'stroke-width:2"/>')
        if site:
            ch.parts.append(f'<rect class="hit" x="{ch.X(a):.1f}" y="{ch.t}" width="{ch.X(b) - ch.X(a):.1f}" '
                            f'height="{ch.b - ch.t}" data-tip="'
                            + w["tip_pos"].format(a=a, b=b, m=m, e=2 * se) + '"/>')
    ch.parts.append(f'<line class="axis" style="stroke:var(--text2)" x1="{ch.l}" x2="{ch.r}" y1="{ch.Y(0):.1f}" '
                    f'y2="{ch.Y(0):.1f}"/>')
    return ch.svg(site, w["a_pos"])


def main():
    figs = {"curves_step": lambda s, g: curves(s, False, g), "curves_time": lambda s, g: curves(s, True, g),
            "kv_vs_bpb": kv_scatter, "chunk_position": chunk_position}
    import diagrams
    for site, d in ((True, ROOT / "site" / "figures"), (False, ROOT / "paper" / "figures")):
        d.mkdir(parents=True, exist_ok=True)
        for lang in ("en", "cn") if site else ("en",):
            suffix = "_cn" if lang == "cn" else ""
            for name, f in figs.items():
                (d / f"{name}{suffix}.svg").write_text(f(site, lang))
            (d / f"layers{suffix}.svg").write_text(diagrams.layers(lang, site))
            (d / f"lastkv{suffix}.svg").write_text(diagrams.lastkv(lang, site))
    print("figures written")


if __name__ == "__main__":
    main()
