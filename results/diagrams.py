"""The explanatory diagrams (what one layer does in each architecture; what LastKV keeps), as SVG, in English and
Chinese. Run by figures.py."""
import html

from figures import style

X_COLOR, M_COLOR = "var(--s2)", "var(--s1)"  # the vector x and the matrix M keep one color each in every diagram

TEXT = {
    "en": dict(
        tpp="Transformer++", loom="LoomFormer", wowo="WoWo",
        x="x: one vector", m="M: a small matrix", per_pos="what each position carries",
        tpp_steps=["q, k, v = projections of x", "attention: each position mixes|the values of earlier positions",
                   "W_o turns the heads' outputs o|into a vector, added to x", "FFN reads x, adds its output to x"],
        loom_steps=["probes are computed from x", "the probes read q, k, v|(and a bypass) out of M",
                    "attention over earlier positions", "W_o o is added to x;|o is also written into M",
                    "FFN_x reads x, adds to x;|FFN_M writes into M"],
        wowo_steps=["x = a fixed read of M|(static probes)", "probes from x read q, k, v|(and a bypass) out of M",
                    "attention over earlier positions", "o is written into M as it is|(no W_o)",
                    "FFN reads M, writes its|output into M"],
        read="read", write="write / add",
        kv_title_tpp="Transformer++: every layer keeps every chunk",
        kv_title_lkv="LastKV: only the last layer keeps every chunk",
        layer="layer {}", chunk="chunk", now="current", kept="kept in the K/V cache", blend="mixed with the last layer's",
        reads_head="For a query in the current chunk, layer 2 reads (outlined):", reads_own="its own K/V", reads_blend="(1 − α) own + α · last layer's",
        reads_last="the last layer's K/V", chunk_c="c", chunk_c1="c − 1", chunk_old="≤ c − 2"),
    "cn": dict(
        tpp="Transformer++", loom="LoomFormer", wowo="WoWo",
        x="x：一个向量", m="M：一个小矩阵", per_pos="每个位置携带的状态",
        tpp_steps=["由 x 投影出 q、k、v", "注意力：每个位置|混合更早位置的值",
                   "W_o 把各头的输出 o 变成|一个向量，加到 x 上", "FFN 读 x，把输出加到 x 上"],
        loom_steps=["由 x 算出探针", "探针从 M 中读出 q、k、v|（以及旁路）",
                    "对更早位置做注意力", "W_o o 加到 x 上；|o 也写入 M",
                    "FFN_x 读 x、加到 x 上；|FFN_M 写入 M"],
        wowo_steps=["x = 对 M 的固定读出|（静态探针）", "由 x 算出的探针从 M 中|读出 q、k、v（以及旁路）",
                    "对更早位置做注意力", "o 原样写入 M|（没有 W_o）",
                    "FFN 读 M，|把输出写入 M"],
        read="读", write="写 / 加",
        kv_title_tpp="Transformer++：每一层都保存每一块",
        kv_title_lkv="LastKV：只有最后一层保存每一块",
        layer="第 {} 层", chunk="块", now="当前块", kept="保存在 K/V 缓存中", blend="与最后一层的混合",
        reads_head="对当前块中的查询，第 2 层读（框出的部分）：", reads_own="自己的 K/V", reads_blend="(1 − α) 自己的 + α · 最后一层的",
        reads_last="最后一层的 K/V", chunk_c="c", chunk_c1="c − 1", chunk_old="≤ c − 2"),
}

def extra_css(small, title):
    return (".box{fill:var(--surface);stroke:var(--axis);stroke-width:1}"
            f".small{{font-size:{small}px}}.head{{font-size:13px}}.title{{font-size:{title}px;font-weight:600}}")


def svg(w, h, parts, site, label, small=13, title=16):
    """The diagram's SVG; on the page its text is 13 / 16 px, in the paper (shrunk to the text width) larger."""
    st = style(site).replace("</style>", extra_css(small, title) + "</style>")
    defs = ('<defs>' + "".join(
        f'<marker id="ah{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:{c}"/></marker>'
        for k, c in (("x", X_COLOR), ("m", M_COLOR), ("g", "var(--text2)"))) + '</defs>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="{html.escape(label)}">'
            f'{st}{defs}<rect class="bg" width="{w}" height="{h}"/>' + "".join(parts) + "</svg>")


def vector_icon(x, y):
    return [f'<rect x="{x + 6 * i}" y="{y}" width="5" height="14" rx="1" style="fill:{X_COLOR}"/>' for i in range(8)]


def matrix_icon(x, y):
    return [f'<rect x="{x + 6 * i}" y="{y + 6 * j}" width="5" height="5" rx="1" style="fill:{M_COLOR}"/>'
            for i in range(6) for j in range(4)]


def layers(lang, site):
    t = TEXT[lang]
    W, colw, top, step_h = 1030, 316, 124 if site else 146, 68
    lh = 17 if site else 19  # line height in the boxes
    parts = []
    cols = [("tpp", ["x"], t["tpp_steps"], [("x", "r"), (None, None), ("x", "w"), ("x", "rw")]),
            ("loom", ["x", "m"], t["loom_steps"], [("x", "r"), ("m", "r"), (None, None), ("xm", "w"), ("xm", "rw")]),
            ("wowo", ["m"], t["wowo_steps"], [("m", "r"), ("m", "r"), (None, None), ("m", "w"), ("m", "rw")])]
    H = top + 5 * step_h + 52
    for ci, (key, rails, steps, io) in enumerate(cols):
        x0 = 20 + ci * (colw + 30)
        parts.append(f'<text class="title" x="{x0}" y="24">{t[key]}</text>')
        parts.append(f'<text class="t2 small" x="{x0}" y="44">{t["per_pos"]}:</text>')
        for k, r in enumerate(rails):  # side by side on the page; one per line in the paper (larger text)
            ix, iy = (x0 + 150 * k, 0) if site else (x0, 28 * k)
            parts += vector_icon(ix, 54 + iy) if r == "x" else matrix_icon(ix, 52 + iy)
            parts.append(f'<text class="small" x="{ix + 54}" y="{65 + iy}">{t[r]}</text>')
        rail_x = {"x": x0 + 10, "m": x0 + 30} if len(rails) == 2 else {rails[0]: x0 + 20}
        y_end = top + len(steps) * step_h - 14
        for r in rails:
            c = X_COLOR if r == "x" else M_COLOR
            parts.append(f'<line x1="{rail_x[r]}" x2="{rail_x[r]}" y1="{top - 22}" y2="{y_end + 18}" '
                         f'style="stroke:{c};stroke-width:4;stroke-linecap:round;opacity:.85"/>')
        bx = x0 + 56
        for si, (text, (who, how)) in enumerate(zip(steps, io)):
            y = top + si * step_h
            attn = who is None
            parts.append(f'<rect class="box" x="{bx}" y="{y - 10}" width="{colw - 58}" height="{step_h - 16}" rx="6"'
                         + (' style="fill:var(--grid);stroke:none"' if attn else "") + "/>")
            for li, line in enumerate(text.split("|")):
                parts.append(f'<text class="small" x="{bx + 10}" y="{y + 9 + lh * li}">{html.escape(line)}</text>')
            if attn:
                continue
            for r in rails:
                if r not in who:
                    continue
                c, k = (X_COLOR, "x") if r == "x" else (M_COLOR, "m")
                xa = rail_x[r] + 4
                ym = y + (step_h - 16) / 2 - 10
                if "r" in how and how != "w":
                    parts.append(f'<line x1="{xa}" x2="{bx - 2}" y1="{ym - (6 if how == "rw" else 0)}" '
                                 f'y2="{ym - (6 if how == "rw" else 0)}" style="stroke:{c};stroke-width:1.5" '
                                 f'marker-end="url(#ah{k})"/>')
                if "w" in how:
                    parts.append(f'<line x1="{bx - 2}" x2="{xa}" y1="{ym + (6 if how == "rw" else 0)}" '
                                 f'y2="{ym + (6 if how == "rw" else 0)}" style="stroke:{c};stroke-width:1.5;'
                                 f'stroke-dasharray:4 3" marker-end="url(#ah{k})"/>')
    ly = H - 18
    parts.append(f'<line x1="20" x2="50" y1="{ly}" y2="{ly}" style="stroke:var(--text2);stroke-width:1.5" '
                 f'marker-end="url(#ahg)"/><text class="small t2" x="56" y="{ly + 4}">{t["read"]}</text>')
    parts.append(f'<line x1="130" x2="160" y1="{ly}" y2="{ly}" style="stroke:var(--text2);stroke-width:1.5;'
                 f'stroke-dasharray:4 3" marker-end="url(#ahg)"/><text class="small t2" x="166" y="{ly + 4}">'
                 f'{t["write"]}</text>')
    return svg(W, H, parts, site, f'{t["tpp"]}, {t["loom"]}, {t["wowo"]}: one layer',
               *((13, 16) if site else (15, 18)))


def lastkv(lang, site):
    t = TEXT[lang]
    rows, ncol, cw, rh, lab = 6, 5, 64, 28, 84 if site else 100
    col2 = 130 if site else 150  # where the notes' second column starts
    labels = ["1", "2", "3", "…", "L − 1", "L"]
    gx = (20, 520)  # the two grids
    y0 = 78
    W, H = 1000, y0 + rows * rh + 120
    parts = []

    def grid(x0, keep, title):
        parts.append(f'<text class="title" x="{x0}" y="{y0 - 44}">{title}</text>')
        for j in range(ncol):
            name = t["now"] if j == ncol - 1 else f'{t["chunk"]} {j}'
            parts.append(f'<text class="t2 head" x="{x0 + lab + j * cw + (cw - 4) / 2}" y="{y0 - 10}" '
                         f'text-anchor="middle">{name}</text>')
        for i in range(rows):
            parts.append(f'<text class="t2 small" x="{x0 + lab - 10}" y="{y0 + i * rh + 18}" text-anchor="end">'
                         f'{t["layer"].format(labels[i])}</text>')
            for j in range(ncol):
                fill = "var(--s1)" if keep(i, j) else "var(--grid)"
                parts.append(f'<rect x="{x0 + lab + j * cw}" y="{y0 + i * rh}" width="{cw - 4}" height="{rh - 4}" '
                             f'rx="3" style="fill:{fill}"/>')
    grid(gx[0], lambda i, j: True, t["kv_title_tpp"])
    grid(gx[1], lambda i, j: i == rows - 1 or j >= ncol - 2, t["kv_title_lkv"])
    # what layer 2 (row 1) reads in LastKV: chunks <= c - 2 from the last layer, c - 1 blended, c its own
    xs = [gx[1] + lab + j * cw for j in range(ncol)]
    box = 'rx="5" style="fill:none;stroke:var(--text);stroke-width:2'
    parts.append(f'<rect x="{xs[0] - 3}" y="{y0 + (rows - 1) * rh - 3}" width="{3 * cw + 2}" height="{rh + 2}" '
                 f'{box}"/>')
    parts.append(f'<rect x="{xs[3] - 3}" y="{y0 + rh - 3}" width="{cw + 2}" height="{rh + 2}" {box};'
                 f'stroke-dasharray:4 3"/>')
    parts.append(f'<rect x="{xs[4] - 3}" y="{y0 + rh - 3}" width="{cw + 2}" height="{rh + 2}" {box}"/>')
    ny = y0 + rows * rh + 30
    parts.append(f'<text class="small" x="{gx[1]}" y="{ny}">{html.escape(t["reads_head"])}</text>')
    notes = [(t["chunk_c"], t["reads_own"], ""), (t["chunk_c1"], t["reads_blend"], ";stroke-dasharray:4 3"),
             (t["chunk_old"], t["reads_last"], "")]
    for k, (c, what, dash) in enumerate(notes):
        y = ny + 24 + 22 * k
        parts.append(f'<rect x="{gx[1]}" y="{y - 12}" width="22" height="15" {box}{dash}"/>')
        parts.append(f'<text class="small t2" x="{gx[1] + 32}" y="{y}">{t["chunk"]} {c}</text>')
        parts.append(f'<text class="small" x="{gx[1] + col2}" y="{y}">{html.escape(what)}</text>')
    parts.append(f'<rect x="{gx[0]}" y="{ny - 12}" width="22" height="15" rx="3" style="fill:var(--s1)"/>'
                 f'<text class="small t2" x="{gx[0] + 32}" y="{ny}">{t["kept"]}</text>')
    return svg(W, H, parts, site, t["kv_title_lkv"], *((13, 16) if site else (16, 18)))
