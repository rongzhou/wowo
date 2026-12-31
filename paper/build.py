"""Prepares the paper's inputs from the results, then (if tectonic is installed) compiles wowo.pdf.

  python paper/build.py

Writes paper/numbers.tex (every number in the text, as macros), paper/tables/*.tex, and paper/figures/*.pdf from
the SVGs that results/figures.py wrote (printed by headless Chrome or Chromium, so the text stays vector).
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "results"))
import analyze  # noqa: E402

S = json.loads((ROOT / "results" / "summary.json").read_text())
DEC = json.loads((ROOT / "results" / "decode.json").read_text())  # results/decode.py
M = S["main"]
P = {(p["a"], p["b"], p["step"]): p for p in S["paired"]}
ORDER = ["tpp", "tpp_lastkv", "loom", "loom_lastkv", "wowo"]
NAME = {"tpp": "Transformer++", "tpp_lastkv": "Transformer++ + LastKV", "loom": "LoomFormer",
        "loom_lastkv": "LoomFormer + LastKV", "wowo": "WoWo"}


def tex_signed(x, k=4):
    return f"{x:+.{k}f}".replace("-", "$-$").replace("+", "$+$")


def numbers():
    m = {}
    for a, key in (("wowo", "Wowo"), ("tpp", "Tpp"), ("tpp_lastkv", "TppLkv"), ("loom", "Loom"),
                   ("loom_lastkv", "LoomLkv")):
        r = M[a]
        m[f"bpb{key}"] = f"{r['bpb']:.4f}"
        m[f"params{key}"] = f"{r['params']:,}"
        m[f"kv{key}"] = f"{r['kv_numbers'] / 1e6:.1f}M"
        m[f"sps{key}"] = f"{r['sec_per_step']:.2f}"
        m[f"hours{key}"] = f"{r['hours_5000']:.2f}"
    m["kvRatio"] = f"{M['tpp']['kv_numbers'] / M['wowo']['kv_numbers']:.1f}"
    m["kvPeakWowo"] = f"{M['wowo']['kv_numbers_peak'] / 1e6:.1f}M"
    for (a, b, step), key in (((("wowo", "loom_lastkv", 5000)), "WowoLoomLkv"), (("wowo", "tpp", 5000), "WowoTpp"),
                              (("wowo", "loom", 5000), "WowoLoom"), (("loom_lastkv", "loom", 5000), "LkvLoom"),
                              (("tpp_lastkv", "tpp", 5000), "LkvTpp"), (("wowo", "onestream", 5000), "WowoOne"),
                              (("tpp_repeat", "tpp", 5000), "AATpp"), (("wowo_repeat", "wowo", 2000), "AAWowo"),
                              (("wowo", "loom_lastkv", 2000), "WowoLoomLkvTwoK")):
        p = P[(a, b, step)]
        m[f"d{key}"] = tex_signed(p["mean"])
        m[f"ci{key}"] = f"[{tex_signed(p['lo'])}, {tex_signed(p['hi'])}]"
        m[f"win{key}"] = str(p["windows_a_better"])
    m["dAATppTwoK"] = tex_signed(S["repeats"]["tpp"]["step_2000"]["mean"])
    et = S["equal_time"]["tpp"]
    m["etHours"] = f"{et['seconds'] / 3600:.2f}"
    m["etWowo"], m["etTpp"] = f"{et['bpb']['wowo']:.4f}", f"{et['bpb']['tpp']:.4f}"
    m["etLoomLkv"] = f"{et['bpb']['loom_lastkv']:.4f}"
    m["etSteps"] = f"{round(et['seconds'] / M['wowo']['sec_per_step']):,}"
    cp = S["chunk_position"]
    m["slideHead"] = tex_signed(cp["sliding_minus_blend"][0])
    m["slideRest"] = f"{sum(cp['sliding_minus_blend'][2:]) / len(cp['sliding_minus_blend'][2:]):.4f}"
    mb, ms = DEC["cache_mb"], DEC["step_ms"]
    m["decRatioShort"] = f"{mb['tpp']['8192'] / mb['wowo']['8192']:.1f}"
    m["decRatioLong"] = f"{mb['tpp']['131072'] / mb['wowo']['131072']:.1f}"
    m["decMsTpp"], m["decMsWowo"] = f"{ms['tpp']['1']:.1f}", f"{ms['wowo']['1']:.1f}"
    m["decMsLoomLkv"] = f"{ms['loom_lastkv']['1']:.1f}"
    m["repoURL"] = "\\url{" + re.search(r'REPO = "(.*?)"', (ROOT / "site" / "build.py").read_text()).group(1) + "}"
    lines = ["% written by paper/build.py from results/summary.json: do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n")


def tables():
    d = HERE / "tables"
    d.mkdir(exist_ok=True)
    rows = []
    for a in ORDER:
        r = M[a]
        b = (lambda s: f"\\textbf{{{s}}}") if a == "wowo" else (lambda s: s)
        rows.append(" & ".join([b(NAME[a]), f"{r['params'] / 1e6:.2f}M", b(f"{r['bpb']:.4f}"), f"{r['first_chunk']:.4f}",
                                f"{r['old_history']:.4f}", f"{r['kv_numbers'] / 1e6:.1f}M", f"{r['sec_per_step']:.2f}"])
                    + r" \\")
    (d / "main.tex").write_text("\n".join(rows) + "\n")
    desc = {
        "onestream": "$x$ as 8 extra rows of $M$, no $W_o$, initialized to equal LoomFormer (predecessor)",
        "onestream_wo": "the same, with $W_o$ kept",
        "wowo_port_keys": "read probes built like the write keys (static + dynamic)",
        "wowo_merged_keys": "one key per writer (static and dynamic merged)",
        "wowo_partial_rotary": "RoPE inside the content reads, no RoPE tails (11\\% less K/V)",
        "wowo_sliding": "LastKV's sliding\\_1c chunk rule instead of the blend",
    }
    rows = []
    for k, v in S["variants"].items():
        p = v["paired_512"]
        pair = f"{tex_signed(p['mean'])} [{tex_signed(p['lo'])}, {tex_signed(p['hi'])}]" if p else "--"
        rows.append(f"{desc[k]} & {v['step']:,} & {tex_signed(v['diff'])} & {pair} \\\\")
    (d / "variants.tex").write_text("\n".join(rows) + "\n")
    mb, ms = DEC["cache_mb"], DEC["step_ms"]
    rows = [" & ".join([NAME[a]] + [f"{mb[a][T]:,.1f}" for T in ("8192", "32768", "131072")]
                       + [f"{ms[a][B]:.1f}" for B in ("1", "16")]) + r" \\" for a in ORDER]
    (d / "decode.tex").write_text("\n".join(rows) + "\n")
    runs = {a: dict(analyze.eval_curve(a)) for a in ORDER}
    rows = [f"{s:,} & " + " & ".join(f"{runs[a][s]:.4f}" for a in ORDER) + r" \\"
            for s in (500, 1000, 2000, 3000, 4000, 5000)]
    (d / "curves.tex").write_text("\n".join(rows) + "\n")


def chrome():
    for c in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if shutil.which(c):
            return shutil.which(c)
    return None


def figures():
    exe = chrome()
    if exe is None:
        print("no Chrome / Chromium: paper/figures/*.pdf not rebuilt")
        return
    for svg in sorted((HERE / "figures").glob("*.svg")):
        w, h = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg.read_text()).groups())
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.html"
            page.write_text(f"<!DOCTYPE html><html><head><style>@page{{size:{w}px {h}px;margin:0}}"
                            f"html,body{{margin:0}}svg{{display:block;width:{w}px;height:{h}px}}</style></head>"
                            f"<body>{svg.read_text()}</body></html>")
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--user-data-dir={tmp}/profile", f"--print-to-pdf={svg.with_suffix('.pdf')}",
                            page.as_uri()], check=True, capture_output=True, timeout=120)
    print("figures converted")


def main():
    numbers()
    tables()
    figures()
    if shutil.which("tectonic"):
        subprocess.run(["tectonic", "wowo.tex"], cwd=HERE, check=True)
        shutil.copy(HERE / "wowo.pdf", ROOT / "site" / "wowo.pdf")
        print("paper/wowo.pdf written (and copied to site/)")
    else:
        print("tectonic not found: the inputs are ready; compile with `tectonic paper/wowo.tex`")


if __name__ == "__main__":
    main()
