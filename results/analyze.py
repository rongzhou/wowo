"""The paper's numbers from the run records in this folder: writes summary.json (and prints the tables).

  runs/<name>.json      every run: the training curve [step, train bpb, training seconds], the evaluations
                        (every 250 steps on the first 64 validation windows; at the end on all 512), the config
  windows/<name>_<step>.json   per validation window (512 of 8192 bytes): bpb, bpb per chunk of 1024
  speed.json            seconds per step of every architecture, measured with this repository's train.py

The paired differences are over the same 512 validation windows: mean and a 95% bootstrap interval over windows
(10000 resamples). They measure how sure the difference is for these trained models on this data; they say
nothing about training noise, for which the repeat runs (same config, seed and batches; non-deterministic GPU
reductions only) are the only evidence.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ARCHS = ["tpp", "tpp_lastkv", "loom", "loom_lastkv", "wowo"]
LABEL = {"tpp": "Transformer++", "tpp_lastkv": "Transformer++ + LastKV", "loom": "LoomFormer",
         "loom_lastkv": "LoomFormer + LastKV", "wowo": "WoWo"}
T, C, L = 8192, 1024, 16


def run(name):
    return json.loads((HERE / "runs" / f"{name}.json").read_text())


def windows(name, step):
    p = HERE / "windows" / f"{name}_{step}.json"
    return json.loads(p.read_text()) if p.exists() else None


def kv_numbers(arch, T=T, peak=False):
    """K/V numbers kept after T positions (as wowo.kv_cache, without importing torch)."""
    D, n = 512, 8
    width = 2 * D if arch.startswith("tpp") else n * (64 + 16 + 64)
    if not arch.endswith("lastkv") and arch != "wowo":
        return L * T * width
    return (T + (2 if peak else 1) * (L - 1) * C) * width


def paired(a, b, step=5000, key="all", seed=0):
    """Mean of (a - b) over the validation windows and its 95% bootstrap interval."""
    wa, wb = windows(a, step), windows(b, step)
    if wa is None or wb is None:
        return None
    d = np.array(wa[key]) - np.array(wb[key])
    if d.ndim > 1:
        d = d.mean(1)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return dict(a=a, b=b, step=step, mean=round(float(d.mean()), 5), lo=round(float(np.quantile(boot, 0.025)), 5),
                hi=round(float(np.quantile(boot, 0.975)), 5), windows_a_better=int((d < 0).sum()), windows=len(d))


def eval_curve(name, n=64):
    """[(step, bpb)] on the first n validation windows. A step evaluated only on all 512 windows (a run's end that
    was later resumed) takes the mean of its first n windows from windows/ (every window has the same number of
    bytes, so this is the n-window bpb)."""
    ev = run(name)["evals"]
    out = {e["step"]: e["all"] for e in ev if e["windows"] == n}
    for e in ev:
        if e["step"] not in out and (w := windows(name, e["step"])) is not None:
            out[e["step"]] = round(float(np.mean(w["all"][:n])), 5)
    return sorted(out.items())


def at_time(name, seconds, speed):
    """The 64-window validation bpb at a training time, from the curve and the measured speed (linear in steps)."""
    steps, vals = zip(*eval_curve(name))
    s = seconds / speed[name]
    return float(np.interp(s, steps, vals)) if steps[0] <= s <= steps[-1] else None


def main():
    speed = {k: v["sec_per_step"] for k, v in json.loads((HERE / "speed.json").read_text())["archs"].items()}
    out = {"main": {}, "paired": [], "equal_time": {}, "repeats": {}, "variants": {}, "chunk_position": {}}
    for a in ARCHS:
        r = run(a)
        f = r["final"]
        out["main"][a] = dict(label=LABEL[a], params=r["params"], bpb=f["all"], first_chunk=f["first_chunk"],
                              old_history=f["old_history"], chunk_head=f["chunk_head"], ident_rep=f["ident_rep"],
                              ident_new=f["ident_new"], close=f["close"], kv_numbers=kv_numbers(a),
                              kv_numbers_peak=kv_numbers(a, peak=True), sec_per_step=speed[a],
                              hours_5000=round(speed[a] * 5000 / 3600, 2))
    for a, b in [("wowo", "loom_lastkv"), ("wowo", "loom"), ("wowo", "tpp"), ("wowo", "tpp_lastkv"),
                 ("loom_lastkv", "loom"), ("tpp_lastkv", "tpp"), ("loom", "tpp"), ("wowo", "onestream"),
                 ("tpp_repeat", "tpp")]:
        out["paired"].append(paired(a, b))
    out["paired"].append(paired("wowo_repeat", "wowo", step=2000))
    out["paired"].append(paired("wowo", "loom_lastkv", step=2000))
    # equal training time: at the time WoWo / the Transformer++ needs for 5000 steps
    for ref in ("tpp", "wowo"):
        t = speed[ref] * 5000
        out["equal_time"][ref] = dict(seconds=round(t), bpb={a: (round(v, 5) if (v := at_time(a, t, speed)) else None)
                                                              for a in ARCHS})
    out["repeats"] = dict(
        tpp=dict(step_5000=paired("tpp_repeat", "tpp"), step_2000=paired("tpp_repeat", "tpp", step=2000)),
        wowo=dict(step_2000=paired("wowo_repeat", "wowo", step=2000),
                  eval64_max_abs_diff_250_2000=round(max(abs(x - y) for (s, x), (_, y) in zip(
                      eval_curve("wowo_repeat"), eval_curve("wowo")) if s <= 2000), 5)))
    for v in ("onestream", "onestream_wo", "wowo_port_keys", "wowo_merged_keys", "wowo_partial_rotary",
              "wowo_sliding"):
        r = run(v)
        last = max(s for s, _ in eval_curve(v))
        step = 5000 if last >= 5000 else 2000
        ev = {s: x for s, x in eval_curve(v)}
        ref = {s: x for s, x in eval_curve("wowo")}
        out["variants"][v] = dict(description=r["description"], params=r["params"], step=step,
                                  eval64=ev[step], wowo_eval64=ref[step], diff=round(ev[step] - ref[step], 5),
                                  paired_512=paired(v, "wowo", step=step) if windows("wowo", step) else None)
    # LastKV's chunk structure: the bpb by position in the chunk (chunks 1..7), WoWo's blend against sliding_1c
    w, s = windows("wowo", 2000), windows("wowo_sliding", 2000)
    if w and s:
        d = np.array(s["later_chunks_by_position"]) - np.array(w["later_chunks_by_position"])
        out["chunk_position"] = dict(bins=w["chunk_position_bins"], sliding_minus_blend=np.round(d.mean(0), 5).tolist(),
                                     se=np.round(d.std(0) / np.sqrt(len(d)), 5).tolist())
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))
    print(f"{'':24s} {'params':>11s} {'bpb':>8s} {'1st chunk':>9s} {'old hist':>8s} {'KV@8192':>10s} {'s/step':>7s}")
    for a, m in out["main"].items():
        print(f"{m['label']:24s} {m['params']:11,d} {m['bpb']:8.4f} {m['first_chunk']:9.4f} {m['old_history']:8.4f} "
              f"{m['kv_numbers'] / 1e6:9.1f}M {m['sec_per_step']:7.3f}")
    for p in out["paired"]:
        print(f"{p['a']} - {p['b']} (step {p['step']}): {p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}], "
              f"a better on {p['windows_a_better']}/{p['windows']} windows")
    print("equal time:", json.dumps(out["equal_time"]))
    print("variants:", json.dumps({k: (v["step"], v["diff"]) for k, v in out["variants"].items()}))
    print("chunk position (sliding - blend):", out["chunk_position"])


if __name__ == "__main__":
    main()
