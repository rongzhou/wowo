"""Writes video/data.js, the numbers the video shows, from results/ (summary, speed and run records)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
S = json.loads((R / "summary.json").read_text())
SPEED = json.loads((R / "speed.json").read_text())["archs"]
out = {}
for a in ["tpp", "tpp_lastkv", "loom", "loom_lastkv", "wowo"]:
    run = json.loads((R / "runs" / f"{a}.json").read_text())
    out[a] = {"label": S["main"][a]["label"], "bpb": S["main"][a]["bpb"], "kv": S["main"][a]["kv_numbers"],
              "sps": SPEED[a]["sec_per_step"],
              "evals": [(e["step"], e["all"]) for e in run["evals"] if e["windows"] == 64]}
(Path(__file__).parent / "data.js").write_text("const DATA=" + json.dumps(out) + ";\n")
