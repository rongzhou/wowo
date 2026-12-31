"""Train one of the five architectures on next-byte prediction, as in the paper.

  python train.py --arch wowo --out runs/wowo              the paper's WoWo run (5000 steps, 2.1 h on an RTX 4090)
  python train.py --arch tpp --micro_B 4 --out runs/tpp    the Transformer++ baseline

Every step trains on 16 windows of 8192 bytes (131072 bytes), drawn by the seed and the step alone. AdamW
(beta 0.9 / 0.95, weight decay 0.1 on the matrices and the embedding), learning rate 1e-3 with a linear warmup over
1% of the schedule and a cosine decay to 0.1 of it over --tokens (2e9 bytes: 15258 steps); the paper stops at step
5000 (--stop_at). bf16 autocast, compiled layers, one CUDA graph per micro-batch, gradient clipping at 1.

Ctrl-C (or SIGTERM) finishes the current step, writes a checkpoint and exits; running the same command again resumes
exactly. Writes out/log.json (the curves, the evaluations), out/ckpt.pt, and at the end the per-position validation
NLL (out/nll_<step>.npz).
"""
import argparse
import dataclasses
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import wowo
from wowo.data import Batches, open_data
from wowo.evaluate import LN2, ValSet, nll_matrix, summarize

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--arch", choices=list(wowo.ARCHS), required=True)
p.add_argument("--out", required=True, help="run directory")
p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE", help="override a config field")
p.add_argument("--T", type=int, default=8192, help="window length (bytes)")
p.add_argument("--step_bytes", type=int, default=131072, help="bytes per optimizer step")
p.add_argument("--micro_B", type=int, default=2, help="windows per micro-batch (memory; not the results)")
p.add_argument("--tokens", type=float, default=2e9, help="bytes of the whole learning-rate schedule")
p.add_argument("--stop_at", type=int, default=5000, help="the last step of this run (0: the whole schedule)")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup", type=float, default=0.01, help="fraction of the schedule (at least 100 steps)")
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0, help="initialization and data order")
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--eval_windows", type=int, default=64)
p.add_argument("--final_windows", type=int, default=512)
p.add_argument("--ckpt_every", type=int, default=250)
p.add_argument("--no_graph", action="store_true", help="no CUDA graph (debugging)")
a = p.parse_args()

stop = {"flag": False, "at": 0.0}


def on_signal(signum, frame):
    if stop["flag"] and time.time() - stop["at"] > 3:  # a second Ctrl-C (not the same keypress forwarded twice)
        raise KeyboardInterrupt
    if not stop["flag"]:
        stop["flag"], stop["at"] = True, time.time()
        print("\nstopping after this step (again to exit at once)", flush=True)


signal.signal(signal.SIGINT, on_signal)
signal.signal(signal.SIGTERM, on_signal)


def parse(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        out[k] = v
    return out


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = wowo.config(a.arch, **parse(a.set))
assert a.step_bytes % a.T == 0 and (a.step_bytes // a.T) % a.micro_B == 0
n_win = a.step_bytes // a.T
accum = n_win // a.micro_B
steps = int(a.tokens // a.step_bytes)
target = a.stop_at or steps
dev = "cuda"

torch.manual_seed(a.seed)
model = wowo.ARCHS[a.arch][0](cfg).to(dev)
decay = [p_ for n, p_ in model.named_parameters() if p_.ndim >= 2 and n != "blend"]
no_decay = [p_ for n, p_ in model.named_parameters() if not (p_.ndim >= 2 and n != "blend")]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), fused=True)
warm = max(100, int(a.warmup * steps))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))

log = {"arch": a.arch, "args": vars(a), "cfg": dataclasses.asdict(cfg), "params": wowo.n_params(model),
       "kv_cache_numbers": wowo.kv_cache(a.arch, a.T) if not a.set else None, "steps": steps, "train": [], "evals": []}
start = 0
ckpt_path = out / "ckpt.pt"
if ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if ck["cfg"] != dataclasses.asdict(cfg) or ck["seed"] != a.seed or ck["arch"] != a.arch:
        raise SystemExit("the checkpoint was made with another architecture, config or seed: refusing to resume")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    start = ck["step"]
    log = json.loads((out / "log.json").read_text())
    log["train"] = [r for r in log["train"] if r[0] <= start]
    log["evals"] = [r for r in log["evals"] if r["step"] <= start]
if start >= target:
    raise SystemExit(f"already at step {start} >= --stop_at {target}")
print(f"{a.arch}: {log['params'] / 1e6:.2f}M parameters, steps {start} -> {target} of {steps}, {n_win} windows x "
      f"{a.T} bytes per step ({accum} micro-batches of {a.micro_B})", flush=True)

train_data, val_data = open_data()
batches = Batches(train_data, a.seed, n_win, a.T, dev)
val = ValSet(val_data, a.T, max(a.eval_windows, a.final_windows), cfg.chunk)
model.compile_layers()

# ------------------------------------------------------------------------------------ one micro-batch, graphed
static = torch.zeros(a.micro_B, a.T + 1, dtype=torch.long, device=dev)


def fwd_bwd():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(static[:, :-1])
    loss = F.cross_entropy(lg.float().flatten(0, 1), static[:, 1:].flatten())
    (loss / accum).backward()
    return loss.detach()


graph = None
if not a.no_graph:
    static.copy_(batches.get(start)[:a.micro_B])
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):  # compile and warm up outside the capture
            fwd_bwd()
    torch.cuda.current_stream().wait_stream(s)
    opt.zero_grad(set_to_none=False)  # the gradients exist before the capture: replays accumulate into them
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_loss = fwd_bwd()
    opt.zero_grad(set_to_none=False)


def micro_step(mb):
    static.copy_(mb)
    if graph is not None:
        graph.replay()
        return static_loss
    return fwd_bwd()


overhead = {"s": 0.0}  # seconds spent in evaluations and checkpoints (not training time)


def save(step):
    t = time.time()
    ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
          "arch": a.arch, "cfg": dataclasses.asdict(cfg), "seed": a.seed}
    torch.save(ck, out / "ckpt.pt.tmp")
    os.replace(out / "ckpt.pt.tmp", ckpt_path)
    (out / "log.json").write_text(json.dumps(log))
    overhead["s"] += time.time() - t


def evaluate(step, n):
    t = time.time()
    nll = nll_matrix(model, val, a.micro_B, n)
    overhead["s"] += time.time() - t
    return {"step": step, "windows": n, **summarize(nll, val)}, nll


# ------------------------------------------------------------------------------------ the loop
t0 = time.time()
train_s = log["train"][-1][4] if log["train"] else 0.0
for step in range(start, target):
    w = batches.get(step)
    opt.zero_grad(set_to_none=False)
    tot = torch.zeros((), device=dev)
    for m in range(accum):
        tot += micro_step(w[m * a.micro_B:(m + 1) * a.micro_B])
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip, foreach=True)
    opt.step()
    sched.step()
    done = step + 1
    bpb = (tot / accum).item() / LN2
    now = train_s + (time.time() - t0) - overhead["s"]  # pure training time, summed over resumed segments
    log["train"].append([done, round(bpb, 5), round(gn.item(), 4), sched.get_last_lr()[0], round(now, 1)])
    if not math.isfinite(bpb):
        save(step)
        raise SystemExit(f"non-finite loss at step {done}")
    if done % 10 == 0 or done == target:
        print(f"step {done:6d}/{target}  bpb {bpb:.4f}  lr {sched.get_last_lr()[0]:.2e}  {now / 60:.1f} min",
              flush=True)
    if done % a.eval_every == 0 and done != target:
        res, _ = evaluate(done, a.eval_windows)
        log["evals"].append(res)
        print(f"  eval ({a.eval_windows} windows): {res['all']:.4f} bpb", flush=True)
    if done % a.ckpt_every == 0 or done == target or stop["flag"]:
        save(done)
    if stop["flag"]:
        print(f"stopped at step {done}; the same command resumes", flush=True)
        sys.exit(3)

res, nll = evaluate(target, a.final_windows)
log["evals"].append({"step": target, "windows": a.eval_windows, **summarize(nll[:a.eval_windows], val)})
log["evals"].append(res)
log["final"] = res
log["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
np.savez_compressed(out / f"nll_{target}.npz", nll=nll.astype(np.float16))
save(target)
print(f"final ({a.final_windows} windows): {res['all']:.4f} bpb", flush=True)
