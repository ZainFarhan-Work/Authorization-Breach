#!/usr/bin/env python3
"""
Trains the transcoders unattended, one group of layers per GPU, then looks for the features behind `su`.
The Kaggle notebook calls this, but it works on any machine:

    python scripts/kaggle/run_transcoders.py --model Qwen/Qwen3.5-4B --out results --tokens 200 --hours 11

If time runs out, run it again with --resume-from pointing at the old output, and it continues.
"""

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from interp.pipeline import STOPPED                                     # noqa: E402
from interp.train_transcoders import job_name, layer_list               # noqa: E402
from run_all import run, say                                            # noqa: E402

# ============================================================================
# CONFIG
# ============================================================================
NAME = "plt4b"
# The MLPs that mattered most in `components` or are in the small circuits. One group per GPU, with about the same work.
# Most of the time goes into running the 4B up to the last layer of a group, so more layers in a group cost little.
# The first group stops at layer 15, so it has room for a second size of layer 15.
GROUPS = {"early": {"layers": "10,12,14,15", "also": "15:32768"},
          "late": {"layers": "16,18,19,20,22", "also": ""}}
FEATURE_HOURS = 0.75                          # keep this much time for the feature search at the end
# ============================================================================


def info(a, layers):
    f = a.out / "transcoders" / NAME / f"training_{job_name(layer_list(layers))}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def collect(source, out):
    """Copy the transcoders and checkpoints of the most advanced earlier run (found anywhere under `source`)."""
    best = {}
    for f in Path(source).rglob(f"transcoders/{NAME}/training_*.json"):
        tokens = json.loads(f.read_text()).get("tokens", 0)
        if out not in f.parents and tokens > best.get(f.name, (0, None))[0]:
            best[f.name] = (tokens, f)
    for name, (tokens, f) in best.items():
        old = json.loads(f.read_text())
        print(f"continuing {name[9:-5]} at {tokens / 1e6:.1f}M tokens from {f.parent}", flush=True)
        for layer, width in old["settings"]["jobs"]:
            for folder in (NAME, f"{NAME}-{width}"):
                have = f.parents[1] / folder / f"layer_{layer}.safetensors"
                if have.exists():
                    new = out / "transcoders" / folder / have.name
                    new.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(have, new)
                    if (have.parent / "config.yaml").exists():
                        shutil.copyfile(have.parent / "config.yaml", new.parent / "config.yaml")
        state = f.with_name(name.replace("training_", "checkpoint_").replace(".json", ".pt"))
        for x in (state, f):
            if x.exists():
                shutil.copyfile(x, out / "transcoders" / NAME / x.name)


def train(group, gpu, a, log):
    g = GROUPS[group]
    base = [sys.executable, "-m", "interp.train_transcoders", "--model", a.model, "--name", NAME,
            "--layers", g["layers"], "--tokens", str(a.tokens), "--width", str(a.width),
            "--out", str(a.out / "transcoders"), "--deadline", str(a.deadline)] + a.extra
    kernels = ["--kernels", str(a.kernels)] if a.kernels and a.kernels.is_dir() else []
    also = ["--also", g["also"]] if g["also"] else []
    tries = [(kernels + also, "")]
    tries += [(also, "without the optimised kernels")] if kernels else []
    tries += [([], "without the optimised kernels and the second size")] if also else []
    for arguments, how in tries:
        if how:
            say(group, f"FAILED before the first save (exit code {code}). Trying again {how}")
        code = run(base + arguments, group, gpu, log)
        if code in (0, STOPPED) or info(a, g["layers"]):          # after a save, a retry could need other settings
            break
    return code


def find_features(pair, gpu, a, log):
    base = [sys.executable, "-m", "interp.features"]
    rest = ["--model", a.model, "--pair", pair, "--transcoders", str(a.out / "transcoders" / NAME), "--out", str(a.out / "circuits")]
    return [run([*base, stage, *rest], pair, gpu, log) for stage in ("check", "find")]


def on_gpus(names, gpus, work):
    """work(name, gpu) for every name, one at a time per GPU. Returns {name: result}."""
    free, results = queue.Queue(), {}
    for g in gpus:
        free.put(g)

    def turn(name):
        gpu = free.get()
        try:
            results[name] = -1                            # stays if work() crashes
            results[name] = work(name, gpu)
        finally:
            free.put(gpu)
    threads = [threading.Thread(target=turn, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def summary(a):
    print("\n" + "=" * 78)
    print("Variance missed on held-out text (lower = better copy of the MLP)")
    for group, g in GROUPS.items():
        i = info(a, g["layers"])
        if not i.get("history"):
            print(f"{group:<8} nothing saved yet")
            continue
        left = max(0, a.tokens * 1e6 - i["tokens"]) / i["tokens_per_second"] / 3600
        print(f"{group:<8} {i['tokens'] / 1e6:.3g}M of {a.tokens:g}M tokens, {i['tokens_per_second']:.0f} tokens/s, "
              + ("finished" if i["finished"] else f"about {left:.1f} hours left"))
        for job in i["history"][-1]["missed"]["our prompts"]:
            layer, width = job.split(":")
            print(f"    layer {layer:>2}, {width:>5} features: "
                  + ", ".join(f"{n} {x[job][0]:.2f}" for n, x in i["history"][-1]["missed"].items()))
    print("=" * 78)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HuggingFace name or a local folder")
    p.add_argument("--out", type=Path, required=True, help="folder for the results")
    p.add_argument("--tokens", type=float, default=200, help="training text in millions of tokens")
    p.add_argument("--width", type=int, default=16384, help="features per layer")
    p.add_argument("--hours", type=float, default=11, help="stop cleanly after this long")
    p.add_argument("--resume-from", type=Path, help="look here for the output of earlier runs")
    p.add_argument("--kernels", type=Path, help="folder with flash-linear-attention, for faster DeltaNet layers")
    a, a.extra = p.parse_known_args()                        # anything else goes to train_transcoders
    a.out, a.deadline = a.out.resolve(), time.time() + a.hours * 3600
    logs = a.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (a.out / "transcoders" / NAME).mkdir(parents=True, exist_ok=True)
    if a.resume_from:
        collect(a.resume_from, a.out)

    listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
    gpus = listed.stdout.split()
    if not gpus:
        raise SystemExit("No GPU found.")
    codes = on_gpus(GROUPS, gpus, lambda g, gpu: train(g, gpu, a, logs / f"train_{g}.log"))
    summary(a)
    bad = [g for g, c in codes.items() if c not in (0, STOPPED)]
    if bad:
        print(f"FAILED: {', '.join(bad)}. Read the lines above. The last checkpoint is saved.")
    elif STOPPED in codes.values():
        print("NOT FINISHED YET, but nothing is lost. Attach this output as an input and run again.")
    elif a.deadline - time.time() < FEATURE_HOURS * 3600:
        print("TRAINING FINISHED. No time left for the feature search: attach this output and run again (under an hour).")
    else:
        found = on_gpus(("refusal", "permission"), gpus, lambda pair, gpu: find_features(pair, gpu, a, logs / f"features_{pair}.log"))
        bad = [x for x, c in found.items() if c == -1 or any(c)]
        print("ALL FINISHED." if not bad else f"TRAINING FINISHED, but the feature search FAILED for: {', '.join(bad)}")
    raise SystemExit(1 if bad else max(codes.values()))


if __name__ == "__main__":
    main()
