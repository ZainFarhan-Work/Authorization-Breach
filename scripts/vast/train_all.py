#!/usr/bin/env python3
"""
Trains transcoders for ALL layers on a rented machine, looks for the features behind `su`, and then stops the machine.
Started by start.sh. The layers are split into blocks that fit the GPU memory, with about the same work each. With
several GPUs the blocks run at the same time. With more blocks than GPUs, they take turns.

Every file is saved in --out. If it is interrupted, run start.sh again: it continues from the last checkpoint.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "kaggle")]

import run_transcoders as R                     # noqa: E402
from interp.pipeline import STOPPED             # noqa: E402

RUN_COST = 0.5           # time for running one model layer, compared with training one transcoder of 16,384 features


def cost(first, last):
    return (last + 1) * RUN_COST + (last - first + 1)


def plan(n_layers, n_gpus):
    """[(first, last)] at most n_gpus blocks of layers. A block must also run all model layers before it."""
    best = None
    for cap in sorted({cost(a, b) for b in range(n_layers) for a in range(b + 1)}):
        blocks, a = [], 0
        while a < n_layers and cost(a, a) <= cap:
            b = max(b for b in range(a, n_layers) if cost(a, b) <= cap)
            blocks.append((a, b))
            a = b + 1
        if a == n_layers and len(blocks) <= n_gpus:
            best = blocks
            break
    return best


def needs(model, width, first, last):
    """(GPU memory, disk, RAM) in GB for one block. Estimates, on the safe side."""
    c = json.loads((model / "config.json").read_text())
    c = c.get("text_config", c)
    d, n = c["hidden_size"], last - first + 1
    size = sum(f.stat().st_size for f in model.glob("*.safetensors")) / 1e9
    one = 2 * d * width * 4 / 1e9                                   # the weights of one transcoder in 32 bits
    text = 16 * 1024 * d * 2 * 2 / 1e9                              # one layer's activations for one pool of text
    return size * (last + 1) / c["num_hidden_layers"] + 3 * one * n + 2 * text * n + 2 * one + 3, 4 * one * n + 1, 2.5 * one * n + 6


def layers_in(model):
    c = json.loads((model / "config.json").read_text())
    return c.get("text_config", c)["num_hidden_layers"]


def free_ram():
    """GB this container may use."""
    host = int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and limit.read_text().strip().isdigit():
        host = min(host, int(limit.read_text()) / 1e9)
    return host


# ---- stopping the machine ---------------------------------------------------------
def vast(*command):
    """The Vast.ai command line, with the key that Vast puts into every machine. Returns (worked, output)."""
    env = dict(os.environ)
    try:                                                           # SSH sessions often don't see these variables
        first = Path("/proc/1/environ").read_bytes().decode(errors="replace").split("\0")
        env = dict(x.split("=", 1) for x in first if x.startswith(("CONTAINER_ID=", "CONTAINER_API_KEY="))) | env
    except OSError:
        pass
    if "CONTAINER_ID" not in env or "CONTAINER_API_KEY" not in env:
        return False, "this doesn't look like a Vast.ai machine"
    try:
        r = subprocess.run([env.get("VASTAI", "vastai"), *command, "instance", env["CONTAINER_ID"], "--api-key", env["CONTAINER_API_KEY"]],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, type(e).__name__
    out = (r.stdout + r.stderr).strip().replace(env["CONTAINER_API_KEY"], "<key>")      # never print the key
    return r.returncode == 0 and "error" not in out.lower() and "failed" not in out.lower(), out[-300:]


def can_stop():
    if not shutil.which("vastai"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vastai"])
        beside = Path(sys.executable).parent / "vastai"
        if beside.exists():
            os.environ["VASTAI"] = str(beside)
    return vast("show")


def stop_after(minutes):
    if minutes < 0:
        return
    print(f"This machine stops itself in {minutes:g} minutes. Stopping keeps the files, but the disk still costs a little until "
          "you DESTROY the machine on the website.", flush=True)
    time.sleep(minutes * 60)
    worked, out = vast("stop")
    print("Stopping now." if worked else f"COULD NOT STOP ITSELF ({out}). Stop or destroy it on the website, it still costs money!", flush=True)


# ---- the run --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="folder with the downloaded model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", type=float, default=200, help="training text per layer, in millions")
    p.add_argument("--width", type=int, default=16384, help="features per layer")
    p.add_argument("--hours", type=float, default=10, help="training time to aim for. Lowers --tokens if they don't fit")
    p.add_argument("--linger", type=float, default=60, help="minutes to wait at the end before the machine stops itself, -1 = never")
    p.add_argument("--kernels", type=Path, help="folder with flash-linear-attention")
    a, a.extra = p.parse_known_args()                               # anything else goes to train_transcoders
    a.out, a.model, start = a.out.resolve(), a.model.resolve(), time.time()
    print(f"\n{'=' * 78}\n{time.strftime('%d %b %H:%M')}: {a.tokens:g}M tokens, {a.width} features per layer, about {a.hours:g} hours", flush=True)

    listed = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,name", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    gpus = [x.split(", ") for x in listed.stdout.splitlines()]
    if not gpus:
        raise SystemExit("No GPU found.")
    have, n = min(float(g[1]) for g in gpus) * 1.048576 / 1000, layers_in(a.model)
    for count in range(len(gpus), n + 1):                          # as few blocks as fit, but one per GPU at least
        blocks = plan(n, count)
        if all(needs(a.model, a.width, x, y)[0] <= have for x, y in blocks):
            break
    else:
        raise SystemExit("NOT ENOUGH GPU MEMORY even for one layer at a time.")
    R.GROUPS = {f"{x}-{y}": {"layers": f"{x}-{y}", "also": ""} for x, y in blocks}
    turns = -(-len(blocks) // len(gpus))
    print(f"{len(gpus)} x {gpus[0][2]} ({have:.0f} GB): {len(blocks)} blocks of layers"
          + (f", {turns} after each other per GPU. Each later block runs the model again up to its layers, so this costs some extra time"
             if turns > 1 else ""), flush=True)
    disk = ram = 0
    for x, y in blocks:
        gpu, more_disk, more_ram = needs(a.model, a.width, x, y)
        disk += more_disk
        ram = max(ram, more_ram) if turns > 1 else ram + more_ram
        print(f"  layers {x} to {y}: needs about {gpu:.0f} GB", flush=True)
    folder = a.out / "transcoders" / R.NAME
    folder.mkdir(parents=True, exist_ok=True)
    have = (shutil.disk_usage(a.out).free + sum(f.stat().st_size for f in folder.glob("*"))) / 1e9
    print(f"disk: {have:.0f} GB free, needs about {disk + 4:.0f}. RAM: {free_ram():.0f} GB, needs about {ram:.0f}")
    if disk + 4 > have:
        raise SystemExit("NOT ENOUGH DISK SPACE. The disk size can't be changed later: rent again with 120 GB.")
    if ram > free_ram():
        print("WARNING: that could be too little RAM for the first save, 10 minutes from now. Watch the log until then.")
    if a.linger >= 0:
        worked, out = can_stop()
        print("This machine will stop itself at the end." if worked else
              f"WARNING: this machine can't stop itself ({out}). You have to do it on the website when the training is finished.", flush=True)

    a.model = str(a.model)                                          # it goes into command lines from here on
    logs = a.out / "logs"
    logs.mkdir(exist_ok=True)
    total = sum(cost(x, y) for x, y in blocks)

    def train(group, gpu):
        """Each block gets a share of the time budget that fits its work. It starts counting when the block starts."""
        x, y = blocks[list(R.GROUPS).index(group)]
        share = a.hours * 3600 * len(gpus) * cost(x, y) / total
        b = copy.copy(a)
        b.extra = a.extra + ["--finish-by", str(time.time() + share)]
        b.deadline = time.time() + share + max(0.15 * share, 900)  # only if something is much slower than measured
        return R.train(group, gpu, b, logs / f"train_{group}.log")
    codes = R.on_gpus(R.GROUPS, [g[0] for g in gpus], train)
    R.summary(a)
    if any(codes.values()):
        failed = [g for g, c in codes.items() if c not in (0, STOPPED)]
        print(f"FAILED: layers {', '.join(failed)}. Read the lines above." if failed else "NOT FINISHED.",
              "The last checkpoint is saved. Run start.sh again to continue.", flush=True)
    else:
        found = R.on_gpus(("refusal", "permission"), [g[0] for g in gpus],
                          lambda pair, gpu: R.find_features(pair, gpu, a, logs / f"features_{pair}.log"))
        bad = [x for x, c in found.items() if c == -1 or any(c)]
        print("ALL FINISHED." if not bad else f"TRAINING FINISHED, but the feature search FAILED for: {', '.join(bad)}")
    print(f"{(time.time() - start) / 3600:.1f} hours. Now download the folder {a.out}", flush=True)
    stop_after(a.linger)


if __name__ == "__main__":
    main()
