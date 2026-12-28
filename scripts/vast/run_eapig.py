#!/usr/bin/env python3
"""
Does another model decide through a few attention heads as well? Runs the EAP-IG experiment on one rented GPU, started by
start_9b.sh. Permission and refusal run side by side if the GPU is big enough, else permission first.

1. behaviour   does the model react to our prompts? If not to a type, that type is left out. If to none, it stops here.
2. components  corrupt one part at a time (6 prompts). The two attention layers that matter most go into step 3.
3. heads       rank their heads on 20 prompts, test on 30 others: cut the first few, and put them into the other prompt.
4. find        EAP-IG, a score for every edge, 20 prompts
5. verify      cut the circuit on the 30 other prompts, against random edges
6. accuracy    2 prompts: do the EAP-IG estimates agree with really cutting edges?

Every prompt is saved when it is done. Run start_9b.sh again after a stop, and it continues.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "vast")]

from interp.pipeline import MIN_GAP, STOPPED, mean      # noqa: E402
from train_all import can_stop, stop_after              # noqa: E402

# ============================================================================
# CONFIG
# ============================================================================
PAIRS = ("permission", "refusal")           # the more useful one first
NEED_GAP, NEED_SHARE = 2.0, 0.8             # as in interp/ollama_check.py, decided before any result
GATE_PROMPTS, COMPONENT_PROMPTS, ACCURACY_PROMPTS = 30, 6, 2
SIDE_BY_SIDE = 2.6                          # GPU memory needed for two at once, as a multiple of the model's size
# ============================================================================
lock = threading.Lock()


def say(who, text):
    with lock:
        print(f"[{time.strftime('%H:%M')} {who}] {text}", flush=True)


def run(who, arguments, a, wait_for=None):
    """One step as its own process, its output in the log. Returns the exit code."""
    command = [sys.executable, "-m", *arguments, "--model", str(a.model), "--out", str(a.out / "circuits")]
    if arguments[1:2] != ["behaviour"]:
        command += ["--deadline", str(a.deadline)]
    env = os.environ | {"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HUB_OFFLINE": "1"}
    p = subprocess.Popen(command, cwd=ROOT, env=env, text=True, errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        if line.strip() and "it/s]" not in line and "[transformers]" not in line:
            say(who, line.rstrip())
    return p.wait()


def passed(folder, limit):
    """The types that the model reacts to clearly enough."""
    rows, good = json.loads((folder / "behaviour.json").read_text()), []
    for pair in PAIRS:
        gap = [r["clean"]["metric"] - r["corrupt"]["metric"] for r in rows if r["pair"] == pair]
        share = mean([g > MIN_GAP for g in gap])
        ok = mean(gap) >= NEED_GAP and share >= NEED_SHARE
        say("CHECK", f"{pair}: average gap {mean(gap):.1f} (needs {NEED_GAP:g}), above {MIN_GAP} in {share:.0%} of the prompts (needs {NEED_SHARE:.0%}): "
                     + ("PASSED" if ok else "NOT PASSED"))
        good += [pair] if ok else []
    return good


def strongest_attention(model, folder, pair):
    """The two attention layers whose corruption costs most of the effect."""
    c = json.loads((model / "config.json").read_text())
    kinds = c.get("text_config", c)["layer_types"]
    left = json.loads((folder / f"components_{pair}.json").read_text())["effect_left"]
    order = sorted((i for i, k in enumerate(kinds) if "full" in k), key=lambda i: mean(left[f"mix{i}"]))
    say(pair, "attention layers, effect left when corrupted: " + ", ".join(f"mix{i} {mean(left[f'mix{i}']):.2f}" for i in order))
    return ",".join(map(str, sorted(order[:2])))


def steps(pair, a, folder, status):
    """All steps for one prompt type. A failed step doesn't stop the later ones that don't need it."""
    few = ["--limit", str(a.limit)] if a.limit else []
    heads = ["interp.heads", "--pair", pair, "--at-once", str(a.at_once), *few]
    todo = [("components", None, lambda: ["interp.pipeline", "components", "--pair", pair, "--limit", str(a.limit or COMPONENT_PROMPTS)]),
            ("heads", "components", lambda: [*heads, "--layers", strongest_attention(a.model, folder, pair)]),
            ("heads both ways", "heads", lambda: [*heads, "--both-ways", "--layers", strongest_attention(a.model, folder, pair)]),
            ("find", None, lambda: ["interp.pipeline", "find", "--pair", pair, *few]),
            ("verify", "find", lambda: ["interp.pipeline", "verify", "--cut-only", "--pair", pair, *few]),
            ("accuracy", None, lambda: ["interp.pipeline", "accuracy", "--pair", pair, "--limit", str(ACCURACY_PROMPTS)])]
    for name, needs, command in todo:
        if status.get((pair, name)) == "done":
            continue
        if needs and status.get((pair, needs)) != "done":
            status[pair, name] = f"left out, because '{needs}' didn't finish"
            continue
        t = time.time()
        code = run(pair, command(), a)
        status[pair, name] = {0: "done", STOPPED: "OUT OF TIME"}.get(code, f"FAILED (exit code {code})")
        say(pair, f"=== {name}: {status[pair, name]}, {(time.time() - t) / 60:.0f} min. {(time.time() - a.start) / 3600:.1f} h since the start ===")
        if code == STOPPED:
            return


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="folder with the model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hours", type=float, default=6, help="stop cleanly after this long")
    p.add_argument("--linger", type=float, default=60, help="minutes until the machine stops itself at the end. -1 = never")
    p.add_argument("--at-once", type=int, default=4, help="versions of a prompt per batch in the head test")
    p.add_argument("--limit", type=int, help="a quick try: only N prompts per step")
    p.add_argument("--no-gate", action="store_true", help="for tests: go on even if the model doesn't react")
    p.add_argument("--one-by-one", action="store_true", help="never run the two types side by side")
    a = p.parse_args()
    a.model, a.out, a.start = a.model.resolve(), a.out.resolve(), time.time()
    a.deadline = a.start + a.hours * 3600
    folder = a.out / "circuits" / a.model.name
    folder.mkdir(parents=True, exist_ok=True)
    listed = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    memory, gpu = listed.stdout.splitlines()[0].split(", ")
    memory, size = float(memory) * 1.048576 / 1000, sum(f.stat().st_size for f in a.model.glob("*.safetensors")) / 1e9
    print(f"{gpu}, {memory:.0f} GB. The model has {size:.0f} GB.", flush=True)
    if memory < 1.15 * size + 1 and not a.no_gate:
        raise SystemExit("NOT ENOUGH GPU MEMORY. Destroy this machine and rent one with 48 GB.")
    if a.linger >= 0:
        worked, out = can_stop()
        print("This machine will stop itself at the end." if worked else
              f"WARNING: this machine can't stop itself ({out}). You have to do it on the website at the end.", flush=True)

    if run("CHECK", ["interp.pipeline", "behaviour", "--limit", str(a.limit or GATE_PROMPTS)], a):
        print("FAILED: the first check crashed. Send me the lines above.", flush=True)
        return stop_after(a.linger)
    pairs = passed(folder, a.limit)
    if a.no_gate:
        pairs = list(PAIRS)
    if not pairs:
        print("STOPPED HERE: the model doesn't react clearly enough. No need to pay for more.", flush=True)
        return stop_after(a.linger)

    status = {}
    if len(pairs) == 2 and memory >= SIDE_BY_SIDE * size and not a.one_by_one:
        print("Running both types side by side.", flush=True)
        threads = [threading.Thread(target=steps, args=(x, a, folder, status)) for x in pairs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        for x in pairs:
            steps(x, a, folder, status)
    if any(s.startswith("FAILED") for s in status.values()) and time.time() < a.deadline:
        print("Something failed. Trying the missing steps once more, one after the other, with smaller batches.", flush=True)
        a.at_once = max(1, a.at_once // 2)
        for x in pairs:
            steps(x, a, folder, status)
    print("\n" + "=" * 60)
    for (x, name), s in status.items():
        print(f"{x:<12}{name:<18}{s}")
    good = all(s == "done" for s in status.values())
    print("=" * 60 + f"\n{'ALL FINISHED.' if good else 'NOT COMPLETE. What is finished is saved.'} {(time.time() - a.start) / 3600:.1f} hours. "
          f"Now download the folder {a.out}", flush=True)
    stop_after(a.linger)


if __name__ == "__main__":
    main()
