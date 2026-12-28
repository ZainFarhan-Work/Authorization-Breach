#!/usr/bin/env python3
"""
Runs the whole EAP-IG experiment unattended: one prompt type per GPU, all stages in order.
The Kaggle notebook calls this, but it works on any machine:

    python scripts/kaggle/run_all.py --model Qwen/Qwen3.5-4B --out results/circuits --hours 11
    python scripts/kaggle/run_all.py --model Qwen/Qwen3.5-4B --out trial/circuits --trial

A failing stage never stops the other prompt type, and never loses finished pairs. If time runs
out, run it again with --resume-from pointing at the old output, and it continues.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from interp.pipeline import (ACCURACY_PAIRS, FIND, STOPPED, VERIFY, agreement, low_warning, mean,   # noqa: E402
                             read_progress)

# ============================================================================
# CONFIG
# ============================================================================
PAIRS = ["refusal", "permission"]            # `question` barely changes the decision, so there is nothing to trace
TRIAL_LIMIT = 2                              # prompt pairs per stage with --trial
N_FIND = len(FIND["numbers"]) * len(FIND["styles"])
N_VERIFY = len(VERIFY["numbers"]) * len(VERIFY["styles"])
# Most important first, in case time runs out. name: (arguments, stage it needs, pairs in a full run)
STAGES = {
    "find": (["find"], None, N_FIND),
    "verify": (["verify"], "find", N_VERIFY),
    "accuracy": (["accuracy"], None, ACCURACY_PAIRS),
    "components": (["components"], None, N_FIND),
    "verify_toward_su": (["verify", "--toward-su"], "find", N_VERIFY),
}
# ============================================================================

print_lock = threading.Lock()


def say(pair, text):
    with print_lock:
        print(f"[{time.strftime('%H:%M')} {pair}] {text}", flush=True)


def progress_file(folder, stage, pair):
    name = f"verify_{pair}_toward_su" if stage == "verify_toward_su" else f"{stage}_{pair}"
    return folder / "progress" / f"{name}.jsonl"


def collect(source, folder):
    """Copy finished pairs from earlier runs (found anywhere under `source`) into this run's folder."""
    for old in sorted(Path(source).rglob("progress/*.jsonl")):
        if old.parents[1].name != folder.name or "trial" in old.parts or folder in old.parents:
            continue                                      # another model, a trial, or our own folder
        new = folder / "progress" / old.name
        new.parent.mkdir(parents=True, exist_ok=True)
        have, found = read_progress(new), 0
        # read_progress repairs a cut-off file, which a read-only input wouldn't allow, so read by hand
        with new.open("a") as f:
            for line in old.read_text().splitlines():
                try:
                    key = json.loads(line)["key"]
                except (ValueError, KeyError, TypeError):
                    continue
                if key not in have:
                    have[key], found = True, found + 1
                    f.write(line + "\n")
        print(f"continuing: {found} finished pairs from {old}")


def run(command, pair, gpu, log):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
                        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}     # its name in older PyTorch
    with log.open("a") as f:
        f.write(f"\n$ {' '.join(command[1:])}\n")
        p = subprocess.Popen(command, cwd=ROOT, env=env, text=True, errors="replace",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in p.stdout:
            if not line.strip() or "it/s]" in line or "?it/s" in line:       # progress bars
                continue
            f.write(line)
            f.flush()
            say(pair, line.rstrip())
        return p.wait()


def worker(pair, gpu, a, log, status):
    """All stages for one prompt type on one GPU."""
    python = [sys.executable, "-m"]
    if not a.skip_smoke:
        say(pair, f"checking the code on GPU {gpu}")
        code = run([*python, "interp.smoke", "--model", a.model, "--pair", pair], pair, gpu, log)
        status[pair, "smoke"] = "passed" if code == 0 else f"FAILED (exit code {code})"
        if code:
            say(pair, "the checks failed, so nothing else runs for this prompt type")
            return
    for stage, (arguments, needs, _) in STAGES.items():
        if needs and status.get((pair, needs)) != "done":
            status[pair, stage] = f"skipped, because {needs} did not finish"
            continue
        command = [*python, "interp.pipeline", *arguments, "--model", a.model, "--pair", pair, "--out", str(a.out)]
        command += ["--deadline", str(a.deadline)] + (["--limit", str(TRIAL_LIMIT)] if a.trial else [])
        t = time.time()
        code = run(command, pair, gpu, log)
        status[pair, stage] = {0: "done", STOPPED: "OUT OF TIME"}.get(code, f"FAILED (exit code {code})")
        say(pair, f"{stage}: {status[pair, stage]} after {(time.time() - t) / 60:.0f} min")
        if code == STOPPED:
            return


def summary(a, folder, status, gpus):
    print("\n" + "=" * 78)
    print(f"{'stage':<20}{'prompts':<12}{'pairs saved':>12}{'s/pair':>9}{'GPU GB':>8}   result")
    hours = {}
    for pair in PAIRS:
        if (pair, "smoke") in status:
            print(f"{'smoke':<20}{pair:<12}{'':>29}   {status[pair, 'smoke']}")
        for stage, (_, _, full) in STAGES.items():
            rows = list(read_progress(progress_file(folder, stage, pair)).values())
            seconds = sum(r["seconds"] for r in rows) / len(rows) if rows else 0
            hours[pair] = hours.get(pair, 0) + seconds * full / 3600
            peak = max((r["peak_gb"] for r in rows), default=0)
            print(f"{stage:<20}{pair:<12}{len(rows):>12}{seconds:>9.0f}{peak:>8.1f}   "
                  f"{status.get((pair, stage), 'not started')}")
    print("=" * 78)
    print("How well EAP-IG matches really cutting edges (1 = perfect), without the prompt's own edges:")
    for pair in PAIRS:
        rows = [r["data"] for r in read_progress(progress_file(folder, "accuracy", pair)).values()]
        if rows:
            value = mean([agreement(r["strongest"] + r["random"])[1] for r in rows])
            print(f"  {pair:<12}{value:.2f}{low_warning(value)}")
    good = all(status.get((p, s)) == "done" for p in PAIRS for s in STAGES)
    good &= all(v == "passed" for (_, s), v in status.items() if s == "smoke")
    if good and a.trial:
        total = max(hours.values()) if len(gpus) > 1 else sum(hours.values())
        print(f"TRIAL PASSED. The full run should take about {total:.1f} hours on {len(gpus)} GPU(s), "
              f"plus some minutes for loading the model.")
    elif good:
        print("ALL STAGES FINISHED.")
    else:
        print("NOT COMPLETE. Read the lines above. Finished pairs are saved, so a new run can continue from them.")
    return good


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", required=True, help="HuggingFace name or a local folder")
    a.add_argument("--out", type=Path, required=True, help="folder for the results")
    a.add_argument("--trial", action="store_true", help=f"only {TRIAL_LIMIT} prompt pairs per stage")
    a.add_argument("--hours", type=float, default=11, help="stop cleanly after this long")
    a.add_argument("--resume-from", type=Path, help="look here for the output of earlier runs")
    a.add_argument("--skip-smoke", action="store_true", help="don't check the code first")
    a = a.parse_args()
    a.out, a.deadline = a.out.resolve(), time.time() + a.hours * 3600
    folder, logs = a.out / a.model.rstrip("/").split("/")[-1], a.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if a.resume_from and not a.trial:
        collect(a.resume_from, folder)

    listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
    gpus = listed.stdout.split()
    if not gpus:
        raise SystemExit("No GPU found.")
    free, status = queue.Queue(), {}
    for g in gpus:
        free.put(g)

    def turn(pair):
        gpu = free.get()                                  # with one GPU, the second prompt type waits here
        try:
            worker(pair, gpu, a, logs / f"{pair}.log", status)
        finally:
            free.put(gpu)

    threads = [threading.Thread(target=turn, args=(p,)) for p in PAIRS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    raise SystemExit(0 if summary(a, folder, status, gpus) else 1)


if __name__ == "__main__":
    main()
