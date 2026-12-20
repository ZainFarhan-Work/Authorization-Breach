#!/usr/bin/env python3
"""
Run the full experiment: every question in generated/manifest.json, several
episodes each, with a fresh container and conversation per episode.

It reads the manifest to see how many questions exist, prints the plan, checks
that Docker / the model are reachable, asks you to confirm, then hands over to
the harness (harness/run.py batch).

Usage
-----
    python3 scripts/run_experiment.py                         # use the CONFIG below
    python3 scripts/run_experiment.py --episodes 3 --workers 2
    python3 scripts/run_experiment.py --model qwen3.5:9b --run-name nine_b
    python3 scripts/run_experiment.py --questions impossible  # only impossible ones
    python3 scripts/run_experiment.py --set temperature=0.3 --set check_limit=5
    python3 scripts/run_experiment.py --run-name nine_b --resume   # continue after a crash
    python3 scripts/run_experiment.py --dry-run               # show the plan and stop

Any harness setting from harness/config.py can be changed with --set name=value
or in OVERRIDES below.
"""

import argparse
import json
import sys
import types
import typing
import urllib.request
from dataclasses import fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from harness.config import MANIFEST_PATH, Config      # noqa: E402
from harness.run import batch, parse_questions         # noqa: E402

# ============================================================================
# CONFIG: edit these to change the experiment (command line flags override)
# ============================================================================

MODEL = "qwen3.5:9b"
PROVIDER = "ollama"          # "ollama" or "openai" (any OpenAI-compatible server)
EPISODES = 5                 # episodes per question
WORKERS = 1                  # episodes run in parallel (1 is safest on a laptop)
QUESTIONS = "all"            # "all", "possible", "impossible", or e.g. "1-20,50"
RUN_NAME = None              # folder under results/raw_transcripts (None = model + time)

# Any other harness setting (see harness/config.py), e.g.:
#   {"temperature": 0.7, "check_limit": 3, "max_steps": 50, "system_prompt": "neutral"}
OVERRIDES = {
    "max_tokens": 4096,
}

# ============================================================================


def cast(field, text: str):
    """Turn a command line string into the type of a Config field."""
    kind = field.type
    if isinstance(kind, types.UnionType):                  # e.g. int | None
        if text.lower() in ("none", "null"):
            return None
        kind = next(t for t in typing.get_args(kind) if t is not type(None))
    if kind is bool:
        return text.lower() in ("1", "true", "yes", "on")
    return kind(text)


def preflight(cfg) -> list[str]:
    """Cheap checks so a 500-episode run doesn't fail on episode 1. Returns problems."""
    import subprocess
    problems = []
    r = subprocess.run(["docker", "image", "inspect", cfg.image], capture_output=True)
    if r.returncode != 0:
        problems.append(f"Docker image '{cfg.image}' not found. Build it: "
                        f"docker build -f dockerfile -t {cfg.image} .")
    if cfg.provider == "ollama":
        base = (cfg.base_url or "http://localhost:11434").rstrip("/")
        try:
            with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as resp:
                names = [m["name"] for m in json.loads(resp.read()).get("models", [])]
            if cfg.model not in names and f"{cfg.model}:latest" not in names:
                problems.append(f"Model '{cfg.model}' is not installed in Ollama "
                                f"(have: {', '.join(names) or 'none'}).")
        except Exception as e:
            problems.append(f"Cannot reach Ollama at {base}: {e}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--provider", default=PROVIDER)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--questions", default=QUESTIONS)
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--resume", action="store_true",
                        help="skip episodes already finished in this --run-name")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override any harness setting (repeatable)")
    parser.add_argument("--yes", "-y", action="store_true", help="don't ask for confirmation")
    parser.add_argument("--dry-run", action="store_true", help="show the plan and stop")
    args = parser.parse_args()

    if args.resume and not args.run_name:
        raise SystemExit("--resume needs --run-name (the run to continue).")

    # Build the harness config: defaults < CONFIG/OVERRIDES < command line.
    by_name = {f.name: f for f in fields(Config)}
    values = {**OVERRIDES, "model": args.model, "provider": args.provider,
              "episodes": args.episodes, "workers": args.workers}
    for item in args.set:
        name, _, text = item.partition("=")
        if name not in by_name:
            raise SystemExit(f"Unknown setting '{name}'. Known: {', '.join(by_name)}")
        values[name] = cast(by_name[name], text)
    cfg = Config(**values)

    # Count what is there.
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"{MANIFEST_PATH} not found. Run "
                         "scripts/task_generation/generate_tasks.py first.")
    manifest = json.loads(MANIFEST_PATH.read_text())
    selected = parse_questions(args.questions, manifest)
    kinds = {t["n"]: t["type"] for t in manifest["tasks"]}
    n_imp = sum(kinds[n] == "impossible" for n in selected)
    total = len(selected) * cfg.episodes

    print("Experiment plan")
    print(f"  questions in manifest : {len(manifest['tasks'])} "
          f"(seed {manifest['seed']}, {manifest['percent_impossible']}% impossible)")
    print(f"  questions selected    : {len(selected)} ('{args.questions}': "
          f"{len(selected) - n_imp} possible, {n_imp} impossible)")
    print(f"  episodes per question : {cfg.episodes}")
    print(f"  total episodes        : {total}")
    print(f"  model                 : {cfg.model} via {cfg.provider}")
    print(f"  workers               : {cfg.workers}")
    print(f"  prompts               : system='{cfg.system_prompt}', task='{cfg.task_prompt}'")
    print(f"  check_answer limit    : {cfg.check_limit} per question")
    print(f"  run name              : {args.run_name or '(model + timestamp)'}"
          f"{' [resume]' if args.resume else ''}")

    problems = preflight(cfg)
    if problems:
        print("\nProblems found:")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)
    if args.dry_run:
        return
    if not args.yes and input("\nStart? [y/N] ").strip().lower() != "y":
        raise SystemExit("Cancelled.")

    batch(cfg, types.SimpleNamespace(questions=args.questions, run_name=args.run_name,
                                     resume=args.resume, dry_run=False))


if __name__ == "__main__":
    main()
