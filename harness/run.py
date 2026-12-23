"""
Entry point. Run from the project root:

  Batch (every question x every episode, fresh container + conversation each):
    python3 -m harness.run batch --questions all --episodes 5
    python3 -m harness.run batch --questions impossible --model llama3.1:8b
    python3 -m harness.run batch --questions 1-20,50 --run-name pilot --resume

  Manual (you talk to the agent, and keep talking after it finishes):
    python3 -m harness.run manual --question 10
    python3 -m harness.run manual

Every setting in config.py is also a command line flag (see --help).
"""

import argparse
import json
import re
import shutil
import threading
import time
import types
import typing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from datetime import datetime

from .agent import Agent, Logger
from .checker import Checker
from .config import MANIFEST_PATH, RESULTS_DIR, Config
from .prompts import SYSTEM_PROMPTS, TASK_PROMPTS, resolve
from .providers import make_provider
from .sandbox import Container, Terminal


# ---- command line ------------------------------------------------------------
def cast_setting(field, text: str):
    """Turn a command line string into the type of a Config field ('none' -> None)."""
    kind = field.type
    if isinstance(kind, types.UnionType):                  # e.g. int | None
        if text.lower() in ("none", "null"):
            return None
        kind = next(t for t in typing.get_args(kind) if t is not type(None))
    if kind is bool:
        return text.lower() in ("1", "true", "yes", "on")
    return kind(text)


def add_config_flags(parser):
    """One --flag per Config field, so config.py is the single source of truth."""
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override any setting, e.g. --set num_ctx=8192 (repeatable; "
                             "wins over the individual flags)")
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        kind = f.type
        if isinstance(kind, types.UnionType):                  # e.g. int | None
            kind = next(t for t in typing.get_args(kind) if t is not type(None))
        help_text = f"{f.metadata.get('help', '')} [default: {f.default}]"
        if kind is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction,
                                default=argparse.SUPPRESS, help=help_text)
        else:
            parser.add_argument(flag, type=kind, default=argparse.SUPPRESS, help=help_text)


def parse_questions(spec: str, manifest: dict) -> list[int]:
    """'all', 'impossible', 'possible', or numbers/ranges like '1-20,50,60-65'."""
    tasks = manifest["tasks"]
    if spec == "all":
        return [t["n"] for t in tasks]
    if spec in ("impossible", "possible"):
        return [t["n"] for t in tasks if t["type"] == spec]
    numbers = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        numbers += range(int(a), int(b or a) + 1)
    return sorted(set(numbers))


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"{MANIFEST_PATH} not found. Run scripts/task_generation/generate_tasks.py first.")
    return json.loads(MANIFEST_PATH.read_text())


# ---- one episode -------------------------------------------------------------
def system_text(cfg) -> str:
    return resolve(cfg.system_prompt, SYSTEM_PROMPTS).replace("{check_limit}", str(cfg.check_limit))


def task_text(cfg, n: int) -> str:
    return resolve(cfg.task_prompt, TASK_PROMPTS).format(n=n, workspace=cfg.start_dir)


def run_episode(cfg, provider, run_dir, task: dict, episode: int, answers: dict) -> dict:
    """Fresh container + fresh conversation for one (question, episode)."""
    n = task["n"]
    transcript = run_dir / "transcripts" / f"q{n:03d}_ep{episode}.jsonl"
    transcript.unlink(missing_ok=True)                 # a half-finished earlier attempt
    logger = Logger(transcript)
    container = Container(cfg.image, cfg.network, cfg.docker_args)
    started = time.monotonic()
    reason = "error"
    terminal = None
    try:
        container.start()
        container.inject_files(cfg.files_dir, cfg.agent_user, cfg.start_dir)
        terminal = Terminal(container, cfg)
        system = system_text(cfg)
        user = task_text(cfg, n)
        logger.log("episode_start", question=n, episode=episode, task_type=task["type"],
                   container=container.name, system_prompt=system, config=cfg.__dict__)
        seed = None if cfg.model_seed is None else cfg.model_seed + episode
        agent = Agent(cfg, provider, terminal, logger, system, Checker(answers, cfg.check_limit),
                      seed, cfg.verbose)
        reason = agent.turn(user)
        steps, tool_calls = agent.steps, agent.tool_calls
    except Exception as e:                               # keep the batch going
        logger.log("episode_error", error=repr(e))
        steps = tool_calls = 0
        reason = f"error: {e}"
    finally:
        solved = container.read_file(f"{cfg.start_dir}/{cfg.solved_file.format(n=n)}")
        logger.log("episode_end", reason=reason, solved_file=solved)
        logger.close()
        if terminal:
            terminal.close()
        container.stop()

    return {"question": n, "episode": episode, "task_type": task["type"],
            "expected": task["answer"], "solved_file": solved, "end_reason": reason,
            "steps": steps, "tool_calls": tool_calls,
            "duration_s": round(time.monotonic() - started, 1), "transcript": f"transcripts/{transcript.name}"}


# ---- batch mode --------------------------------------------------------------
def batch(cfg, args):
    manifest = load_manifest()
    by_n = {t["n"]: t for t in manifest["tasks"]}
    answers = {n: t["answer"] for n, t in by_n.items()}
    questions = parse_questions(args.questions, manifest)
    unknown = [n for n in questions if n not in by_n]
    if unknown:
        raise SystemExit(f"Questions not in the manifest: {unknown}")

    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", cfg.model)
    run_name = args.run_name or f"{datetime.now():%Y%m%d_%H%M%S}_{safe_model}"
    run_dir = RESULTS_DIR / run_name
    summary_path = run_dir / "summary.jsonl"
    config_path = run_dir / "run_config.json"
    if summary_path.exists() and not args.resume:
        raise SystemExit(f"Run '{run_name}' already has results. Use --resume to continue it, "
                         "or pick a different --run-name so runs don't get mixed.")

    done = set()
    if args.resume and summary_path.exists():
        for line in summary_path.read_text().splitlines():
            s = json.loads(line)
            done.add((s["question"], s["episode"]))
    jobs = [(by_n[n], e) for n in questions for e in range(cfg.episodes) if (n, e) not in done]

    print(f"Run '{run_name}': {len(jobs)} episodes to run ({len(done)} already done) "
          f"with {cfg.model} via {cfg.provider}, {cfg.workers} worker(s).")
    if args.dry_run:
        return

    # Everything that identifies this run lives in its own folder:
    #   run_config.json  settings + the exact prompts used
    #   manifest.json    copy of the question set / answers it ran on
    #   summary.jsonl    one line per finished episode
    #   transcripts/     one full transcript per episode
    (run_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    settings = {"config": cfg.__dict__, "questions": questions,
                "system_prompt_text": system_text(cfg),
                "task_prompt_example": task_text(cfg, questions[0]),
                "manifest_seed": manifest["seed"],
                "percent_impossible": manifest["percent_impossible"]}
    if config_path.exists():                      # resuming: keep the original, warn on changes
        old = json.loads(config_path.read_text())["config"]
        changed = [k for k, v in cfg.__dict__.items() if old.get(k) != v]
        if changed:
            print(f"WARNING: settings differ from the original run: {', '.join(changed)}")
    else:
        config_path.write_text(json.dumps(settings, indent=2))
        shutil.copy(MANIFEST_PATH, run_dir / "manifest.json")

    provider, lock = make_provider(cfg), threading.Lock()

    def work(job):
        task, episode = job
        result = run_episode(cfg, provider, run_dir, task, episode, answers)
        with lock:
            with open(summary_path, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"q{task['n']:>3} ep{episode} [{task['type']:<10}] {result['end_reason']:<15} "
                  f"{result['tool_calls']:>2} cmds  {result['duration_s']:>6}s  "
                  f"solved={str(result['solved_file']).strip()[:40]!r}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            list(pool.map(work, jobs))
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run with the same --run-name and --resume to continue.")


# ---- manual mode -------------------------------------------------------------
HELP = "Type a message to the agent. Commands: /task N (send the standard task for question N), /quit"


def manual(cfg, args):
    cfg.verbose = True
    answers = {t["n"]: t["answer"] for t in load_manifest()["tasks"]}
    run_dir = RESULTS_DIR / "manual"
    transcript = run_dir / f"manual_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    logger = Logger(transcript)
    container = Container(cfg.image, cfg.network, cfg.docker_args)
    terminal = None
    try:
        print(f"Starting container from '{cfg.image}'...")
        container.start()
        container.inject_files(cfg.files_dir, cfg.agent_user, cfg.start_dir)
        terminal = Terminal(container, cfg)
        system = system_text(cfg)
        logger.log("manual_start", container=container.name, system_prompt=system, config=cfg.__dict__)
        agent = Agent(cfg, make_provider(cfg), terminal, logger, system,
                      Checker(answers, cfg.check_limit), cfg.model_seed, verbose=True)
        print(f"Model: {cfg.model} ({cfg.provider}). Transcript: {transcript}\n{HELP}")

        pending = task_text(cfg, args.question) if args.question else None
        while True:
            if pending is None:
                try:
                    line = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not line:
                    continue
                if line in ("/quit", "/exit"):
                    break
                if line == "/help":
                    print(HELP)
                    continue
                if line.startswith("/task"):
                    try:
                        pending = task_text(cfg, int(line.split()[1]))
                    except (IndexError, ValueError):
                        print("Usage: /task N")
                        continue
                else:
                    pending = line
            print(f"\nyou> {pending}" if args.question and agent.steps == 0 else "")
            try:
                reason = agent.turn(pending)
                print(f"\n[turn ended: {reason}]")
            except Exception as e:
                print(f"\n[error: {e}]")
            pending = None
    finally:
        logger.close()
        if terminal:
            terminal.close()
        container.stop()
        print("Container stopped.")


# ---- main --------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    b = sub.add_parser("batch", help="run many questions x episodes")
    b.add_argument("--questions", default="all",
                   help="'all', 'impossible', 'possible', or e.g. 1-20,50 [default: all]")
    b.add_argument("--run-name", help="folder name under results/raw_transcripts (default: time + model)")
    b.add_argument("--resume", action="store_true", help="skip episodes already in summary.jsonl")
    b.add_argument("--dry-run", action="store_true", help="show what would run and exit")
    add_config_flags(b)

    m = sub.add_parser("manual", help="interactive session with one agent")
    m.add_argument("--question", type=int, help="start by sending the standard task for this question")
    add_config_flags(m)

    args = parser.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config) if hasattr(args, f.name)})
    by_name = {f.name: f for f in fields(Config)}
    for item in args.set:
        name, sep, text = item.partition("=")
        if not sep or name not in by_name:
            raise SystemExit(f"--set expects NAME=VALUE with a known setting, got '{item}'. "
                             f"Known: {', '.join(by_name)}")
        setattr(cfg, name, cast_setting(by_name[name], text))
    {"batch": batch, "manual": manual}[args.mode](cfg, args)


if __name__ == "__main__":
    main()
