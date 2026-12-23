#!/usr/bin/env python3
"""
Build the environment on a rented GPU machine, but only what is missing.

It runs the same checks as check_env.py, installs/downloads whatever failed,
then re-checks in a fresh process. If everything is already fine it does nothing.
Copy BOTH files (check_env.py and setup_env.py) to the machine, same folder.

Usage
-----
    python3 setup_env.py --dry-run                   # show what it would do, change nothing
    python3 setup_env.py                             # fix what is missing
    python3 setup_env.py --models Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B
    python3 setup_env.py --with-kernels              # also install the fast DeltaNet kernels
    python3 setup_env.py --transformers-from-source  # if released transformers lacks Qwen3.5
    python3 setup_env.py --smoke                     # finish with a forward-pass test
    python3 setup_env.py --require-docker            # also demand Docker (it is only reported, never installed)
    python3 setup_env.py --force                     # run the install steps even if ready

What it will NOT do: install GPU drivers, or touch a working PyTorch. If PyTorch
is installed but cannot see the GPU, that is a driver/image problem: pick another image.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import check_env

HERE = Path(__file__).resolve().parent

# The fast DeltaNet kernels. Off by default: the fast path may block hooks/gradients.
KERNEL_PACKAGES = {"flash-linear-attention", "causal-conv1d"}
TRANSFORMERS_SOURCE = "git+https://github.com/huggingface/transformers"
DOWNLOAD_CODE = ("import sys; from huggingface_hub import snapshot_download; "
                 "snapshot_download(sys.argv[1], ignore_patterns=['*.gguf', 'original/*'])")


def show(cmd):
    print("  $ " + " ".join(shlex.quote(c) for c in cmd), flush=True)


def run(cmd, dry_run) -> bool:
    show(cmd)
    return True if dry_run else subprocess.run(cmd).returncode == 0


def fresh_results(args) -> list[check_env.Result]:
    """Run check_env.py in a new process so newly installed packages are seen."""
    cmd = [sys.executable, str(HERE / "check_env.py"), "--json", "--models", *args.models,
           "--min-vram-gb", str(args.min_vram_gb), "--min-disk-gb", str(args.min_disk_gb)]
    if args.require_docker:
        cmd.append("--require-docker")
    out = subprocess.run(cmd, capture_output=True, text=True)
    return [check_env.Result(**d) for d in json.loads(out.stdout)]


def failures(results):
    return [r for r in results if r.status == "fail"]


def collect(results, kind, only_failing=True):
    items = []
    for r in results:
        if r.fix and r.fix[0] == kind and (r.status == "fail" or not only_failing):
            items += r.fix[1]
    return items


def pip_install(args, packages):
    """Install packages; kernels get their own (non-fatal) steps."""
    pip = [sys.executable, "-m", "pip", "install", *shlex.split(args.pip_args)]
    normal = [p for p in packages if p != "causal-conv1d"]
    ok = True
    if normal:
        ok = run(pip + normal, args.dry_run) and ok
    if "causal-conv1d" in packages:                  # compiles CUDA code; may fail, that's fine
        if not run(pip + ["--no-build-isolation", "causal-conv1d"], args.dry_run):
            print("  (causal-conv1d failed to build; the torch fallback will be used)")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=check_env.MODELS)
    parser.add_argument("--min-vram-gb", type=float, default=check_env.MIN_VRAM_GB)
    parser.add_argument("--min-disk-gb", type=float, default=check_env.MIN_FREE_DISK_GB)
    parser.add_argument("--with-kernels", action="store_true",
                        help="also install flash-linear-attention and causal-conv1d")
    parser.add_argument("--transformers-from-source", action="store_true",
                        help="install transformers from GitHub main instead of the release")
    parser.add_argument("--pip-args", default="", help="extra arguments for every pip call, "
                        "e.g. '--break-system-packages'")
    parser.add_argument("--smoke", action="store_true", help="finish with a forward-pass test")
    parser.add_argument("--require-docker", action="store_true",
                        help="treat missing Docker as a failure (setup cannot install it for you)")
    parser.add_argument("--force", action="store_true", help="install steps run even if ready")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    args = parser.parse_args()

    print("== Checking the current state ==")
    results = fresh_results(args)
    for r in results:
        if r.status != "ok":
            print(f"  [{r.status.upper():<4}] {r.name}: {r.detail}")
    if not failures(results) and not args.force:
        print("\nAlready ready: nothing to install. (Run check_env.py for the full report.)")
        sys.exit(0)

    # ---- step 1: Python packages ------------------------------------------------
    packages = collect(results, "pip")
    for name in collect(results, "pip-optional", only_failing=False):
        if name not in KERNEL_PACKAGES or args.with_kernels:
            packages.append(name)
    if args.with_kernels:
        packages += [k for k in KERNEL_PACKAGES if k not in packages]
    packages = list(dict.fromkeys(packages))
    print("\n== Step 1: Python packages ==")
    if packages:
        pip_install(args, packages)
    else:
        print("  nothing to install")

    # ---- step 2: transformers must know Qwen3.5 ---------------------------------
    if not args.dry_run:
        results = fresh_results(args)
    print("\n== Step 2: Qwen3.5 support in transformers ==")
    if collect(results, "transformers") or args.transformers_from_source:
        pip = [sys.executable, "-m", "pip", "install", "--upgrade", *shlex.split(args.pip_args)]
        run(pip + ([TRANSFORMERS_SOURCE] if args.transformers_from_source else ["transformers"]),
            args.dry_run)
    else:
        print("  nothing to do")

    # ---- step 3: model weights -----------------------------------------------------
    print("\n== Step 3: model weights ==")
    missing = list(dict.fromkeys(collect(results, "models")))
    for model in missing:
        run([sys.executable, "-c", DOWNLOAD_CODE, model], args.dry_run)
    if not missing:
        print("  nothing to download")

    # ---- step 4: system tools ---------------------------------------------------------
    print("\n== Step 4: system tools ==")
    tools = list(dict.fromkeys(collect(results, "apt", only_failing=False)))
    if tools and os.geteuid() == 0 and shutil.which("apt-get"):
        run(["apt-get", "update", "-qq"], args.dry_run)
        run(["apt-get", "install", "-y", "-qq", *tools], args.dry_run)
    elif tools:
        print(f"  not root or no apt-get: install {', '.join(tools)} yourself (optional)")
    else:
        print("  nothing to install")

    # ---- final check --------------------------------------------------------------------
    if args.dry_run:
        print("\nDry run: nothing was changed.")
        sys.exit(0)
    print("\n== Final check ==")
    final = [sys.executable, str(HERE / "check_env.py"), "--models", *args.models,
             "--min-vram-gb", str(args.min_vram_gb), "--min-disk-gb", str(args.min_disk_gb)]
    if args.smoke:
        final.append("--smoke")
    if args.require_docker:
        final.append("--require-docker")
    code = subprocess.run(final).returncode
    if code != 0:
        print("\nStill not ready. If transformers could not load Qwen3.5, retry with "
              "--transformers-from-source; GPU or disk problems need a different machine.")
    sys.exit(code)


if __name__ == "__main__":
    main()
