#!/usr/bin/env python3
"""
Check whether this machine is ready for the interpretability work (EAP-IG,
transcoders) on Qwen3.5. It only reads and reports; setup_env.py fixes things.

Uses only the standard library at import time, so it runs on a bare machine.

Usage
-----
    python3 check_env.py                       # run all checks
    python3 check_env.py --smoke               # also load a small model and run it once
    python3 check_env.py --models Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B --min-vram-gb 40
    python3 check_env.py --require-docker      # treat missing Docker as a failure
    python3 check_env.py --json                # machine-readable output

Exit code 0 = ready (no FAIL). Exit code 1 = something required is missing.
WARN means "worth knowing, not blocking".
"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

# ============================================================================
# CONFIG: edit these to change what "ready" means
# ============================================================================

MIN_PYTHON = (3, 10)
MIN_VRAM_GB = 24            # total across GPUs. ~24 GB for the 4B, ~40+ GB for the 9B
MIN_FREE_DISK_GB = 100      # weights (4B ~9 GB, 9B ~19 GB) + caches + saved activations
DISK_PATH = os.path.expanduser("~")   # where the Hugging Face cache lives; change if
                                      # your rented disk is mounted elsewhere (e.g. /workspace)

MODELS = ["Qwen/Qwen3.5-4B"]           # weights that must already be downloaded
ARCH_PROBE_MODEL = "Qwen/Qwen3.5-4B"   # used to test that transformers knows the architecture
SMOKE_MODEL = "Qwen/Qwen3.5-2B"        # small model for --smoke

# (import name, pip name). Missing ones FAIL.
REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("huggingface_hub", "huggingface_hub"),
    ("safetensors", "safetensors"),
    ("numpy", "numpy"),
    ("einops", "einops"),
    ("tqdm", "tqdm"),
]
# Missing ones only WARN. The two kernel packages speed up DeltaNet layers, but the
# fast path may block hooks/gradients, so setup only installs them with --with-kernels.
OPTIONAL_PACKAGES = [
    ("datasets", "datasets"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("fla", "flash-linear-attention"),
    ("causal_conv1d", "causal-conv1d"),
]
OPTIONAL_TOOLS = ["tmux", "git"]       # tmux keeps long jobs alive if you disconnect
DOCKER_IMAGE = "auth-breach"           # image the agent harness starts containers from

# ============================================================================


@dataclass
class Result:
    name: str
    status: str                 # "ok" | "warn" | "fail"
    detail: str
    fix: tuple | None = None    # hint for setup_env.py: (kind, [items])


def ok(name, detail, fix=None):
    return Result(name, "ok", detail, fix)


def warn(name, detail, fix=None):
    return Result(name, "warn", detail, fix)


def fail(name, detail, fix=None):
    return Result(name, "fail", detail, fix)


def pkg_version(pip_name: str) -> str:
    try:
        return importlib.metadata.version(pip_name)
    except importlib.metadata.PackageNotFoundError:
        return "?"


# ---- individual checks -------------------------------------------------------
def check_python(s):
    v = sys.version_info
    text = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) >= MIN_PYTHON:
        return [ok("Python", text)]
    return [fail("Python", f"{text}, need >= {'.'.join(map(str, MIN_PYTHON))}")]


def check_gpu(s):
    if not shutil.which("nvidia-smi"):
        return [fail("GPU", "nvidia-smi not found (no NVIDIA driver on this machine?)")]
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    rows = [[c.strip() for c in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]
    if r.returncode != 0 or not rows:
        return [fail("GPU", f"nvidia-smi failed: {r.stderr.strip()[:120]}")]
    total_gb = sum(float(row[1]) for row in rows) / 1024
    names = ", ".join(sorted({row[0] for row in rows}))
    text = f"{len(rows)}x {names}, {total_gb:.0f} GB total, driver {rows[0][2]}"
    if total_gb + 0.5 < s.min_vram_gb:
        return [fail("GPU memory", f"{text} (need >= {s.min_vram_gb} GB)")]
    return [ok("GPU", text)]


def check_torch(s):
    if importlib.util.find_spec("torch") is None:
        return [fail("PyTorch", "not installed", ("pip", ["torch"]))]
    import torch
    if not torch.cuda.is_available():
        return [fail("PyTorch CUDA", f"torch {torch.__version__} cannot see a GPU "
                                     "(driver/CUDA mismatch, or a CPU-only build)")]
    text = f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.device_count()} device(s)"
    out = [ok("PyTorch CUDA", text)]
    if torch.cuda.is_bf16_supported():
        out.append(ok("bf16", "supported"))
    else:
        out.append(warn("bf16", "not supported on this GPU: fp16/fp32 only (gradient precision may suffer)"))
    return out


def check_packages(s):
    out = []
    for import_name, pip_name in REQUIRED_PACKAGES:
        if importlib.util.find_spec(import_name) is None:
            out.append(fail(f"package {pip_name}", "missing", ("pip", [pip_name])))
        else:
            out.append(ok(f"package {pip_name}", pkg_version(pip_name)))
    for import_name, pip_name in OPTIONAL_PACKAGES:
        if importlib.util.find_spec(import_name) is None:
            out.append(warn(f"optional {pip_name}", "not installed", ("pip-optional", [pip_name])))
        else:
            out.append(ok(f"optional {pip_name}", pkg_version(pip_name)))
    return out


def check_network(s):
    try:
        socket.create_connection(("huggingface.co", 443), timeout=5).close()
        return [ok("network", "huggingface.co reachable")]
    except OSError as e:
        return [warn("network", f"cannot reach huggingface.co ({e}); fine only if weights are already cached")]


def check_hf_token(s):
    token_file = os.path.expanduser("~/.cache/huggingface/token")
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.path.exists(token_file):
        return [ok("HF token", "found")]
    return [warn("HF token", "not set. Public models work without it, but a token avoids rate limits "
                             "(export HF_TOKEN=...)")]


def check_architecture(s):
    if importlib.util.find_spec("transformers") is None:
        return [fail("Qwen3.5 support", "skipped: transformers not installed")]
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(ARCH_PROBE_MODEL)
    except Exception as e:
        first_line = str(e).strip().splitlines()[0][:160] if str(e).strip() else type(e).__name__
        return [fail("Qwen3.5 support", f"transformers cannot load {ARCH_PROBE_MODEL}: {first_line}",
                     ("transformers", []))]
    out = [ok("Qwen3.5 support", f"config loads (model_type={getattr(cfg, 'model_type', '?')})")]
    try:
        from transformers import AutoModelForCausalLM
        AutoModelForCausalLM._model_mapping[type(cfg)]
        out.append(ok("text model class", "AutoModelForCausalLM can load it"))
    except Exception:
        out.append(warn("text model class", "not in AutoModelForCausalLM; you may need another Auto class "
                                             "(--smoke will try)"))
    return out


def check_disk(s):
    path = DISK_PATH if os.path.exists(DISK_PATH) else "."
    free_gb = shutil.disk_usage(path).free / 1024 ** 3
    text = f"{free_gb:.0f} GB free at {path}"
    if free_gb < s.min_disk_gb:
        return [fail("disk space", f"{text} (need >= {s.min_disk_gb} GB)")]
    return [ok("disk space", text)]


def check_models(s):
    if importlib.util.find_spec("huggingface_hub") is None:
        return [fail(f"weights {m}", "skipped: huggingface_hub not installed", ("models", [m])) for m in s.models]
    from huggingface_hub import snapshot_download
    out = []
    for m in s.models:
        try:
            snapshot_download(m, local_files_only=True)
            out.append(ok(f"weights {m}", "downloaded"))
        except Exception:
            out.append(fail(f"weights {m}", "not downloaded", ("models", [m])))
    return out


def check_tools(s):
    out = []
    for tool in OPTIONAL_TOOLS:
        if shutil.which(tool):
            out.append(ok(f"tool {tool}", "found"))
        else:
            out.append(warn(f"tool {tool}", "not found", ("apt", [tool])))
    return out


def check_docker(s):
    """Only needed to run the agent harness on THIS machine. WARN unless --require-docker."""
    level = fail if s.require_docker else warn
    note = "only needed if the agent harness runs on this machine; many rented GPU machines cannot run Docker"
    if not shutil.which("docker"):
        return [level("docker", f"not installed ({note})")]
    r = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if r.returncode != 0:
        return [level("docker daemon", f"installed but the daemon is not reachable ({note})")]
    out = [ok("docker daemon", "reachable")]
    img = subprocess.run(["docker", "image", "inspect", DOCKER_IMAGE], capture_output=True)
    if img.returncode == 0:
        out.append(ok(f"docker image {DOCKER_IMAGE}", "present"))
    else:
        out.append(level(f"docker image {DOCKER_IMAGE}",
                         f"not built here (docker build -f dockerfile -t {DOCKER_IMAGE} .)"))
    return out


def check_smoke(s):
    """Load a small model, run one forward pass, check the output is finite."""
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SMOKE_MODEL)
        start, loaded_with = time.time(), "AutoModelForCausalLM"
        try:
            model = AutoModelForCausalLM.from_pretrained(SMOKE_MODEL, dtype=torch.bfloat16)
        except TypeError:                                       # older transformers
            model = AutoModelForCausalLM.from_pretrained(SMOKE_MODEL, torch_dtype=torch.bfloat16)
        except Exception:
            loaded_with = "AutoModelForImageTextToText"
            model = transformers.AutoModelForImageTextToText.from_pretrained(SMOKE_MODEL, dtype=torch.bfloat16)
        model = model.to("cuda").eval()
        ids = tok("Permission denied. The next command is", return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**ids).logits
        finite = bool(torch.isfinite(logits).all())
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        fast = (importlib.util.find_spec("fla") is not None
                and importlib.util.find_spec("causal_conv1d") is not None)
        path = "fast DeltaNet kernels installed" if fast else "torch fallback for DeltaNet (hookable, slower)"
        detail = (f"{SMOKE_MODEL} via {loaded_with}: forward ok in {time.time() - start:.0f}s, "
                  f"peak {peak:.1f} GB; {path}")
        return [ok("smoke test", detail) if finite else fail("smoke test", "logits contain NaN/inf")]
    except Exception as e:
        first_line = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
        return [fail("smoke test", f"{type(e).__name__}: {first_line}")]


def run_checks(s) -> list[Result]:
    results = []
    for check in (check_python, check_gpu, check_torch, check_packages, check_network,
                  check_hf_token, check_architecture, check_disk, check_models, check_tools,
                  check_docker):
        results += check(s)
    if s.smoke:
        results += check_smoke(s)
    return results


def print_report(results: list[Result]) -> None:
    tag = {"ok": "  OK  ", "warn": " WARN ", "fail": " FAIL "}
    width = max(len(r.name) for r in results)
    for r in results:
        print(f"[{tag[r.status]}] {r.name:<{width}}  {r.detail}")
    n = {k: sum(r.status == k for r in results) for k in ("ok", "warn", "fail")}
    verdict = "READY" if n["fail"] == 0 else "NOT READY"
    print(f"\n{verdict}: {n['ok']} ok, {n['warn']} warnings, {n['fail']} failures")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, help=f"weights to require (default: {MODELS})")
    parser.add_argument("--min-vram-gb", type=float, default=MIN_VRAM_GB)
    parser.add_argument("--min-disk-gb", type=float, default=MIN_FREE_DISK_GB)
    parser.add_argument("--smoke", action="store_true", help=f"also run a forward pass on {SMOKE_MODEL}")
    parser.add_argument("--require-docker", action="store_true",
                        help="fail (not just warn) if Docker or the harness image is missing")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    s = parser.parse_args()

    results = run_checks(s)
    if s.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print_report(results)
    sys.exit(1 if any(r.status == "fail" for r in results) else 0)


if __name__ == "__main__":
    main()
