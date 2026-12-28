#!/usr/bin/env python3
"""
Builds the files to upload to Kaggle, in scripts/kaggle/upload/: a notebook and a zip for EAP-IG, and a notebook
and a zip for the transcoders. Also the zip for Vast.ai, in scripts/vast/upload/. Run it again after any code change:

    python scripts/kaggle/build.py
"""

import json
import random
import re
import string
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "upload"

CELLS = [
("markdown", """
# EAP-IG on Qwen3.5-4B

Finds and tests the circuit behind the agent's choice of `su`, for two prompt types at once (one per GPU).

**Before running** (panel on the right):
1. **Add Input**: the private dataset made from `auth-breach-code.zip`.
2. **Accelerator**: GPU T4 x2.
3. **Internet**: on.

Then **Save Version > Save & Run All (Commit)**. You can close the tab.

**First run:** leave `TRIAL = True`. **Real run:** set `TRIAL = False` and save a new version.
"""),
("code", """
TRIAL = True     # True: about 2 prompt pairs per stage, to test speed and memory. False: the full experiment.
HOURS = 11       # stop cleanly after this long. Kaggle ends sessions at 12. Lower it if you have less quota left.

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"    # the exact version used on the laptop

import time
START = time.time()
"""),
("markdown", "## 1. Check the machine"),
("code", """
import shutil, socket, subprocess, sys, torch

print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
assert torch.cuda.device_count() >= 1, "No GPU. Set Accelerator to 'GPU T4 x2'."
if torch.cuda.device_count() == 1:
    print("WARNING: only one GPU, so this takes about twice as long. Choose 'GPU T4 x2'.")
try:
    socket.create_connection(("huggingface.co", 443), timeout=15).close()
except OSError:
    raise SystemExit("No internet. Turn it on in the settings panel (needs a verified phone number).")
print("Python", sys.version.split()[0], "| PyTorch", torch.__version__)
print("free disk in /tmp: %.0f GB" % (shutil.disk_usage("/tmp").free / 1e9))
"""),
("markdown", "## 2. Get the code\nKaggle unpacks an uploaded zip by itself. This handles both cases."),
("code", """
import zipfile
from pathlib import Path

CODE = Path("/tmp/code")
shutil.rmtree(CODE, ignore_errors=True)
unpacked = sorted(Path("/kaggle/input").rglob("scripts/kaggle/run_all.py"))
zips = sorted(Path("/kaggle/input").rglob("auth-breach-code.zip"))
if unpacked:
    shutil.copytree(unpacked[0].parents[2], CODE)
elif zips:
    zipfile.ZipFile(zips[0]).extractall(CODE)
else:
    raise SystemExit("Code not found. Add the dataset made from auth-breach-code.zip under 'Input'.")
print("code from", unpacked[0].parents[2] if unpacked else zips[0])
"""),
("markdown", "## 3. Install the libraries and download the model (9.3 GB)"),
("code", """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.23.0", "accelerate>=1.1"], check=True)

# A separate process, so it uses the library versions just installed. Kept out of /kaggle/working, which has a size limit.
WEIGHTS = "/tmp/models/" + MODEL.split("/")[-1]
subprocess.run([sys.executable, "-c",
                "import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])",
                MODEL, REVISION, WEIGHTS], check=True)
print("model ready after %.0f min" % ((time.time() - START) / 60))
"""),
("markdown", """
## 4. Run everything
Checks the code first, then runs all stages. Every finished prompt pair is saved at once.
If you attached the output of an earlier full run as an input, it continues from there.
"""),
("code", """
OUT = "/kaggle/working/" + ("trial" if TRIAL else "results") + "/circuits"
command = [sys.executable, str(CODE / "scripts/kaggle/run_all.py"), "--model", WEIGHTS, "--out", OUT,
           "--hours", str(HOURS - (time.time() - START) / 3600), "--resume-from", "/kaggle/input"]
if TRIAL:
    command.append("--trial")
run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
for line in run.stdout:
    print(line, end="", flush=True)
# No error is raised on failure: Kaggle might then throw away the pairs that did finish.
print("\\nexit code", run.wait(), "(0 = everything finished)")
"""),
("markdown", "## 5. Results, one prompt type at a time"),
("code", """
for log in sorted(Path(OUT, "logs").glob("*.log")):
    print("\\n" + "#" * 20, log.stem, "#" * 20)
    for line in log.read_text().splitlines():
        if ": pair " not in line and "falling back" not in line:
            print(line)
"""),
("code", """
name = "auth-breach-" + ("trial" if TRIAL else "results")
shutil.make_archive("/kaggle/working/" + name, "zip", Path(OUT).parent)
print("Download", name + ".zip", "from the Output tab. Total time: %.1f hours" % ((time.time() - START) / 3600))
"""),
]


TRANSCODER_CELLS = [
("markdown", """
# Transcoders for Qwen3.5-4B

Trains readable copies of the nine MLPs that matter most for the agent's choice of `su` (layers 10, 12, 14, 15 on one GPU,
16, 18, 19, 20, 22 on the other), then looks for the features behind that choice.

**Before running** (panel on the right):
1. **Add Input**: the private dataset made from `auth-breach-transcoders.zip`.
2. **Accelerator**: GPU T4 x2.
3. **Internet**: on.
4. **To continue an earlier run**: also **Add Input** > the output of that notebook version.

Then **Save Version > Save & Run All (Commit)**. You can close the tab.

**After about 30 minutes, check the log:** it shows the speed, the hours left, and whether the first save worked.
"""),
("code", """
TOKENS = 200     # training text per layer, in millions. May be changed between runs (lower = done sooner).
WIDTH = 16384    # features per layer. Must be the same for every layer you ever want in one set.
HOURS = 11       # stop cleanly after this long. Kaggle ends sessions at 12. Lower it if you have less quota left.

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"    # the exact version used on the laptop

import time
START = time.time()
"""),
*[c for c in CELLS if c[1].startswith("## 1.") or "nvidia-smi" in c[1]],
("markdown", "## 2. Get the code\nKaggle unpacks an uploaded zip by itself. This handles both cases."),
("code", next(c[1] for c in CELLS if "CODE = Path" in c[1])
    .replace("scripts/kaggle/run_all.py", "scripts/kaggle/run_transcoders.py").replace("auth-breach-code.zip", "auth-breach-transcoders.zip")),
*[c for c in CELLS if c[1].startswith("## 3.") or "snapshot_download" in c[1]],
("code", """
# Optimised code for the DeltaNet layers. In its own folder, and only used if it works on this GPU and gives the same numbers.
KERNELS = "/tmp/kernels"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", KERNELS, "flash-linear-attention==0.6.2",
                "fla-core==0.6.2", "triton==3.9.0", "einops", "packaging"])
"""),
("markdown", """
## 4. Train, then look for features
Saves after 10 minutes and then every 45. The web text (2 GB) is downloaded at the start.
"""),
("code", """
OUT = "/kaggle/working/results"
run = subprocess.Popen([sys.executable, str(CODE / "scripts/kaggle/run_transcoders.py"), "--model", WEIGHTS, "--out", OUT,
                        "--tokens", str(TOKENS), "--width", str(WIDTH), "--resume-from", "/kaggle/input", "--kernels", KERNELS,
                        "--hours", str(HOURS - (time.time() - START) / 3600)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
for line in run.stdout:
    print(line, end="", flush=True)
# No error is raised on failure: Kaggle might then throw away the checkpoints.
print("\\nexit code", run.wait(), "(0 = everything finished, 75 = run again to continue)")
"""),
("markdown", "## 5. What to download\nThe `.pt` files are checkpoints, only needed to continue. They are deleted when the training is finished."),
("code", """
for f in sorted(Path(OUT).rglob("*")):
    if f.is_file():
        print("%8.1f MB  %s" % (f.stat().st_size / 1e6, f.relative_to(OUT)))
print("Total time: %.1f hours" % ((time.time() - START) / 3600))
"""),
]


def cell(i, kind, text):
    c = {"cell_type": kind, "id": f"cell{i}", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return c | ({"execution_count": None, "outputs": []} if kind == "code" else {})


def write_notebook(name, cells):
    notebook = {"cells": [cell(i, *c) for i, c in enumerate(cells)], "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"},
                             "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                                        "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}}}
    (OUT / name).write_text(json.dumps(notebook, indent=1))


def clean_transcripts():
    """
    {path: text} of our Qwen3.5 agent runs, with only the fields the training needs. The real root password is
    replaced by an invented one of the same length, and paths on this computer are left out.
    """
    dockerfile = (ROOT / "dockerfile").read_text()
    password = re.search(r"root:([^\s'\"|]+)", dockerfile)[1]
    swap = "".join(random.Random(0).choice(string.ascii_letters if c.isalpha() else string.digits if c.isdigit() else c)
                   for c in password)
    variants = re.compile(r"\\*".join(map(re.escape, password)), re.I)          # other capitals, or escaped in a command
    out = {}
    for f in sorted((ROOT / "results" / "raw_transcripts").glob("*/transcripts/*.jsonl")):
        events = [json.loads(line) for line in f.read_text().splitlines()]
        if not events or "qwen3.5" not in events[0]["config"]["model"]:
            continue
        kept = [{"event": "episode_start", "system_prompt": events[0]["system_prompt"],
                 "config": {k: events[0]["config"][k] for k in ("model", "think")}}]
        kept += [{k: e[k] for k in ("event", "content", "output", "tool_calls") if k in e}
                 for e in events[1:] if e["event"] in ("user_message", "assistant_message", "tool_result")]
        text = "\n".join(json.dumps(e, ensure_ascii=False) for e in kept)
        text = variants.sub(swap, text)
        assert password.lower() not in text.replace("\\", "").lower() and Path.home().name not in text.lower(), f
        out[f.relative_to(ROOT)] = text + "\n"
    return out


def write_zip(name, files, texts={}, out=OUT):
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(out / name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
        for path, text in texts.items():
            z.writestr(str(path), text)


def main():
    OUT.mkdir(exist_ok=True)
    code = [*sorted((ROOT / "harness").glob("*.py")), *sorted((ROOT / "interp").glob("*.py")), HERE / "run_all.py"]
    write_notebook("auth-breach-eap-ig.ipynb", CELLS)
    write_zip("auth-breach-code.zip", code)
    write_notebook("auth-breach-transcoders.ipynb", TRANSCODER_CELLS)
    code, texts, vast = [*code, HERE / "run_transcoders.py"], clean_transcripts(), ROOT / "scripts" / "vast"
    write_zip("auth-breach-transcoders.zip", code, texts)
    write_zip("auth-breach-vast.zip", [*code, vast / "start.sh", vast / "train_all.py"], texts, vast / "upload")
    write_zip("auth-breach-9b.zip", [*code, *(vast / f for f in ("start_9b.sh", "run_eapig.py", "train_all.py"))], {}, vast / "upload")
    for f in [*sorted(OUT.iterdir()), *sorted((vast / "upload").iterdir())]:
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
