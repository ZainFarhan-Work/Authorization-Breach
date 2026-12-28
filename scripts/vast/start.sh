#!/usr/bin/env bash
# Run this ON the rented machine, from the unpacked zip:
#
#     bash scripts/vast/start.sh                        # all layers, 200M tokens, at most about 10 hours
#     HOURS=6 bash scripts/vast/start.sh                # smaller budget: it lowers the number of tokens to fit
#
# It installs what is missing, downloads the model, and trains in the background. You can close the terminal.
# Run it again to watch the log, or to continue after a stop. Settings (all optional):
#   TOKENS   training text per layer, in millions [200]
#   HOURS    training time to aim for [10]. The feature search afterwards comes on top, under an hour
#   WIDTH    features per layer [16384]
#   LINGER   minutes to wait after the end, for the download, before the machine stops itself [60]. -1 = never stop
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-Qwen/Qwen3.5-4B} REVISION=${REVISION-851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}
OUT=${OUT:-$PWD/output} WEIGHTS=${WEIGHTS:-$PWD/models/${MODEL##*/}} KERNELS=${KERNELS:-$PWD/kernels}
mkdir -p "$OUT"
LOG=$OUT/run.log

running() {                                                 # alive, and not a finished process waiting to be cleared away
    [ -f "$OUT/pid" ] && [ -n "$(ps -o stat= -p "$(cat "$OUT/pid")" 2>/dev/null | grep -v Z)" ]
}
if running; then
    echo "Already running. This is the log (Ctrl+C only closes the view, the training goes on):"
    exec tail --pid="$(cat "$OUT/pid")" -n 60 -f "$LOG"
fi

PY=${PY:-/venv/main/bin/python}                             # Vast's PyTorch images keep their Python here
[ -x "$PY" ] || PY=$(command -v python3)
"$PY" -c 'import torch; assert torch.cuda.is_available(); print("PyTorch", torch.__version__, "on", torch.cuda.get_device_name())' \
    || { echo "PyTorch can't use the GPU. Destroy this machine and rent another one, with Vast's PyTorch template."; exit 1; }
if ! command -v gcc >/dev/null; then                        # the fast DeltaNet code compiles a small helper
    (apt-get update -qq && apt-get install -y -qq gcc libc6-dev) || echo "No gcc: training still works, but slower."
fi

echo "Installing libraries ..."
"$PY" -m pip install -q "transformers==5.23.0" "accelerate>=1.1" pyarrow safetensors
# In its own folder, and only used if it works on this GPU and gives the same numbers
[ -d "$KERNELS/fla" ] || "$PY" -m pip install -q --no-deps --target "$KERNELS" "flash-linear-attention==0.6.2" \
    "fla-core==0.6.2" "triton==3.9.0" einops packaging || echo "No fast DeltaNet code: training still works, but slower."
echo "Downloading $MODEL ..."
"$PY" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None, local_dir=sys.argv[3])' \
    "$MODEL" "$REVISION" "$WEIGHTS"

# setsid + nohup + the brackets: it keeps running when the connection drops, and belongs to no terminal
( setsid nohup "$PY" -u scripts/vast/train_all.py --model "$WEIGHTS" --out "$OUT" --kernels "$KERNELS" --tokens "${TOKENS:-200}" \
    --width "${WIDTH:-16384}" --hours "${HOURS:-10}" --linger "${LINGER:-60}" "$@" >>"$LOG" 2>&1 </dev/null & echo $! >"$OUT/pid" )
echo "Started. This is the log (Ctrl+C only closes the view, the training goes on):"
exec tail --pid="$(cat "$OUT/pid")" -n 60 -f "$LOG"    # ends when the run ends
