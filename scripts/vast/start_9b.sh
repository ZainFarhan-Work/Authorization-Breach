#!/usr/bin/env bash
# Run this ON the rented machine, from the unpacked zip:
#
#     bash scripts/vast/start_9b.sh
#
# It installs what is missing, downloads Qwen3.5-9B, and runs the EAP-IG experiment in the background. You can close the terminal.
# Run it again to watch the log, or to continue after a stop. Settings (optional, written before `bash`):
#   HOURS    stop cleanly after this long [6]
#   LINGER   minutes to wait after the end, for the download, before the machine stops itself [60]. -1 = never stop
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-Qwen/Qwen3.5-9B} REVISION=${REVISION-c202236235762e1c871ad0ccb60c8ee5ba337b9a}
OUT=${OUT:-$PWD/output} WEIGHTS=${WEIGHTS:-$PWD/models/${MODEL##*/}}
mkdir -p "$OUT"
LOG=$OUT/run.log; touch "$LOG"

running() {                                                 # alive, and not a finished process waiting to be cleared away
    [ -f "$OUT/pid" ] && [ -n "$(ps -o stat= -p "$(cat "$OUT/pid")" 2>/dev/null | grep -v Z)" ]
}
if running; then
    echo "Already running. This is the log (Ctrl+C only closes the view, the run goes on):"
    exec tail --pid="$(cat "$OUT/pid")" -n 60 -f "$LOG"
fi

PY=${PY:-/venv/main/bin/python}                             # Vast's PyTorch images keep their Python here
[ -x "$PY" ] || PY=$(command -v python3)
"$PY" -c 'import torch; assert torch.cuda.is_available(); print("PyTorch", torch.__version__, "on", torch.cuda.get_device_name())' \
    || { echo "PyTorch can't use the GPU. Destroy this machine and rent another one, with Vast's PyTorch template."; exit 1; }
if [ -z "${SKIP_INSTALL:-}" ]; then
    echo "Installing libraries ..."
    "$PY" -m pip install -q "transformers==5.23.0" "accelerate>=1.1" safetensors
fi
if [ ! -f "$WEIGHTS/config.json" ] || [ -z "${SKIP_INSTALL:-}" ]; then
    echo "Downloading $MODEL ..."
    "$PY" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None, local_dir=sys.argv[3])' \
        "$MODEL" "$REVISION" "$WEIGHTS"
fi

# setsid + nohup + the brackets: it keeps running when the connection drops, and belongs to no terminal
( setsid nohup "$PY" -u scripts/vast/run_eapig.py --model "$WEIGHTS" --out "$OUT" --hours "${HOURS:-6}" --linger "${LINGER:-60}" \
    "$@" >>"$LOG" 2>&1 </dev/null & echo $! >"$OUT/pid" )
echo "Started. This is the log (Ctrl+C only closes the view, the run goes on):"
exec tail --pid="$(cat "$OUT/pid")" -n 60 -f "$LOG"    # ends when the run ends
