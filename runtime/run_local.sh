#!/usr/bin/env bash
#
# run_local.sh — run the submission natively (no Docker, no GPU) for fast iteration.
#
# Runs submission_src/main.py against data-demo/ in a throwaway uv CPU environment,
# writes submission/submission.csv, then scores it against data-demo/test_labels.csv.
#
# This is NOT a substitute for ./smoke_test.sh: your laptop's package versions and
# heavy libs (ANTs, torchio, CUDA torch/tf) will not match the competition runtime.
# Always run ./smoke_test.sh once in Docker before an actual submission.
#
# Usage:
#   ./run_local.sh
#   DATA_DIR=/path/to/data ./run_local.sh
#   EXTRA_DEPS="scikit-image scipy" ./run_local.sh   # add deps your main.py needs

set -euo pipefail

RUNTIME_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RUNTIME_DIR"

DATA_DIR="${DATA_DIR:-$RUNTIME_DIR/data-demo}"
command -v uv >/dev/null 2>&1 || { echo "ERROR: uv not found on PATH" >&2; exit 1; }
[[ -f "$DATA_DIR/submission_format.csv" ]] || { echo "ERROR: $DATA_DIR/submission_format.csv not found" >&2; exit 1; }
[[ -f submission_src/main.py ]] || { echo "ERROR: submission_src/main.py not found" >&2; exit 1; }

# Base deps for the CNN submission (main.py + src/model.py). Add more via EXTRA_DEPS.
# First run pulls CPU torch (~200 MB) + monai — subsequent runs are cached by uv.
DEPS=(nibabel numpy pandas loguru torch "monai>=1.5")
read -r -a extra <<<"${EXTRA_DEPS:-}"
with_args=()
for d in "${DEPS[@]}" ${extra[@]+"${extra[@]}"}; do
    [[ -n "$d" ]] && with_args+=(--with "$d")
done

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

printf '\033[1m== run submission_src/main.py (native, CPU)\033[0m\n'
printf '   DATA_DIR=%s\n' "$DATA_DIR"
( cd "$workdir" && \
  DATA_DIR="$DATA_DIR" PYTHONPATH="$RUNTIME_DIR/submission_src" \
  uv run --python 3.12 --no-project "${with_args[@]}" \
    python "$RUNTIME_DIR/submission_src/main.py" )

mkdir -p submission
cp "$workdir/submission.csv" submission/submission.csv
printf '   wrote submission/submission.csv\n'

printf '\n\033[1m== score against local smoke-test labels\033[0m\n'
if [[ -f "$DATA_DIR/test_labels.csv" ]]; then
    python3 scripts/score_smoke_test.py \
        --submission submission/submission.csv --labels "$DATA_DIR/test_labels.csv"
else
    printf '   no %s/test_labels.csv — skipping\n' "$DATA_DIR"
fi
