#!/usr/bin/env bash
#
# gpu_server_smoke_test.sh
# -----------------------------------------------------------------------------
# Bootstrap a fresh Linux GPU box and run the DaT Parkinson's Challenge smoke
# test in the REAL competition runtime (Docker image, --gpus all, no internet).
#
# Assumes on the box already:
#   * NVIDIA driver + CUDA 12  (`nvidia-smi` works)
#   * Docker  (current user can run `docker` without sudo)
#   * NVIDIA Container Toolkit  (`docker run --gpus all ...` works)
#   * outbound internet on the HOST (the container itself runs with no network)
#
# This script installs `just` and `uv` into ~/.local/bin if missing, gets the
# runtime image (pull, else build), writes runtime/.env, optionally runs the
# runtime package tests, then hands off to ./smoke_test.sh.
#
# --- Get the project onto the box first, e.g. from your Mac -------------------
#   rsync -av --delete \
#     --exclude .git --exclude .venv --exclude '__pycache__' \
#     ~/Desktop/DaT_parkinson_challenge/ user@GPU_BOX:~/DaT_parkinson_challenge/
#
# --- Then on the box --------------------------------------------------------
#   cd ~/DaT_parkinson_challenge/runtime
#   bash gpu_server_smoke_test.sh
#
# Options (env vars):
#   RUN_RUNTIME_TESTS=0   skip `just build-tests && just run-tests`
#   FORCE_BUILD=1         skip `just pull`, build the image locally (~30-45 min)
# -----------------------------------------------------------------------------

set -euo pipefail

RUN_RUNTIME_TESTS="${RUN_RUNTIME_TESTS:-1}"
FORCE_BUILD="${FORCE_BUILD:-0}"

say()  { printf '\n\033[1m### %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# --- locate runtime/ --------------------------------------------------------
if [[ -f justfile && -d runtime && -f smoke_test.sh ]]; then
    RUNTIME_DIR="$PWD"
elif [[ -f runtime/justfile ]]; then
    RUNTIME_DIR="$PWD/runtime"
else
    die "run this from the repo root or the runtime/ directory (justfile + smoke_test.sh not found)"
fi
cd "$RUNTIME_DIR"
info "runtime dir: $RUNTIME_DIR"

# --- PATH for user-local installs ----------------------------------------------
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# ===========================================================================
say "1. Host prerequisites"

command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found — install the NVIDIA driver first"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/    GPU: /'

command -v docker >/dev/null 2>&1 || die "docker not found"
docker info >/dev/null 2>&1 || die "cannot talk to the Docker daemon as $(whoami) — add yourself to the 'docker' group or start dockerd"
info "docker OK: $(docker --version)"

say "2. GPU visible inside Docker"
if docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi -L >/tmp/gpucheck 2>&1; then
    sed 's/^/    /' /tmp/gpucheck
else
    cat /tmp/gpucheck
    die "'docker run --gpus all' failed — install/repair the NVIDIA Container Toolkit"
fi

# ===========================================================================
say "3. Install just / uv if missing"

if ! command -v just >/dev/null 2>&1; then
    info "installing just -> ~/.local/bin"
    mkdir -p "$HOME/.local/bin"
    curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh \
        | bash -s -- --to "$HOME/.local/bin"
fi
info "just: $(command -v just) ($(just --version))"

if ! command -v uv >/dev/null 2>&1; then
    info "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    [[ -f "$HOME/.local/bin/env" ]] && . "$HOME/.local/bin/env"
fi
info "uv: $(command -v uv) ($(uv --version))"

# ===========================================================================
say "4. Acquire the runtime image"

OFFICIAL_IMAGE="competitionsfmnparkinsonsprodacr.azurecr.io/competition-sfmn-parkinsons-runtime:gpu-latest"
IMAGE_FOR_ENV=""   # empty => justfile default competition-sfmn-parkinsons-runtime:gpu-local

if [[ "$FORCE_BUILD" != "1" ]] && just pull; then
    info "pulled official image"
    IMAGE_FOR_ENV="$OFFICIAL_IMAGE"
else
    info "pull skipped/failed — building the image locally (this can take 30-45 min)"
    just build
    info "built competition-sfmn-parkinsons-runtime:gpu-local"
fi

say "5. Write runtime/.env"
{
    echo "# written by gpu_server_smoke_test.sh on $(date -u +%FT%TZ)"
    [[ -n "$IMAGE_FOR_ENV" ]] && echo "SUBMISSION_IMAGE=$IMAGE_FOR_ENV"
    echo "BLOCK_INTERNET=true"
} > .env
sed 's/^/    /' .env

# ===========================================================================
if [[ "$RUN_RUNTIME_TESTS" == "1" ]]; then
    say "6. Runtime package tests (torch/tf can see the GPU)"
    if just build-tests && just run-tests; then
        info "runtime tests passed"
    else
        info "WARNING: runtime tests failed — inspect above before trusting the smoke test"
    fi
else
    say "6. Runtime package tests — skipped (RUN_RUNTIME_TESTS=0)"
fi

# ===========================================================================
say "7. Smoke test in the runtime container"
# smoke_test.sh does: prepare data-demo/ -> pack-submission -> check-submission
# -> test-submission (IS_SMOKE_TEST=1, --gpus all, --network none) -> score.
bash ./smoke_test.sh

say "Done"
cat <<'EOF'

    Artifacts on the box:
      runtime/submission/submission.csv   predictions for the 20 smoke-test images
      runtime/submission/log.txt          full container log
      runtime/submission/submission.zip   <-- upload THIS to the platform

    Next: on drivendata.org submit submission.zip, choosing "smoke test" first,
    then a full submission once the platform smoke test is green.
EOF
