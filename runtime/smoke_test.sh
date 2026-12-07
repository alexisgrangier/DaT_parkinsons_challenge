#!/usr/bin/env bash
#
# smoke_test.sh — end-to-end local smoke test for the DaT Parkinson's Challenge.
#
# Mirrors the workflow in runtime/README.md:
#   0. preflight            check docker / just / uv and that a runtime image exists
#   1. prepare data-demo/   niftis/<uid>.nii.gz + submission_format.csv
#   2. pack submission      submission_src/  ->  submission/submission.zip
#   3. validate archive     just check-submission  (must contain main.py)
#   4. run in container     just test-submission   (IS_SMOKE_TEST=1, no internet)
#   5. score (local only)   submission.csv vs data-demo/test_labels.csv
#
# This script does NOT pull or build the runtime image — do that once yourself:
#   just pull      # official image  (then set SUBMISSION_IMAGE in runtime/.env)
#   just build     # or build an equivalent image locally
#
# Usage:
#   ./smoke_test.sh                 # run the full pipeline
#   ./smoke_test.sh --dry-run       # print each step without executing it
#   DATA_DIR=/path/to/data ./smoke_test.sh
#   SMOKE_TEST_TARBALL=/path/to/smoke_test_data.tar.gz ./smoke_test.sh

set -euo pipefail

RUNTIME_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RUNTIME_DIR"

DRY_RUN="${DRY_RUN:-0}"
for arg in "$@"; do
    case "$arg" in
        --dry-run|-n) DRY_RUN=1 ;;
        -h|--help) sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

DATA_DIR="${DATA_DIR:-$RUNTIME_DIR/data-demo}"

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
info() { printf '   %s\n' "$*"; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

run() {
    printf '\033[2m$ %s\033[0m\n' "$*"
    if [[ "$DRY_RUN" != "1" ]]; then
        "$@"
    fi
}

# ---------------------------------------------------------------------------
say "0/5  Preflight"

missing_tools=()
for tool in docker just uv; do
    command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
done
if [[ ${#missing_tools[@]} -gt 0 ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
        info "WARNING: not on PATH: ${missing_tools[*]} (needed for a real run — see runtime/README.md Prerequisites)"
    else
        die "not found on PATH: ${missing_tools[*]} (see runtime/README.md Prerequisites)"
    fi
else
    info "docker / just / uv found"
fi

if [[ "$DRY_RUN" != "1" ]]; then
    docker info >/dev/null 2>&1 || die "Docker daemon is not running — start Docker Desktop and retry"
    info "docker daemon is up"
fi

# Which image will `just test-submission` use? SUBMISSION_IMAGE from .env, else the local build tag.
SUBMISSION_IMAGE="$(grep -E '^\s*SUBMISSION_IMAGE=' .env 2>/dev/null | tail -1 | cut -d= -f2- | xargs || true)"
SUBMISSION_IMAGE="${SUBMISSION_IMAGE:-competition-sfmn-parkinsons-runtime:gpu-local}"
info "expected runtime image: $SUBMISSION_IMAGE"
if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -z "$(docker images -q "$SUBMISSION_IMAGE" 2>/dev/null)" ]]; then
        die "image '$SUBMISSION_IMAGE' not present locally — run 'just pull' (and set SUBMISSION_IMAGE in runtime/.env) or 'just build'"
    fi
    info "runtime image is present"
fi

# ---------------------------------------------------------------------------
say "1/5  Prepare data-demo/"

need_data=0
[[ -f "$DATA_DIR/submission_format.csv" ]] || need_data=1
compgen -G "$DATA_DIR/niftis/*.nii.gz" >/dev/null 2>&1 || need_data=1

if [[ "$need_data" == "1" ]]; then
    tarball="${SMOKE_TEST_TARBALL:-}"
    if [[ -z "$tarball" ]]; then
        tarball="$(ls -1 "$RUNTIME_DIR"/../smoke_test_data*.tar.gz "$RUNTIME_DIR"/smoke_test_data*.tar.gz 2>/dev/null | head -1 || true)"
    fi
    [[ -n "$tarball" && -f "$tarball" ]] || die "data-demo/ is not populated and no smoke_test_data*.tar.gz found — download it from the competition data page or set SMOKE_TEST_TARBALL"
    info "extracting $tarball -> $DATA_DIR"
    run mkdir -p "$DATA_DIR"
    run tar xzf "$tarball" -C "$DATA_DIR"
fi

if [[ "$DRY_RUN" != "1" ]]; then
    n_imgs="$(ls -1 "$DATA_DIR"/niftis/*.nii.gz 2>/dev/null | wc -l | xargs)"
    n_rows="$(($(wc -l < "$DATA_DIR/submission_format.csv") - 1))"
    info "submission_format.csv rows: $n_rows"
    info "niftis/*.nii.gz files    : $n_imgs"
    [[ "$n_imgs" -ge "$n_rows" && "$n_rows" -gt 0 ]] || die "image count ($n_imgs) does not cover submission rows ($n_rows)"
fi

# ---------------------------------------------------------------------------
say "2/5  Pack submission_src/ -> submission/submission.zip"

[[ -f submission_src/main.py ]] || die "submission_src/main.py is missing"
run rm -f submission/submission.zip
run just pack-submission

# ---------------------------------------------------------------------------
say "3/5  Validate archive"

run just check-submission

# ---------------------------------------------------------------------------
say "4/5  Run submission in the runtime container (smoke test)"

# GITHUB_ACTIONS_NO_TTY=true drops the `-it` flags so this works with no TTY.
run env GITHUB_ACTIONS_NO_TTY=true DATA_DIR="$DATA_DIR" just test-submission

if [[ "$DRY_RUN" != "1" ]]; then
    [[ -f submission/submission.csv ]] || die "container finished but submission/submission.csv was not produced (see submission/log.txt)"
    info "submission/submission.csv and submission/log.txt written"
fi

# ---------------------------------------------------------------------------
say "5/5  Score against local smoke-test labels"

if [[ -f "$DATA_DIR/test_labels.csv" ]]; then
    run python3 scripts/score_smoke_test.py --submission submission/submission.csv --labels "$DATA_DIR/test_labels.csv"
else
    info "no $DATA_DIR/test_labels.csv — skipping local scoring"
fi

say "Smoke test pipeline complete"
