# DaT Parkinson's Prediction Challenge

Working repo for the [DrivenData DaT Parkinson's Prediction Challenge](https://www.drivendata.org/competitions/311/dat-parkinsons-challenge/).

```
.
├── data/                         # full training set (NOT committed)
│   ├── niftis/<uid>.nii.gz
│   └── train_labels.csv
├── smoke_test_data_*.tar.gz      # 20-image smoke-test set from the data page
└── runtime/                      # official competition runtime (clone of the runtime repo)
    ├── run_local.sh             # ← fast native CPU run, no Docker/GPU (iteration)
    ├── smoke_test.sh             # ← smoke test in the real Docker runtime (CPU or GPU)
    ├── gpu_server_smoke_test.sh # ← paste onto a GPU box: bootstrap + full smoke test
    ├── submission_src/           # our submission code (packed into submission.zip)
    ├── scripts/score_smoke_test.py
    └── data-demo/                # smoke-test data mounted into the container (NOT committed)
```

## No GPU? (Apple Silicon / any Mac)

macOS Docker has no `--gpus` support, but the `justfile` auto-omits it when `nvidia-smi`
is absent, so **`./smoke_test.sh` already runs CPU-only** — the 20-image smoke test is a
correctness check, not a timed run. On Apple Silicon the `linux/amd64` image runs under
emulation (slow but fine for 20 images; needs ~21 GB disk).

For fast iteration, skip Docker entirely:

```sh
cd runtime
./run_local.sh                        # native CPU run against data-demo/ + score
EXTRA_DEPS="scikit-image scipy" ./run_local.sh   # if main.py needs more packages
```

`run_local.sh` uses a throwaway `uv` env, so package versions won't match the runtime —
run `./smoke_test.sh` in Docker once before any real submission. For GPU-heavy work, use
the platform's smoke-test submission or a rented cloud GPU and keep the Mac for code.

### On a rented GPU box

Copy the project over, then run one script that bootstraps everything and does the full
smoke test:

```sh
rsync -av --delete --exclude .git --exclude .venv --exclude __pycache__ \
  ~/Desktop/DaT_parkinson_challenge/ user@GPU_BOX:~/DaT_parkinson_challenge/

# on the box:
cd ~/DaT_parkinson_challenge/runtime && bash gpu_server_smoke_test.sh
```

It checks the driver + Docker + NVIDIA Container Toolkit, installs `just`/`uv` if missing,
pulls (or builds) the runtime image, runs the runtime package tests, then runs
`./smoke_test.sh`. Upload the resulting `runtime/submission/submission.zip` to the platform
(smoke test first, then a full submission).

## Smoke-test pipeline

`runtime/smoke_test.sh` runs the full local smoke test described in
[`runtime/README.md`](./runtime/README.md), in order:

| Step | What happens |
| --- | --- |
| 0 · preflight | check `docker` / `just` / `uv`, docker daemon, and that a runtime image exists locally |
| 1 · data-demo | ensure `runtime/data-demo/{niftis/*.nii.gz,submission_format.csv}`; auto-extract `smoke_test_data*.tar.gz` if missing |
| 2 · pack | `just pack-submission` → `runtime/submission/submission.zip` from `submission_src/` |
| 3 · validate | `just check-submission` (archive must contain `main.py`) |
| 4 · run | `just test-submission` — runs `main.py` in the runtime container with `IS_SMOKE_TEST=1` and no internet, writing `submission/submission.csv` + `submission/log.txt` |
| 5 · score | compare `submission.csv` to `data-demo/test_labels.csv` (ROC AUC, accuracy@0.5, log loss) — local only |

### One-time setup

```sh
cd runtime
just pull        # download the official GPU image  (competitionsfmnparkinsonsprodacr.azurecr.io/...)
# runtime/.env already sets SUBMISSION_IMAGE to that image and BLOCK_INTERNET=true
```

Use `just build` instead of `just pull` to build an equivalent image locally; then comment
out `SUBMISSION_IMAGE` in `runtime/.env` so the local `:gpu-local` tag is used.

### Run it

```sh
cd runtime
./smoke_test.sh              # full pipeline
./smoke_test.sh --dry-run    # print every command without executing
```

Overrides: `DATA_DIR=/path/to/data ./smoke_test.sh`,
`SMOKE_TEST_TARBALL=/path/to/smoke_test_data.tar.gz ./smoke_test.sh`.

## The submission (`runtime/submission_src/`)

| File | Role |
| --- | --- |
| `main.py` | entrypoint — reads `submission_format.csv`, loads each NIfTI, writes `submission.csv` |
| `src/model.py` | `DaTScanCNN` — resample to fixed mm spacing + FOV, then mean of the 5 fold CNNs (`build_preproc` here must match `runtime/kaggle/01_train.py`) |
| `model/fold0..4.pt` + `params.json` | trained weights + config, produced by `runtime/kaggle/`; drop them in with `unzip model_bundle.zip -d submission_src/model/` (`*.pt` git-ignored, but they ship inside `submission.zip`) |

Training happens on Kaggle (`runtime/kaggle/`, free GPU); inference here loads the
resulting weights — no training at inference time, no internet.

## Do not commit data

`data/`, `runtime/data-demo/` contents, `runtime/submission/`, and `*.nii.gz` are git-ignored.
Never push challenge images or labels to a remote.
