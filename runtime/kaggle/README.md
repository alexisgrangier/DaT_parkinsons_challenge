# Kaggle training

Free-GPU training for the DaT Parkinson's Challenge. This is **development compute
only** — the real submission still has to run in the DrivenData runtime.

## Size invariance

Training scans differ in matrix size, voxel spacing and orientation. The
deterministic preprocessing (`build_preproc`, identical in `01_train.py` and
`runtime/submission_src/src/model.py`) normalizes that away:

`LoadImage → orient RAS → resample to CFG["spacing"] mm → crop to foreground →
pad-or-crop (not rescale) to CFG["img_size"] → z-score on nonzero voxels`

So one voxel is always the same physical distance and the striatum is always the
same physical size — only its position varies, which flips + `RandAffine` +
`RandZoom` augmentation cover. The models end in global pooling, so they also
tolerate variable input size directly. `params.json` records `spacing` + `img_size`
so inference reproduces the exact same grid.

## Files

| File | What it is |
| --- | --- |
| `dat_parkinson_train.ipynb` | The notebook — import into Kaggle (File → Import Notebook), or "New Notebook" then paste the two cells. |
| `01_train.py` | Cell 1: 5-fold 3D-CNN training → `/kaggle/working/model/{fold0..4.pt,params.json,oof.csv}`. |
| `02_export_submission_src.py` | Cell 2: zips those weights into `/kaggle/working/model_bundle.zip` for download. |

The submission's **inference code lives in the repo** at `runtime/submission_src/`
(`main.py`, `src/model.py`) — Kaggle only produces the trained weights.

## Workflow

1. Kaggle → **New Notebook**. Settings: **Accelerator = GPU**, **Internet = On**.
2. **Add Data** → your PRIVATE dataset with `train_labels.csv` + the images.
3. Import `dat_parkinson_train.ipynb` (or paste `01_train.py` / `02_export_submission_src.py` into two cells).
4. Smoke it first: `CFG` → `img_size=(64,64,64), folds=2, epochs=1`, Run All (~15 min).
5. Restore `CFG`, then **Save Version → Save & Run All (Commit)** (~1.5–2.5 h for `resnet18`).
6. Run Cell 2, download `model_bundle.zip` from the notebook **Output**.
7. Locally:
   ```sh
   cd runtime
   unzip ~/Downloads/model_bundle.zip -d submission_src/model/
   just pack-submission && just check-submission
   ./run_local.sh          # CPU sanity on the 20 smoke images (first run pulls torch)
   ```
8. Validate in the real runtime (`./smoke_test.sh` on a GPU box, or a platform smoke
   test), then submit `submission/submission.zip`.

## Troubleshooting

- **pip prints a wall of red "numpy 1.26.4 is incompatible" conflicts** — that was
  `monai==1.4.0` pinning `numpy<2` and downgrading Kaggle's numpy. Cell 1 now
  installs `monai>=1.5` with `--no-deps`, which leaves numpy 2.x alone. If you
  already ran the old cell in this session, do **Run → Factory reset** (or
  Restart) first so nothing stays half-downgraded, then run again.
- **`LoadImaged` cannot find a reader** — `pip install --no-deps nibabel` (cell 1
  does this automatically if nibabel is missing).

## Rules reminder

Keep the dataset and the notebook **private**. The trained weights are committed
into `submission_src/model/` (well — `*.pt` is git-ignored, but they ride inside
`submission.zip`), so nothing downloads at inference; the runtime has no internet.
Disclose the training setup in your solution write-up.
