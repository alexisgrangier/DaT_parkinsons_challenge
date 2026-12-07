"""Submission entrypoint for the DaT Parkinson's Prediction Challenge.

Contract (see runtime/README.md):
  * read  $DATA_DIR/submission_format.csv   ($DATA_DIR defaults to /code_execution/data)
  * for each `uid`, read  $DATA_DIR/niftis/<uid>.nii.gz
  * write `submission.csv` next to this file, one `is_pathologic` probability per row.

Model: 5-fold 3D-CNN ensemble trained by runtime/kaggle/01_train.py. Weights and
config live in model/ (fold*.pt + params.json).
"""

from __future__ import annotations

import os
from pathlib import Path

import nibabel  # noqa: F401  (ensures the NIfTI reader backend is importable)
import pandas as pd
from loguru import logger

from src.model import DaTScanCNN

DATA_DIR = Path(os.environ.get("DATA_DIR", "/code_execution/data"))
NIFTI_DIR = DATA_DIR / "niftis"
SUBMISSION_FORMAT_PATH = DATA_DIR / "submission_format.csv"
WRITE_SUBMISSION_PATH = Path("submission.csv")
SRC_ROOT = Path(__file__).parent.resolve()


def main() -> None:
    if os.environ.get("IS_SMOKE_TEST"):
        logger.info("Running in smoke-test mode (IS_SMOKE_TEST is set).")

    submission_format = pd.read_csv(SUBMISSION_FORMAT_PATH)
    logger.info(f"Loaded submission format with {len(submission_format):,} rows.")
    if "uid" not in submission_format.columns:
        raise KeyError("submission_format.csv is missing the 'uid' column")

    model = DaTScanCNN.load(SRC_ROOT / "model")
    logger.info(
        f"Loaded {len(model.models)} fold model(s) on {model.dev} "
        f"(model={model.p['model']}, img_size={model.p['img_size']})."
    )

    predictions: dict[str, float] = {}
    for i, uid in enumerate(submission_format["uid"], start=1):
        img_path = NIFTI_DIR / f"{uid}.nii.gz"
        if not img_path.exists():
            raise FileNotFoundError(f"missing NIfTI for uid {uid}: {img_path}")
        predictions[uid] = model.predict_proba(img_path)
        if i % 25 == 0 or i == len(submission_format):
            logger.info(f"Scored {i:,}/{len(submission_format):,} images.")

    submission_format["is_pathologic"] = submission_format["uid"].map(predictions)
    n_missing = int(submission_format["is_pathologic"].isna().sum())
    if n_missing:
        raise RuntimeError(f"{n_missing} rows have no prediction")

    submission_format.to_csv(WRITE_SUBMISSION_PATH, index=False)
    logger.success(
        f"Wrote {len(submission_format):,} predictions to {WRITE_SUBMISSION_PATH} "
        f"(mean p={submission_format['is_pathologic'].mean():.4f})."
    )


if __name__ == "__main__":
    main()
