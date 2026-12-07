"""DaTscan 3D-CNN inference: preprocess -> per-fold sigmoid -> mean.

Preprocessing MUST stay byte-for-byte in sync with build_preproc() in
runtime/kaggle/01_train.py — the trained weights only make sense on the exact
grid they were trained on. Config (spacing, img_size, model) comes from
model/params.json, which is written by the training notebook.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    ResizeWithPadOrCropd,
    Spacingd,
)


def build_preproc(spacing, img_size) -> Compose:
    return Compose([
        LoadImaged(keys="image", image_only=True),
        EnsureChannelFirstd(keys="image"),
        Orientationd(keys="image", axcodes="RAS"),
        Spacingd(keys="image", pixdim=tuple(spacing), mode="bilinear"),
        CropForegroundd(keys="image", source_key="image", allow_smaller=True),
        ResizeWithPadOrCropd(keys="image", spatial_size=tuple(img_size)),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])


class DaTScanCNN:
    def __init__(self, params: dict, model_dir: str | Path):
        self.p = params
        self.dir = Path(model_dir)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._pre = build_preproc(params["spacing"], params["img_size"])
        # rglob: tolerate weights sitting in model/ or in a nested model/model_bundle/
        weights = sorted(self.dir.rglob("fold*.pt"))
        if not weights:
            raise FileNotFoundError(f"no fold*.pt weights under {self.dir}")
        self.models = [self._load(w) for w in weights]

    @classmethod
    def load(cls, model_dir: str | Path) -> "DaTScanCNN":
        model_dir = Path(model_dir)
        params_files = sorted(model_dir.rglob("params.json"))
        if not params_files:
            raise FileNotFoundError(f"no params.json under {model_dir}")
        params = json.loads(params_files[0].read_text())
        return cls(params, model_dir)

    def _build(self):
        if self.p["model"] == "resnet18":
            from monai.networks.nets import resnet18

            return resnet18(spatial_dims=3, n_input_channels=1, num_classes=1)
        from monai.networks.nets import DenseNet121

        return DenseNet121(spatial_dims=3, in_channels=1, out_channels=1)

    def _load(self, weights: Path):
        m = self._build()
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return m.to(self.dev).eval()

    def _prep(self, path) -> torch.Tensor:
        x = np.asarray(self._pre({"image": str(path)})["image"], dtype=np.float32)
        return torch.from_numpy(x)[None].to(self.dev)  # (1, 1, *img_size)

    @torch.no_grad()
    def predict_proba(self, nifti_path) -> float:
        x = self._prep(nifti_path)
        p = float(np.mean([torch.sigmoid(m(x).squeeze()).item() for m in self.models]))
        return float(np.clip(p, self.p.get("prob_floor", 1e-4), self.p.get("prob_ceil", 0.9999)))
