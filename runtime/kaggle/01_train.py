# ==========================================================================
#  DaT Parkinson's Prediction Challenge — 3D CNN training (5-fold CV)
#  Paste this whole file into the FIRST cell of a Kaggle notebook.
#
#  Notebook settings: Accelerator = GPU, Internet = ON.
#  Data: a PRIVATE Kaggle Dataset that contains, anywhere in its tree,
#        `train_labels.csv` and the NIfTI images (`*.nii` or `*.nii.gz`).
#        Folder names / nesting / extension are auto-detected below.
#
#  Output in /kaggle/working/model/:  fold{k}.pt, params.json, oof.csv
# ==========================================================================
import subprocess, sys, importlib.util
# monai>=1.5 supports numpy 2.x, so it does NOT downgrade Kaggle's numpy
# (monai 1.4 pins numpy<2 and breaks the preinstalled stack). --no-deps keeps
# pip from touching numpy / torch / anything else already on the image.
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps",
                "monai>=1.5.0"], check=True)
if importlib.util.find_spec("nibabel") is None:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps",
                    "nibabel"], check=True)

import os, json, time, random, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    CropForegroundd, ResizeWithPadOrCropd, NormalizeIntensityd,
    RandFlip, RandAffine, RandZoom, RandGaussianNoise, RandScaleIntensity,
    RandShiftIntensity,
)
warnings.filterwarnings("ignore")

# ------------------------------- CONFIG -----------------------------------
CFG = dict(
    seed=42,
    spacing=(2.0, 2.0, 2.0),   # resample every scan to this mm/voxel -> size-invariant
    img_size=(96, 96, 96),     # fixed FOV in voxels AFTER resampling (96 * 2mm = 192mm cube)
    model="resnet18",          # "resnet18" (safe on 16GB) or "densenet121"
    folds=5,
    epochs=30,
    batch_size=8,              # lower to 4 if you hit OOM
    lr=1e-4,
    weight_decay=1e-4,
    num_workers=2,
    patience=8,                # early stop on val AUC
    amp=True,
)
OUT = Path("/kaggle/working/model"); OUT.mkdir(parents=True, exist_ok=True)

# --------------------------- locate dataset ------------------------------
# The Kaggle dataset layout is arbitrary (nested / renamed folders, .nii or
# .nii.gz), so find things by content rather than by a fixed path.
KIN = Path("/kaggle/input")

def nifti_stem(p: Path) -> str:
    return p.name[:-7] if p.name.endswith(".nii.gz") else p.stem  # strip .nii.gz / .nii

def locate():
    csvs = [p for p in KIN.rglob("train_labels.csv")]
    if not csvs:
        raise FileNotFoundError(
            "train_labels.csv not found under /kaggle/input — add it to your Kaggle "
            "dataset (Data panel -> the dataset -> ... -> New Version, drop the file in)."
        )
    niftis = [p for p in KIN.rglob("*.nii*")
              if p.suffix == ".nii" or p.name.endswith(".nii.gz")]
    if not niftis:
        raise FileNotFoundError("no *.nii / *.nii.gz images found under /kaggle/input")
    # if images are split across dirs, take the one holding the most
    counts = {}
    for p in niftis:
        counts[p.parent] = counts.get(p.parent, 0) + 1
    main_dir = max(counts, key=counts.get)
    return csvs[0], [p for p in niftis if p.parent == main_dir]

LABELS_CSV, NIFTI_FILES = locate()
NIFTI_BY_UID = {nifti_stem(p): p for p in NIFTI_FILES}
_ext = ".nii.gz" if NIFTI_FILES[0].name.endswith(".nii.gz") else ".nii"
print("labels :", LABELS_CSV)
print("niftis :", NIFTI_FILES[0].parent, f"({len(NIFTI_BY_UID)} files, {_ext})")

# ------------------------------- seeding --------------------------------
def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_everything(CFG["seed"]); torch.backends.cudnn.benchmark = True
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")

# ------------------------------- labels --------------------------------
df = pd.read_csv(LABELS_CSV)
df["uid"] = df["uid"].astype(str)
df["is_pathologic"] = df["is_pathologic"].round().astype(int)
df["path"] = df["uid"].map(NIFTI_BY_UID.get)
n_missing = int(df["path"].isna().sum())
if n_missing:
    print(f"WARNING: {n_missing}/{len(df)} labelled uids have no image file — dropped")
df = df[df["path"].notna()].reset_index(drop=True)
print(f"{len(df)} imgs | pos={int(df.is_pathologic.sum())} neg={int((df.is_pathologic==0).sum())}")

# ------------- deterministic preprocessing (MUST match inference) --------
# Handles heterogeneous input sizes / voxel spacings / orientations:
#   RAS orient -> resample to CFG["spacing"] mm -> crop to foreground ->
#   pad-or-crop (NOT rescale) to CFG["img_size"] -> z-score on nonzero voxels.
# Result: identical physical scale for every scan; only translation varies.
# Keep build_preproc() byte-for-byte in sync with runtime/submission_src/src/model.py.
def build_preproc(spacing, img_size):
    return Compose([
        LoadImaged(keys="image", image_only=True),
        EnsureChannelFirstd(keys="image"),
        Orientationd(keys="image", axcodes="RAS"),
        Spacingd(keys="image", pixdim=tuple(spacing), mode="bilinear"),
        CropForegroundd(keys="image", source_key="image", allow_smaller=True),
        ResizeWithPadOrCropd(keys="image", spatial_size=tuple(img_size)),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ])

PREPROC = build_preproc(CFG["spacing"], CFG["img_size"])

def preprocess(path):
    try:
        out = PREPROC({"image": str(path)})["image"]
        return np.asarray(out, dtype=np.float16)          # (1, *img_size)
    except Exception as e:
        print(f"  skip {Path(path).name}: {e}")
        return None

# ---------- precompute every volume once, cache to disk, reuse on re-runs ----------
# Preprocessing ~1400 scans takes ~15 min; persist so kernel restarts / Save & Run
# All skip it. Cache key = spacing + img_size + preproc version.
CACHE_NPZ = Path(f"/kaggle/working/preproc_{'x'.join(map(str,CFG['spacing']))}"
                 f"_{'x'.join(map(str,CFG['img_size']))}_v2.npz")
t0 = time.time()
if CACHE_NPZ.exists():
    z = np.load(CACHE_NPZ)
    CACHE = {u: z[u] for u in z.files}
    print(f"loaded {len(CACHE)} cached vols from {CACHE_NPZ.name} in {time.time()-t0:.0f}s")
else:
    with ThreadPoolExecutor(max_workers=8) as ex:
        vols = list(ex.map(preprocess, df["path"].tolist()))
    CACHE = {u: v for u, v in zip(df["uid"], vols) if v is not None}
    np.savez(CACHE_NPZ, **CACHE)
    print(f"preprocessed {len(CACHE)} vols in {time.time()-t0:.0f}s -> saved {CACHE_NPZ.name}")

df = df[df["uid"].isin(CACHE)].reset_index(drop=True)
shapes = {tuple(v.shape) for v in CACHE.values()}
print(f"{len(CACHE)} vols | ~{sum(v.nbytes for v in CACHE.values())/1e9:.1f} GB RAM | shapes={shapes}")
assert len(shapes) == 1, "preprocessing must yield a single fixed shape"

# ------------------------------- dataset --------------------------------
_train_aug = Compose([
    RandFlip(prob=0.5, spatial_axis=0), RandFlip(prob=0.5, spatial_axis=1),
    RandFlip(prob=0.5, spatial_axis=2),
    # RandZoom simulates residual scale / spacing error -> robustness to size.
    RandZoom(prob=0.3, min_zoom=0.85, max_zoom=1.15, mode="trilinear", keep_size=True),
    RandAffine(prob=0.5, rotate_range=(0.087,)*3, scale_range=(0.1,)*3,
               mode="bilinear", padding_mode="border"),
    RandGaussianNoise(prob=0.2, std=0.03),
    RandScaleIntensity(factors=0.1, prob=0.3),
    RandShiftIntensity(offsets=0.1, prob=0.3),
])

class DS(Dataset):
    def __init__(self, frame, train): self.f = frame.reset_index(drop=True); self.train = train
    def __len__(self): return len(self.f)
    def __getitem__(self, i):
        r = self.f.iloc[i]
        x = torch.from_numpy(CACHE[r["uid"]].astype(np.float32))
        if self.train: x = torch.as_tensor(np.asarray(_train_aug(x)))
        return x, torch.tensor(float(r["is_pathologic"]))

def make_model():
    if CFG["model"] == "resnet18":
        from monai.networks.nets import resnet18
        return resnet18(spatial_dims=3, n_input_channels=1, num_classes=1).to(DEV)
    from monai.networks.nets import DenseNet121
    return DenseNet121(spatial_dims=3, in_channels=1, out_channels=1, dropout_prob=0.2).to(DEV)

# ------------------------------ CV training -----------------------------
skf = StratifiedKFold(n_splits=CFG["folds"], shuffle=True, random_state=CFG["seed"])
oof = np.zeros(len(df), np.float32); fold_aucs = []

for k, (tr, va) in enumerate(skf.split(df, df["is_pathologic"])):
    print(f"\n===== fold {k}  train {len(tr)} / val {len(va)} =====")
    tl = DataLoader(DS(df.iloc[tr], True), batch_size=CFG["batch_size"], shuffle=True,
                    num_workers=CFG["num_workers"], pin_memory=True, drop_last=True,
                    persistent_workers=True)
    vl = DataLoader(DS(df.iloc[va], False), batch_size=CFG["batch_size"], shuffle=False,
                    num_workers=CFG["num_workers"], pin_memory=True, persistent_workers=True)

    model = make_model()
    n_pos = int(df["is_pathologic"].iloc[tr].sum()); n_neg = len(tr) - n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / max(n_pos, 1)], device=DEV))
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=CFG["amp"])

    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(CFG["epochs"]):
        model.train(); tic = time.time()
        for x, y in tl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=CFG["amp"]):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sch.step()

        model.eval(); ps, gs = [], []
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=CFG["amp"]):
            for x, y in vl:
                ps.append(torch.sigmoid(model(x.to(DEV)).squeeze(1)).float().cpu().numpy())
                gs.append(y.numpy())
        ps, gs = np.concatenate(ps), np.concatenate(gs)
        auc = roc_auc_score(gs, ps)
        print(f"  ep {ep:02d}  val AUC {auc:.4f}  ({time.time()-tic:.0f}s)")
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
            oof[va] = ps
        else:
            bad += 1
            if bad >= CFG["patience"]:
                print(f"  early stop (best {best_auc:.4f})"); break

    torch.save(best_state, OUT / f"fold{k}.pt"); fold_aucs.append(best_auc)
    print(f"  >> fold {k} best val AUC {best_auc:.4f}")
    del model, tl, vl; torch.cuda.empty_cache()

cv_auc = roc_auc_score(df["is_pathologic"].values, oof)
print(f"\n==== fold AUCs {[round(float(a),4) for a in fold_aucs]}  |  OOF AUC {cv_auc:.4f} ====")

pd.DataFrame({"uid": df["uid"], "is_pathologic_true": df["is_pathologic"], "oof_pred": oof}
             ).to_csv(OUT / "oof.csv", index=False)
json.dump({"spacing": list(CFG["spacing"]), "img_size": list(CFG["img_size"]),
           "model": CFG["model"], "in_channels": 1,
           "preproc": "RAS+spacing+cropfg+padcrop+znorm_nonzero", "n_folds": CFG["folds"],
           "cv_auc": float(cv_auc), "fold_aucs": [float(a) for a in fold_aucs],
           "prob_floor": 1e-4, "prob_ceil": 0.9999},
          open(OUT / "params.json", "w"), indent=2)
print("saved:", sorted(os.listdir(OUT)))
