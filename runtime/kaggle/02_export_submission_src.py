# ==========================================================================
#  Cell 2 — bundle the trained folds for download.
#  Run after 01_train.py. The inference code (main.py + src/model.py) already
#  lives in the repo at runtime/submission_src/ ; this cell only packages the
#  weights that 01_train.py produced in /kaggle/working/model/.
# ==========================================================================
import os, shutil

MODEL_DIR = "/kaggle/working/model"
assert os.path.isdir(MODEL_DIR), f"{MODEL_DIR} not found — run 01_train.py first"

print("bundling:", sorted(os.listdir(MODEL_DIR)))
zip_path = shutil.make_archive("/kaggle/working/model_bundle", "zip", MODEL_DIR)
print("wrote", zip_path, f"({os.path.getsize(zip_path) / 1e6:.0f} MB)")
print()
print("Next, on your machine:")
print("  unzip ~/Downloads/model_bundle.zip -d runtime/submission_src/model/")
print("  cd runtime && just pack-submission && just check-submission && ./run_local.sh")
