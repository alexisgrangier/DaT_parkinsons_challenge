# Trained model weights go here

Populate this directory from the Kaggle training run (`runtime/kaggle/`):

    fold0.pt … fold4.pt   # per-fold state dicts
    params.json           # spacing / img_size / model / cv_auc

Get them by running cell 2 of the notebook, which zips `/kaggle/working/model/`
into `model_bundle.zip`; download and unzip it here:

    unzip ~/Downloads/model_bundle.zip -d runtime/submission_src/model/

`*.pt` is git-ignored (large binaries) — keep your trained weights locally / on Kaggle.
