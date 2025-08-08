import os, joblib

CANDIDATES = [
    "models/attrition_lr_smote.joblib",
    "models/attrition_lr_smote.pkl",
]

def load_pipeline():
    # allow override via env; otherwise try common filenames
    model_path = os.getenv("MODEL_PATH")
    if model_path and os.path.exists(model_path):
        return joblib.load(model_path), os.path.basename(model_path)

    for p in CANDIDATES:
        if os.path.exists(p):
            return joblib.load(p), os.path.basename(p)

    raise FileNotFoundError(
        "Model not found. Set MODEL_PATH env or place your file as "
        "'models/attrition_lr_smote.joblib' or '.pkl'."
    )