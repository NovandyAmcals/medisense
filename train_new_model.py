import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DATA_DIR = Path("dataset_50_50")
MODEL_OUT = Path("vision_ai_model.joblib")
METRICS_OUT = Path("vision_metrics.json")
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SEED = 42

FEATURE_NAMES = [
    "mean_intensity",
    "std_contrast",
    "q25_intensity",
    "median_intensity",
    "q75_intensity",
    "q90_intensity",
    "iqr_spread",
    "edge_density",
    "edge_variation",
    "focal_lesion_ratio",
    "high_opacity_ratio",
    "low_density_ratio",
]


def extract_features(img: Image.Image) -> np.ndarray:
    gray = img.convert("L").resize((128, 128))
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    p25, p50, p75, p90 = [float(x) for x in np.percentile(arr, [25, 50, 75, 90])]
    iqr_val = p75 - p25

    gx = np.abs(np.diff(arr, axis=1))
    gy = np.abs(np.diff(arr, axis=0))
    grad_mean = float(np.mean(gx) + np.mean(gy)) * 0.5
    grad_std = float(np.std(gx) + np.std(gy)) * 0.5

    center = arr[36:92, 36:92]
    periphery_mask = np.ones_like(arr, dtype=bool)
    periphery_mask[36:92, 36:92] = False
    focal_ratio = float(np.mean(center)) / (float(np.mean(arr[periphery_mask])) + 1e-5)

    bright_frac = float(np.mean(arr > 0.72))
    dark_frac = float(np.mean(arr < 0.22))

    return np.array(
        [
            mean_val,
            std_val,
            p25,
            p50,
            p75,
            p90,
            iqr_val,
            grad_mean,
            grad_std,
            focal_ratio,
            bright_frac,
            dark_frac,
        ],
        dtype=np.float32,
    )


def load_data():
    X, y = [], []
    for label, subfolder in [(0, "normal"), (1, "abnormal")]:
        files = sorted(
            [p for p in (DATA_DIR / subfolder).iterdir() if p.is_file() and p.suffix.lower() in EXTS]
        )
        for f in files:
            with Image.open(f) as im:
                X.append(extract_features(im))
            y.append(label)
    return np.vstack(X), np.array(y, dtype=np.int64)


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    model = HistGradientBoostingClassifier(random_state=SEED)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, digits=2))

    joblib.dump(model, MODEL_OUT)

    metrics = {
        "model_name": "HistGradientBoosting Vision Classifier + Radiomic Feature Extractor",
        "dataset_name": "Balanced 50/50 Kaggle Brain MRI Subset (280 Scans)",
        "total_images": int(len(y)),
        "train_images": int(len(y_train)),
        "test_images": int(len(y_test)),
        "extracted_features": FEATURE_NAMES,
        "accuracy": round(float(accuracy_score(y_test, y_pred) * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision_abnormal": round(float(precision_score(y_test, y_pred, pos_label=1) * 100), 2),
        "recall_abnormal": round(float(recall_score(y_test, y_pred, pos_label=1) * 100), 2),
        "f1_abnormal": round(float(f1_score(y_test, y_pred, pos_label=1) * 100), 2),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    METRICS_OUT.write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    print("DONE: Saved vision_ai_model.joblib and vision_metrics.json")


if __name__ == "__main__":
    main()