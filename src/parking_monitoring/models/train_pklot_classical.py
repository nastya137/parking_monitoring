"""Train and compare classical PKLot occupancy classifiers on validation.

The prepared matrices already use a StandardScaler fitted on train only.
This script never loads X_test or y_test. PCA is fitted on train only;
t-SNE, when requested, is a validation visualization, not a model feature.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
import yaml


ROOT = Path(__file__).resolve().parents[3]


def project_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def metrics(y: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision_occupied": float(precision_score(y, predicted, zero_division=0)),
        "recall_occupied": float(recall_score(y, predicted, zero_division=0)),
        "f1_occupied": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def plot_embedding(points: np.ndarray, labels: np.ndarray, cameras: np.ndarray,
                   title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for value, color, name in ((0, "#19a55b", "Free"), (1, "#d64045", "Occupied")):
        mask = labels == value
        axes[0].scatter(points[mask, 0], points[mask, 1], s=7, alpha=0.5,
                        c=color, label=name)
    axes[0].set_title("Occupancy")
    for camera, color in (("PUCPR", "#4876aa"), ("UFPR04", "#ed9b40"), ("UFPR05", "#8058a5")):
        mask = cameras == camera
        axes[1].scatter(points[mask, 0], points[mask, 1], s=7, alpha=0.5,
                        c=color, label=camera)
    axes[1].set_title("Camera")
    for ax in axes:
        ax.legend(markerscale=2)
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(root: Path, prepared_dir: Path | None, model_dir: Path | None,
          artifact_dir: Path | None, pca_components: int, seed: int,
          tsne: bool, force: bool) -> dict:
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    prepared = prepared_dir or project_path(root, config["data"]["processed"]) / "features" / "pklot" / "handcrafted" / "prepared"
    models = model_dir or project_path(root, config["outputs"]["models"]) / "pklot" / "classical" / "handcrafted"
    artifacts = artifact_dir or project_path(root, config["outputs"]["artifacts"]) / "models" / "pklot" / "classical"
    if not force and (artifacts / "validation_metrics.csv").exists():
        raise FileExistsError(f"Existing results in {artifacts}; use --force to replace them")

    X_train = np.load(prepared / "X_train.npy", mmap_mode="r")
    X_validation = np.load(prepared / "X_validation.npy", mmap_mode="r")
    y_train = np.load(prepared / "y_train.npy")
    y_validation = np.load(prepared / "y_validation.npy")
    source_rows = np.load(prepared / "source_rows_validation.npy")
    source_report = json.loads((prepared / "report.json").read_text(encoding="utf-8"))
    metadata = pd.read_parquet(Path(source_report["feature_source"]) / "rows.parquet",
                               columns=["camera", "occupied", "split"])
    val_rows = metadata.iloc[source_rows]
    if (X_train.ndim != 2 or X_validation.ndim != 2 or
            X_train.shape[1] != X_validation.shape[1] or
            len(X_train) != len(y_train) or len(X_validation) != len(y_validation) or
            len(source_rows) != len(y_validation)):
        raise ValueError("Prepared feature, label, or source-row shapes disagree")
    if not np.array_equal(val_rows.occupied.to_numpy(), y_validation) or not val_rows.split.eq("validation").all():
        raise ValueError("Validation metadata is not aligned with prepared features")
    if not np.isin(y_train, [0, 1]).all() or not np.isin(y_validation, [0, 1]).all():
        raise ValueError("Occupancy labels must be binary")
    if pca_components < 2 or pca_components > min(len(X_train), X_train.shape[1]):
        raise ValueError("Invalid PCA dimension")
    cameras = val_rows.camera.to_numpy()
    models.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    pca = PCA(n_components=pca_components, svd_solver="randomized", random_state=seed)
    X_train_pca = pca.fit_transform(X_train).astype(np.float32)
    X_val_pca = pca.transform(X_validation).astype(np.float32)
    joblib.dump(pca, models / "pca.joblib")
    rng = np.random.default_rng(seed)
    plot_idx = np.sort(rng.choice(len(y_validation), size=min(3000, len(y_validation)), replace=False))
    plot_embedding(X_val_pca[plot_idx, :2], y_validation[plot_idx], cameras[plot_idx],
                   "PCA projection of validation crops", artifacts / "pca_validation.png")
    if tsne:
        tsne_idx = np.sort(rng.choice(len(y_validation), size=min(1800, len(y_validation)), replace=False))
        points = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed,
                      max_iter=1000).fit_transform(X_val_pca[tsne_idx])
        plot_embedding(points, y_validation[tsne_idx], cameras[tsne_idx],
                       "t-SNE of validation crops (PCA features)", artifacts / "tsne_validation.png")

    candidates = [
        ("linear_svm", LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=5000,
                                  random_state=seed), X_train, X_validation),
        ("linear_svm_pca", LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=5000,
                                      random_state=seed), X_train_pca, X_val_pca),
        ("random_forest", RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                                  max_features="sqrt", n_jobs=1, random_state=seed),
         X_train, X_validation),
        ("xgboost", XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.07,
                                   subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                                   eval_metric="logloss", n_jobs=4, random_state=seed),
         X_train, X_validation),
        ("lightgbm", LGBMClassifier(n_estimators=250, num_leaves=31, learning_rate=0.07,
                                     verbosity=-1, n_jobs=4, random_state=seed),
         X_train, X_validation),
    ]
    records, per_camera = [], []
    for name, model, train_x, val_x in candidates:
        started = time.perf_counter()
        model.fit(train_x, y_train)
        elapsed = time.perf_counter() - started
        predicted = model.predict(val_x).astype(np.int8)
        result = {"model": name, "train_seconds": round(elapsed, 2), **metrics(y_validation, predicted)}
        records.append(result)
        for camera in sorted(np.unique(cameras)):
            mask = cameras == camera
            per_camera.append({"model": name, "camera": camera, "rows": int(mask.sum()),
                               **metrics(y_validation[mask], predicted[mask])})
        joblib.dump(model, models / f"{name}.joblib")
        print(f"{name}: F1={result['f1_occupied']:.4f}, accuracy={result['accuracy']:.4f}, time={elapsed:.1f}s", flush=True)

    table = pd.DataFrame(records).sort_values("f1_occupied", ascending=False)
    table.to_csv(artifacts / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_camera).to_csv(artifacts / "validation_by_camera.csv", index=False, encoding="utf-8-sig")
    report = {
        "input": str(prepared), "models": str(models), "artifacts": str(artifacts),
        "selection_metric": "validation f1_occupied", "best_model": str(table.iloc[0].model),
        "pca_components": pca_components,
        "pca_explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        "tsne_created": tsne, "seed": seed,
        "test_used": False,
        "notes": ["PCA fitted on train only; t-SNE is visualization only.",
                  "The source sample is balanced by camera/class, so final metrics require the natural test distribution."],
    }
    (artifacts / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tsne", action="store_true", help="Also create a t-SNE plot on 1800 validation crops")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = train(args.project_root.resolve(), args.prepared_dir, args.model_dir,
                   args.artifact_dir, args.pca_components, args.seed, args.tsne, args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
