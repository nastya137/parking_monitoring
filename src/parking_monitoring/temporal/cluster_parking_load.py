"""Discover recurring PKLot daily parking-load regimes with KMeans.

The statistically meaningful sample is a *camera-day*, not one of the three
physical parking lots. Each sample is a 30-minute occupancy profile over the
common 08:00--18:00 observation window. Model selection, imputation statistics,
and PCA are fitted on the chronological training split only. Validation and
test profiles are assigned with the frozen pipeline.

Outputs include the auditable daily-profile table, fitted bundle, selection
metrics, cluster centers, assignments, and diagnostic plots.

Run from any directory:
    python src/parking_monitoring/temporal/cluster_parking_load.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
import sklearn
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = Path("models/clustering/pklot_load_regimes.joblib")
DEFAULT_ARTIFACTS = Path("artifacts/clustering/load_regimes")
SPLIT_ORDER = ("train", "validation", "test")
REQUIRED_COLUMNS = {
    "frame_id",
    "camera",
    "timestamp",
    "date",
    "split",
    "external_split",
    "weather",
    "valid_spaces",
    "occupied_spaces",
    "is_weekend",
}


def project_path(root: Path, configured: str | Path) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_joblib(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, temporary, compress=3)
    os.replace(temporary, path)


def atomic_figure(path: Path, figure: plt.Figure) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp" + path.suffix)
    figure.savefig(temporary, dpi=170, bbox_inches="tight")
    plt.close(figure)
    os.replace(temporary, path)


def require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"Temporal dataset is missing columns: {sorted(missing)}")


def parse_clock(value: str) -> int:
    match = re.fullmatch(r"(\d{2}):(\d{2})", value)
    if match is None:
        raise ValueError(f"Invalid clock value {value!r}; expected HH:MM")
    hour, minute = map(int, match.groups())
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid clock value {value!r}")
    return hour * 60 + minute


def bin_label(minute_of_day: int) -> str:
    return f"{minute_of_day // 60:02d}{minute_of_day % 60:02d}"


def dominant_value(values: pd.Series) -> str:
    counts = values.astype(str).value_counts()
    maximum = counts.max()
    return sorted(counts[counts.eq(maximum)].index)[0]


def validate_temporal_input(frame: pd.DataFrame) -> pd.DataFrame:
    require_columns(frame, REQUIRED_COLUMNS)
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    if result["timestamp"].isna().any():
        raise ValueError("Temporal input contains invalid timestamps")
    if result.empty or result.duplicated(["camera", "timestamp"]).any():
        raise ValueError("Temporal input must have unique camera/timestamp rows")
    if not result["split"].isin(SPLIT_ORDER).all():
        raise ValueError("Temporal input contains an unknown primary split")
    if (result["valid_spaces"] <= 0).any():
        raise ValueError("valid_spaces must be positive")
    if (result["occupied_spaces"] < 0).any() or (
        result["occupied_spaces"] > result["valid_spaces"]
    ).any():
        raise ValueError("Invalid occupied/valid space counts")
    source_dates = result["timestamp"].dt.strftime("%Y-%m-%d")
    if not source_dates.eq(result["date"]).all():
        raise ValueError("date does not match timestamp in temporal input")
    for column in ("split", "external_split", "is_weekend"):
        unique_per_day = result.groupby(
            ["camera", "date"], observed=True
        )[column].nunique()
        if not unique_per_day.eq(1).all():
            raise ValueError(f"{column} changes within a camera-day")
    return result.sort_values(["camera", "timestamp"]).reset_index(drop=True)


def build_daily_profiles(
    temporal: pd.DataFrame,
    start_minute: int,
    end_minute: int,
    bin_minutes: int,
    minimum_bin_observations: int,
    minimum_profile_coverage: float,
) -> tuple[pd.DataFrame, list[int], list[str], list[str]]:
    """Aggregate five-minute states into auditable camera-day profiles."""
    if not (0 <= start_minute < end_minute <= 24 * 60):
        raise ValueError("Profile window must fall within one day")
    if bin_minutes <= 0 or (end_minute - start_minute) % bin_minutes:
        raise ValueError("Profile window must contain an integer number of bins")
    if start_minute % bin_minutes or end_minute % bin_minutes:
        raise ValueError("Profile bounds must be aligned to bin_minutes")
    if minimum_bin_observations < 1:
        raise ValueError("minimum_bin_observations must be positive")
    if not 0.0 < minimum_profile_coverage <= 1.0:
        raise ValueError("minimum_profile_coverage must be in (0, 1]")

    bins = list(range(start_minute, end_minute, bin_minutes))
    raw_columns = [f"observed_load_{bin_label(value)}" for value in bins]
    count_columns = [f"observations_{bin_label(value)}" for value in bins]

    day_keys = ["camera", "date"]
    daily = (
        temporal.groupby(day_keys, observed=True, sort=True)
        .agg(
            split=("split", "first"),
            external_split=("external_split", "first"),
            is_weekend=("is_weekend", "first"),
            dominant_weather=("weather", dominant_value),
            source_rows=("frame_id", "size"),
            source_start=("timestamp", "min"),
            source_end=("timestamp", "max"),
        )
        .reset_index()
    )
    daily["profile_id"] = daily["camera"] + "/" + daily["date"]

    weather_counts = (
        temporal.groupby(day_keys + ["weather"], observed=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    weather_counts["fraction"] = weather_counts["rows"] / weather_counts.groupby(
        day_keys, observed=True
    )["rows"].transform("sum")
    weather_fractions = weather_counts.pivot(
        index=day_keys, columns="weather", values="fraction"
    ).fillna(0.0)
    weather_fractions.columns = [
        f"weather_fraction_{str(value).lower()}" for value in weather_fractions.columns
    ]
    weather_fractions = weather_fractions.reset_index()
    daily = daily.merge(weather_fractions, on=day_keys, how="left", validate="one_to_one")

    in_window = temporal.loc[
        temporal["timestamp"].dt.hour.mul(60).add(temporal["timestamp"].dt.minute)
        .ge(start_minute)
        & temporal["timestamp"].dt.hour.mul(60).add(temporal["timestamp"].dt.minute)
        .lt(end_minute)
    ].copy()
    minute_of_day = in_window["timestamp"].dt.hour * 60 + in_window["timestamp"].dt.minute
    in_window["profile_bin"] = (
        ((minute_of_day - start_minute) // bin_minutes) * bin_minutes + start_minute
    ).astype("int16")
    aggregated = (
        in_window.groupby(day_keys + ["profile_bin"], observed=True)
        .agg(
            occupied_sum=("occupied_spaces", "sum"),
            valid_sum=("valid_spaces", "sum"),
            observations=("frame_id", "size"),
        )
        .reset_index()
    )
    aggregated["weighted_load"] = aggregated["occupied_sum"] / aggregated["valid_sum"]
    aggregated.loc[
        aggregated["observations"].lt(minimum_bin_observations), "weighted_load"
    ] = np.nan

    raw_wide = aggregated.pivot(
        index=day_keys, columns="profile_bin", values="weighted_load"
    ).reindex(columns=bins)
    raw_wide.columns = raw_columns
    raw_wide = raw_wide.reset_index()
    count_wide = (
        aggregated.pivot(index=day_keys, columns="profile_bin", values="observations")
        .reindex(columns=bins)
        .fillna(0)
    )
    count_wide.columns = count_columns
    count_wide = count_wide.reset_index()
    daily = daily.merge(raw_wide, on=day_keys, how="left", validate="one_to_one")
    daily = daily.merge(count_wide, on=day_keys, how="left", validate="one_to_one")
    daily[count_columns] = daily[count_columns].fillna(0).astype("int16")
    daily["observed_bins"] = daily[raw_columns].notna().sum(axis=1).astype("int8")
    daily["expected_bins"] = np.int8(len(bins))
    daily["profile_coverage"] = (
        daily["observed_bins"] / len(bins)
    ).astype("float32")
    daily["eligible"] = daily["profile_coverage"].ge(minimum_profile_coverage)
    daily["exclusion_reason"] = np.where(
        daily["eligible"], pd.NA, "insufficient_profile_coverage"
    )
    return daily, bins, raw_columns, count_columns


def fit_imputation_statistics(
    profiles: pd.DataFrame, bins: list[int], raw_columns: list[str]
) -> dict[str, Any]:
    train = profiles.loc[profiles["eligible"] & profiles["split"].eq("train")]
    if train.empty:
        raise ValueError("No eligible training profiles for imputation")
    global_by_bin = {
        column: float(train[column].median()) for column in raw_columns
    }
    overall = float(train[raw_columns].stack().median())
    camera_by_bin: dict[str, dict[str, float | None]] = {}
    for camera, part in train.groupby("camera", sort=True, observed=True):
        camera_by_bin[str(camera)] = {
            column: (float(part[column].median()) if part[column].notna().any() else None)
            for column in raw_columns
        }
    if not math.isfinite(overall):
        raise ValueError("Cannot derive a finite training fallback median")
    if any(not math.isfinite(value) for value in global_by_bin.values()):
        raise ValueError("At least one time bin is absent from every training profile")
    return {
        "bins": bins,
        "raw_columns": raw_columns,
        "camera_by_bin": camera_by_bin,
        "global_by_bin": global_by_bin,
        "overall": overall,
        "linear_interpolation_limit_bins": 2,
    }


def apply_imputation(
    profiles: pd.DataFrame,
    raw_columns: list[str],
    statistics: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Interpolate short internal gaps, then use train-only historical medians."""
    result = profiles.copy()
    feature_columns = [column.replace("observed_", "", 1) for column in raw_columns]
    result[feature_columns] = np.nan
    result["linear_imputed_bins"] = np.int8(0)
    result["historical_imputed_bins"] = np.int8(0)

    for index, row in result.loc[result["eligible"]].iterrows():
        observed = row[raw_columns].astype("float64")
        interpolated = observed.interpolate(
            method="linear",
            limit=statistics["linear_interpolation_limit_bins"],
            limit_area="inside",
        )
        linear_count = int((observed.isna() & interpolated.notna()).sum())
        filled = interpolated.copy()
        historical_count = 0
        camera_statistics = statistics["camera_by_bin"].get(str(row["camera"]), {})
        for column in raw_columns:
            if pd.notna(filled[column]):
                continue
            value = camera_statistics.get(column)
            if value is None or not math.isfinite(value):
                value = statistics["global_by_bin"].get(column, statistics["overall"])
            if value is None or not math.isfinite(value):
                value = statistics["overall"]
            filled[column] = float(value)
            historical_count += 1
        result.loc[index, feature_columns] = filled.to_numpy(dtype="float64")
        result.loc[index, "linear_imputed_bins"] = linear_count
        result.loc[index, "historical_imputed_bins"] = historical_count

    result["imputed_bins"] = (
        result["linear_imputed_bins"] + result["historical_imputed_bins"]
    ).astype("int8")
    result["imputed_fraction"] = (
        result["imputed_bins"] / len(raw_columns)
    ).astype("float32")
    eligible_values = result.loc[result["eligible"], feature_columns]
    if eligible_values.isna().any().any():
        raise AssertionError("Eligible profiles remain incomplete after imputation")
    if not np.isfinite(eligible_values.to_numpy()).all():
        raise AssertionError("Eligible profiles contain non-finite model features")
    if not eligible_values.apply(lambda column: column.between(0.0, 1.0).all()).all():
        raise AssertionError("Imputed occupancy profile is outside [0, 1]")
    return result, feature_columns


def kmeans_model(k: int, seed: int) -> KMeans:
    return KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=50,
        max_iter=500,
        algorithm="lloyd",
        random_state=seed,
    )


def selection_metrics(
    matrix: np.ndarray,
    candidate_k: Iterable[int],
    seed: int,
    stability_repeats: int,
    stability_fraction: float,
    minimum_cluster_days: int,
) -> pd.DataFrame:
    """Evaluate K using train-only separation, size, and subsample stability."""
    rows: list[dict[str, Any]] = []
    sample_count = len(matrix)
    subsample_size = max(2, int(math.ceil(sample_count * stability_fraction)))
    for k in candidate_k:
        if k < 2 or k >= sample_count or k >= subsample_size:
            continue
        reference = kmeans_model(k, seed).fit(matrix)
        labels = reference.labels_
        counts = np.bincount(labels, minlength=k)
        rng = np.random.default_rng(seed + k * 1000)
        stability: list[float] = []
        for repeat in range(stability_repeats):
            indices = np.sort(rng.choice(sample_count, size=subsample_size, replace=False))
            fitted = kmeans_model(k, seed + repeat + 1).fit(matrix[indices])
            stability.append(
                float(adjusted_rand_score(labels, fitted.predict(matrix)))
            )
        rows.append(
            {
                "k": int(k),
                "silhouette": float(silhouette_score(matrix, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
                "inertia": float(reference.inertia_),
                "minimum_cluster_size": int(counts.min()),
                "maximum_cluster_size": int(counts.max()),
                "stability_ari_mean": float(np.mean(stability)),
                "stability_ari_std": float(np.std(stability, ddof=1)),
                "stability_ari_min": float(np.min(stability)),
                "size_admissible": bool(counts.min() >= minimum_cluster_days),
                "stable": bool(np.mean(stability) >= 0.80),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No valid K candidates for the number of training profiles")
    return result.sort_values("k").reset_index(drop=True)


def choose_k(metrics: pd.DataFrame) -> tuple[int, str]:
    admissible = metrics.loc[metrics["size_admissible"]]
    if admissible.empty:
        raise ValueError("Every K candidate creates a cluster below the minimum size")
    stable = admissible.loc[admissible["stable"]]
    pool = stable if not stable.empty else admissible
    best = pool.sort_values(
        ["silhouette", "stability_ari_mean", "k"],
        ascending=[False, False, True],
    ).iloc[0]
    rule = (
        "highest train silhouette among size-admissible candidates with mean "
        "subsample ARI >= 0.80"
        if not stable.empty
        else "highest train silhouette among size-admissible candidates; no K reached ARI >= 0.80"
    )
    return int(best["k"]), rule


def regime_names(k: int) -> list[str]:
    predefined = {
        2: ["low_load", "high_load"],
        3: ["low_load", "moderate_load", "high_load"],
        4: ["very_low_load", "low_load", "high_load", "very_high_load"],
        5: [
            "very_low_load",
            "low_load",
            "moderate_load",
            "high_load",
            "very_high_load",
        ],
    }
    return predefined.get(k, [f"load_level_{index + 1}_of_{k}" for index in range(k)])


def ordered_cluster_mapping(model: KMeans) -> tuple[dict[int, int], np.ndarray]:
    order = np.argsort(model.cluster_centers_.mean(axis=1), kind="stable")
    mapping = {int(original): int(ordered) for ordered, original in enumerate(order)}
    return mapping, model.cluster_centers_[order]


def cluster_metrics(matrix: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    unique = np.unique(labels)
    result: dict[str, Any] = {
        "rows": int(len(matrix)),
        "clusters_present": int(len(unique)),
        "cluster_counts": {
            str(int(label)): int((labels == label).sum()) for label in unique
        },
    }
    if 1 < len(unique) < len(matrix):
        result.update(
            {
                "silhouette": float(silhouette_score(matrix, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            }
        )
    else:
        result.update(
            {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
        )
    return result


def center_table(
    centers: np.ndarray,
    bins: list[int],
    feature_columns: list[str],
    names: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster_id, center in enumerate(centers):
        peak_index = int(np.argmax(center))
        minimum_index = int(np.argmin(center))
        row: dict[str, Any] = {
            "cluster_id": cluster_id,
            "regime_name": names[cluster_id],
            "mean_load": float(center.mean()),
            "minimum_load": float(center[minimum_index]),
            "minimum_time": f"{bins[minimum_index] // 60:02d}:{bins[minimum_index] % 60:02d}",
            "peak_load": float(center[peak_index]),
            "peak_time": f"{bins[peak_index] // 60:02d}:{bins[peak_index] % 60:02d}",
            "amplitude": float(center.max() - center.min()),
        }
        for column, value in zip(feature_columns, center):
            row[column] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def assignment_table(profiles: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "profile_id",
        "camera",
        "date",
        "split",
        "external_split",
        "dominant_weather",
        "is_weekend",
        "source_rows",
        "observed_bins",
        "expected_bins",
        "profile_coverage",
        "eligible",
        "exclusion_reason",
        "linear_imputed_bins",
        "historical_imputed_bins",
        "imputed_bins",
        "imputed_fraction",
        "daily_mean_load",
        "daily_peak_load",
        "daily_peak_time",
        "cluster_id",
        "regime_name",
        "distance_to_centroid",
        "pca_1",
        "pca_2",
    ]
    return profiles[columns].copy()


def normalized_distribution(
    profiles: pd.DataFrame, category: str
) -> pd.DataFrame:
    eligible = profiles.loc[profiles["eligible"]]
    table = pd.crosstab(eligible[category], eligible["regime_name"], normalize="index")
    return table.sort_index()


def plot_k_selection(metrics: pd.DataFrame, selected_k: int, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].plot(metrics["k"], metrics["silhouette"], marker="o", label="Silhouette")
    axes[0].plot(
        metrics["k"], metrics["stability_ari_mean"], marker="s", label="Stability ARI"
    )
    axes[0].axvline(selected_k, color="black", linestyle="--", alpha=0.65)
    axes[0].set(xlabel="Number of clusters K", ylabel="Score", ylim=(-0.05, 1.05))
    axes[0].set_title("Train-only separation and stability")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(metrics["k"], metrics["davies_bouldin"], marker="o", color="#d95f02")
    axes[1].axvline(selected_k, color="black", linestyle="--", alpha=0.65)
    axes[1].set(xlabel="Number of clusters K", ylabel="Davies–Bouldin (lower is better)")
    axes[1].set_title("Cluster compactness")
    axes[1].grid(alpha=0.25)
    figure.suptitle(f"KMeans model selection (selected K={selected_k})")
    figure.tight_layout()
    atomic_figure(path, figure)


def plot_cluster_profiles(
    profiles: pd.DataFrame,
    centers: pd.DataFrame,
    bins: list[int],
    feature_columns: list[str],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(11.5, 5.8))
    colors = plt.get_cmap("tab10")(np.arange(len(centers)))
    train = profiles.loc[profiles["eligible"] & profiles["split"].eq("train")]
    for cluster_id, color in enumerate(colors):
        members = train.loc[train["cluster_id"].eq(cluster_id), feature_columns]
        for values in members.to_numpy():
            axis.plot(bins, values, color=color, alpha=0.07, linewidth=0.8)
        center = centers.loc[centers["cluster_id"].eq(cluster_id), feature_columns].iloc[0]
        name = centers.loc[centers["cluster_id"].eq(cluster_id), "regime_name"].iloc[0]
        axis.plot(
            bins,
            center,
            color=color,
            linewidth=2.8,
            marker="o",
            markersize=3.5,
            label=f"{cluster_id}: {name} (n={len(members)})",
        )
    axis.set_xticks(bins[::2], [f"{value // 60:02d}:{value % 60:02d}" for value in bins[::2]])
    axis.set(xlabel="Time", ylabel="Occupied fraction", ylim=(-0.03, 1.03))
    axis.set_title("Daily parking-load regimes: train profiles and centroids")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    atomic_figure(path, figure)


def plot_pca(profiles: pd.DataFrame, names: list[str], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 6.4))
    colors = plt.get_cmap("tab10")(np.arange(len(names)))
    markers = {"train": "o", "validation": "s", "test": "^"}
    eligible = profiles.loc[profiles["eligible"]]
    for split in SPLIT_ORDER:
        for cluster_id, name in enumerate(names):
            part = eligible.loc[
                eligible["split"].eq(split) & eligible["cluster_id"].eq(cluster_id)
            ]
            if part.empty:
                continue
            axis.scatter(
                part["pca_1"],
                part["pca_2"],
                s=52,
                color=colors[cluster_id],
                marker=markers[split],
                edgecolor="white",
                linewidth=0.5,
                alpha=0.85,
                label=f"{name} / {split}",
            )
    axis.set(xlabel="PCA component 1", ylabel="PCA component 2")
    axis.set_title("Daily load profiles in train-fitted PCA space")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2, loc="best")
    figure.tight_layout()
    atomic_figure(path, figure)


def plot_distributions(profiles: pd.DataFrame, path: Path) -> None:
    camera = normalized_distribution(profiles, "camera")
    weather = normalized_distribution(profiles, "dominant_weather")
    regime_order = (
        profiles.loc[profiles["eligible"], ["cluster_id", "regime_name"]]
        .drop_duplicates()
        .sort_values("cluster_id")["regime_name"]
        .tolist()
    )
    camera = camera.reindex(columns=regime_order, fill_value=0.0)
    weather = weather.reindex(columns=regime_order, fill_value=0.0)
    colors = plt.get_cmap("tab10")(np.arange(len(regime_order)))
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    camera.plot(kind="bar", stacked=True, ax=axes[0], color=colors, width=0.75)
    weather.plot(kind="bar", stacked=True, ax=axes[1], color=colors, width=0.75)
    for axis, title in zip(axes, ("By parking camera", "By dominant weather")):
        axis.set(title=title, xlabel="", ylabel="Share of eligible days", ylim=(0, 1))
        axis.tick_params(axis="x", rotation=0)
        axis.grid(axis="y", alpha=0.2)
    axes[0].get_legend().remove()
    axes[1].legend(title="Regime", fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.suptitle("Post-hoc regime distributions (not clustering inputs)")
    figure.tight_layout()
    atomic_figure(path, figure)


def build_regime_clusters(
    root: Path,
    input_path: Path | None = None,
    profiles_path: Path | None = None,
    model_path: Path | None = None,
    artifacts_dir: Path | None = None,
    start_time: str = "08:00",
    end_time: str = "18:00",
    bin_minutes: int = 30,
    minimum_bin_observations: int = 3,
    minimum_profile_coverage: float = 0.80,
    candidate_k: Iterable[int] = range(2, 7),
    minimum_cluster_days: int = 3,
    stability_repeats: int = 30,
    stability_fraction: float = 0.80,
    seed: int = 42,
) -> dict[str, Any]:
    config = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    input_path = input_path or project_path(root, config["manifests"]["pklot_temporal"])
    profiles_path = profiles_path or project_path(
        root, config["manifests"]["pklot_daily_profiles"]
    )
    model_path = model_path or root / DEFAULT_MODEL
    artifacts_dir = artifacts_dir or root / DEFAULT_ARTIFACTS
    start_minute, end_minute = parse_clock(start_time), parse_clock(end_time)
    if not 0.5 <= stability_fraction < 1.0:
        raise ValueError("stability_fraction must be in [0.5, 1.0)")
    if stability_repeats < 2:
        raise ValueError("stability_repeats must be at least two")
    if minimum_cluster_days < 1:
        raise ValueError("minimum_cluster_days must be positive")
    candidate_k = sorted(set(int(value) for value in candidate_k))
    if not candidate_k:
        raise ValueError("At least one candidate K is required")

    temporal = validate_temporal_input(pd.read_parquet(input_path))
    profiles, bins, raw_columns, count_columns = build_daily_profiles(
        temporal,
        start_minute,
        end_minute,
        bin_minutes,
        minimum_bin_observations,
        minimum_profile_coverage,
    )
    imputation = fit_imputation_statistics(profiles, bins, raw_columns)
    profiles, feature_columns = apply_imputation(profiles, raw_columns, imputation)
    eligible = profiles["eligible"]
    train_mask = eligible & profiles["split"].eq("train")
    train_matrix = profiles.loc[train_mask, feature_columns].to_numpy(dtype="float64")

    k_metrics = selection_metrics(
        train_matrix,
        candidate_k,
        seed,
        stability_repeats,
        stability_fraction,
        minimum_cluster_days,
    )
    selected_k, selection_rule = choose_k(k_metrics)
    final_model = kmeans_model(selected_k, seed).fit(train_matrix)
    old_to_new, ordered_centers = ordered_cluster_mapping(final_model)
    names = regime_names(selected_k)
    centers = center_table(ordered_centers, bins, feature_columns, names)

    profiles["cluster_id"] = pd.Series(pd.NA, index=profiles.index, dtype="Int16")
    profiles["regime_name"] = pd.Series(pd.NA, index=profiles.index, dtype="string")
    profiles["distance_to_centroid"] = np.nan
    profiles["pca_1"] = np.nan
    profiles["pca_2"] = np.nan
    eligible_matrix = profiles.loc[eligible, feature_columns].to_numpy(dtype="float64")
    original_labels = final_model.predict(eligible_matrix)
    ordered_labels = np.array([old_to_new[int(value)] for value in original_labels], dtype=np.int16)
    distances = np.linalg.norm(
        eligible_matrix - final_model.cluster_centers_[original_labels], axis=1
    )
    profiles.loc[eligible, "cluster_id"] = ordered_labels
    profiles.loc[eligible, "regime_name"] = [names[value] for value in ordered_labels]
    profiles.loc[eligible, "distance_to_centroid"] = distances

    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(train_matrix)
    transformed = pca.transform(eligible_matrix)
    profiles.loc[eligible, "pca_1"] = transformed[:, 0]
    profiles.loc[eligible, "pca_2"] = transformed[:, 1]

    profile_values = profiles.loc[eligible, feature_columns].to_numpy(dtype="float64")
    peak_indices = np.argmax(profile_values, axis=1)
    profiles["daily_mean_load"] = np.nan
    profiles["daily_peak_load"] = np.nan
    profiles["daily_peak_time"] = pd.Series(pd.NA, index=profiles.index, dtype="string")
    profiles.loc[eligible, "daily_mean_load"] = profile_values.mean(axis=1)
    profiles.loc[eligible, "daily_peak_load"] = profile_values.max(axis=1)
    profiles.loc[eligible, "daily_peak_time"] = [
        f"{bins[index] // 60:02d}:{bins[index] % 60:02d}" for index in peak_indices
    ]

    if profiles.loc[eligible, "cluster_id"].isna().any():
        raise AssertionError("An eligible profile was not assigned to a cluster")
    if profiles.loc[~eligible, "cluster_id"].notna().any():
        raise AssertionError("An ineligible profile received a cluster")
    train_ids = set(profiles.loc[train_mask, "profile_id"])
    later_ids = set(profiles.loc[eligible & ~profiles["split"].eq("train"), "profile_id"])
    if train_ids & later_ids:
        raise AssertionError("A camera-day leaked across primary splits")

    split_metrics: dict[str, Any] = {}
    for split in SPLIT_ORDER:
        mask = eligible & profiles["split"].eq(split)
        matrix = profiles.loc[mask, feature_columns].to_numpy(dtype="float64")
        if len(matrix) == 0:
            raise ValueError(f"No eligible profiles remain in the {split} split")
        labels = profiles.loc[mask, "cluster_id"].astype(int).to_numpy()
        split_metrics[split] = cluster_metrics(matrix, labels)
        split_metrics[split]["mean_distance_to_centroid"] = float(
            profiles.loc[mask, "distance_to_centroid"].mean()
        )

    eligible_profiles = profiles.loc[eligible].copy()
    train_profiles = profiles.loc[train_mask].copy()
    diagnostic = {
        "train_cluster_camera_nmi": float(
            normalized_mutual_info_score(
                train_profiles["camera"], train_profiles["cluster_id"].astype(str)
            )
        ),
        "all_cluster_camera_nmi": float(
            normalized_mutual_info_score(
                eligible_profiles["camera"], eligible_profiles["cluster_id"].astype(str)
            )
        ),
        "all_cluster_dominant_weather_nmi": float(
            normalized_mutual_info_score(
                eligible_profiles["dominant_weather"],
                eligible_profiles["cluster_id"].astype(str),
            )
        ),
    }

    bundle = {
        "schema_version": 1,
        "task": "PKLot camera-day parking-load regime clustering",
        "input_sha256": sha256(input_path),
        "configuration": {
            "start_time": start_time,
            "end_time": end_time,
            "bin_minutes": bin_minutes,
            "minimum_bin_observations": minimum_bin_observations,
            "minimum_profile_coverage": minimum_profile_coverage,
            "seed": seed,
        },
        "bins_minute_of_day": bins,
        "raw_columns": raw_columns,
        "count_columns": count_columns,
        "feature_columns": feature_columns,
        "imputation": imputation,
        "selected_k": selected_k,
        "selection_rule": selection_rule,
        "kmeans": final_model,
        "original_to_ordered_cluster": old_to_new,
        "ordered_cluster_names": names,
        "ordered_centers": ordered_centers,
        "pca": pca,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    k_metrics_path = artifacts_dir / "k_selection.csv"
    centers_path = artifacts_dir / "cluster_centers.csv"
    assignments_path = artifacts_dir / "daily_clusters.csv"
    metrics_path = artifacts_dir / "metrics.json"
    atomic_parquet(profiles_path, profiles)
    atomic_csv(k_metrics_path, k_metrics)
    atomic_csv(centers_path, centers)
    atomic_csv(assignments_path, assignment_table(profiles))
    atomic_joblib(model_path, bundle)
    plot_k_selection(k_metrics, selected_k, artifacts_dir / "k_selection.png")
    plot_cluster_profiles(
        profiles, centers, bins, feature_columns, artifacts_dir / "cluster_profiles.png"
    )
    plot_pca(profiles, names, artifacts_dir / "pca_clusters.png")
    plot_distributions(profiles, artifacts_dir / "cluster_distributions.png")

    cluster_records = centers[
        [
            "cluster_id",
            "regime_name",
            "mean_load",
            "minimum_load",
            "minimum_time",
            "peak_load",
            "peak_time",
            "amplitude",
        ]
    ].to_dict(orient="records")
    for record in cluster_records:
        cluster_id = record["cluster_id"]
        record["counts_by_split"] = {
            split: int(
                (
                    profiles["eligible"]
                    & profiles["split"].eq(split)
                    & profiles["cluster_id"].eq(cluster_id)
                ).sum()
            )
            for split in SPLIT_ORDER
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_definition": (
            "cluster camera-days by absolute 30-minute occupied-fraction profiles; "
            "camera and weather are interpretation fields, not model inputs"
        ),
        "leakage_policy": {
            "imputation_fit": "historical fallback medians fitted on train only",
            "within_day_interpolation": (
                "up to two internal bins from the same completed daily profile; "
                "valid for offline clustering only and never reused for forecasting"
            ),
            "k_selection": "train only",
            "kmeans_fit": "train only",
            "pca_fit": "train only",
            "validation_and_test": "frozen transform and predict only",
        },
        "configuration": bundle["configuration"]
        | {
            "candidate_k": candidate_k,
            "minimum_cluster_days": minimum_cluster_days,
            "stability_repeats": stability_repeats,
            "stability_fraction": stability_fraction,
        },
        "data": {
            "source_path": str(input_path),
            "source_sha256": sha256(input_path),
            "camera_days_total": int(len(profiles)),
            "eligible_camera_days": int(profiles["eligible"].sum()),
            "excluded_camera_days": int((~profiles["eligible"]).sum()),
            "eligible_by_split": {
                split: int((profiles["eligible"] & profiles["split"].eq(split)).sum())
                for split in SPLIT_ORDER
            },
            "eligible_by_camera": {
                str(key): int(value)
                for key, value in profiles.loc[profiles["eligible"], "camera"]
                .value_counts()
                .sort_index()
                .items()
            },
            "mean_imputed_fraction_eligible": float(
                profiles.loc[profiles["eligible"], "imputed_fraction"].mean()
            ),
            "maximum_imputed_fraction_eligible": float(
                profiles.loc[profiles["eligible"], "imputed_fraction"].max()
            ),
        },
        "model_selection": {
            "selected_k": selected_k,
            "selection_rule": selection_rule,
            "candidates": k_metrics.to_dict(orient="records"),
        },
        "evaluation": {
            "by_split": split_metrics,
            "pca_explained_variance_ratio": [
                float(value) for value in pca.explained_variance_ratio_
            ],
            "diagnostic_association_nmi": diagnostic,
        },
        "clusters": cluster_records,
        "outputs": {
            "profiles": str(profiles_path),
            "profiles_sha256": sha256(profiles_path),
            "model": str(model_path),
            "model_sha256": sha256(model_path),
            "assignments": str(assignments_path),
            "centers": str(centers_path),
            "k_selection": str(k_metrics_path),
            "plots": [
                str(artifacts_dir / name)
                for name in (
                    "k_selection.png",
                    "cluster_profiles.png",
                    "pca_clusters.png",
                    "cluster_distributions.png",
                )
            ],
            "metrics": str(metrics_path),
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    atomic_json(metrics_path, report)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--profiles", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--artifacts-dir", type=Path)
    cli.add_argument("--start-time", default="08:00")
    cli.add_argument("--end-time", default="18:00")
    cli.add_argument("--bin-minutes", type=int, default=30)
    cli.add_argument("--minimum-bin-observations", type=int, default=3)
    cli.add_argument("--minimum-profile-coverage", type=float, default=0.80)
    cli.add_argument("--candidate-k", type=int, nargs="+", default=list(range(2, 7)))
    cli.add_argument("--minimum-cluster-days", type=int, default=3)
    cli.add_argument("--stability-repeats", type=int, default=30)
    cli.add_argument("--stability-fraction", type=float, default=0.80)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    root = args.project_root.resolve()

    def resolve_optional(value: Path | None) -> Path | None:
        if value is None:
            return None
        return value if value.is_absolute() else root / value

    report = build_regime_clusters(
        root=root,
        input_path=resolve_optional(args.input),
        profiles_path=resolve_optional(args.profiles),
        model_path=resolve_optional(args.model),
        artifacts_dir=resolve_optional(args.artifacts_dir),
        start_time=args.start_time,
        end_time=args.end_time,
        bin_minutes=args.bin_minutes,
        minimum_bin_observations=args.minimum_bin_observations,
        minimum_profile_coverage=args.minimum_profile_coverage,
        candidate_k=args.candidate_k,
        minimum_cluster_days=args.minimum_cluster_days,
        stability_repeats=args.stability_repeats,
        stability_fraction=args.stability_fraction,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "selected_k": report["model_selection"]["selected_k"],
                "data": report["data"],
                "evaluation": report["evaluation"]["by_split"],
                "clusters": report["clusters"],
                "outputs": report["outputs"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
