"""Train and evaluate the activity classifier (Phase 7).

Steps:
  1. Load every recording (CSV) from a folder.
  2. Cut each recording into windows and compute window features.
  3. Split by PARTICIPANT: test people never appear in training.
  4. Train a Random Forest and an SVM, compare them on the test set.
  5. Save the best model together with its settings, plus reports and plots.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from shr.activity.dataset import build_window_dataset, load_recordings
from shr.pose.features import FEATURE_VERSION, WINDOW_FEATURE_NAMES

log = logging.getLogger(__name__)

MODEL_CHOICES = ("random_forest", "svm")


def make_candidates(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                           random_state=seed, n_jobs=-1)),
        ]),
        # The SVM is wrapped in a calibrator so it gives probabilities (used for "uncertain").
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=seed),
                cv=3, ensemble=False)),
        ]),
    }


def choose_split(y: np.ndarray, groups: np.ndarray, test_size: float, seed: int, tries: int = 50):
    """Group split that, if possible, puts every activity in both the training and the test set."""
    all_labels = set(y.tolist())
    fallback = None
    for k in range(tries):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + k)
        tr, te = next(gss.split(np.zeros(len(y)), y, groups))
        if fallback is None:
            fallback = (tr, te)
        if set(y[tr].tolist()) == all_labels and set(y[te].tolist()) == all_labels:
            return tr, te
    log.warning("Could not find a split with every activity in the test set. Collect data from more participants.")
    return fallback


def train_activity_model(data_dir: str | Path, out_path: str | Path, *, window_size: int = 20, stride: int = 5,
                         sample_rate_hz: float = 10.0, min_visibility: float = 0.5, max_missing_ratio: float = 0.3,
                         test_size: float = 0.25, seed: int = 42, refit_all: bool = False,
                         reports_dir: str | Path | None = None,
                         models: tuple[str, ...] = MODEL_CHOICES) -> dict:
    data_dir, out_path = Path(data_dir), Path(out_path)
    recordings = load_recordings(data_dir)
    if not recordings:
        raise FileNotFoundError(f"No recordings (*.csv) found in {data_dir}. "
                                "Record some with: python scripts/collect_activity_data.py --participant P01")
    ds = build_window_dataset(recordings, window_size, stride, sample_rate_hz, min_visibility, max_missing_ratio)
    if len(ds.X) < 10:
        raise ValueError(f"Only {len(ds.X)} usable windows. Record longer clips (at least 5 seconds each).")
    labels = sorted(set(ds.y.tolist()))
    if len(labels) < 2:
        raise ValueError("At least two different activities are needed to train a classifier.")

    groups, split_by = ds.groups, "participant"
    if len(set(groups.tolist())) < 2:
        log.warning("Only one participant found: splitting by recording. Test scores will be too optimistic.")
        groups, split_by = ds.recording_ids.astype(str), "recording"
    tr, te = choose_split(ds.y, groups, test_size, seed)

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    candidates = make_candidates(seed)
    for name in models:
        pipe = candidates[name]
        pipe.fit(ds.X[tr], ds.y[tr])
        pred = pipe.predict(ds.X[te])
        results[name] = {
            "accuracy": float(accuracy_score(ds.y[te], pred)),
            "macro_f1": float(f1_score(ds.y[te], pred, average="macro", zero_division=0)),
            "report": classification_report(ds.y[te], pred, labels=labels, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(ds.y[te], pred, labels=labels).tolist(),
        }
        fitted[name] = pipe
        log.info("%s: accuracy %.3f, macro F1 %.3f", name, results[name]["accuracy"], results[name]["macro_f1"])

    best = max(results, key=lambda n: results[n]["macro_f1"])
    final = make_candidates(seed)[best].fit(ds.X, ds.y) if refit_all else fitted[best]

    participants = sorted(set(ds.groups.tolist()))
    summary = {
        "best_model": best,
        "results": {n: {k: v for k, v in r.items() if k != "report"} for n, r in results.items()},
        "labels": labels,
        "n_recordings": len(recordings),
        "n_windows": int(len(ds.X)),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "skipped_windows": int(ds.skipped),
        "split_by": split_by,
        "participants": participants,
        "test_groups": sorted(set(groups[te].tolist())),
        "refit_all": refit_all,
        "out_path": str(out_path),
    }
    bundle = {
        "type": "sklearn",
        "pipeline": final,
        "model_name": best,
        "feature_version": FEATURE_VERSION,
        "feature_names": WINDOW_FEATURE_NAMES,
        "window_size": window_size,
        "stride": stride,
        "sample_rate_hz": sample_rate_hz,
        "min_visibility": min_visibility,
        "max_missing_ratio": max_missing_ratio,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": summary["results"][best],
        "split_by": split_by,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    log.info("Saved %s model to %s", best, out_path)

    if reports_dir is not None:
        _write_reports(Path(reports_dir), results, labels, fitted, summary)
    return summary


def _write_reports(folder: Path, results: dict, labels: list[str], fitted: dict, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "activity_report.json").write_text(
        json.dumps({"summary": summary, "detailed": results}, indent=2, default=str), encoding="utf-8")

    for name, res in results.items():
        cm = np.array(res["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{name} - macro F1 {res['macro_f1']:.2f}")
        fig.tight_layout()
        fig.savefig(folder / f"confusion_matrix_{name}.png", dpi=120)
        plt.close(fig)

    rf = fitted.get("random_forest")
    if rf is not None:
        imp = rf.named_steps["clf"].feature_importances_
        order = np.argsort(imp)[::-1][:20]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh([WINDOW_FEATURE_NAMES[i] for i in order][::-1], imp[order][::-1], color="#0b7a75")
        ax.set_title("Top 20 features (Random Forest)")
        fig.tight_layout()
        fig.savefig(folder / "feature_importance.png", dpi=120)
        plt.close(fig)
