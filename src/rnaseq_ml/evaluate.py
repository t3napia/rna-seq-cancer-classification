"""Refit the frozen RNA-seq baseline and evaluate its recorded test split."""

import argparse
import json
import platform
import shutil
import warnings
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from .baseline import N_SPLITS, _fingerprint, make_baseline
from .data import EXPECTED_CLASSES, load_dataset, load_or_create_split


def _normalized_settings(settings: dict) -> dict:
    """Compare equivalent L2 configuration across scikit-learn versions."""
    classifier = settings["classifier"].copy()
    penalty = classifier.get("penalty", "deprecated")
    ratio = classifier.get("l1_ratio")
    if penalty == "l2" or (penalty == "deprecated" and ratio == 0.0):
        classifier["penalty"] = "l2"
        classifier["l1_ratio"] = 0.0
    return {**settings, "classifier": classifier}


def _matches_holdout_line_endings(path: Path, expected_digest: str) -> bool:
    """Check whether the saved split differs only in LF versus CRLF endings."""
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return expected_digest in {sha256(lf).hexdigest(), sha256(crlf).hexdigest()}


def _verify_baseline(
    run: dict, pipeline: Pipeline, data_dir: Path, split_file: Path
) -> None:
    cv = run["cross_validation"]
    if run["model"] != "l2_logistic_regression" or cv["folds_run"] != N_SPLITS:
        raise ValueError("run.json must record the baseline's complete five-fold development run.")

    current_settings = {name: step.get_params() for name, step in pipeline.steps}
    if _normalized_settings(run["pipeline"]) != _normalized_settings(current_settings):
        raise ValueError("The pipeline settings differ from those recorded in run.json.")

    paths = {
        "features": data_dir / "data.csv",
        "labels": data_dir / "labels.csv",
        "holdout": split_file,
    }
    for key, path in paths.items():
        expected_digest = run["data"][key]["sha256"]
        actual_digest = _fingerprint(path)["sha256"]
        if actual_digest == expected_digest:
            continue
        if key == "holdout" and _matches_holdout_line_endings(path, expected_digest):
            continue
        raise ValueError(
            f"{path} differs from the {key} file recorded in run.json. "
            f"Expected SHA-256 {expected_digest}, got {actual_digest}. "
            "Use the same data directory and split manifest as the baseline run."
        )


def _score_holdout(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    development_ids: pd.Index,
    test_ids: pd.Index,
) -> tuple[dict, pd.DataFrame]:
    classes = sorted(EXPECTED_CLASSES)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(features.loc[development_ids], target.loc[development_ids])
    fit_seconds = perf_counter() - start
    for item in caught:
        warnings.warn(str(item.message), item.category, stacklevel=2)

    actual = target.loc[test_ids]
    predicted = pipeline.predict(features.loc[test_ids])
    report = classification_report(
        actual, predicted, labels=classes, output_dict=True, zero_division=0
    )
    metrics = {
        "development_samples": len(development_ids),
        "test_samples": len(test_ids),
        "test_errors": int((actual != predicted).sum()),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in classes
        },
        "features_retained": int(pipeline.named_steps["variance"].get_support().sum()),
        "fit_seconds": fit_seconds,
        "converged": not any(issubclass(item.category, ConvergenceWarning) for item in caught),
    }
    matrix = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=classes),
        index=pd.Index(classes, name="actual"),
        columns=pd.Index(classes, name="predicted"),
    )
    return metrics, matrix


def _write_evaluation(output_dir: Path, metrics: dict, matrix: pd.DataFrame) -> None:
    """Publish both completed holdout artifacts as one directory."""
    staging_dir = Path(mkdtemp(prefix=".holdout-", dir=output_dir.parent))
    try:
        (staging_dir / "test_metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        matrix.to_csv(staging_dir / "confusion_matrix.csv")
        staging_dir.rename(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/holdout.csv"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/baseline"))
    args = parser.parse_args()

    output_dir = args.run_dir / "holdout"
    if output_dir.exists():
        parser.error(f"{output_dir} already contains the recorded holdout evaluation.")

    run_path = args.run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    pipeline = make_baseline()
    _verify_baseline(run, pipeline, args.data_dir, args.split_file)

    features, target = load_dataset(args.data_dir)
    development_ids, test_ids = load_or_create_split(target, args.split_file)
    if (len(development_ids), len(test_ids)) != (
        run["data"]["development_samples"],
        run["data"]["holdout_samples"],
    ):
        raise ValueError("The split counts differ from those recorded in run.json.")

    metrics, matrix = _score_holdout(pipeline, features, target, development_ids, test_ids)
    metrics["baseline_run"] = _fingerprint(run_path)
    metrics["versions"] = {
        "python": platform.python_version(),
        **{package: version(package) for package in ("numpy", "pandas", "scipy", "scikit-learn")},
    }
    _write_evaluation(output_dir, metrics, matrix)

    print(f"Test macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print(f"Test errors: {metrics['test_errors']} / {metrics['test_samples']}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
