"""Run development-only cross-validation for the RNA-seq logistic regression baseline."""

import argparse
import json
import platform
import shutil
import warnings
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import RANDOM_STATE, load_dataset, load_or_create_split


N_SPLITS = 5


def make_baseline() -> Pipeline:
    """Create the fixed L2 baseline and its training-only preprocessing."""
    return Pipeline(
        [
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
        ]
    )


def cross_validate_baseline(
    features: pd.DataFrame, target: pd.Series, *, one_fold: bool = False
) -> pd.DataFrame:
    """Fit fresh pipelines across the development folds and score macro-F1."""
    if not features.index.equals(target.index):
        raise ValueError("Development features and labels must have the same ordered sample IDs.")
    if target.empty or target.value_counts().min() < N_SPLITS:
        raise ValueError(f"Every development class needs at least {N_SPLITS} samples.")

    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = islice(splitter.split(features, target), 1 if one_fold else N_SPLITS)
    results = []
    for fold, (train_idx, validation_idx) in enumerate(folds, start=1):
        model = make_baseline()
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(features.iloc[train_idx], target.iloc[train_idx])
        fit_seconds = perf_counter() - start

        convergence_warnings = [item for item in caught if issubclass(item.category, ConvergenceWarning)]
        for item in caught:
            warnings.warn(f"Fold {fold}: {item.message}", item.category, stacklevel=2)

        predictions = model.predict(features.iloc[validation_idx])
        macro_f1 = f1_score(
            target.iloc[validation_idx], predictions, average="macro", zero_division=0
        )
        results.append(
            {
                "fold": fold,
                "train_samples": len(train_idx),
                "validation_samples": len(validation_idx),
                "features_retained": int(model.named_steps["variance"].get_support().sum()),
                "macro_f1": float(macro_f1),
                "fit_seconds": fit_seconds,
                "converged": not convergence_warnings,
            }
        )
    return pd.DataFrame(results)


def _fingerprint(path: Path) -> dict[str, str]:
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": checksum}


def _write_run(output_dir: Path, scores: pd.DataFrame, run: dict) -> None:
    """Publish both completed files together in a fresh output directory."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(mkdtemp(prefix=".baseline-", dir=output_dir.parent))
    try:
        scores.to_csv(staging_dir / "cv_results.csv", index=False)
        (staging_dir / "run.json").write_text(
            json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging_dir.rename(output_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/holdout.csv"))
    parser.add_argument("--output-dir", type=Path, help="New directory for metrics and run metadata.")
    parser.add_argument("--one-fold", action="store_true", help="Run the first fold as a smoke check.")
    args = parser.parse_args()

    default_dir = "outputs/baseline_smoke" if args.one_fold else "outputs/baseline"
    output_dir = args.output_dir or Path(default_dir)
    if output_dir.exists():
        parser.error(f"{output_dir} already exists. Choose a new --output-dir for this run.")

    features, target = load_dataset(args.data_dir)
    development_ids, test_ids = load_or_create_split(target, args.split_file)
    scores = cross_validate_baseline(
        features.loc[development_ids], target.loc[development_ids], one_fold=args.one_fold
    )
    macro_f1_mean = float(scores["macro_f1"].mean())
    macro_f1_std = float(scores["macro_f1"].std(ddof=1)) if len(scores) > 1 else None
    pipeline = make_baseline()
    run = {
        "model": "l2_logistic_regression",
        "pipeline": {name: step.get_params() for name, step in pipeline.steps},
        "data": {
            "features": _fingerprint(args.data_dir / "data.csv"),
            "labels": _fingerprint(args.data_dir / "labels.csv"),
            "holdout": _fingerprint(args.split_file),
            "development_samples": len(development_ids),
            "holdout_samples": len(test_ids),
        },
        "cross_validation": {
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "folds_run": len(scores),
            "metric": "macro_f1",
            "macro_f1_mean": macro_f1_mean,
            "macro_f1_std": macro_f1_std,
            "all_folds_converged": bool(scores["converged"].all()),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    _write_run(output_dir, scores, run)

    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Mean development macro-F1: {macro_f1_mean:.4f}")
    if macro_f1_std is not None:
        print(f"Fold standard deviation: {macro_f1_std:.4f}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
