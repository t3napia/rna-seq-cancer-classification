import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from rnaseq_ml import baseline
from rnaseq_ml.data import RANDOM_STATE


def test_cross_validation_fits_preprocessing_on_training_rows(monkeypatch):
    target = pd.Series(["BRCA", "COAD", "KIRC", "LUAD", "PRAD"] * 10)
    features = pd.DataFrame(
        {"signal": np.arange(len(target), dtype=float), "validation_only": 0.0}
    )
    splitter = StratifiedKFold(
        n_splits=baseline.N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    train_rows, validation_rows = next(splitter.split(features, target))
    features.loc[validation_rows[0], "validation_only"] = 1.0
    assert features["validation_only"].nunique() == 2

    pipeline = baseline.make_baseline()
    monkeypatch.setattr(baseline, "make_baseline", lambda: pipeline)
    results = baseline.cross_validate_baseline(features, target, one_fold=True)

    assert len(results) == 1
    assert results.loc[0, "features_retained"] == 1
    assert results.loc[0, "validation_samples"] == len(validation_rows)
    np.testing.assert_allclose(
        pipeline.named_steps["scale"].mean_, [features.loc[train_rows, "signal"].mean()]
    )
