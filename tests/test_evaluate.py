import pytest

from rnaseq_ml.baseline import N_SPLITS, _fingerprint, make_baseline
from rnaseq_ml.evaluate import _verify_baseline


@pytest.mark.parametrize(
    "recorded_ending,current_ending", [(b"\n", b"\r\n"), (b"\r\n", b"\n")]
)
def test_holdout_verification_accepts_line_endings_but_rejects_changes(
    tmp_path, recorded_ending, current_ending
):
    features = tmp_path / "data.csv"
    labels = tmp_path / "labels.csv"
    holdout = tmp_path / "holdout.csv"
    features.write_bytes(b"sample_id,gene_0\nsample_0,1\nsample_1,2\n")
    labels.write_bytes(b"sample_id,Class\nsample_0,BRCA\nsample_1,COAD\n")
    split = b"sample_id,partition\nsample_0,development\nsample_1,test\n"
    holdout.write_bytes(split.replace(b"\n", recorded_ending))

    pipeline = make_baseline()
    run = {
        "model": "l2_logistic_regression",
        "pipeline": {name: step.get_params() for name, step in pipeline.steps},
        "cross_validation": {"folds_run": N_SPLITS},
        "data": {
            "features": _fingerprint(features),
            "labels": _fingerprint(labels),
            "holdout": _fingerprint(holdout),
        },
    }

    holdout.write_bytes(split.replace(b"\n", current_ending))
    _verify_baseline(run, pipeline, tmp_path, holdout)

    changed = b"sample_id,partition\nsample_0,test\nsample_1,development\n"
    holdout.write_bytes(changed.replace(b"\n", current_ending))
    with pytest.raises(ValueError, match=r"holdout\.csv differs"):
        _verify_baseline(run, pipeline, tmp_path, holdout)

    holdout.write_bytes(split.replace(b"\n", current_ending))
    features.write_bytes(features.read_bytes().replace(b"sample_1,2", b"sample_1,3"))
    with pytest.raises(ValueError, match=r"data\.csv differs"):
        _verify_baseline(run, pipeline, tmp_path, holdout)
