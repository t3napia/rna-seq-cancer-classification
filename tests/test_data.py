import pandas as pd

from rnaseq_ml.data import load_dataset


def test_load_dataset_aligns_reordered_labels_by_sample_id(tmp_path):
    features = pd.DataFrame(
        {"gene_0": [0.0, 0.2, 1.0, 3.0, 5.0]},
        index=["001", "002", "003", "004", "005"],
    )
    labels = pd.Series(
        ["BRCA", "COAD", "KIRC", "LUAD", "PRAD"],
        index=features.index,
        name="Class",
    )
    features.to_csv(tmp_path / "data.csv")
    labels.iloc[::-1].to_csv(tmp_path / "labels.csv")

    loaded_features, loaded_labels = load_dataset(tmp_path)

    assert loaded_features.index.tolist() == features.index.tolist()
    assert loaded_labels.index.equals(loaded_features.index)
    assert loaded_labels.tolist() == labels.tolist()
    assert loaded_features.columns.tolist() == ["gene_0"]
