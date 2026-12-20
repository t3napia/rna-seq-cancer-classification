"""Load the UCI RNA-seq tables and preserve the development/test holdout."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


EXPECTED_CLASSES = {"BRCA", "COAD", "KIRC", "LUAD", "PRAD"}
TEST_SIZE = 0.20
RANDOM_STATE = 42


def _read_sample_table(path: Path) -> pd.DataFrame:
    """Use the first CSV column as the sample ID, keeping IDs as strings."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if len(header) < 2:
        raise ValueError(f"{path} must have a sample ID column and at least one data column.")

    id_column = header[0] or "Unnamed: 0"
    column_names = [id_column, *header[1:]]
    if any(not name.strip() for name in column_names) or len(set(column_names)) != len(column_names):
        raise ValueError(f"{path} has blank or duplicate column names.")

    table = pd.read_csv(path, dtype={id_column: "string"}).set_index(id_column)
    if table.index.isna().any() or (table.index.str.strip() == "").any():
        raise ValueError(f"{path} contains missing or blank sample IDs.")
    if not table.index.is_unique:
        raise ValueError(f"{path} contains duplicate sample IDs.")
    return table.rename_axis("sample_id")


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Return finite numeric features and cancer labels aligned by sample ID."""
    data_dir = Path(data_dir)
    features = _read_sample_table(data_dir / "data.csv")
    labels = _read_sample_table(data_dir / "labels.csv")
    if "Class" not in labels:
        raise ValueError("labels.csv must contain a 'Class' column.")

    missing = features.index.difference(labels.index)
    extra = labels.index.difference(features.index)
    if len(missing) or len(extra):
        raise ValueError(
            f"Sample IDs differ: {len(missing)} expression rows without labels "
            f"and {len(extra)} label rows without expression data."
        )

    target = labels["Class"].astype("string").reindex(features.index).rename("cancer_type")
    if target.isna().any() or set(target.unique()) != EXPECTED_CLASSES:
        raise ValueError("labels.csv must contain the five cancer classes and no missing labels.")
    if features.select_dtypes(include="number").shape[1] != features.shape[1]:
        raise ValueError("data.csv contains non-numeric expression features.")
    if not np.isfinite(features.to_numpy(copy=False)).all():
        raise ValueError("data.csv contains missing or infinite expression values.")

    return features, target


def _create_split_file(target: pd.Series, split_file: Path) -> None:
    development_ids, test_ids = train_test_split(
        target.index, test_size=TEST_SIZE, stratify=target, random_state=RANDOM_STATE
    )
    manifest = pd.DataFrame(
        {
            "sample_id": development_ids.append(test_ids),
            "partition": ["development"] * len(development_ids) + ["test"] * len(test_ids),
        }
    )

    split_file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=split_file.parent, delete=False
    ) as stream:
        temporary_path = Path(stream.name)
    try:
        manifest.to_csv(temporary_path, index=False, lineterminator="\n")
        # Publish the complete CSV without replacing a split created by another process.
        try:
            os.link(temporary_path, split_file)
        except FileExistsError:
            pass
    finally:
        temporary_path.unlink()


def load_or_create_split(
    target: pd.Series, split_file: str | Path
) -> tuple[pd.Index, pd.Index]:
    """Return ordered development and test sample IDs from a reusable manifest."""
    if not target.index.is_unique or target.index.hasnans:
        raise ValueError("The target must have unique, non-missing sample IDs.")
    split_file = Path(split_file)
    if not split_file.exists():
        _create_split_file(target, split_file)

    manifest = pd.read_csv(split_file, dtype="string")
    if set(manifest.columns) != {"sample_id", "partition"}:
        raise ValueError(f"{split_file} must have sample_id and partition columns.")
    if manifest["sample_id"].isna().any() or manifest["sample_id"].duplicated().any():
        raise ValueError(f"{split_file} contains missing or duplicate sample IDs.")
    if set(manifest["partition"]) != {"development", "test"}:
        raise ValueError(f"{split_file} must have development and test assignments.")

    manifest = manifest.set_index("sample_id")
    if len(manifest) != len(target) or len(target.index.difference(manifest.index)):
        raise ValueError(f"{split_file} does not cover the same sample IDs as the dataset.")

    development_ids = manifest.index[manifest["partition"] == "development"]
    test_ids = manifest.index[manifest["partition"] == "test"]
    return development_ids, test_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/holdout.csv"))
    args = parser.parse_args()

    features, target = load_dataset(args.data_dir)
    development_ids, test_ids = load_or_create_split(target, args.split_file)
    print(f"Dataset: {features.shape[0]:,} samples × {features.shape[1]:,} features")
    print(f"Development: {len(development_ids):,} samples | Test: {len(test_ids):,} samples")
    print(f"Split manifest: {args.split_file}")


if __name__ == "__main__":
    main()
