# RNA-seq Cancer Type Classification

I built a reproducible baseline for classifying five tumor types from RNA expression measurements. The project covers exploratory analysis, data validation, development cross-validation, and evaluation on a fixed test split.

The [project report](report.md) explains the dataset, model, and results for readers new to machine learning.

## Results

| Evaluation | Result |
|---|---:|
| Development macro-F1, five-fold mean | 0.9954 |
| Development macro-F1, fold standard deviation | 0.0073 |
| Held-out macro-F1 | 0.9749 |
| Held-out accuracy | 98.14% (158 of 161 samples) |

The baseline is L2-regularized logistic regression. I fit constant-feature filtering and standardization within each training fold. I used the 640 development samples to fit the final pipeline and the 161 reserved samples to score it. These results describe the five tumor types in this benchmark cohort.

See the [development scores](results/baseline/cv_results.csv), [run settings](results/baseline/run.json), [per-class test metrics](results/baseline/holdout/test_metrics.json), and [confusion matrix](results/baseline/holdout/confusion_matrix.csv).

## Repository guide

| Location | Role |
|---|---|
| [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) | Data checks, class balance, expression plots, and PCA |
| [src/rnaseq_ml/](src/rnaseq_ml/) | Data loading, baseline training, and final evaluation |
| [data/splits/holdout.csv](data/splits/holdout.csv) | The exact development and test sample assignments |
| [results/baseline/](results/baseline/) | Reference results from the completed run |
| [tests/](tests/) | Regression tests for sample alignment and fold-local preprocessing |

## Install and reproduce

Use Python 3.11 or newer. From the repository root, install the package and testing dependencies in your virtual environment.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Download the archive for [UCI dataset 401](https://archive.ics.uci.edu/dataset/401/gene). Extract the ZIP and then the `TCGA-PANCAN-HiSeq-801x20531.tar.gz` archive inside it. Put `data.csv` and `labels.csv` in `data/raw/`. The project includes the saved split, so the data loader can reuse the same 640 development and 161 test samples.

```bash
python -m rnaseq_ml.data
python -m rnaseq_ml.baseline
python -m rnaseq_ml.evaluate
```

A fresh run writes to `outputs/baseline/`. To keep another run beside it, use a new directory with `baseline --output-dir` and pass that directory to `evaluate --run-dir`. The reference run records the software versions and fingerprints of the input files.

If evaluation reports a fingerprint mismatch, check the CSV named in the final error line. The expression and label files must match the baseline inputs byte for byte. The split check accepts Windows or Unix line endings while preserving sample IDs, row order, and partition assignments.

To open the exploratory notebook, install the optional notebook dependencies and launch Jupyter.

```bash
python -m pip install -e ".[eda]"
jupyter lab notebooks/01_eda.ipynb
```

## Dataset credit

Samuele Fiorini (2016), *Gene Expression Cancer RNA-Seq*, UCI Machine Learning Repository. [DOI 10.24432/C5R88H](https://doi.org/10.24432/C5R88H) · [CC BY 4.0 dataset license](https://creativecommons.org/licenses/by/4.0/).
