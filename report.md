# Classifying five tumor types from RNA sequencing data

I investigated whether the pattern of gene activity in a tumor sample could identify which of five tumor types it belonged to. I checked the data, explored patterns in a Jupyter notebook, and then built a classifier in Python. On the final test, it assigned **158 of 161 samples** to the correct category, giving **98.14% accuracy** and a **macro-F1 score of 0.9749**. These results describe performance on a reserved portion of one public dataset.

## What the data represent

RNA sequencing, or RNA-seq, measures RNA in a sample. The amount of RNA associated with a gene gives an indication of how active that gene was in the sampled tissue. I used a public dataset of **801 tumor samples**, each described by **20,531 gene-expression measurements**. Each row represents a sample, each column represents a measurement, and each sample comes with a known tumor type. The measurements were already processed when I obtained them. [Fiorini (2016), UCI Gene Expression Cancer RNA-Seq](https://doi.org/10.24432/C5R88H)

The five categories have different numbers of examples. I kept roughly one fifth of each category for the final test. The category names below follow the [NCI TCGA study abbreviations](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tcga-study-abbreviations).

| Code | Tumor type | Total samples | Development | Final test |
|---|---|---:|---:|---:|
| BRCA | Breast invasive carcinoma | 300 | 240 | 60 |
| COAD | Colon adenocarcinoma | 78 | 62 | 16 |
| KIRC | Kidney renal clear cell carcinoma | 146 | 116 | 30 |
| LUAD | Lung adenocarcinoma | 141 | 113 | 28 |
| PRAD | Prostate adenocarcinoma | 136 | 109 | 27 |
| **Total** | | **801** | **640** | **161** |

## How I checked and explored the data

The expression measurements and tumor labels came in two separate files. I matched the rows by sample ID so that each profile was paired with its own label. The sample ID stayed outside the set of measurements supplied to the model.

In Python, I read sample IDs as strings, checked that IDs were unique and present in both files, and reordered the label table to the order of the expression matrix. Matching IDs protects against silent mislabeling if someone sorts one CSV independently. Reading IDs as strings also preserves identifiers such as `001`. I validated the five expected class labels and checked that every input measurement was numeric and finite. Since the dataset passed those checks, I used the supplied values directly without imputing missing data or applying a second expression normalization.

I found **zero missing or infinite measurements and zero duplicate expression rows**. I also found **267 measurements that had the same value in every sample**. A measurement that never changes gives the model no way to distinguish one sample from another. I kept all samples and used a filter in the modeling pipeline to drop constant columns based on the training data available at each fit.

I wanted to see whether samples with the same label tended to group together. I used **principal component analysis (PCA)**, which summarizes many measurements into a few combined measurements. I plotted the first two, which captured **19.3%** of the variation after bringing each gene measurement to a comparable scale. Kidney tumor samples formed the clearest group in that view, and several other groups overlapped. I used the plot to describe the full dataset.

I also ranked measurements by how much they varied **between** tumor types relative to **within** each type. Because this comparison uses the known labels, I ran it on the development samples. The resulting heatmap showed patterns associated with the tumor categories. The dataset uses anonymized column names such as `gene_9175`, so I treated those patterns as statistical associations. Both the PCA and the feature ranking were exploratory. The prediction pipeline started from the original expression columns.

### What each exploratory analysis was for

| Decision | Setting and reason |
|---|---|
| Summarize expression by gene and by sample | I inspected gene means, variances, and zero fractions to understand the spread and sparsity of the inputs. I also checked each sample's mean and standard deviation across genes to look for broad shifts among tumor types. |
| Inspect near-constant features | I counted **564 columns** at or below an exploratory variance threshold of `0.01`, including the 267 exact constants. I kept the modeling threshold at zero because a small positive variance can still contain useful signal. |
| Standardize before PCA | Centering and scaling each gene puts patterns on more comparable scales. I used two components so I could plot the samples on a plane, with `PCA(n_components=2, svd_solver="randomized", random_state=42)` to estimate the leading directions without computing the full decomposition. [PCA documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.PCA.html) |
| Rank and visualize selected features | I applied a one-way ANOVA F-score separately to each nonconstant development feature. The score compares variation between class means with variation among samples within classes. I displayed the top 30 features in the heatmap so class-level patterns could be inspected directly. |

I kept both explorations out of the predictive pipeline. The two PCA axes capture a limited share of variation, and the ANOVA ranking evaluates one feature at a time. Using all nonconstant features in the baseline establishes a reference before testing any dimension reduction or supervised feature selection. A follow-up using either method would fit it inside each training fold.

## How I trained and tested the model

The **640 development samples** were available for building and checking the model. The **161 test samples** were reserved for scoring the fixed model after development. I saved the split by sample ID so it can be reused even if the rows are later reordered. Some early charts summarized all 801 samples. I kept the final test samples out of model fitting, the development folds, and the label-based feature ranking.

I used `train_test_split(test_size=0.20, stratify=y, random_state=42)`. Stratification keeps the test share near 20% within each class, including COAD, the smallest group. The seed reproduces the initial assignment on the same input order. The saved ID file is the record of which samples belong to each group. This split measures performance on held-out samples from the same cohort.

I started with **logistic regression**, a model that learns to give each tumor category a score based on a weighted combination of the measurements. It predicts the category with the highest score. There are far more measurements than samples in this dataset, so a model can learn patterns that happen to work for the examples it has already seen. I used **L2 regularization**, which discourages the model from assigning very large weights to individual measurements.

The modeling pipeline combined three steps that I repeated at each fit.

1. **Remove constant measurements.** I identify which columns stay constant using the current training samples.
2. **Bring measurements to a comparable scale.** I learn how to center and scale each remaining measurement from those same training samples.
3. **Fit the classifier.** I learn the category weights from the transformed training data.

To check performance during development, I divided the 640 samples into five groups. On each round, I trained on **512 samples** from four groups and checked predictions on **128 samples** in the fifth. I repeated this until every group had served once as the check. This is called **five-fold cross-validation**. I rebuilt the three-step pipeline in every round, so the samples being scored could not influence either preprocessing or training for that round.

### How the pipeline works

I used `VarianceThreshold(threshold=0.0)` because a column that is constant within the training partition supplies no information for that fit. The filter is relearned on each partition, so the number of retained genes can change from fold to fold. For the remaining columns, `StandardScaler` transforms expression value $x_{ij}$ for sample $i$ and gene $j$ as follows.

$$
z_{ij}=rac{x_{ij}-\mu_j}{\sigma_j}
$$

Here $\mu_j$ and $\sigma_j$ are the mean and standard deviation estimated from the current training partition. I apply those same values to the validation or test samples. Scaling matters because the model penalizes the size of its weights. If expression columns have very different scales, a given weight can have very different effects across genes. [StandardScaler documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.StandardScaler.html)

The classifier uses **multinomial logistic regression** to consider all five tumor types together. For a standardized sample vector $z$, it computes one score $s_k$ for each class $k$, then converts the five scores into probabilities using **softmax**.

$$
s_k=w_k^\top z+b_k,\qquad
P(y=k\mid z)=\frac{e^{s_k}}{\sum_{j=1}^{5}e^{s_j}}.
$$

Each $w_k$ contains the expression weights for one class, and $b_k$ is its intercept. Training minimizes the negative log-probability assigned to the correct labels plus an L2 penalty proportional to $\sum_{k=1}^{5}\lVert w_k\rVert_2^2$. The penalty makes very large weights costly. That is useful here because each fold trains on 512 samples with roughly 20,000 retained features. The linear model gives me a useful starting point for measuring how far the expression data can take a simple classifier. [Multinomial logistic regression reference](https://scikit-learn.org/1.8/modules/linear_model.html#multinomial-case)

| Setting | Why I used it |
|---|---|
| `C=1.0` and L2 regularization | I fixed a single reference setting without a hyperparameter search. L2 allows the prediction to draw on many genes while keeping individual weights small. Smaller values of `C` would apply stronger regularization. |
| `solver="lbfgs"`, `max_iter=1000` | L-BFGS supports the multinomial L2 objective and approximates curvature using limited memory. The iteration cap gives it room to converge on the standardized inputs. |
| Default class weights | I fit the reference model with equal weight per sample and used macro-F1 and per-class results to check whether the smaller classes performed well. |
| `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Five folds give each development sample one turn in validation. Stratification preserves class representation, and seeded shuffling makes the assignments repeatable without following CSV order. |
| One final refit on all 640 development samples | After cross-validation I kept the configuration fixed and fit it again using all available development data before making the final test predictions. |

The reported baseline used scikit-learn **1.8.0**, where `l1_ratio=0.0` sets the L2 penalty. [LogisticRegression settings](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html)

## How to read the results

**Accuracy** is the fraction of all samples classified correctly. I also report **macro-F1**, which gives equal weight to all five categories, including the ones with fewer samples. **Precision** measures how often the model is right when it predicts a category. **Recall** measures how many samples it finds out of all the samples that really belong to that category. F1 combines precision and recall into one score, and macro-F1 averages the five category-level scores. A score of 1 is the highest possible.

More precisely, if $P_k$ and $R_k$ are precision and recall for class $k$, its F1 score is their harmonic mean. Macro-F1 then averages the five values. This makes a low score in a smaller class count as much as a low score in the largest class. [F1 scoring reference](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.f1_score.html)

$$
F1_k=\frac{2P_kR_k}{P_k+R_k},\qquad
\mathrm{Macro\text{-}F1}=\frac{1}{5}\sum_{k=1}^{5}F1_k.
$$

| Evaluation | Result |
|---|---|
| Development cross-validation | Mean macro-F1 **0.9954** across five folds |
| Variation across development folds | Standard deviation **0.0073** |
| Final test | Macro-F1 **0.9749** |
| Final test | Accuracy **98.14%**, or **158 correct predictions out of 161** |

### Development folds

| Fold | Features retained | Validation macro-F1 |
|---|---:|---:|
| 1 | 20,244 | 1.0000 |
| 2 | 20,248 | 0.9936 |
| 3 | 20,242 | 0.9833 |
| 4 | 20,246 | 1.0000 |
| 5 | 20,248 | 1.0000 |

All five fits completed without a convergence warning. I report the sample standard deviation of the five scores to describe their spread across development folds. These folds share training samples, so that spread describes this cross-validation run.

### Held-out test

The final fit completed without a convergence warning and retained **20,254 features**. The three errors were **one colon tumor predicted as lung, one lung tumor predicted as breast, and one lung tumor predicted as colon**. I keep the confusion matrix alongside the scores because it shows which pairs of classes account for the errors.

| Tumor type | Correct / total on the final test | Recall | F1 |
|---|---:|---:|---:|
| BRCA | 60 / 60 | 100.00% | 0.9917 |
| COAD | 15 / 16 | 93.75% | 0.9375 |
| KIRC | 30 / 30 | 100.00% | 1.0000 |
| LUAD | 26 / 28 | 92.86% | 0.9455 |
| PRAD | 27 / 27 | 100.00% | 1.0000 |

For example, the model found **26 of the 28** lung tumors, which gives a recall of **92.86%**. It predicted LUAD for **27 samples**, of which **26** were lung tumors, which gives a precision of **96.30%**. The count of 27 includes the colon tumor that was assigned to LUAD.

## What I can conclude

Gene-expression measurements contained enough information for a simple classifier to distinguish most of the samples in this dataset. The tumor types come from different organs, and differences between tissues may contribute to the clear separation. The experiment leaves open how well the method transfers to samples from another hospital, study, or sequencing process. Some categories also have small test groups. In COAD, a single error changes recall by **6.25 percentage points**. I would use an independent cohort to test whether these patterns carry over.

The available files identify samples and tumor types. The split is therefore sample-level, and study-site or sequencing-batch generalization remains unmeasured. To test transfer, I would first map the anonymized columns to gene identifiers that are shared with an external cohort, then evaluate the fixed pipeline on compatible expression measurements.

## Project files and reproduction

I kept the exploratory analysis in Jupyter and the repeatable data and modeling steps in Python. The saved split and run records preserve which samples went into each stage and which software settings produced the results.

The evaluation script compares SHA-256 fingerprints of the expression, label, and split files with those from the development run. A fingerprint changes when the file contents change. This check is useful because two files with the same name can contain different samples or assignments. The release includes two regression tests that exercise the most consequential data-handling decisions. One checks sample alignment with reordered label rows. The other checks that both the feature filter and scaler learn from the training fold alone.

| File | Role |
|---|---|
| `notebooks/01_eda.ipynb` | Data checks, exploratory plots, PCA, and the feature-ranking heatmap |
| `src/rnaseq_ml/data.py` | Loads and checks the two CSV files, aligns their rows, and manages the saved split |
| `src/rnaseq_ml/baseline.py` | Trains and checks the classifier on the development samples |
| `src/rnaseq_ml/evaluate.py` | Verifies the saved run and split, then fits and scores the final classifier |
| [holdout.csv](data/splits/holdout.csv) | Sample IDs and their development or test assignments |
| [cv_results.csv](results/baseline/cv_results.csv) and [run.json](results/baseline/run.json) | Fold scores, model settings, software versions, and input fingerprints |
| [test_metrics.json](results/baseline/holdout/test_metrics.json) and [confusion_matrix.csv](results/baseline/holdout/confusion_matrix.csv) | Overall and per-category test scores, plus counts of each actual and predicted label pair |

I used the two processed CSVs from the [UCI archive](https://archive.ics.uci.edu/dataset/401/gene) under `data/raw/`. With those files and the saved split in place, these commands run the development and test stages into a fresh output directory from the project root.

```bash
python -m pip install -e ".[eda]"
python -m rnaseq_ml.baseline --output-dir outputs/baseline_reproduce
python -m rnaseq_ml.evaluate --run-dir outputs/baseline_reproduce
```
