# InceptionTime on UCI HAR: Validation Study

Subject-disjoint validation study of [InceptionTime](https://github.com/hfawaz/InceptionTime) (Fawaz et al.) on the
[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dataset.

This update separates training and validation strictly within the official UCI training split so the official test split is never used for validation or model selection, and evaluates:
- **Unbiased subject-disjoint train/validation split** (zero subject overlap, train-only normalization)
- **Separated sensor channels** across all 7 non-empty combinations of `total_acc`, `body_acc`, and `gyro`
- **Multiple random seeds** per sensor combination (mean ± std and probability-averaged seed ensembles)
- **Per-subject performance spread** across all held-out validation subjects and activities
- **Static-pair ambiguity** (`SITTING` vs `STANDING`, contrasted with `WALKING_UPSTAIRS` vs `WALKING_DOWNSTAIRS`)

## Repository Structure

```text
.
├── Inceptiontime_HAR.ipynb                # full validation pipeline: split, training, evaluation, figures
├── results/
│   ├── val/
│   │   ├── <sensor_combo>/seed<id>/       # cached runs (best_model.keras, history.csv, df_metrics.csv, df_best_model.csv, y_pred.npy, test_duration.csv, epochs_loss.png)
│   │   ├── figures/                       # exported summary & diagnostic plots
│   │   ├── runs.csv                       # per-run accuracy and macro F1 (21 runs: 7 combos × 3 seeds)
│   │   ├── summary.csv                    # per-combo mean ± std and seed-ensemble scores
│   │   ├── per_subject_runs.csv           # per-run accuracy by validation subject
│   │   ├── per_subject_mean.csv           # subject × sensor-combo mean accuracy table
│   │   ├── per_subject_per_class_runs.csv # per-subject, per-activity recall across runs
│   │   ├── static_pair_runs.csv           # SITTING vs STANDING metrics per run
│   │   └── static_pair_summary.csv        # SITTING vs STANDING mean ± std per sensor combo
│   └── inception_<sensor_combo>/          # earlier single-seed baseline runs (retained for reference)
└── README.md
```

## Validation Design & Anti-Bias Split

- **Test split untouched**: Only `train/` from UCI HAR (21 subjects, 7,352 windows) is loaded in `Inceptiontime_HAR.ipynb`; the official UCI test set is never read.
- **Subject-disjoint split**:
  - **Train**: 14 subjects, **4,694 windows** (`WALKING`: 805, `WALKING_UPSTAIRS`: 686, `WALKING_DOWNSTAIRS`: 624, `SITTING`: 811, `STANDING`: 875, `LAYING`: 893)
  - **Validation**: 7 held-out subjects (`23, 25, 26, 27, 28, 29, 30`; subject 24 belongs to UCI's test split), **2,658 windows** (`WALKING`: 421, `WALKING_UPSTAIRS`: 387, `WALKING_DOWNSTAIRS`: 362, `SITTING`: 475, `STANDING`: 499, `LAYING`: 514)
- **Train-only normalization**: Per-channel z-score (`NORMALIZE = True`) is fitted strictly on the 14 training subjects and applied to the validation subjects.
- **Training setup**: 200 epochs, batch size 64, InceptionTime default architecture on GPU (`NVIDIA GeForce RTX 3090`, TF 2.22.0 / Keras 3.14.1), evaluated across 3 random seeds (`53043`, `61334`, `91445`) per sensor combination (`best_model.keras` checkpoint selected by validation loss). Earlier CPU-cached runs for seeds `0, 1, 2` are also stored under `results/val/`.

## Results Summary (3 Random Seeds, 200 Epochs)

### 1. Sensor Combinations & Multi-Seed Stability

| Sensor Combination | Channels | Val Acc (mean ± std) | Macro F1 (mean ± std) | Ensemble Acc | Ensemble F1 |
|---|---:|---:|---:|---:|---:|
| `body_acc+gyro` | 6 | **0.9516 ± 0.0009** | **0.9556 ± 0.0006** | **0.9552** | **0.9592** |
| `total_acc+gyro` | 6 | 0.9266 ± 0.0179 | 0.9308 ± 0.0185 | 0.9338 | 0.9384 |
| `total_acc+body_acc+gyro` | 9 | 0.9240 ± 0.0104 | 0.9292 ± 0.0111 | 0.9323 | 0.9376 |
| `total_acc+body_acc` | 6 | 0.9211 ± 0.0073 | 0.9267 ± 0.0081 | 0.9266 | 0.9326 |
| `gyro` | 3 | 0.8911 ± 0.0029 | 0.9004 ± 0.0029 | 0.9007 | 0.9096 |
| `total_acc` | 3 | 0.8909 ± 0.0224 | 0.8958 ± 0.0227 | 0.8999 | 0.9055 |
| `body_acc` | 3 | 0.8727 ± 0.0073 | 0.8851 ± 0.0067 | 0.8886 | 0.8998 |

![Per-seed validation accuracy across sensor combinations](results/val/figures/seeds_sensor_combos.png)

> Averaging predicted class probabilities across the 3 seeds consistently improves both accuracy and macro F1 across all 7 sensor combinations.

### 2. Per-Subject Performance Spread

Validation accuracy varies substantially across held-out subjects (`23`–`30`), showing strong inter-subject differences even with all 9 channels:

| Sensor Combination | Subject Mean | Subject Std | Min (Worst Subject) | Max |
|---|---:|---:|---:|---:|
| `body_acc+gyro` | **0.9527** | **0.0408** | **0.8927** (subj 28) | 0.9855 |
| `total_acc+gyro` | 0.9277 | 0.0703 | 0.8036 (subj 25) | **0.9991** |
| `total_acc+body_acc+gyro` | 0.9245 | 0.0587 | 0.8460 (subj 25) | **0.9991** |
| `total_acc+body_acc` | 0.9213 | 0.0533 | 0.8582 (subj 25) | 0.9929 |
| `gyro` | 0.8923 | 0.0425 | 0.8325 (subj 28) | 0.9409 |
| `total_acc` | 0.8920 | 0.0720 | 0.7840 (subj 25) | 0.9876 |
| `body_acc` | 0.8736 | 0.0415 | 0.8240 (subj 25) | 0.9286 |

Per-subject detail for `total_acc+body_acc+gyro` vs `body_acc+gyro` (mean over the 3 seeds):

| Subject | Windows | `total_acc+body_acc+gyro` | `body_acc+gyro` | Key Bottleneck (`total_acc+body_acc+gyro`) |
|---:|---:|---:|---:|---|
| 23 | 372 | 0.8987 | 0.9812 | `STANDING` (0.711) & `SITTING` (0.740) |
| 25 | 409 | 0.8460 | 0.8998 | `STANDING` (0.518), `WALKING_DOWNSTAIRS` (0.724) |
| 26 | 392 | 0.9889 | 0.9838 | `SITTING` (0.970) |
| 27 | 376 | 0.9991 | 0.9787 | `STANDING` (0.996) |
| 28 | 382 | 0.8682 | 0.8927 | `SITTING` (0.477), `LAYING` (0.846) |
| 29 | 344 | 0.9167 | 0.9855 | `STANDING` (0.559) |
| 30 | 383 | 0.9539 | 0.9469 | `STANDING` (0.768) |

![Per-subject validation accuracy heatmap and boxplot](results/val/figures/per_subject.png)

### 3. Static-Pair Ambiguity (`SITTING` vs `STANDING`)

Confusing `SITTING` and `STANDING` dominates validation errors whenever `total_acc` is included, whereas `body_acc+gyro` separates those two classes much more cleanly under subject-disjoint evaluation (at the cost of higher `LAYING` error on subjects 25 and 28 where gravity orientation helps):

| Sensor Combination | `SITTING → STANDING` (%) | `STANDING → SITTING` (%) | Pair Accuracy (%) | Share of All Errors (%) | Separability (AUC) |
|---|---:|---:|---:|---:|---:|
| `body_acc+gyro` | **2.6 ± 1.5** | **2.7 ± 0.8** | **96.4 ± 0.4** | 19.9 ± 3.5 | **0.997 ± 0.001** |
| `gyro` | 4.2 ± 0.6 | 4.0 ± 0.9 | 88.0 ± 0.8 | 13.8 ± 1.0 | 0.988 ± 0.002 |
| `total_acc+gyro` | 11.6 ± 1.7 | 17.1 ± 1.6 | 85.6 ± 1.4 | 73.9 ± 12.6 | 0.910 ± 0.004 |
| `total_acc+body_acc+gyro` | 12.9 ± 1.3 | 19.8 ± 2.0 | 83.5 ± 1.5 | 80.8 ± 17.1 | 0.892 ± 0.008 |
| `total_acc+body_acc` | 14.2 ± 0.3 | 22.5 ± 1.2 | 81.5 ± 0.5 | 86.2 ± 8.9 | 0.869 ± 0.022 |
| `total_acc` | 17.9 ± 6.4 | 21.6 ± 1.3 | 80.2 ± 3.5 | 67.7 ± 13.5 | 0.873 ± 0.013 |
| `body_acc` | 21.0 ± 9.0 | 22.4 ± 5.7 | 74.6 ± 1.1 | 62.5 ± 2.1 | 0.854 ± 0.016 |

By comparison, dynamic stair classes (`WALKING_UPSTAIRS` vs `WALKING_DOWNSTAIRS`) achieve **1.000 ± 0.000** pairwise AUC across all 7 sensor combinations (`0.0%` pairwise cross-confusion on `total_acc+body_acc+gyro`).

![Confusion matrix and SITTING vs STANDING ambiguity distributions](results/val/figures/static_pair.png)

## Usage

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter
```

1. Place `human_activity_recognition_using_smartphones.zip` next to `Inceptiontime_HAR.ipynb` (or let the notebook download it automatically from UCI).
2. Open `Inceptiontime_HAR.ipynb` and run all cells. Cached runs under `results/val/` are skipped automatically when `FORCE_RERUN = False`.

Load any saved validation model:

```python
import keras
model = keras.models.load_model("results/val/body_acc+gyro/seed61334/best_model.keras")
```

Note: Models expect `(N, 128, C)` inputs with the exact channel ordering (`total_acc`, `body_acc`, `gyro` in `x, y, z` order) and z-score normalization computed from the training subjects.

## Reference

Fawaz et al., *InceptionTime: Finding AlexNet for Time Series Classification*, Data Mining and Knowledge Discovery, 2020.
