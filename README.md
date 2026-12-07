# InceptionTime on UCI HAR: Validation, Cross-Validation & Two-Stream Gravity Study

Subject-disjoint validation, 3-fold cross-validation, and two-stream gravity-branch experiments with [InceptionTime](https://github.com/hfawaz/InceptionTime) (Fawaz et al.) on the
[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dataset.

All experiments operate strictly within the official 21-subject UCI `train` split (7,352 windows) so the official UCI `test` split is never touched for validation, tuning, or model selection:
- **Unbiased subject-disjoint splits** (zero subject overlap, train-fold-only z-score normalization)
- **Separated sensor channels** across all 7 non-empty combinations of `total_acc`, `body_acc`, and `gyro`
- **Multiple random seeds & ensembles** (3-seed single-fold study + 10-seed × 3-fold cross-validation)
- **Per-subject performance spread & gravity ablation** (isolating subject-specific phone tilt in `SITTING` vs `STANDING` vs gravity orientation in `LAYING`)
- **Hierarchical routing & two-stream Gravity-Branch InceptionTime** fusing a `body_acc+gyro` motion backbone with an explicit gravity stream (`total_acc - body_acc`)

## Repository Structure

```text
.
├── Inceptiontime_HAR.ipynb                # Fold-0 validation study: 7 sensor combos, per-subject spread, static-pair & gravity ablation
├── Inceptiontime_HAR_CV.ipynb             # 3-fold subject-disjoint CV comparing baselines vs Hierarchical A->B routing
├── Inceptiontime_HAR_Branch.ipynb         # 3-fold × 10-seed evaluation of two-stream Gravity-Branch InceptionTime variants & bootstrap CIs
├── har_common.py                          # Shared setup, UCI loader, 3 subject-disjoint folds, baseline training & hierarchical/scoring helpers
├── har_branch.py                          # Two-stream InceptionTime builder (MLP & Inception gravity branches, modality dropout, auxiliary head)
├── Inceptiontime_HAR_Results.xlsx         # Spreadsheet summary of the initial 200-epoch baseline runs
├── results/
│   ├── val/                               # Fold-0 validation study (7 sensor combos, figures, summary CSVs, cached checkpoints)
│   ├── cv/                                # 3-fold × 10-seed CV & branch study (y_pred.npy, history.csv, summary CSVs, figures; .keras/.h5 gitignored)
│   └── inception_<sensor_combo>/          # Initial single-seed baseline runs (retained for reference)
└── README.md
```

> **Note:** Individual `.keras` / `.h5` checkpoints under `results/cv/` (~2.36 GB across 310 models) are excluded via `.gitignore` to stay within GitHub repository size limits. All evaluation predictions (`y_pred.npy`), training logs (`history.csv`), figures, and summary tables are tracked so every notebook analysis cell runs directly without retraining.

---

## Part 1: 3-Fold Subject-Disjoint CV & Gravity-Branch Architecture (`Inceptiontime_HAR_CV.ipynb`, `Inceptiontime_HAR_Branch.ipynb`)

### Fold Design (`har_common.py`)

All 21 UCI training subjects are partitioned into 3 disjoint validation folds (7 subjects each; 14 training subjects per fold):

| Fold | Validation Subjects | Val Windows |
|---:|---|---:|
| 0 | `23, 25, 26, 27, 28, 29, 30` | 2,658 |
| 1 | `1, 3, 5, 6, 7, 8, 11` | 2,220 |
| 2 | `14, 15, 16, 17, 19, 21, 22` | 2,474 |

### Why Two-Stream / Hierarchical Separation?

In fold-0 gravity ablation (`Inceptiontime_HAR.ipynb`), replacing gravity in `total_acc` with the training-set mean drops `SITTING` recall from `0.871` to `0.388` and overall accuracy from `0.924` to `0.633`, while keeping gravity alone (`total_acc - body_acc`) already reaches `0.914` accuracy—meaning the 9-channel model (`A = total_acc+body_acc+gyro`) leans heavily on subject-specific gravity tilt, causing `SITTING` ↔ `STANDING` errors across unseen subjects. Conversely, the motion-only model (`B = body_acc+gyro`) generalizes strongly between `SITTING` and `STANDING` (`0.964` pair accuracy on fold 0) but loses gravity orientation needed for `LAYING`.

Two solutions are evaluated across all 3 folds:
1. **Hierarchical `A -> B`** (`har_common.py`): Model `A` (`total_acc+body_acc+gyro`) makes the initial prediction (preserving `LAYING` recall), and whenever `A` predicts `SITTING` or `STANDING`, Model `B` (`body_acc+gyro`) breaks the tie.
2. **Two-Stream Gravity-Branch InceptionTime** (`har_branch.py`): A shared `body_acc+gyro` InceptionTime motion backbone fused before the classifier with a dedicated gravity branch (`total_acc - body_acc`), tested across 7 architectural ablations (`mlp` window-mean gravity vs `inception` 128-step gravity backbone, modality dropout `0.3` vs `0.0`, and motion-only auxiliary head `aux = 0.5` vs `0.0`).

### 3-Fold × 10-Seed Results (`results/cv/mean_over_folds.csv` & `accuracy_per_fold.csv`)

Evaluated over **10 random seeds** (`12235, 23146, 24559, 29842, 30573, 34208, 37701, 38721, 60421, 94935`) across all 3 folds (270 runs total, 200 epochs each):

| Method | Fold 0 | Fold 1 | Fold 2 | Mean Acc | Macro F1 | `LAYING` | `SITTING` | `STANDING` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gravity_inception_aux` (seed-ensemble) | 0.9925 | 0.9743 | **0.9378** | **0.9682** | **0.9670** | 0.9954 | 0.9358 | 0.9557 |
| `branch_aux_no_moddrop` (seed-ensemble) | **0.9947** | 0.9752 | 0.9325 | 0.9675 | 0.9654 | **1.0000** | 0.9471 | 0.9529 |
| `gravity_inception_moddrop` (seed-ensemble) | 0.9895 | 0.9739 | 0.9357 | 0.9664 | 0.9642 | **1.0000** | **0.9555** | 0.9390 |
| `Hierarchical A->B` (seed-ensembles) | 0.9872 | 0.9730 | 0.9361 | 0.9654 | 0.9639 | **1.0000** | 0.9433 | 0.9546 |
| `branch_aux_no_moddrop` (single model) | 0.9887 | 0.9700 | 0.9312 | 0.9633 | 0.9620 | 0.9958 | 0.9339 | 0.9488 |
| `branch_no_moddrop` (seed-ensemble) | 0.9880 | **0.9824** | 0.9179 | 0.9628 | 0.9614 | **1.0000** | 0.9190 | **0.9594** |
| `gravity_branch` (seed-ensemble) | 0.9868 | 0.9748 | 0.9200 | 0.9605 | 0.9593 | 0.9987 | 0.9031 | 0.9588 |
| `gravity_inception_aux` (single model) | 0.9830 | 0.9671 | 0.9291 | 0.9597 | 0.9591 | 0.9817 | 0.9247 | 0.9486 |
| `Hierarchical A->B` (single pair) | 0.9772 | 0.9677 | 0.9299 | 0.9583 | 0.9570 | 0.9913 | 0.9312 | 0.9464 |
| `B seed-ensemble` (`body_acc+gyro`) | 0.9628 | 0.9545 | 0.9179 | 0.9451 | 0.9458 | 0.9143 | 0.9147 | 0.9415 |
| `B single` (`body_acc+gyro`) | 0.9527 | 0.9439 | 0.9057 | 0.9341 | 0.9360 | 0.8918 | 0.8943 | 0.9308 |
| `A single` (3 sensors) | 0.9308 | 0.9589 | 0.8591 | 0.9163 | 0.9198 | 0.9913 | 0.8224 | 0.8414 |

**Key Takeaways (with 5,000-resample subject-level bootstrap CIs over the 21 subjects):**
- Compared to `B seed-ensemble` (`0.9451`), `gravity_inception_aux seed-ensemble` improves accuracy by **+2.34 pp** (95% CI `[+1.43, +3.39]`), `branch_aux_no_moddrop seed-ensemble` by **+2.27 pp** (95% CI `[+1.34, +3.36]`), and `Hierarchical A->B (seed-ensembles)` by **+2.05 pp** (95% CI `[+1.23, +3.14]`).
- For **single-model** deployment (no ensembling), `branch_aux_no_moddrop` achieves **0.9633** mean accuracy (`std = 0.0029` across the 10 seeds), beating single-seed `A` (`0.9163`), `B` (`0.9341`), and `Hierarchical A->B` (`0.9583`) while recovering `LAYING` recall (`0.9958`) and `SITTING`/`STANDING` accuracy (`0.9339` / `0.9488`).
- Modality dropout (`0.3`) on the gravity branch without an auxiliary head hurts single-model seed stability (`0.9286`, `std = 0.0178` for `gravity_branch` vs `0.9633`, `std = 0.0029` for `branch_aux_no_moddrop`), whereas adding the motion-only auxiliary head stabilizes both MLP and Inception gravity branches.

![Accuracy across folds for baselines, hierarchical routing, and gravity-branch models](results/cv/figures/branch_methods.png)

![95% subject-level bootstrap accuracy differences](results/cv/figures/bootstrap_differences.png)

---

## Part 2: Fold-0 Sensor Combinations & Diagnostic Study (`Inceptiontime_HAR.ipynb`)

Fold 0 (`train`: 14 subjects / 4,694 windows; `val`: 7 subjects `23, 25, 26, 27, 28, 29, 30` / 2,658 windows) across all 7 sensor combinations and 3 random seeds (`53043, 61334, 91445`, 200 epochs):

### Sensor Combinations & Multi-Seed Stability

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

### Per-Subject Spread & Static-Pair Ambiguity (`SITTING` vs `STANDING`)

- Validation accuracy varies sharply across held-out subjects (`0.8460` on subject 25 and `0.8682` on subject 28 vs `0.9991` on subject 27 for `total_acc+body_acc+gyro`). `body_acc+gyro` achieves both the highest per-subject mean (`0.9527`) and tightest spread (`std = 0.0408`).
- For `total_acc+body_acc+gyro`, `SITTING` ↔ `STANDING` accounts for **80.8% ± 17.1%** of all errors (`pair accuracy = 83.5% ± 1.5%`, `AUC = 0.892 ± 0.008`). By contrast, `body_acc+gyro` separates them cleanly (`pair accuracy = 96.4% ± 0.4%`, `AUC = 0.997 ± 0.001`, `19.9% ± 3.5%` of errors).
- Dynamic stair classes (`WALKING_UPSTAIRS` vs `WALKING_DOWNSTAIRS`) achieve **1.000 ± 0.000** pairwise AUC across all 7 sensor combinations.

![Per-subject validation accuracy heatmap and boxplot](results/val/figures/per_subject.png)

![Confusion matrix and SITTING vs STANDING ambiguity distributions](results/val/figures/static_pair.png)

---

## Usage

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter
```

1. Place `human_activity_recognition_using_smartphones.zip` in the repo root (or let `har_common.load_data()` / the notebooks download it automatically from UCI).
2. Run any of the three notebooks:
   - `Inceptiontime_HAR.ipynb` — fold-0 7-combo sensor ablation, per-subject breakdown, and gravity ablation
   - `Inceptiontime_HAR_CV.ipynb` — 3-fold subject-disjoint CV (baselines + hierarchical routing)
   - `Inceptiontime_HAR_Branch.ipynb` — 3-fold × 10-seed two-stream Gravity-Branch InceptionTime experiments & bootstrap intervals
3. Cached runs are skipped automatically via `y_pred.npy` lookup (`har_common.pred_path`).

Load a fold-0 saved validation model:

```python
import keras
model = keras.models.load_model("results/val/body_acc+gyro/seed61334/best_model.keras")
```

Note: Models expect `(N, 128, C)` inputs with the exact channel ordering (`total_acc`, `body_acc`, `gyro` in `x, y, z` order) and z-score normalization computed strictly from the training fold subjects.

## Reference

Fawaz et al., *InceptionTime: Finding AlexNet for Time Series Classification*, Data Mining and Knowledge Discovery, 2020.
