# InceptionTime Baseline on UCI HAR

Baseline runs of [InceptionTime](https://github.com/hfawaz/InceptionTime) (Fawaz et al.) across all 7 sensor signal combinations on the
[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dataset.

## Repository Structure

```
.
├── Inceptiontime_HAR.ipynb      # full pipeline: setup, data, plots, training, evaluation
├── results/
│   ├── inception_total_acc+body_acc+gyro/
│   ├── inception_total_acc+gyro/
│   ├── inception_total_acc+body_acc/
│   ├── inception_total_acc/
│   ├── inception_body_acc+gyro/
│   ├── inception_gyro/
│   └── inception_body_acc/
│       ├── best_model.keras         # best checkpoint (lowest train loss)
│       ├── last_model.keras         # model after the final epoch
│       ├── model_init.weights.h5    # initial weights
│       ├── history.csv              # per-epoch loss / accuracy
│       ├── df_metrics.csv           # test metrics
│       ├── df_best_model.csv        # best-epoch summary
│       ├── y_pred.npy               # test-set class probabilities
│       └── test_duration.csv        # inference time
└── README.md
```

## Notebook Overview

1. **Setup** – clones the official repo and patches it to run on current Keras/TensorFlow.
2. **Config** – choose input channels with `SIGNALS` (any combination of `total_acc`, `body_acc`, `gyro`; each gives x/y/z channels), plus `EPOCHS`, `BATCH_SIZE`, `NORMALIZE`.
3. **Load Data** – extracts the dataset zip (downloads it if missing) and builds `(N, 128, C)` arrays.
4. **Sample Plots** – x / y / z subplots per selected signal type, one line per activity.
5. **Train / Results** – trains InceptionTime and reports metrics, classification report, training curves, and confusion matrix across all 7 non-empty signal subsets.

## Results (200 Epochs)

Setup: per-channel z-score using train statistics, 200 epochs, batch size 64, repo-default architecture, CPU only, single seed, evaluated on the 2,947 test windows.

### Signal Combination Comparison

| Signals | Channels | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| `total_acc + body_acc + gyro` | 9 | **0.9691** | **0.9703** | **0.9697** | **0.9696** |
| `total_acc + gyro` | 6 | 0.9674 | 0.9676 | 0.9675 | 0.9673 |
| `total_acc + body_acc` | 6 | 0.9077 | 0.9101 | 0.9095 | 0.9087 |
| `total_acc` | 3 | 0.9050 | 0.9061 | 0.9072 | 0.9066 |
| `body_acc + gyro` | 6 | 0.8724 | 0.8950 | 0.8806 | 0.8778 |
| `gyro` | 3 | 0.7445 | 0.8362 | 0.7516 | 0.7389 |
| `body_acc` | 3 | 0.7350 | 0.8073 | 0.7421 | 0.7157 |

### Per-Activity Breakdown (`total_acc + body_acc + gyro`)

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| WALKING_DOWNSTAIRS | 0.9882 | 1.0000 | 0.9941 | 420 |
| WALKING | 0.9821 | 0.9940 | 0.9880 | 496 |
| LAYING | 0.9943 | 0.9702 | 0.9821 | 537 |
| WALKING_UPSTAIRS | 0.9583 | 0.9766 | 0.9674 | 471 |
| STANDING | 0.9253 | 0.9774 | 0.9506 | 532 |
| SITTING | 0.9736 | 0.9002 | 0.9354 | 491 |

Main remaining confusion: `SITTING` vs `STANDING` (both upright static postures). Runs without `total_acc` drop sharply on static activities because `total_acc` carries the gravity vector needed to distinguish posture orientation.

> These runs train a single model for 200 epochs. The original paper trains for 1500 epochs on GPU and ensembles 5 models, so expect stronger numbers with `EPOCHS = 1500` and ensembling.

## Usage

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn jupyter
```

1. Put `human_activity_recognition_using_smartphones.zip` next to the notebook (or let the notebook download it from UCI).
2. Open `Inceptiontime_HAR.ipynb`, set `SIGNALS` / `EPOCHS`, and run all cells.

Load a saved model:

```python
import keras
model = keras.models.load_model("results/inception_total_acc+body_acc+gyro/best_model.keras")
```

Note: each model expects inputs with the same channel order and normalization (train-set mean/std) used in training.

## Notes

- The dataset itself is not included in this repo.
- Model selection follows the original code: the best checkpoint is chosen by training loss, and the test set is only used for final prediction.

## Reference

Fawaz et al., *InceptionTime: Finding AlexNet for Time Series Classification*, Data Mining and Knowledge Discovery, 2020.
