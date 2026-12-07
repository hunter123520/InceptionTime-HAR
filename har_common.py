"""Shared helpers for the InceptionTime / UCI HAR notebooks (setup, data, folds, training)."""
import re, sys, os, time, zipfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

SENSORS    = ["total_acc", "body_acc", "gyro"]
FILES      = {"total_acc": "total_acc", "body_acc": "body_acc", "gyro": "body_gyro"}
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
SIT, STAND, LAY = 3, 4, 5

# 3 subject-disjoint folds over the 21 TRAIN subjects (fold 0 = the validation split used so far)
FOLDS = {0: [23, 25, 26, 27, 28, 29, 30],
         1: [1, 3, 5, 6, 7, 8, 11],
         2: [14, 15, 16, 17, 19, 21, 22]}


def setup_repo(repo="InceptionTime"):
    """Clone the official repo, patch it for current Keras/TF, return Classifier_INCEPTION."""
    repo = Path(repo)
    if not repo.exists():
        os.system("git clone -q --depth 1 https://github.com/hfawaz/InceptionTime.git")
    p = repo / "classifiers/inception.py"; s = p.read_text()
    s = s.replace("keras.layers.normalization.BatchNormalization", "keras.layers.BatchNormalization")
    s = s.replace("model.predict(x_test, batch_size=self.batch_size)", "model.predict(x_test, batch_size=self.batch_size, verbose=0)")
    s = s.replace("model_init.hdf5", "model_init.weights.h5").replace(".hdf5", ".keras")
    s = re.sub(r"        if len\(keras\.backend\.tensorflow_backend.*?exit\(\)\n", "", s, flags=re.S)
    p.write_text(s)
    p = repo / "utils/utils.py"; s = p.read_text()
    s = s.replace("np.float)", "float)").replace("['acc']", "['accuracy']").replace("['val_acc']", "['val_accuracy']").replace("['lr']", "['learning_rate']")
    p.write_text(s)
    sys.path.insert(0, str(repo.resolve()))
    from classifiers.inception import Classifier_INCEPTION
    return Classifier_INCEPTION


def load_data(zip_path="human_activity_recognition_using_smartphones.zip", root="data"):
    """Extract (download if needed) and load the TRAIN split only: X (N,128,9), y, subject ids, channel names."""
    root = Path(root); root.mkdir(exist_ok=True); data = root / "UCI HAR Dataset"
    urls = ["https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"]
    if not data.exists():
        zp = Path(zip_path)
        if not (zp.exists() and zipfile.is_zipfile(zp)):
            zp.unlink(missing_ok=True)
            for u in urls:
                try:
                    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as r, open(zp, "wb") as f: f.write(r.read())
                    if zipfile.is_zipfile(zp): break
                except Exception as e:
                    print("failed:", u, e)
            assert zipfile.is_zipfile(zp), "download failed: put a valid UCI HAR zip next to the notebook"
        zipfile.ZipFile(zp).extractall(root)
        if (root / "UCI HAR Dataset.zip").exists():
            zipfile.ZipFile(root / "UCI HAR Dataset.zip").extractall(root)
    folder = data / "train" / "Inertial Signals"
    names = [f"{s}_{a}" for s in SENSORS for a in "xyz"]
    X = np.stack([pd.read_csv(folder / f"{FILES[n[:-2]]}_{n[-1]}_train.txt", sep=r"\s+", header=None).values
                  for n in names], axis=-1).astype("float32")
    y = pd.read_csv(data / "train" / "y_train.txt", header=None)[0].values - 1
    subj = pd.read_csv(data / "train" / "subject_train.txt", header=None)[0].values
    return X, y, subj, names


def get_fold(data, fold, signals, normalize=True):
    """Train on all other subjects, validate on FOLDS[fold]. Normalisation statistics come from the train subjects only."""
    X, y, subj, names = data
    is_val = np.isin(subj, FOLDS[fold])
    idx = [i for i, n in enumerate(names) if n[:-2] in signals]
    xtr, xva = X[~is_val][:, :, idx], X[is_val][:, :, idx]
    if normalize:
        mu, sd = xtr.mean((0, 1)), xtr.std((0, 1)) + 1e-8
        xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    return xtr, y[~is_val], xva, y[is_val]


def pred_path(root, fold, tag, seed, legacy=None):
    """Where the predictions of a finished run live (fold 0 can come from the earlier results/val folder)."""
    p = Path(root) / f"fold{fold}" / tag / f"seed{seed}"
    if (p / "y_pred.npy").exists(): return p
    if fold == 0 and legacy:
        q = Path(legacy) / tag / f"seed{seed}"
        if (q / "y_pred.npy").exists(): return q
    return None


def run(Clf, data, fold, signals, seed, epochs, batch_size, root, legacy=None):
    """Train one InceptionTime (cached on disk). Keeps best_model.keras only."""
    import keras
    tag = "+".join(signals)
    if pred_path(root, fold, tag, seed, legacy): return
    out = Path(root) / f"fold{fold}" / tag / f"seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    xtr, ytr, xva, yva = get_fold(data, fold, signals)
    keras.utils.set_random_seed(seed); t0 = time.time()
    clf = Clf(f"{out}/", xtr.shape[1:], 6, batch_size=batch_size, nb_epochs=epochs)
    clf.verbose = 0
    clf.fit(xtr, np.eye(6)[ytr], xva, np.eye(6)[yva], yva, plot_test_acc=True)    # val monitored, never trained on
    for f in ["model_init.weights.h5", "last_model.keras"]: (out / f).unlink(missing_ok=True)
    acc = (np.load(out / "y_pred.npy").argmax(1) == yva).mean()
    print(f"fold {fold} | {tag:<24} seed {seed}  val acc {acc:.4f}  ({time.time() - t0:.0f}s)")


def hierarchical(p_group, p_motion):
    """p_group decides the class (incl. LAYING); if it says SITTING/STANDING, p_motion picks between the two."""
    pred = p_group.argmax(1).copy(); st = np.isin(pred, [SIT, STAND])
    pred[st] = np.where(p_motion[st, SIT] > p_motion[st, STAND], SIT, STAND)
    return pred


def scores(yv, preds):
    """Mean over a list of predictions: accuracy, macro-F1, recall of LAYING/SITTING/STANDING, SIT<->STAND confusion rates."""
    from sklearn.metrics import accuracy_score, f1_score
    f = lambda fn: float(np.mean([fn(p) for p in preds]))
    return dict(acc=f(lambda p: accuracy_score(yv, p)), f1=f(lambda p: f1_score(yv, p, average="macro")),
                LAYING=f(lambda p: (p[yv == LAY] == LAY).mean()), SITTING=f(lambda p: (p[yv == SIT] == SIT).mean()),
                STANDING=f(lambda p: (p[yv == STAND] == STAND).mean()),
                sit_to_stand=f(lambda p: (p[yv == SIT] == STAND).mean()), stand_to_sit=f(lambda p: (p[yv == STAND] == SIT).mean()))


def cm_pct(yv, preds):
    """Confusion matrix in % of each true class, pooled over a list of predictions."""
    cm = sum(np.bincount(yv * 6 + p, minlength=36).reshape(6, 6) for p in preds)
    return 100 * cm / cm.sum(1, keepdims=True)