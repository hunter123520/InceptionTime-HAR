"""Two-stream InceptionTime: motion stream (body_acc + gyro) + gravity branch, fused before the classifier."""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # allocate GPU memory as needed instead of grabbing ~all of it

import time
from pathlib import Path
import numpy as np, pandas as pd, keras
import har_common as hc

MOTION = ["body_acc", "gyro"]


def _gravity_raw(data):
    X, y, subj, names = data
    ct = [names.index(f"total_acc_{a}") for a in "xyz"]; cb = [names.index(f"body_acc_{a}") for a in "xyz"]
    return X[:, :, ct] - X[:, :, cb], subj                                         # gravity = total_acc - body_acc, (N, 128, 3)


def gravity_features(data, fold):
    """Gravity averaged over each window -> 3 numbers (z-scored with train-subject statistics)."""
    G, subj = _gravity_raw(data); g = G.mean(1)
    is_val = np.isin(subj, hc.FOLDS[fold])
    mu, sd = g[~is_val].mean(0), g[~is_val].std(0) + 1e-8
    return (g[~is_val] - mu) / sd, (g[is_val] - mu) / sd


def gravity_series(data, fold):
    """Gravity as a time series (128 steps x 3 channels, x/y/z), z-scored per channel with train-subject statistics."""
    G, subj = _gravity_raw(data)
    is_val = np.isin(subj, hc.FOLDS[fold])
    mu, sd = G[~is_val].mean((0, 1)), G[~is_val].std((0, 1)) + 1e-8
    return (G[~is_val] - mu) / sd, (G[is_val] - mu) / sd


def _backbone(h, inp):
    """The repo's InceptionTime blocks (same settings), ending with average over time -> 128 numbers."""
    x, res = inp, inp
    for d in range(h.depth):
        x = h._inception_module(x)
        if h.use_residual and d % 3 == 2:
            x = h._shortcut_layer(res, x); res = x
    return keras.layers.GlobalAveragePooling1D()(x)


def build_model(Clf, motion_shape, out_dir, mod_drop=0.3, feat_drop=0.2, aux=0.0, grav="mlp", gravity_shape=(3,),
                batch_size=64, epochs=200, nb_classes=6):
    """grav="mlp": gravity averaged to 3 numbers -> small network.  grav="inception": gravity time series -> its own InceptionTime."""
    h = Clf(out_dir, motion_shape, nb_classes, build=False, batch_size=batch_size, nb_epochs=epochs)   # only used for its layers/settings
    m_in = keras.layers.Input(motion_shape, name="motion")
    m = _backbone(h, m_in)                                                         # 128 numbers from body acc + gyro

    g_in = keras.layers.Input(gravity_shape, name="gravity")
    if grav == "inception":
        g = _backbone(h, g_in)                                                     # 128 numbers from the gravity time series
    else:
        g = keras.layers.Dense(16, activation="relu")(g_in)
        g = keras.layers.Dropout(feat_drop)(g)
        g = keras.layers.Dense(16, activation="relu")(g)
    if mod_drop > 0:                                                               # modality dropout: whole branch zeroed per sample
        g = keras.layers.Dropout(mod_drop, noise_shape=(None, 1))(g)

    main = keras.layers.Dense(nb_classes, activation="softmax", name="main")(keras.layers.Concatenate()([m, g]))
    outputs = [main] + ([keras.layers.Dense(nb_classes, activation="softmax", name="aux")(m)] if aux > 0 else [])   # aux: body acc + gyro only
    model = keras.models.Model([m_in, g_in], outputs)
    if aux > 0:
        model.compile(loss={"main": "categorical_crossentropy", "aux": "categorical_crossentropy"},
                      loss_weights={"main": 1.0, "aux": aux}, optimizer=keras.optimizers.Adam(), metrics={"main": ["accuracy"]})
    else:
        model.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(), metrics=["accuracy"])
    callbacks = [keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5, patience=50, min_lr=0.0001),
                 keras.callbacks.ModelCheckpoint(filepath=str(Path(out_dir) / "best_model.keras"), monitor="loss", save_best_only=True)]
    return model, callbacks


def run(Clf, data, fold, name, cfg, seed, epochs, batch_size, root):
    """Train one branch model (cached on disk). Same folder layout as the baselines: root/fold{k}/{name}/seed{s}/y_pred.npy"""
    out = Path(root) / f"fold{fold}" / name / f"seed{seed}"
    if (out / "y_pred.npy").exists(): return
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr, xva, yva = hc.get_fold(data, fold, MOTION)
    gtr, gva = (gravity_series if cfg.get("grav") == "inception" else gravity_features)(data, fold)
    keras.utils.set_random_seed(seed); t0 = time.time()
    model, cbs = build_model(Clf, xtr.shape[1:], str(out), gravity_shape=gtr.shape[1:], batch_size=batch_size, epochs=epochs, **cfg)
    wrap = (lambda a: {"main": a, "aux": a}) if cfg.get("aux", 0) > 0 else (lambda a: a)
    hist = model.fit({"motion": xtr, "gravity": gtr}, wrap(np.eye(6)[ytr]), batch_size=batch_size, epochs=epochs, verbose=0,
                     validation_data=({"motion": xva, "gravity": gva}, wrap(np.eye(6)[yva])), callbacks=cbs)   # val monitored only
    pd.DataFrame(hist.history).to_csv(out / "history.csv", index=False)
    best = keras.models.load_model(out / "best_model.keras")
    prob = best.predict({"motion": xva, "gravity": gva}, batch_size=256, verbose=0)
    prob = prob[0] if isinstance(prob, (list, tuple)) else prob
    np.save(out / "y_pred.npy", prob)
    print(f"fold {fold} | {name:<20} seed {seed}  val acc {(prob.argmax(1) == yva).mean():.4f}  ({time.time() - t0:.0f}s)")