"""C-MAPSS remaining-useful-life pipeline: data, features, models, metrics."""
from pathlib import Path
import os, random
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import optuna
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ["setting1", "setting2", "setting3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS
RUL_CAP, WINDOW, SEED = 125, 30, 42
optuna.logging.set_verbosity(optuna.logging.WARNING)


def seed_everything():
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)


def _read(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def load(subset):
    """Return train, test and the true RUL at each test engine's last cycle."""
    d = ROOT / "data"
    train, test = _read(d / f"train_{subset}.txt"), _read(d / f"test_{subset}.txt")
    truth = pd.read_csv(d / f"RUL_{subset}.txt", header=None)[0].to_numpy()
    life = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = (life - train["cycle"]).clip(upper=RUL_CAP)
    return train, test, np.minimum(truth, RUL_CAP)


def normalise(train, test):
    """Standardise sensors within each operating condition, fitted on train only."""
    train, test = train.copy(), test.copy()
    for df in (train, test):
        df["condition"] = list(zip(df.setting1.round(0), df.setting2.round(1), df.setting3))
        df[SENSORS] = df[SENSORS].astype(float)
    stats = train.groupby("condition")[SENSORS].agg(["mean", "std"])
    for cond, s in stats.iterrows():
        mean, std = s.xs("mean", level=1), s.xs("std", level=1)
        # A sensor that is constant within a condition carries no signal: set it to 0.
        flat = std < 1e-6
        for df in (train, test):
            m = df.condition == cond
            z = (df.loc[m, SENSORS] - mean) / std.where(~flat, 1.0)
            z.loc[:, flat[flat].index] = 0.0
            df.loc[m, SENSORS] = z.astype(float)
    for df in (train, test):
        df[SENSORS] = df[SENSORS].astype(float)
    return train, test


def select_features(train, threshold=0.6, minimum=5):
    corr = train[SENSORS].corrwith(train["RUL"]).abs().fillna(0).sort_values(ascending=False)
    chosen = list(corr[corr > threshold].index)
    return chosen if len(chosen) >= minimum else list(corr.head(9).index)


def smooth(df, features, alpha):
    """Causal exponential smoothing per engine (uses past cycles only)."""
    out = df.copy()
    out[features] = out.groupby("unit")[features].transform(lambda s: s.ewm(alpha=alpha).mean())
    return out


def metrics(y, pred):
    err = pred - y
    score = np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1))
    return {"RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": float(mean_absolute_error(y, pred)),
            "R2": float(r2_score(y, pred)), "NASA_score": float(score)}


def last_rows(df):
    return df.groupby("unit").tail(1)


def classical_models():
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
        "SVM": SVR(C=10, epsilon=5),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12,
                                              min_samples_leaf=10, n_jobs=-1, random_state=SEED),
    }


def tune_xgboost(X, y, groups, trials=15):
    def objective(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 500),
                 max_depth=trial.suggest_int("max_depth", 2, 7),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                 min_child_weight=trial.suggest_int("min_child_weight", 1, 20))
        scores = []
        for a, b in GroupKFold(3).split(X, y, groups):
            m = xgb.XGBRegressor(**p, n_jobs=-1, random_state=SEED).fit(X[a], y[a])
            scores.append(np.sqrt(mean_squared_error(y[b], m.predict(X[b]))))
        return float(np.mean(scores))
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    return xgb.XGBRegressor(**study.best_params, n_jobs=-1, random_state=SEED).fit(X, y)


def windows(df, features, last_only=False):
    """Sliding windows per engine; short histories are left-padded with the first row."""
    X, y, units = [], [], []
    for unit, g in df.groupby("unit"):
        a = g[features].to_numpy("float32")
        if len(a) < WINDOW:
            a = np.vstack([np.repeat(a[:1], WINDOW - len(a), axis=0), a])
        ends = [len(a)] if last_only else range(WINDOW, len(a) + 1)
        offset = len(a) - len(g)
        for e in ends:
            X.append(a[e - WINDOW:e]); units.append(unit)
            if not last_only:
                y.append(g["RUL"].iloc[max(e - 1 - offset, 0)])
    return np.stack(X), np.array(y, "float32"), np.array(units)


def build_network(kind, n_features):
    inp = layers.Input((WINDOW, n_features))
    x = inp
    if kind == "LSTM":
        x = layers.LSTM(64, return_sequences=True)(x)
        x = layers.LSTM(32)(x)
    elif kind == "CNN-LSTM":
        x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
        x = layers.Conv1D(32, 3, padding="same", activation="relu")(x)
        x = layers.LSTM(48)(x)
    else:  # Transformer-LSTM
        x = layers.Dense(32)(x)
        att = layers.MultiHeadAttention(num_heads=4, key_dim=8)(x, x)
        x = layers.LayerNormalization()(x + att)
        ff = layers.Dense(32)(layers.Dense(64, activation="relu")(x))
        x = layers.LayerNormalization()(x + ff)
        x = layers.LSTM(48)(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1)(layers.Dropout(0.2)(x))
    model = Model(inp, out, name=kind.replace("-", "_"))
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="mse")
    return model


def fit_network(kind, X, y, units, epochs=30):
    """Hold out 20% of engines (not rows) for early stopping."""
    seed_everything()
    ids = np.unique(units)
    val_ids = np.random.RandomState(SEED).choice(ids, max(1, len(ids) // 5), replace=False)
    val = np.isin(units, val_ids)
    model = build_network(kind, X.shape[2])
    # Targets are scaled to 0..1 for stable training.
    hist = model.fit(X[~val], y[~val] / RUL_CAP, validation_data=(X[val], y[val] / RUL_CAP),
                     epochs=epochs, batch_size=256, verbose=0,
                     callbacks=[callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
    return model, hist.history
