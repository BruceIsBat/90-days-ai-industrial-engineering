"""
01-predictive-maintenance/experiments/lightgbm_window30.py

EXPLORATORY check, declared in docs/EXPLORATORY_lgbm_w30.md before running.
Same LightGBM pipeline as the frozen baseline (same split, 50 Optuna trials per
seed, same search space), with ONE change: rolling windows (5, 10, 20, 30)
instead of (5, 10, 20), so the baseline sees the same 30-cycle context as the
deep models. The frozen baseline and the preregistered verdicts are untouched.
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_nasa_score, compute_rmse
from common.run_logger import log_experiment
from common.seeds import set_seed
from common.splits import split_trajectories_by_unit
from src.data.cmapss_loader import load_cmapss_subset
from src.data.features import add_rolling_features

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

WINDOWS = (5, 10, 20, 30)
SEEDS = [42, 43, 44, 45, 46]
N_TRIALS = 50
SPLIT_SEED = 42  # same fixed split as the frozen baseline
MODEL_NAME = "lightgbm_w30_exploratory"
PRED_DIR = PROJECT_ROOT / "predictions"


def to_xy(df: pl.DataFrame, with_target: bool):
    cols = [c for c in df.columns if c not in ("unit_number", "time_cycles", "rul")]
    X = df.select(cols).to_numpy()
    y = df.select("rul").to_numpy().flatten() if with_target else None
    return X, y


def paired_bootstrap_ci(y, base, cand, n=10_000, seed=42):
    rng = np.random.default_rng(seed)
    be, ce = (base - y) ** 2, (cand - y) ** 2
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), size=len(y))
        diffs[i] = np.sqrt(ce[idx].mean()) - np.sqrt(be[idx].mean())
    return np.percentile(diffs, [2.5, 97.5])


def main():
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    train_df, test_df, raw_test_rul = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)

    units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(units, val_ratio=0.2, seed=SPLIT_SEED)

    train_feat = add_rolling_features(train_df, window_sizes=WINDOWS)
    test_feat = add_rolling_features(test_df, window_sizes=WINDOWS)

    X_train, y_train = to_xy(train_feat.filter(pl.col("unit_number").is_in(train_units)), True)
    X_val, y_val = to_xy(train_feat.filter(pl.col("unit_number").is_in(val_units)), True)
    X_test, _ = to_xy(test_feat.group_by("unit_number").last().sort("unit_number"), False)
    y_test = np.minimum(raw_test_rul, 125.0).astype(np.float64)
    print(f"features: {X_train.shape[1]} | train rows {len(y_train)} | val rows {len(y_val)}")

    all_preds = []
    for seed in SEEDS:
        set_seed(seed)

        def objective(trial):
            params = {
                "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
                "verbosity": -1, "random_state": seed, "n_estimators": 500, "n_jobs": 1,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }
            m = lgb.LGBMRegressor(**params)
            m.fit(X_train, y_train, eval_X=X_val, eval_y=y_val,
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])
            return compute_rmse(y_val, m.predict(X_val))

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=N_TRIALS)

        best = dict(study.best_params)
        best.update({"objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
                     "verbosity": -1, "random_state": seed, "n_estimators": 500, "n_jobs": 1})
        final = lgb.LGBMRegressor(**best)
        final.fit(X_train, y_train, eval_X=X_val, eval_y=y_val,
                  callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)])

        preds = np.clip(final.predict(X_test), 0.0, 125.0)
        all_preds.append(preds)
        rmse, nasa = compute_rmse(y_test, preds), compute_nasa_score(y_test, preds)
        print(f"[seed {seed}] RMSE {rmse:.4f} | NASA {nasa:.1f}")

        cfg = {"best_params": study.best_params, "windows": list(WINDOWS),
               "split_seed": SPLIT_SEED, "n_features": int(X_train.shape[1]), "n_trials": N_TRIALS}
        for metric, value in (("RMSE", rmse), ("NASA_Score", nasa)):
            log_experiment(project="01-predictive-maintenance", phase="Phase 2",
                           model_name=MODEL_NAME, dataset="C-MAPSS_FD001", split="test",
                           seed=seed, metric_name=metric, metric_value=value, device="cpu",
                           config=cfg, notes="EXPLORATORY: LightGBM with rolling windows 5/10/20/30")
        np.save(PRED_DIR / f"lightgbm_w30_fd001_seed_{seed}.npy", preds)

    ens = np.mean(all_preds, axis=0)
    np.save(PRED_DIR / "lightgbm_w30_fd001_ensemble.npy", ens)
    ens_rmse = compute_rmse(y_test, ens)
    log_experiment(project="01-predictive-maintenance", phase="Phase 2",
                   model_name=f"{MODEL_NAME}_ensemble", dataset="C-MAPSS_FD001", split="test",
                   seed=42, metric_name="RMSE", metric_value=ens_rmse, device="cpu",
                   config={"seeds": SEEDS, "windows": list(WINDOWS)},
                   notes="EXPLORATORY: mean of 5 per-seed LightGBM w30 predictions")
    print(f"\nLightGBM w30 5-seed ensemble RMSE: {ens_rmse:.4f} (frozen baseline: 17.5434)")

    print("\nPaired bootstrap, candidate minus LightGBM w30 (negative = candidate better):")
    for name in ("lstm", "cnn", "transformer", "deep_models"):
        fname = f"{name}_fd001_5seed_ensemble.npy" if name != "deep_models" else "deep_models_fd001_ensemble.npy"
        cand = np.load(PRED_DIR / fname).reshape(-1)
        lo, hi = paired_bootstrap_ci(y_test, ens, cand)
        print(f"  {name:12s} RMSE={compute_rmse(y_test, cand):.4f} CI=[{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
