"""Audit results.csv for the final run.

Usage: python scripts/check_ledger.py --commit <short_hash> [--out file.csv]

Passes only if, for the given clean commit:
  * no row carries a '-dirty' or 'unknown' hash
  * each deep model has exactly 5 test RMSE rows, seeds 42-46, one per seed
Prints per-seed RMSE with mean/std, then the bootstrap verdicts.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SEEDS = [42, 43, 44, 45, 46]
MODELS = ["lstm_baseline", "cnn_baseline", "transformer_baseline"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument("--ledger", default="results.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    df = pd.read_csv(a.ledger)
    problems = []

    final = df[df["commit_hash"].astype(str) == a.commit]
    if final.empty:
        print(f"FAIL: no rows with commit_hash == {a.commit} (dirty rows do not count)")
        return 1

    for m in MODELS:
        rows = final[(final.model_name == m) & (final.split == "test") & (final.metric_name == "RMSE")]
        if sorted(rows.seed.tolist()) != SEEDS:
            problems.append(f"{m}: expected one test RMSE row per seed {SEEDS}, got seeds {sorted(rows.seed.tolist())}")

    for name in ["lightgbm_ensemble", "lstm_ensemble", "cnn_ensemble", "transformer_ensemble"]:
        if final[(final.model_name == name) & (final.metric_name == "RMSE")].empty:
            problems.append(f"{name}: no clean RMSE row")
    for name in ["lstm", "cnn", "transformer", "deep_models"]:
        if final[final.model_name == f"{name}_bootstrap"].empty:
            problems.append(f"{name}_bootstrap: no clean row")

    print("\nPer-seed test RMSE (capped), final commit", a.commit)
    table = []
    for m in MODELS:
        rows = final[(final.model_name == m) & (final.split == "test") & (final.metric_name == "RMSE")].sort_values("seed")
        v = rows.metric_value.to_numpy()
        if len(v):
            table.append({"model": m, **{f"seed_{s}": x for s, x in zip(rows.seed, v)},
                          "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else float("nan")})
    t = pd.DataFrame(table)
    print(t.to_string(index=False))
    if a.out and not t.empty:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.out, index=False)

    print("\nBootstrap verdicts")
    for _, r in final[final.model_name.str.endswith("_bootstrap")].iterrows():
        c = json.loads(r.config_json)
        print(f"{c['candidate']:12s} RMSE={c['candidate_rmse']:.4f} "
              f"CI=[{c['ci_low']:.4f}, {c['ci_high']:.4f}] verdict={c['verdict']}")

    if problems:
        print("\nFAIL:")
        for p in problems:
            print(" -", p)
        return 1
    print("\nOK: ledger is consistent for", a.commit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
