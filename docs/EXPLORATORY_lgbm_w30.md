# Exploratory check: LightGBM with 30-cycle rolling context

Declared before running. Not part of the preregistered Project 1 verdict.

**Question:** does the deep models' advantage survive a tree baseline given the same 30-cycle context?

**Design:** frozen baseline pipeline (fixed split seed 42, 50 Optuna trials per seed, same search space, seeds 42-46) with rolling windows (5, 10, 20, 30). One variant only, chosen before seeing test results. No other variants will be tried and reported selectively.

**Interpretation (fixed in advance), using the paired engine bootstrap of LSTM ensemble minus LightGBM-w30 ensemble:**
- CI upper bound < 0: the deep advantage survives a matched-context baseline.
- CI includes 0: the paper states the advantage over a matched-context tree model is not established.
- CI lower bound > 0: the frozen baseline was under-engineered; the paper says so.

The preregistered verdicts against the frozen 17.5434 baseline are reported unchanged either way.

## Result (commit 9db8913, `logs/lgbm_w30.log`)
LightGBM w30 5-seed ensemble RMSE 15.8836 (frozen baseline 17.5434). Paired bootstrap, candidate minus LightGBM-w30: LSTM [-5.07, -0.44], CNN [-4.92, -0.70], Transformer [-5.13, -0.27], combined [-5.20, -0.80]. All upper bounds < 0, so by the rule above the deep advantage survives a matched-context baseline. Relative RMSE reduction is about 17-19%, against about 25-27% for the frozen baseline.
