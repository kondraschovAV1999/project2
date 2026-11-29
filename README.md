# Cold-Start Churn Prediction: Zero-Shot Rubric Models vs. Supervised Baselines

> We evaluate JEV, a zero-shot, instruction-driven model, for customer churn
> prediction on the heavily imbalanced KKBox dataset (6% churn). Through
> ablation and isolation studies, we assess probability calibration, decision
> threshold optimization, aggregated behavioral features, and chronological
> transaction histories, then benchmark JEV against five supervised classical
> machine learning baselines across training sizes N ∈ {50, 100, 200, 500, 1000}.
> Our component analysis shows that chronological transaction histories alone
> outperform both other isolated modules and the full pipeline, achieving an F1
> score of ≈ 0.23 and balanced accuracy of ≈ 0.69 with lower variance. Against
> the strongest supervised baseline (Random Forest), JEV achieves higher F1
> performance and stability in low-data regimes (N ∈ {50, 100}) and at N = 500,
> before Random Forest overtakes it at N = 1000. While Random Forest maintains
> higher precision, JEV consistently delivers substantially higher recall
> (≈ 0.58) and balanced accuracy across all label budgets, offering a stable,
> high-recall alternative for data-scarce churn prediction.

## Overview

This repository runs a full experiment suite comparing **JEV** (a zero-shot,
instruction-driven model accessed via the [TypeSafe](https://typesafe.ai) SDK)
against supervised classical baselines for churn prediction.

The JEV pipeline is decomposed into four independent components that can be
toggled on/off:

| component | flag | what it does |
|---|---|---|
| calibration | `calibrate` | Platt scaling on raw JEV probabilities |
| threshold tuning | `tune_threshold` | `TunedThresholdClassifierCV` (F1, pos_label=1) |
| aggregation | `include_aggregated` | 17 aggregate behavioral features |
| transactions | `include_transactions` | chronological transaction history |

`user_info` (`registration_duration`) is always sent.

## Project layout

```
src/
├── experiments.py   # experiment suite (ablation / size / isolation)
├── full_ml.py       # full-dataset ML baseline (stratified split)
├── visualize.py     # bar charts from experiment results
├── runner.py        # single-run CLI (legacy)
├── models/
│   ├── jev.py       # JEV model + payload + threshold tuning
│   └── classical.py # classical ML models + dummy baselines
├── utils/
│   ├── data.py      # KKBox loading / sampling
│   ├── eval.py      # metrics
│   ├── features.py  # feature engineering + aggregation
│   ├── threshold.py # shared threshold-tuning helpers
│   └── validate.py  # leakage / sanity checks
└── experiments.md   # full experiment specification
```

## Install

Requires Python ≥ 3.10.

```bash
pip install -e ".[dev]"
```

Dependencies are declared in `pyproject.toml`:
`pandas`, `numpy`, `scikit-learn`, `duckdb`, `xgboost`, `lightgbm`,
`matplotlib`, `typesafe-sdk`, `python-dotenv`, `kagglehub` (dev: `pytest`, `ruff`).

## Data

Download the [KKBox Churn Prediction](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge)
competition data and place these files under `data/raw/`:

```
data/raw/
├── train.csv           # labeled users (msno, is_churn)
├── transactions.csv
├── user_logs.csv
├── members_v3.csv
```

The data can be fetched with `kagglehub`:

```python
import kagglehub
kagglehub.competition_download("kkbox-churn-prediction-challenge", output_dir="data")
```

Set your TypeSafe API key in a `.env` file at the repo root:

```
TYPESAFE_API_KEY=...
```

(see `.env.example`).

## Run experiments

```bash
python -m src.experiments --list                    # show the experiment matrix
python -m src.experiments                            # run everything
python -m src.experiments --ids 1,2                  # run a subset
python -m src.experiments --ids 10                   # largest (timing comparison)
```

### Parameters

| flag | default | description |
|---|---|---|
| `--ids` | all | comma-separated experiment ids to run |
| `--list` | — | list experiments and exit |
| `--cutoff` | `2017-01-31` | cutoff date for feature engineering |
| `--churn-ratio` | `0.06` | target churn prevalence for sampling |
| `--size-jev` | `aggregation,threshold` | JEV components enabled in size experiments |

`--size-jev` accepts any comma-separated combination of `calibration`,
`threshold`, `aggregation`, `transactions` — use it to run the size comparison
with the best JEV variant found by the ablation study:

```bash
python -m src.experiments --size-jev calibration,aggregation,transactions,threshold
```

### Experiment matrix

| ids | study | description |
|---|---|---|
| 1–5 | ablation | full system, then one component disabled at a time |
| 6–10 | size | JEV vs 5 classical + 2 dummies at train sizes 50…1000 |
| 11–14 | isolation | only one component active |

**Seed policy:** train ≤ 200 → 5 seeds `(0,1,2,3,4)`; train ≥ 500 → 1 seed
`(42,)`. Seed threads through sampling, model init, and threshold-tuning CV.

## Full-dataset ML baseline

Train/evaluate only classical models (no JEV) on the whole labeled dataset with
a stratified train/test split:

```bash
python -m src.full_ml                      # 80/20 stratified, seed 42
python -m src.full_ml --test-size 0.3 --seed 0 --cutoff 2017-01-31
```

## Visualization

Generate bar charts from the experiment results:

```bash
python -m src.visualize                       # f1 + pr_auc charts
python -m src.visualize --metrics f1,log_loss
```

Charts are written to `data/output/experiments/charts/`:

- `jev_ablations_{metric}.png` — experiments 1–5 (disabled component)
- `size_{metric}.png` — experiments 6–10 (training size), JEV vs best classical vs dummies
- `component_isolation_{metric}.png` — experiments 11–14 (active component)

## Output

`data/output/experiments/`:

- `metrics.csv` — one row per (experiment, seed, model): all metrics, timing,
  threshold, and config flags
- `summary.csv` — mean ± std across seeds, per (experiment, model)
- `config.json` — run metadata (cutoff, churn ratio, experiment list)
- `predictions/{exp}_{seed}.csv` — per-user probabilities, labels, predictions,
  thresholds (JEV includes pre-calibration `raw_prob`)

`data/output/full_ml/metrics.csv` — full-dataset ML baseline results.

## Metrics

Per (experiment, seed, model): `log_loss`, `roc_auc`, `pr_auc`, `accuracy`,
`balanced_accuracy`, `precision`, `recall`, `f1`, `threshold`, plus train/test
timing (`train_time_s`, `test_time_s`, `train_time_per_point_s`,
`test_time_per_point_s`). `pr_auc` is the headline ranking metric at 6% churn.
