# Experiments

Churn-prediction experiment suite. Run via `python -m src.experiments`.

## Design principles

- **Same seed everywhere**: one `seed` threads through data sampling, model
  initialization, and threshold-tuning CV.
- **Unified threshold tuning**: every model (JEV and classical) tunes its
  decision threshold the same way — `TunedThresholdClassifierCV` with
  `scoring=f1`, `pos_label=1`, `zero_division=0`. When tuning is disabled, the
  threshold is fixed at `0.5`.
- **One-component-at-a-time ablation**: Experiments 1–5 start from the full
  system and disable exactly one component each — calibration, threshold
  tuning, aggregation, or transactions.
- **No JEV-vs-ML comparison at tiny sizes**: Experiments 1–5 are JEV-only
  ablations. Classical + dummy baselines enter only in the size experiments
  (6–10), where training sets are large enough for a fair comparison.

## JEV payload

JEV is always sent three possible sections, assembled from flags:

| flag | section | contents |
|---|---|---|
| always | `user_info` | `registration_duration` |
| `include_aggregated=True` | `aggregated` | 17 aggregate transaction features |
| `include_transactions=True` | `transactions` | raw chronological transaction list |

This lets us isolate: aggregated-only, transactions-only, or both.

## Baselines

- `dummy_prior` — `DummyClassifier(strategy="prior")`: prevalence floor
  (log loss ≈ 0.227 at 6% churn, AUC 0.5).
- `dummy_uniform` — `DummyClassifier(strategy="uniform")`: uninformed 50/50
  (log loss 0.693, AUC 0.5).

Deterministic; threshold tuning disabled (meaningless for constant outputs).

## Seed policy

- `train_size ≤ 200` → 5 seeds `(0, 1, 2, 3, 4)`, report mean ± std.
- `train_size ≥ 500` → 1 seed `(42,)` (variance is small, and JEV API calls at
  n=1000 are expensive).

## Experiment matrix

### JEV ablations (JEV only) — train=100, test=200, one component off at a time

| id | calibration | threshold tuning | aggregation | transactions | disabled |
|---|---|---|---|---|---|
| 1 | on | on | on | on | — (full system) |
| 2 | **off** | on | on | on | calibration |
| 3 | on | **off** | on | on | threshold tuning |
| 4 | on | on | **off** | on | aggregation |
| 5 | on | on | on | **off** | transactions |

### Size / ML comparison — JEV + 5 classical + 2 dummy, threshold on

JEV variant is configurable via `--size-jev` (default: *fair* = aggregation +
threshold, no calibration, no transactions).

| id | train | test | seeds |
|---|---|---|---|
| 6 | 50 | 200 | 5 |
| 7 | 100 | 400 | 5 |
| 8 | 200 | 400 | 5 |
| 9 | 500 | 1000 | 1 |
| 10 | 1000 | 2000 | 1 |

### Component isolation (JEV only) — train=100, test=200, only one component active

Separate from the ablation study; used to explore each component's individual
contribution. `user_info` is always sent.

| id | calibration | threshold tuning | aggregation | transactions | active |
|---|---|---|---|---|---|
| 11 | **on** | off | off | off | calibration |
| 12 | off | **on** | off | off | threshold tuning |
| 13 | off | off | **on** | off | aggregation |
| 14 | off | off | off | **on** | transactions |

## Metrics

Per (experiment, seed, model):

- `log_loss`, `roc_auc`, `pr_auc` (probability / ranking)
- `accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1` (at tuned/fixed threshold)
- `threshold` (the threshold actually used)
- `train_size` / `test_size` — requested (nominal) sizes
- `n_train` / `n_test` — actual rows used (fewer than nominal when sampled
  users have no transactions before the cutoff)

`pr_auc` is the headline ranking metric at 6% churn (ROC-AUC is optimistic on
heavy imbalance).

## Timing

Every run records `train_time_s` and `test_time_s`, plus per-data-point cost:

- `train_time_per_point_s = train_time_s / n_train`
- `test_time_per_point_s = test_time_s / n_test`

For JEV these are dominated by API latency; for ML models by CPU. The honest
JEV-vs-ML timing comparison is Experiment 10 (train=1000, test=2000), where the
JEV prediction cache is cold (those users are seen for the first time).

## Output

`data/output/experiments/`:

- `metrics.csv` — one row per (experiment, seed, model)
- `summary.csv` — mean ± std across seeds, per (experiment, model)
- `config.json` — run metadata (cutoff, churn ratio, experiment list)
- `predictions/{exp}_{seed}.csv` — per-user rows (`msno`, `y_true`, `model`,
  `prob`, `pred`, `threshold`, and JEV `raw_prob` before calibration)

`metrics.csv` is rewritten after each experiment completes, so a mid-run crash
keeps the results of every finished experiment.

## Running

```bash
python -m src.experiments --list
python -m src.experiments                     # run all (fair JEV in size exp)
python -m src.experiments --ids 1,2           # run a subset
python -m src.experiments --ids 10            # largest (timing comparison)
```

Size experiments use a configurable JEV variant. Default is the *fair* config
(`aggregation,threshold` — no calibration, no transactions). To use a different
variant (e.g. the best option found by the ablation study), pass `--size-jev`:

```bash
python -m src.experiments --size-jev calibration,aggregation,transactions,threshold
python -m src.experiments --size-jev calibration,transactions,threshold
```

`--size-jev` accepts a comma-separated list of enabled components
(`calibration`, `threshold`, `aggregation`, `transactions`).

## Visualization

```bash
python -m src.visualize                       # f1 + pr_auc charts
python -m src.visualize --metrics f1,log_loss
```

Writes to `data/output/experiments/charts/`:

- `jev_ablations_{metric}.png` — experiments 1–5 (JEV only), x = disabled
  component, error bars = std
- `component_isolation_{metric}.png` — experiments 11–14 (JEV only), x = active
  component, error bars = std
- `size_{metric}.png` — experiments 6–10 (x = training size), JEV vs best
  classical model vs prior/uniform dummies; error bars only where multiple
  seeds ran (6–8)

## Caveats

- Threshold tuning on `train=50` (~3 churn) is near-noise; treat F1-at-threshold
  at small sizes as unstable, rely on `pr_auc`.
- Calibration (Exp 1–3, 5) fits Platt on ~6 positive examples — expect small,
  noisy effects.
- Experiments 1, 2, 4, 5 include the transactions section, so the prompt and
  payload differ from Experiment 3's aggregated-only config; acknowledge this
  when interpreting ablation 4 vs 5.
