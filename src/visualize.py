"""Generate bar charts from the experiment results.

Reads ``data/output/experiments/metrics.csv`` and writes charts to
``data/output/experiments/charts/``:

  - ``jev_ablations_{metric}.png``  experiments 1a–5b (JEV only), error bars = std
  - ``size_{metric}.png``            experiments 6–10 (train sizes), JEV vs best
                                    classical model, error bars only where multiple
                                    seeds were run

Usage:
    python -m src.visualize                       # f1 + pr_auc
    python -m src.visualize --metrics f1,log_loss
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments import OUTPUT_DIR

ABLATION_IDS = [1, 2, 3, 4, 5]
ABLATION_LABELS = {
    1: "full",
    2: "- calib.",
    3: "- threshold",
    4: "- aggreg.",
    5: "- transact.",
}
ISOLATION_IDS = [11, 12, 13, 14]
ISOLATION_LABELS = {
    11: "only calib.",
    12: "only threshold",
    13: "only aggreg.",
    14: "only transact.",
}
SIZE_IDS = [6, 7, 8, 9, 10]
CLASSICAL_NAMES = [
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "lightgbm",
]
DEFAULT_METRICS = ["f1", "pr_auc"]
FIG_SIZE = (4, 3)

plt.rcParams.update({
    # Global font family, style, and weight
    "font.family": "Times New Roman",  # "sans-serif", "serif", "monospace", or a specific name like "Arial"
    "font.style": "normal",  # "normal", "italic", "oblique"
    "font.weight": "normal",  # "normal", "bold", or numeric (e.g., 400, 700)
    "font.size": 14,  # Default fallback size

    # Specific element sizes
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "legend.title_fontsize": 11,
    "axes.labelsize": 12,  # X and Y axis labels
    "axes.titlesize": 14,  # Plot title
})


def _mean_std(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    return (
        df.groupby(by)[value]
        .agg(mean="mean", std="std")
        .reset_index()
    )


def _best_classical(metrics: pd.DataFrame, metric: str) -> str:
    """Classical model with the highest mean metric across the size experiments."""
    size = metrics[metrics["experiment"].isin(SIZE_IDS)]
    classical = size[size["model"].isin(CLASSICAL_NAMES)]
    return str(classical.groupby("model")[metric].mean().idxmax())


def _single_series_chart(
    metrics: pd.DataFrame,
    ids: list[int],
    labels: dict[int, str],
    metric: str,
    filename: str,
    out_dir: Path,
) -> Path | None:
    """Bar chart of a single model's mean metric across a set of experiments."""
    sub = metrics[
        (metrics["model"] == "jev") & (metrics["experiment"].isin(ids))
    ].copy()
    if sub.empty:
        return None

    sub = sub.sort_values("experiment")

    stats = _mean_std(sub, ["experiment"], metric)

    x = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.bar(
        x,
        stats["mean"],
        yerr=stats["std"].fillna(0),
        capsize=3,
        color="#4c72b0",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([labels[e] for e in stats["experiment"]], rotation=45, ha="right")
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    out = out_dir / filename
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _jev_ablation_chart(metrics: pd.DataFrame, metric: str, out_dir: Path) -> Path | None:
    return _single_series_chart(
        metrics, ABLATION_IDS, ABLATION_LABELS, metric,
        f"jev_ablations_{metric}.png", out_dir,
    )


def _isolation_chart(metrics: pd.DataFrame, metric: str, out_dir: Path) -> Path | None:
    return _single_series_chart(
        metrics, ISOLATION_IDS, ISOLATION_LABELS, metric,
        f"component_isolation_{metric}.png", out_dir,
    )


def _size_chart(metrics: pd.DataFrame, metric: str, out_dir: Path) -> Path | None:
    size = metrics[metrics["experiment"].isin(SIZE_IDS)].copy()
    if size.empty:
        return None

    best = _best_classical(metrics, metric)

    # JEV, best classical model, and both dummy baselines.
    models = ["jev", best, "dummy_prior", "dummy_uniform"]
    size = size[size["model"].isin(models)]
    size["train_size"] = size["train_size"].astype(int)

    # X axis = training size, sorted ascending.
    sizes = sorted(size["train_size"].unique())

    def label(model: str) -> str:
        return {
            "jev": "JEV",
            "dummy_prior": "prior (dummy)",
            "dummy_uniform": "uniform (dummy)",
        }.get(model, model.replace("_", " "))

    means = {}
    stds = {}
    for model in models:
        sub = size[size["model"] == model]
        stats = _mean_std(sub, ["train_size"], metric).set_index("train_size")
        means[model] = [stats.loc[s, "mean"] for s in sizes]
        stds[model] = [stats.loc[s, "std"] if pd.notna(stats.loc[s, "std"]) else 0.0 for s in sizes]

    x = np.arange(len(sizes))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for i, model in enumerate(models):
        ax.bar(
            x + i * width,
            means[model],
            width,
            yerr=stds[model],
            capsize=3,
            label=label(model),
        )
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([str(s) for s in sizes])
    # ax.set_xlabel("Training size")
    # ax.set_ylabel(metric.replace("_", " ").title())
    # ax.set_title(f"JEV vs best classical model — {metric}")
    ax.legend()
    ax.set_ylim(bottom=0)

    ax.set_ylim(top=1)
    fig.tight_layout()

    out = out_dir / f"size_{metric}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_charts(
        metrics: pd.DataFrame,
        metrics_list: list[str],
        out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = metrics.copy()
    metrics["experiment"] = metrics["experiment"].astype(int)
    written = []

    for metric in metrics_list:
        if metric not in metrics.columns:
            raise SystemExit(f"Metric {metric!r} not in metrics.csv. Columns: {list(metrics.columns)}")
        for result in (
            _jev_ablation_chart(metrics, metric, out_dir),
            _isolation_chart(metrics, metric, out_dir),
            _size_chart(metrics, metric, out_dir),
        ):
            if result is not None:
                written.append(result)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment result charts.")
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated metrics to chart (default: f1,pr_auc).",
    )
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    input_dir = Path(args.input_dir) if args.input_dir else OUTPUT_DIR
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR / "charts"

    metrics_path = input_dir / "metrics.csv"
    if not metrics_path.exists():
        raise SystemExit(
            f"{metrics_path} not found. Run `python -m src.experiments` first."
        )

    metrics = pd.read_csv(metrics_path)
    metrics_list = [m.strip() for m in args.metrics.split(",") if m.strip()]

    written = make_charts(metrics, metrics_list, out_dir)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
