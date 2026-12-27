"""Generate matplotlib/seaborn figures from the benchmark results JSON files.

Outputs:
  results/figures/main_comparison.png
  results/figures/scaling_overview.png
  results/figures/worker_speedup.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

ENGINES = ["blood", "rust", "v", "odin", "kova", "scikit-learn", "ranger"]
LABELS = {
    "blood": "Blood",
    "rust": "Rust",
    "v": "V",
    "odin": "Odin",
    "kova": "Kova",
    "scikit-learn": "scikit-learn",
    "ranger": "ranger",
}
COLORS = {
    "blood": "#0072B2",
    "rust": "#D55E00",
    "v": "#009E73",
    "odin": "#CC79A7",
    "kova": "#E69F00",
    "scikit-learn": "#56B4E9",
    "ranger": "#7F7F7F",
}
MARKERS = {
    "blood": "o",
    "rust": "s",
    "v": "^",
    "odin": "D",
    "kova": "P",
    "scikit-learn": "v",
    "ranger": "X",
}

FIGURES.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 17,
    }
)


def load_results(name: str) -> dict:
    return json.loads((RESULTS / name / "results.json").read_text())


def engine_handles(*, marker_only: bool = False) -> list[Line2D]:
    handles = []
    for engine in ENGINES:
        handles.append(
            Line2D(
                [0],
                [0],
                color=COLORS[engine],
                marker=MARKERS[engine],
                linestyle="None" if marker_only else "-",
                markersize=7,
                linewidth=1.8,
                label=LABELS[engine],
            )
        )
    return handles


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B0B0")
    ax.spines["bottom"].set_color("#B0B0B0")
    ax.tick_params(length=0)


def generate_scaling_overview() -> None:
    modes = [
        ("scaling_lang", "1 worker"),
        ("scaling_lang_mt", "8 workers"),
    ]
    metrics = [
        ("train_s", "train_s_min", "train_s_max", "Fit time (s, log scale)"),
        ("predict_ms", "predict_ms_min", "predict_ms_max", "Inference time (ms, log scale)"),
        ("peak_rss_mib", "peak_rss_mib_min", "peak_rss_mib_max", "Peak process RSS (MiB, log scale)"),
    ]
    size_order = ["rows_10k", "rows_100k", "rows_500k", "rows_1m"]
    tick_labels = ["10K", "100K", "500K", "1M"]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True, sharey="col")
    for row, (result_name, mode_label) in enumerate(modes):
        payload = load_results(result_name)
        records = payload["records"]
        for col, (metric, low_key, high_key, title) in enumerate(metrics):
            ax = axes[row][col]
            for engine in ENGINES:
                values = {
                    rec["experiment"]: rec
                    for rec in records
                    if rec["engine"] == engine
                }
                xs = [values[name]["rows"] for name in size_order]
                ys = np.array([values[name][metric] for name in size_order], dtype=float)
                los = np.array([values[name][low_key] for name in size_order], dtype=float)
                his = np.array([values[name][high_key] for name in size_order], dtype=float)
                yerr = np.vstack([np.maximum(ys - los, 0.0), np.maximum(his - ys, 0.0)])
                ax.errorbar(
                    xs,
                    ys,
                    yerr=yerr,
                    color=COLORS[engine],
                    marker=MARKERS[engine],
                    markersize=6.5,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    linewidth=1.9,
                    elinewidth=0.8,
                    capsize=2,
                    alpha=0.92,
                    zorder=3,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([10000, 100000, 500000, 1000000], tick_labels)
            ax.minorticks_off()
            ax.set_title(f"{mode_label} · {title}", loc="left")
            ax.grid(axis="y", alpha=0.25)
            ax.grid(axis="x", alpha=0.0)
            despine(ax)
            if row == 0:
                ax.set_xlabel("")
            else:
                ax.set_xlabel("Training rows")
            if col == 0:
                ax.set_ylabel(mode_label)

    fig.legend(
        handles=engine_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=7,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.4,
    )
    fig.suptitle(
        "Scaling across 10K → 1M training rows — median of 7 rotated trials",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        "Lower is better in all panels. Points are medians; error bars show min–max across 7 trials. "
        "Shared 100K-row test set.",
        ha="center",
        color="#555555",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.89], h_pad=2.2, w_pad=2.6)
    fig.savefig(FIGURES / "scaling_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_main_comparison() -> None:
    experiments = [
        ("wine_forest", "Wine"),
        ("synthetic_class_forest", "Synthetic classification"),
        ("concrete_forest", "Concrete"),
        ("synthetic_reg_forest", "Synthetic regression"),
    ]
    mode_specs = [
        ("latest_lang", "1 thread"),
        ("latest_lang_mt", "8 threads"),
    ]
    payloads = {name: load_results(name) for name, _ in mode_specs}
    metrics = [
        ("train_ms", "Fit time (ms, log scale)"),
        ("predict_ms", "Prediction time (ms, log scale)"),
        ("peak_rss_mib", "Peak process RSS (MiB, log scale)"),
    ]

    row_labels = []
    for _, pretty in experiments:
        for _, mode_label in mode_specs:
            row_labels.append(f"{pretty} · {mode_label}")
    y_positions = np.arange(len(row_labels))
    offsets = np.linspace(-0.3, 0.3, len(ENGINES))

    fig, axes = plt.subplots(1, 3, figsize=(18, 10), sharey=True)
    for col, (metric, title) in enumerate(metrics):
        ax = axes[col]
        row_index = 0
        for experiment, _ in experiments:
            for mode_name, _ in mode_specs:
                records = payloads[mode_name]["records"]
                by_engine = {
                    rec["engine"]: rec
                    for rec in records
                    if rec["experiment"] == experiment
                }
                for engine_index, engine in enumerate(ENGINES):
                    value = float(by_engine[engine][metric])
                    ax.scatter(
                        value,
                        row_index + offsets[engine_index],
                        s=54,
                        color=COLORS[engine],
                        marker=MARKERS[engine],
                        edgecolors="white",
                        linewidths=0.6,
                        zorder=3,
                    )
                row_index += 1
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", alpha=0.0)
        despine(ax)
        ax.set_xlabel("Milliseconds" if metric != "peak_rss_mib" else "MiB")
        ax.set_yticks(y_positions)
        ax.invert_yaxis()
        if col > 0:
            ax.tick_params(axis="y", labelleft=False)
    axes[0].set_yticklabels(row_labels)

    fig.legend(
        handles=engine_handles(marker_only=True),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=7,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.4,
    )
    fig.suptitle(
        "Core forest comparison — median of 7 rotated trials (lower is better)",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        "Rows pair single-thread and 8-thread runs for each dataset. "
        "Blood, Rust, V, Odin, and Kova produce identical predictions within each thread mode.",
        ha="center",
        color="#555555",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.89], w_pad=3.0)
    fig.savefig(FIGURES / "main_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_worker_speedup() -> None:
    one = load_results("scaling_lang")
    eight = load_results("scaling_lang_mt")
    one_records = {
        rec["engine"]: rec
        for rec in one["records"]
        if rec["experiment"] == "rows_1m"
    }
    eight_records = {
        rec["engine"]: rec
        for rec in eight["records"]
        if rec["experiment"] == "rows_1m"
    }
    fit_speedup = [
        one_records[engine]["train_s"] / eight_records[engine]["train_s"]
        for engine in ENGINES
    ]
    infer_speedup = [
        one_records[engine]["predict_ms"] / eight_records[engine]["predict_ms"]
        for engine in ENGINES
    ]
    rss_change = [
        (eight_records[engine]["peak_rss_mib"] / one_records[engine]["peak_rss_mib"] - 1.0) * 100.0
        for engine in ENGINES
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    y = np.arange(len(ENGINES))
    panels = [
        (fit_speedup, "Fit speedup at 1M rows (×, higher is better)", "×", 1.0),
        (infer_speedup, "Inference speedup at 1M rows (×, higher is better)", "×", 1.0),
        (rss_change, "Peak RSS change from 1 to 8 workers (%, lower is better)", "%", 0.0),
    ]
    for col, (values, title, unit, reference) in enumerate(panels):
        ax = axes[col]
        bars = ax.barh(
            y,
            values,
            height=0.62,
            color=[COLORS[engine] for engine in ENGINES],
            alpha=0.92,
            zorder=3,
        )
        ax.axvline(reference, color="#666666", linewidth=1.0, linestyle="--", zorder=1)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", alpha=0.0)
        despine(ax)
        ax.set_xlabel(unit)
        ax.invert_yaxis()
        ax.set_yticks(y, [LABELS[engine] for engine in ENGINES] if col == 0 else [])
        if col > 0:
            ax.tick_params(axis="y", labelleft=False)
        max_value = max(values)
        if unit == "×":
            ax.set_xlim(0, max_value * 1.22)
        else:
            ax.set_xlim(min(0.0, min(values) * 1.2), max_value * 1.25)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_width() + max_value * 0.025,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}×" if unit == "×" else f"{value:+.1f}%",
                va="center",
                ha="left",
                fontsize=10,
                color="#333333",
            )

    fig.suptitle(
        "Effect of using 8 workers instead of 1 at 1M rows — median of 7 trials",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "Bars start at zero; dashed lines mark 1× (no speedup) and 0% memory change.",
        ha="center",
        color="#555555",
        fontsize=10,
    )
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIGURES / "worker_speedup.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    generate_scaling_overview()
    generate_main_comparison()
    generate_worker_speedup()
    for name in ["scaling_overview.png", "main_comparison.png", "worker_speedup.png"]:
        print(f"Wrote {FIGURES / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
