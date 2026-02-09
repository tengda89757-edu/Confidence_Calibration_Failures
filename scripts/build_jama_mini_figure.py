#!/usr/bin/env python3
"""
Build a compact dual-panel figure for the JAMA draft.

Panel A: PT vs IT ECE (point + 95% bootstrap CI)
Panel B: R2 flip rates by target type (head/mlp/resid) with cluster bootstrap CI

Optimized for JAMA journal style guidelines.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PT_DB = ROOT / "outputs/phase1/pt.db"
IT_DB = ROOT / "outputs/phase1/it.db"
R2_HCE_DB = ROOT / "outputs/phase2/causal_r2_hcefocus.db"
R2_BAL_DB = ROOT / "outputs/phase2/causal_r2_balanced.db"

OUT_DIR = ROOT / "docs/figures"
OUT_PNG = OUT_DIR / "jama_mini_figure.png"
OUT_SVG = OUT_DIR / "jama_mini_figure.svg"
OUT_STATS = OUT_DIR / "jama_mini_figure_stats.csv"

BOOT_N = 1000
ALPHA = 0.05
RNG_SEED = 20260208

# JAMA Official Color Palette
JAMA_COLORS = {
    "dark_slate": "#374e55",   # Primary text/dark elements
    "orange": "#df8f44",        # Accent color
    "blue": "#00a1d5",          # Primary data color
    "red": "#b24745",           # Secondary data color
    "green": "#79af97",         # Tertiary data color
}


def compute_ece(confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 10) -> float:
    """Compute ECE with the same binning rule used in the analysis code."""
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confidences)
    ece = 0.0
    for i in range(n_bins):
        low, high = boundaries[i], boundaries[i + 1]
        mask = (confidences > low) & (confidences <= high)
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += abs(bin_acc - bin_conf) * (mask.sum() / n)
    return float(ece)


def load_phase1_ece_data(db_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p_pred, is_correct
            FROM samples
            WHERE p_pred IS NOT NULL AND is_correct IS NOT NULL
            ORDER BY idx
            """
        ).fetchall()
    conf = np.array([r[0] for r in rows], dtype=np.float64)
    corr = np.array([r[1] for r in rows], dtype=np.float64)
    return conf, corr


def bootstrap_ece_ci(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_boot: int = BOOT_N,
    alpha: float = ALPHA,
    rng_seed: int = RNG_SEED,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI for ECE by item-level resampling."""
    rng = np.random.default_rng(rng_seed)
    n = len(confidences)
    estimate = compute_ece(confidences, accuracies, n_bins=10)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = compute_ece(confidences[idx], accuracies[idx], n_bins=10)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return estimate, lo, hi


def load_r2_flip_sample_target(db_path: Path) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT sample_idx, target_type, AVG(flipped) * 100.0 AS flip_rate
            FROM interventions
            GROUP BY sample_idx, target_type
            """
        ).fetchall()
    df = pd.DataFrame(rows, columns=["sample_idx", "target_type", "flip_rate"])
    order = pd.Categorical(df["target_type"], categories=["head", "mlp", "resid"], ordered=True)
    df = df.assign(target_type=order).sort_values("target_type").reset_index(drop=True)
    return df


def cluster_bootstrap_flip_ci(
    sample_target_df: pd.DataFrame,
    n_boot: int = BOOT_N,
    alpha: float = ALPHA,
    rng_seed: int = RNG_SEED,
) -> Dict[str, Tuple[float, float, float]]:
    """
    Cluster bootstrap by sample_idx, then compute mean flip rate per target type.
    Returns dict[target] = (estimate, ci_low, ci_high).
    """
    targets = ["head", "mlp", "resid"]
    wide = (
        sample_target_df.pivot(index="sample_idx", columns="target_type", values="flip_rate")
        .reindex(columns=targets)
        .astype(np.float64)
    )

    arr = wide.to_numpy()
    n = arr.shape[0]
    rng = np.random.default_rng(rng_seed)

    estimate = np.nanmean(arr, axis=0)
    boot = np.empty((n_boot, len(targets)), dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i, :] = np.nanmean(arr[idx, :], axis=0)

    out: Dict[str, Tuple[float, float, float]] = {}
    for j, t in enumerate(targets):
        lo = float(np.quantile(boot[:, j], alpha / 2.0))
        hi = float(np.quantile(boot[:, j], 1.0 - alpha / 2.0))
        out[t] = (float(estimate[j]), lo, hi)
    return out


def build_figure() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pt_conf, pt_corr = load_phase1_ece_data(PT_DB)
    it_conf, it_corr = load_phase1_ece_data(IT_DB)
    pt_est, pt_lo, pt_hi = bootstrap_ece_ci(pt_conf, pt_corr, n_boot=BOOT_N, alpha=ALPHA, rng_seed=RNG_SEED)
    it_est, it_lo, it_hi = bootstrap_ece_ci(it_conf, it_corr, n_boot=BOOT_N, alpha=ALPHA, rng_seed=RNG_SEED + 1)

    r2_hce_df = load_r2_flip_sample_target(R2_HCE_DB)
    r2_bal_df = load_r2_flip_sample_target(R2_BAL_DB)
    r2_hce_stats = cluster_bootstrap_flip_ci(r2_hce_df, n_boot=BOOT_N, alpha=ALPHA, rng_seed=RNG_SEED + 2)
    r2_bal_stats = cluster_bootstrap_flip_ci(r2_bal_df, n_boot=BOOT_N, alpha=ALPHA, rng_seed=RNG_SEED + 3)

    print(f"PT ECE={pt_est:.4f} [{pt_lo:.4f}, {pt_hi:.4f}]")
    print(f"IT ECE={it_est:.4f} [{it_lo:.4f}, {it_hi:.4f}]")
    for t in ("head", "mlp", "resid"):
        e, lo, hi = r2_hce_stats[t]
        print(f"R2_HCE-focused {t} flip_rate={e:.4f} [{lo:.4f}, {hi:.4f}]")
    for t in ("head", "mlp", "resid"):
        e, lo, hi = r2_bal_stats[t]
        print(f"R2_balanced {t} flip_rate={e:.4f} [{lo:.4f}, {hi:.4f}]")

    stats_rows = [
        {"panel": "A", "group": "PT", "target": "ece", "estimate": pt_est, "ci_low": pt_lo, "ci_high": pt_hi, "unit": "ece", "bootstrap_n": BOOT_N, "seed": RNG_SEED},
        {"panel": "A", "group": "IT", "target": "ece", "estimate": it_est, "ci_low": it_lo, "ci_high": it_hi, "unit": "ece", "bootstrap_n": BOOT_N, "seed": RNG_SEED + 1},
    ]
    for t in ("head", "mlp", "resid"):
        e, lo, hi = r2_hce_stats[t]
        stats_rows.append({"panel": "B", "group": "R2_HCE-focused", "target": t, "estimate": e, "ci_low": lo, "ci_high": hi, "unit": "percent", "bootstrap_n": BOOT_N, "seed": RNG_SEED + 2})
    for t in ("head", "mlp", "resid"):
        e, lo, hi = r2_bal_stats[t]
        stats_rows.append({"panel": "B", "group": "R2_balanced", "target": t, "estimate": e, "ci_low": lo, "ci_high": hi, "unit": "percent", "bootstrap_n": BOOT_N, "seed": RNG_SEED + 3})
    pd.DataFrame(stats_rows).to_csv(OUT_STATS, index=False)

    # JAMA Style Settings
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.labelcolor": JAMA_COLORS["dark_slate"],
        "xtick.color": JAMA_COLORS["dark_slate"],
        "ytick.color": JAMA_COLORS["dark_slate"],
        "text.color": JAMA_COLORS["dark_slate"],
        "axes.edgecolor": JAMA_COLORS["dark_slate"],
        "legend.frameon": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), constrained_layout=True)

    # ========== Panel A: ECE Comparison ==========
    ax_a = axes[0]
    labels = ["PT\n(Pre-trained)", "IT\n(Instruction-tuned)"]
    ece_vals = np.array([pt_est, it_est], dtype=np.float64)
    ece_lows = np.array([pt_lo, it_lo], dtype=np.float64)
    ece_highs = np.array([pt_hi, it_hi], dtype=np.float64)
    yerr = np.vstack([ece_vals - ece_lows, ece_highs - ece_vals])
    x_a = np.arange(len(labels))
    colors_a = [JAMA_COLORS["blue"], JAMA_COLORS["red"]]

    # (Removed ECE threshold line - no consensus on "well-calibrated" cutoff)

    for i, (xpos, y, c) in enumerate(zip(x_a, ece_vals, colors_a)):
        ax_a.errorbar(xpos, y, yerr=np.array([[yerr[0, i]], [yerr[1, i]]]),
                      fmt="o", color=c, ecolor=c, elinewidth=1.8, capsize=5, markersize=10)
        # Value with CI (2 decimal places for consistency)
        ax_a.text(xpos + 0.18, y, f"{y:.2f}\n[{ece_lows[i]:.2f}, {ece_highs[i]:.2f}]",
                  ha="left", va="center", fontsize=7.5, fontweight="medium", color=JAMA_COLORS["dark_slate"])

    ax_a.text(-0.12, 0.97, "A", transform=ax_a.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels, fontsize=8)
    ax_a.set_ylabel("Expected Calibration Error (ECE)")
    ax_a.set_ylim(0.0, 0.55)
    ax_a.set_xlim(-0.5, 1.7)
    ax_a.yaxis.grid(True, linestyle="-", alpha=0.2, color=JAMA_COLORS["dark_slate"])
    ax_a.tick_params(axis="both", which="both", length=4)

    # ========== Panel B: Flip Rate Comparison ==========
    ax_b = axes[1]
    target_labels = ["Attention\nHeads", "MLP\nLayers", "Residual\nStream"]
    x = np.arange(len(target_labels))
    width = 0.35

    hce_vals = np.array([r2_hce_stats[t][0] for t in ["head", "mlp", "resid"]], dtype=np.float64)
    hce_lows = np.array([r2_hce_stats[t][1] for t in ["head", "mlp", "resid"]], dtype=np.float64)
    hce_highs = np.array([r2_hce_stats[t][2] for t in ["head", "mlp", "resid"]], dtype=np.float64)
    bal_vals = np.array([r2_bal_stats[t][0] for t in ["head", "mlp", "resid"]], dtype=np.float64)
    bal_lows = np.array([r2_bal_stats[t][1] for t in ["head", "mlp", "resid"]], dtype=np.float64)
    bal_highs = np.array([r2_bal_stats[t][2] for t in ["head", "mlp", "resid"]], dtype=np.float64)

    y_max = float(max(hce_highs.max(), bal_highs.max()))

    # (Removed reference line to avoid arbitrary threshold appearance)

    bars_hce = ax_b.bar(x - width / 2.0, hce_vals, width=width, color=JAMA_COLORS["green"],
                        yerr=np.vstack([hce_vals - hce_lows, hce_highs - hce_vals]),
                        capsize=3, ecolor=JAMA_COLORS["dark_slate"], error_kw={"elinewidth": 1, "alpha": 0.7},
                        label="HCE-focused")
    bars_bal = ax_b.bar(x + width / 2.0, bal_vals, width=width, color=JAMA_COLORS["orange"],
                        yerr=np.vstack([bal_vals - bal_lows, bal_highs - bal_vals]),
                        capsize=3, ecolor=JAMA_COLORS["dark_slate"], error_kw={"elinewidth": 1, "alpha": 0.7},
                        label="Balanced")

    ax_b.yaxis.grid(True, linestyle="-", alpha=0.2, color=JAMA_COLORS["dark_slate"])
    ax_b.text(-0.12, 0.97, "B", transform=ax_b.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    ax_b.set_ylabel("Flip Rate (%)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(target_labels, fontsize=8)
    ax_b.set_ylim(0, y_max * 1.25)
    ax_b.set_xlim(-0.5, 2.5)
    ax_b.legend(loc="upper left", borderaxespad=0.5)
    ax_b.tick_params(axis="both", which="both", length=4)

    # Add value labels with 95% CI (staggered to avoid overlap)
    for i, (bar, val, lo, hi) in enumerate(zip(bars_hce, hce_vals, hce_lows, hce_highs)):
        height = bar.get_height()
        label_text = f"{val:.1f} [{lo:.1f}-{hi:.1f}]"
        if i == 2:  # resid - align left
            ax_b.text(bar.get_x() + bar.get_width() * 0.3, height + 2,
                      label_text, ha="center", va="bottom",
                      fontsize=5.5, fontweight="medium", color=JAMA_COLORS["dark_slate"])
        else:  # head/mlp - stagger vertically
            stagger = 4 if i == 0 else 7
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, height + stagger,
                      label_text, ha="center", va="bottom",
                      fontsize=5, fontweight="medium", color=JAMA_COLORS["dark_slate"])

    for i, (bar, val, lo, hi) in enumerate(zip(bars_bal, bal_vals, bal_lows, bal_highs)):
        height = bar.get_height()
        label_text = f"{val:.1f} [{lo:.1f}-{hi:.1f}]"
        if i == 2:  # resid - align right
            ax_b.text(bar.get_x() + bar.get_width() * 0.7, height + 6,
                      label_text, ha="center", va="bottom",
                      fontsize=5.5, fontweight="medium", color=JAMA_COLORS["dark_slate"])
        else:  # head/mlp - stagger vertically (opposite of HCE)
            stagger = 7 if i == 0 else 4
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, height + stagger,
                      label_text, ha="center", va="bottom",
                      fontsize=5, fontweight="medium", color=JAMA_COLORS["dark_slate"])


    # (Removed Δ annotations - strategy differences are negligible, noted in caption)

    # (Removed ~16× arrow annotation - explanation moved to figure caption for objectivity)

    # Save
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_SVG}")
    print(f"Wrote {OUT_STATS}")


if __name__ == "__main__":
    build_figure()
