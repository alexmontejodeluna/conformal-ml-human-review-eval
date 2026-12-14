"""Generate clean 2-panel conformal human-oversight & subgroup-coverage overview chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_overview_plot(metrics_path: Path, output_path: Path) -> Path:
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    pols = {p["id"]: p for p in m["in_distribution_policies"]}
    subgroups = m["cross_variable_subgroups_limit_x_pay0"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 6.7), gridspec_kw={"width_ratios": [1.08, 1.06]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Defaulter (y=1) coverage vs Total expected loss (k EUR) on 6,000 test clients ----
    order = [
        ("always_auto_050", "Always auto\n(p ≥ 0.50, 0% review)", "#94A3B8"),
        ("split_conformal_marginal", "Split Conformal\nmarginal (α=0.10)", "#DC2626"),
        ("mondrian_conformal_10_10", "Mondrian Conformal\n(α0=0.10, α1=0.10)", "#0F766E"),
        ("mondrian_group_pay0", "Group-Mondrian\n(y × PAY_0≥1, α=0.10)", "#2563EB"),
        ("mondrian_asym_10_05", "Mondrian Risk-Asym\n(α0=0.10, α1=0.05)", "#047857"),
    ]
    y = np.arange(len(order))
    losses = [pols[pid]["expected_loss_eur"] / 1000.0 for pid, _, _ in order]
    colors = [c for _, _, c in order]

    bars = ax1.barh(y, losses, height=0.56, color=colors, zorder=3)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in order], fontsize=9.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(losses) * 1.62)
    ax1.set_xlabel("Expected business loss on 6,001 clients (k EUR: €500 FN, €80 FP, €20 review)", fontsize=9.2)
    ax1.set_title("A. Expected loss & defaulter coverage (6,001 real clients)", fontsize=10.9, fontweight="bold", pad=32)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, (pid, _, _) in zip(bars, order):
        p = pols[pid]
        txt = f"€{p['expected_loss_eur']:,.0f}  (y1 cov {p['default_coverage_y1']*100:.1f}%, {p['missed_defaults_fn']} FN)"
        ax1.text(
            bar.get_width() + 8.0,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if pid.startswith("mondrian") else "normal",
            color="#991B1B" if pid == "split_conformal_marginal" else "#0F172A",
        )

    # ---- Panel B: Cross-variable subgroup defaulter (y=1) coverage across LIMIT_BAL x PAY_0 ----
    g_labels = [
        "Low limit\n& On-time",
        "Low limit\n& Late",
        "High limit\n& On-time",
        "High limit\n& Late",
    ]
    x = np.arange(len(subgroups))
    w = 0.25
    marg_y1 = [g["policies"]["split_conformal_marginal"]["y1_coverage"] * 100.0 for g in subgroups]
    mond_y1 = [g["policies"]["mondrian_conformal_10_10"]["y1_coverage"] * 100.0 for g in subgroups]
    grp_y1 = [g["policies"]["mondrian_group_pay0"]["y1_coverage"] * 100.0 for g in subgroups]

    b1 = ax2.bar(x - w, marg_y1, width=w, color="#DC2626", label="Marginal Conformal (α=0.10)", zorder=3)
    b2 = ax2.bar(x, mond_y1, width=w, color="#0F766E", label="Class-Conditional Mondrian", zorder=3)
    b3 = ax2.bar(x + w, grp_y1, width=w, color="#2563EB", label="Group-Mondrian (y × PAY_0≥1)", zorder=3)

    ax2.axhline(90.0, color="#0F172A", linestyle="--", linewidth=1.2, zorder=4, label="90% target coverage")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(g_labels, fontsize=9.2)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Defaulter (y = 1) coverage (%)", fontsize=9.6)
    ax2.set_title("B. Cross-variable subgroup defaulter coverage (LIMIT_BAL × PAY_0)", fontsize=10.9, fontweight="bold", pad=32)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.115),
        ncol=2,
        fontsize=8.0,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )

    for grp_bars in (b1, b2, b3):
        for bar in grp_bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.8,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    sh = m["domain_shift_limit_ge_140k_to_lt_140k"]["policies"]
    sh_map = {p["id"]: p for p in sh}
    s_mond = sh_map["shift_static_mondrian"]
    s_aci = sh_map["shift_adaptive_mondrian_aci"]

    fig.suptitle(
        "When should an ML model ask a human? Conformal human-oversight on 30,000 real credit clients",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    footer = (
        f"UCI Default of Credit Card Clients (30,000 real records, CC BY 4.0, pure-NumPy IRLS ROC-AUC {m['dataset']['base_model']['test_roc_auc']:.3f}) · 0 synthetic rows\n"
        f"Domain shift (LIMIT≥140k → <140k, n=14,541): Static Mondrian y0 cov drops to {s_mond['non_default_coverage_y0']*100:.1f}% ({s_mond['false_declines_fp']:,} FP)  |  "
        f"Online Adaptive ACI recovers {s_aci['non_default_coverage_y0']*100:.1f}% y0 / {s_aci['default_coverage_y1']*100:.1f}% y1 ({s_aci['false_declines_fp']:,} FP) · Alejandro Montejo de Luna"
    )
    fig.text(
        0.5, 0.014, footer, ha="center", va="bottom", fontsize=8.2, linespacing=1.4,
        color="#334155", bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.088, 1.0, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return output_path
