"""Marginal, Mondrian (class-conditional), group-conditional, and online Adaptive Conformal Inference (ACI)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .model import (
    average_precision_np,
    brier_score_np,
    build_credit_features,
    ece_score_np,
    fit_irls_logreg,
    roc_auc_score_np,
)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile at level ceil((n+1)(1-alpha))/n."""
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        return 1.0
    k = min(max(int(np.ceil((n + 1) * (1.0 - alpha))), 1), n)
    return float(np.sort(arr)[k - 1])


def per_row_loss(
    inc0: np.ndarray,
    inc1: np.ndarray,
    y_true: np.ndarray,
    fn_cost: float = 500.0,
    fp_cost: float = 80.0,
    review_cost: float = 20.0,
) -> np.ndarray:
    auto_app = inc0 & (~inc1)
    auto_rej = inc1 & (~inc0)
    esc = ~(auto_app | auto_rej)
    return np.where(
        esc,
        review_cost,
        np.where(auto_app & (y_true == 1), fn_cost, np.where(auto_rej & (y_true == 0), fp_cost, 0.0)),
    )


def evaluate_prediction_sets(
    policy_id: str,
    label: str,
    inc0: np.ndarray,
    inc1: np.ndarray,
    y_true: np.ndarray,
    fn_cost: float = 500.0,
    fp_cost: float = 80.0,
    review_cost: float = 20.0,
) -> dict[str, Any]:
    """Summarize coverage, minority-class coverage, automation rate, error rate, and expected business loss."""
    auto_app = inc0 & (~inc1)
    auto_rej = inc1 & (~inc0)
    esc = ~(auto_app | auto_rej)
    auto_mask = auto_app | auto_rej

    covered = np.where(y_true == 1, inc1, inc0)
    cov_all = float(covered.mean())
    cov_y0 = float(inc0[y_true == 0].mean()) if np.any(y_true == 0) else 0.0
    cov_y1 = float(inc1[y_true == 1].mean()) if np.any(y_true == 1) else 0.0

    fn = int(np.sum(auto_app & (y_true == 1)))
    fp = int(np.sum(auto_rej & (y_true == 0)))
    n_auto = int(np.sum(auto_mask))
    n_esc = int(np.sum(esc))
    auto_err = (fn + fp) / n_auto if n_auto > 0 else 0.0

    losses = per_row_loss(inc0, inc1, y_true, fn_cost=fn_cost, fp_cost=fp_cost, review_cost=review_cost)
    return {
        "id": policy_id,
        "label": label,
        "n_rows": int(len(y_true)),
        "marginal_coverage": round(cov_all, 4),
        "non_default_coverage_y0": round(cov_y0, 4),
        "default_coverage_y1": round(cov_y1, 4),
        "automation_rate": round(n_auto / len(y_true), 4),
        "escalation_rate": round(n_esc / len(y_true), 4),
        "auto_approve_count": int(np.sum(auto_app)),
        "auto_reject_count": int(np.sum(auto_rej)),
        "escalate_count": n_esc,
        "automated_error_rate": round(auto_err, 4),
        "missed_defaults_fn": fn,
        "false_declines_fp": fp,
        "expected_loss_eur": round(float(losses.sum()), 2),
        "loss_per_case_eur": round(float(losses.mean()), 2),
    }


def paired_bootstrap_loss_delta(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for total expected loss difference (A minus B; negative means A saves money)."""
    rng = np.random.default_rng(seed)
    diff = loss_a - loss_b
    n = len(diff)
    boots = np.array([float(diff[rng.integers(0, n, size=n)].sum()) for _ in range(n_resamples)])
    return {
        "total_loss_delta_eur": round(float(diff.sum()), 2),
        "ci95_eur": [round(float(np.quantile(boots, 0.025)), 2), round(float(np.quantile(boots, 0.975)), 2)],
        "p_value_a_saves_over_b": round(float(np.mean(boots >= 0.0)), 4),
        "n_resamples": n_resamples,
    }


def audit_subgroups(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    policies_sets: dict[str, tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    """Audit coverage across cross-variable subgroups (LIMIT_BAL x PAY_0) to catch hidden intersection gaps."""
    groups = [
        ("low_limit_ontime", "Low limit (<100k) & On-time (PAY_0 <= 0)", (test_df["LIMIT_BAL"] < 100_000) & (test_df["PAY_0"] <= 0)),
        ("low_limit_late", "Low limit (<100k) & Late (PAY_0 >= 1)", (test_df["LIMIT_BAL"] < 100_000) & (test_df["PAY_0"] >= 1)),
        ("high_limit_ontime", "High limit (>=100k) & On-time (PAY_0 <= 0)", (test_df["LIMIT_BAL"] >= 100_000) & (test_df["PAY_0"] <= 0)),
        ("high_limit_late", "High limit (>=100k) & Late (PAY_0 >= 1)", (test_df["LIMIT_BAL"] >= 100_000) & (test_df["PAY_0"] >= 1)),
    ]
    rows: list[dict[str, Any]] = []
    for gid, glabel, mask_s in groups:
        mask = mask_s.to_numpy(bool)
        yt = y_test[mask]
        entry: dict[str, Any] = {
            "group_id": gid,
            "label": glabel,
            "n_rows": int(mask.sum()),
            "default_rate": round(float(yt.mean()), 4),
            "policies": {},
        }
        for pid, (inc0, inc1) in policies_sets.items():
            i0 = inc0[mask]
            i1 = inc1[mask]
            cov = float(np.where(yt == 1, i1, i0).mean())
            cov0 = float(i0[yt == 0].mean()) if np.any(yt == 0) else 0.0
            cov1 = float(i1[yt == 1].mean()) if np.any(yt == 1) else 0.0
            esc = float((~(i0 ^ i1)).mean())
            entry["policies"][pid] = {
                "coverage": round(cov, 4),
                "y0_coverage": round(cov0, 4),
                "y1_coverage": round(cov1, 4),
                "escalation_rate": round(esc, 4),
            }
        rows.append(entry)
    return rows


def run_adaptive_mondrian_aci(
    cal_s0: np.ndarray,
    cal_s1: np.ndarray,
    p_stream: np.ndarray,
    y_stream: np.ndarray,
    alpha_target: float = 0.10,
    gamma: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Class-conditional Adaptive Conformal Inference (Gibbs & Candès, 2021) on a shifted stream."""
    s0 = np.sort(cal_s0)
    s1 = np.sort(cal_s1)
    n0, n1 = len(s0), len(s1)
    a0_t, a1_t = alpha_target, alpha_target
    inc0 = np.zeros(len(y_stream), dtype=bool)
    inc1 = np.zeros(len(y_stream), dtype=bool)

    for i in range(len(y_stream)):
        k0 = min(max(int(np.ceil((n0 + 1) * (1.0 - float(np.clip(a0_t, 0.001, 0.999))))), 1), n0)
        k1 = min(max(int(np.ceil((n1 + 1) * (1.0 - float(np.clip(a1_t, 0.001, 0.999))))), 1), n1)
        i0 = bool(p_stream[i] <= s0[k0 - 1])
        i1 = bool((1.0 - p_stream[i]) <= s1[k1 - 1])
        inc0[i] = i0
        inc1[i] = i1
        if y_stream[i] == 0:
            a0_t += gamma * (alpha_target - (0.0 if i0 else 1.0))
        else:
            a1_t += gamma * (alpha_target - (0.0 if i1 else 1.0))
    return inc0, inc1


def run_full_benchmark(df: pd.DataFrame) -> dict[str, Any]:
    """Run the complete reproducible in-distribution, cross-variable subgroup, and domain-shift benchmark."""
    x_all = build_credit_features(df)
    y_all = df["target"].to_numpy(int)

    # Deterministic stratified 60 / 20 / 20 split
    rng = np.random.default_rng(0)
    idx0 = rng.permutation(np.where(y_all == 0)[0])
    idx1 = rng.permutation(np.where(y_all == 1)[0])

    def _split3(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b = int(0.60 * len(arr)), int(0.80 * len(arr))
        return arr[:a], arr[a:b], arr[b:]

    tr0, ca0, te0 = _split3(idx0)
    tr1, ca1, te1 = _split3(idx1)
    tr_idx = np.concatenate([tr0, tr1])
    ca_idx = np.concatenate([ca0, ca1])
    te_idx = np.concatenate([te0, te1])

    model = fit_irls_logreg(x_all[tr_idx], y_all[tr_idx], l2=10.0)
    p_cal = model.predict_proba(x_all[ca_idx])
    y_cal = y_all[ca_idx]
    p_test = model.predict_proba(x_all[te_idx])
    y_test = y_all[te_idx]

    cal_df = df.iloc[ca_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    # ---- Part A: 7 selective human-review policies on 6,000 held-out real credit clients ----
    q_marg = conformal_quantile(np.where(y_cal == 1, 1.0 - p_cal, p_cal), 0.10)
    q0_10 = conformal_quantile(p_cal[y_cal == 0], 0.10)
    q1_10 = conformal_quantile(1.0 - p_cal[y_cal == 1], 0.10)
    q1_05 = conformal_quantile(1.0 - p_cal[y_cal == 1], 0.05)

    # Group-conditional Mondrian stratified on (y x PAY_0 >= 1) to equalize coverage across payment-status subgroups!
    cal_late = (cal_df["PAY_0"] >= 1).to_numpy(bool)
    test_late = (test_df["PAY_0"] >= 1).to_numpy(bool)
    q0_ontime = conformal_quantile(p_cal[(y_cal == 0) & (~cal_late)], 0.10)
    q0_late = conformal_quantile(p_cal[(y_cal == 0) & cal_late], 0.10)
    q1_ontime = conformal_quantile(1.0 - p_cal[(y_cal == 1) & (~cal_late)], 0.10)
    q1_late = conformal_quantile(1.0 - p_cal[(y_cal == 1) & cal_late], 0.10)
    grp_inc0 = np.where(test_late, p_test <= q0_late, p_test <= q0_ontime)
    grp_inc1 = np.where(test_late, (1.0 - p_test) <= q1_late, (1.0 - p_test) <= q1_ontime)

    policy_sets: dict[str, tuple[str, np.ndarray, np.ndarray]] = {
        "always_auto_050": ("Always auto (p >= 0.50)", p_test < 0.50, p_test >= 0.50),
        "cost_thresh_016": ("Cost threshold (p >= 0.16, 0% review)", p_test < 0.16, p_test >= 0.16),
        "adhoc_band_20_55": ("Ad-hoc review band (0.20 <= p < 0.55)", p_test < 0.55, p_test >= 0.20),
        "split_conformal_marginal": ("Split Conformal marginal (α = 0.10)", p_test <= q_marg, (1.0 - p_test) <= q_marg),
        "mondrian_conformal_10_10": ("Mondrian Conformal (α0=0.10, α1=0.10)", p_test <= q0_10, (1.0 - p_test) <= q1_10),
        "mondrian_group_pay0": ("Group-Mondrian (y × PAY_0≥1, α=0.10)", grp_inc0, grp_inc1),
        "mondrian_asym_10_05": ("Mondrian Risk-Asym (α0=0.10, α1=0.05)", p_test <= q0_10, (1.0 - p_test) <= q1_05),
    }

    in_dist_results = [
        evaluate_prediction_sets(pid, lbl, i0, i1, y_test)
        for pid, (lbl, i0, i1) in policy_sets.items()
    ]

    # Paired bootstrap CIs comparing Mondrian vs Marginal and Always-Auto
    l_marg = per_row_loss(policy_sets["split_conformal_marginal"][1], policy_sets["split_conformal_marginal"][2], y_test)
    l_mond = per_row_loss(policy_sets["mondrian_conformal_10_10"][1], policy_sets["mondrian_conformal_10_10"][2], y_test)
    l_auto = per_row_loss(policy_sets["always_auto_050"][1], policy_sets["always_auto_050"][2], y_test)
    l_grp = per_row_loss(policy_sets["mondrian_group_pay0"][1], policy_sets["mondrian_group_pay0"][2], y_test)

    paired_boot = {
        "mondrian_vs_marginal": paired_bootstrap_loss_delta(l_mond, l_marg, seed=0),
        "mondrian_vs_always_auto": paired_bootstrap_loss_delta(l_mond, l_auto, seed=1),
        "group_mondrian_vs_marginal": paired_bootstrap_loss_delta(l_grp, l_marg, seed=2),
    }

    # Sensitivity across human-review cost (€5, €20, €50, €100) and missed-default cost (€250, €500, €1,000)
    cost_sensitivity: list[dict[str, Any]] = []
    for fn_c, rev_c, scenario in [
        (500.0, 5.0, "Low review cost (€5) / €500 FN"),
        (500.0, 20.0, "Baseline (€20 review / €500 FN)"),
        (500.0, 50.0, "High review cost (€50) / €500 FN"),
        (500.0, 100.0, "Expensive review (€100) / €500 FN"),
        (1000.0, 20.0, "High default severity (€1,000 FN / €20 rev)"),
        (250.0, 20.0, "Low default severity (€250 FN / €20 rev)"),
    ]:
        row: dict[str, Any] = {"scenario": scenario, "fn_cost_eur": fn_c, "review_cost_eur": rev_c}
        for pid in ("always_auto_050", "split_conformal_marginal", "mondrian_conformal_10_10", "mondrian_group_pay0", "mondrian_asym_10_05"):
            _, i0, i1 = policy_sets[pid]
            row[pid] = round(float(per_row_loss(i0, i1, y_test, fn_cost=fn_c, fp_cost=80.0, review_cost=rev_c).sum()), 2)
        cost_sensitivity.append(row)

    # ---- Part B: Cross-variable subgroup audit (LIMIT_BAL x PAY_0) ----
    subgroup_audit = audit_subgroups(
        test_df,
        y_test,
        {
            "split_conformal_marginal": (policy_sets["split_conformal_marginal"][1], policy_sets["split_conformal_marginal"][2]),
            "mondrian_conformal_10_10": (policy_sets["mondrian_conformal_10_10"][1], policy_sets["mondrian_conformal_10_10"][2]),
            "mondrian_group_pay0": (policy_sets["mondrian_group_pay0"][1], policy_sets["mondrian_group_pay0"][2]),
        },
    )

    # ---- Part C: Real domain shift (LIMIT_BAL >= 140k -> LIMIT_BAL < 140k, 14,541 shifted clients) ----
    src = df[df["LIMIT_BAL"] >= 140_000].reset_index(drop=True)
    tgt = df[df["LIMIT_BAL"] < 140_000].reset_index(drop=True)
    tgt = tgt.iloc[np.random.default_rng(7).permutation(len(tgt))].reset_index(drop=True)

    xs_all, ys_all = build_credit_features(src), src["target"].to_numpy(int)
    xt_all, yt_all = build_credit_features(tgt), tgt["target"].to_numpy(int)

    s_idx0 = np.random.default_rng(1).permutation(np.where(ys_all == 0)[0])
    s_idx1 = np.random.default_rng(1).permutation(np.where(ys_all == 1)[0])
    s_tr = np.concatenate([s_idx0[: int(0.75 * len(s_idx0))], s_idx1[: int(0.75 * len(s_idx1))]])
    s_ca = np.concatenate([s_idx0[int(0.75 * len(s_idx0)) :], s_idx1[int(0.75 * len(s_idx1)) :]])

    m_shift = fit_irls_logreg(xs_all[s_tr], ys_all[s_tr], l2=10.0)
    ps_ca = m_shift.predict_proba(xs_all[s_ca])
    ys_ca = ys_all[s_ca]
    ps_t = m_shift.predict_proba(xt_all)

    qs_m = conformal_quantile(np.where(ys_ca == 1, 1.0 - ps_ca, ps_ca), 0.10)
    qs0 = conformal_quantile(ps_ca[ys_ca == 0], 0.10)
    qs1 = conformal_quantile(1.0 - ps_ca[ys_ca == 1], 0.10)
    aci0, aci1 = run_adaptive_mondrian_aci(ps_ca[ys_ca == 0], 1.0 - ps_ca[ys_ca == 1], ps_t, yt_all, alpha_target=0.10, gamma=0.005)

    domain_shift_results = [
        evaluate_prediction_sets("shift_static_marginal", "Static Split Conformal (marginal α=0.10)", ps_t <= qs_m, (1.0 - ps_t) <= qs_m, yt_all),
        evaluate_prediction_sets("shift_static_mondrian", "Static Mondrian Conformal (α=0.10)", ps_t <= qs0, (1.0 - ps_t) <= qs1, yt_all),
        evaluate_prediction_sets("shift_adaptive_mondrian_aci", "Online Adaptive Mondrian ACI (γ=0.005)", aci0, aci1, yt_all),
    ]

    return {
        "dataset": {
            "name": "UCI Default of Credit Card Clients",
            "doi": "10.24432/C55S3H",
            "licence": "CC BY 4.0",
            "provenance": "100% real public banking records (no synthetic data)",
            "total_rows": int(len(df)),
            "default_rate": round(float(y_all.mean()), 4),
            "splits": {"train": int(len(tr_idx)), "calibration": int(len(ca_idx)), "test": int(len(te_idx))},
            "base_model": {
                "type": "Pure-NumPy L2-IRLS Logistic Regression (26 engineered credit features)",
                "test_roc_auc": round(roc_auc_score_np(y_test, p_test), 4),
                "test_pr_auc": round(average_precision_np(y_test, p_test), 4),
                "test_brier": round(brier_score_np(y_test, p_test), 4),
                "test_ece": round(ece_score_np(y_test, p_test), 4),
            },
            "unit_economics": {"missed_default_fn_eur": 500.0, "false_decline_fp_eur": 80.0, "human_review_eur": 20.0},
        },
        "conformal_quantiles": {
            "marginal_q_010": round(q_marg, 4),
            "mondrian_q0_010": round(q0_10, 4),
            "mondrian_q1_010": round(q1_10, 4),
            "mondrian_q1_005": round(q1_05, 4),
        },
        "in_distribution_policies": in_dist_results,
        "paired_bootstrap": paired_boot,
        "cost_sensitivity": cost_sensitivity,
        "cross_variable_subgroups_limit_x_pay0": subgroup_audit,
        "domain_shift_limit_ge_140k_to_lt_140k": {
            "source_rows": int(len(src)),
            "source_default_rate": round(float(ys_all.mean()), 4),
            "target_rows": int(len(tgt)),
            "target_default_rate": round(float(yt_all.mean()), 4),
            "policies": domain_shift_results,
        },
    }
