"""CLI for confgate: download, run, report, plot, and check (on any calibration/test probability CSV)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import conformal_quantile, evaluate_prediction_sets, run_full_benchmark
from .data import download_credit_default, load_credit_default


def _cmd_download(args: argparse.Namespace) -> int:
    p = download_credit_default(Path(args.data_dir), force=args.force)
    print(f"Verified dataset ready: {p}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    xls = download_credit_default(Path(args.data_dir))
    df = load_credit_default(xls)
    metrics = run_full_benchmark(df)
    out = Path(args.results_dir) / "metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    met_path = Path(args.results_dir) / "metrics.json"
    if not met_path.exists():
        print(f"Missing {met_path}", file=sys.stderr)
        return 1
    m = json.loads(met_path.read_text(encoding="utf-8"))
    header = f"{'Policy':40s} {'Cov':>6s} {'y0':>6s} {'y1':>6s} {'Auto':>6s} {'Esc':>6s} {'FN':>5s} {'FP':>5s} {'Loss €':>10s}"
    print(header)
    print("-" * len(header))
    for p in m["in_distribution_policies"]:
        print(
            f"{p['label']:40s} {p['marginal_coverage']*100:5.1f}% {p['non_default_coverage_y0']*100:5.1f}% "
            f"{p['default_coverage_y1']*100:5.1f}% {p['automation_rate']*100:5.1f}% {p['escalation_rate']*100:5.1f}% "
            f"{p['missed_defaults_fn']:5d} {p['false_declines_fp']:5d} {p['expected_loss_eur']:10,.0f}"
        )
    print("\nReal domain shift (LIMIT_BAL >= 140k -> < 140k, n=14,541):")
    for p in m["domain_shift_limit_ge_140k_to_lt_140k"]["policies"]:
        print(
            f"  {p['label']:42s} cov={p['marginal_coverage']*100:5.1f}% "
            f"(y0={p['non_default_coverage_y0']*100:5.1f}%, y1={p['default_coverage_y1']*100:5.1f}%) "
            f"FN={p['missed_defaults_fn']:4d} FP={p['false_declines_fp']:4d} loss=€{p['expected_loss_eur']:,.0f}"
        )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .plot import generate_overview_plot

    out = generate_overview_plot(Path(args.results_dir) / "metrics.json", Path(args.output))
    print(f"Wrote chart: {out}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    """Calibrate marginal vs Mondrian conformal thresholds on a calibration CSV and audit a test CSV."""
    cal_df = pd.read_csv(args.cal_csv)
    test_df = pd.read_csv(args.test_csv)
    y_cal = cal_df[args.target_col].to_numpy(int)
    p_cal = cal_df[args.prob_col].to_numpy(float)
    y_test = test_df[args.target_col].to_numpy(int)
    p_test = test_df[args.prob_col].to_numpy(float)

    q_m = conformal_quantile(np.where(y_cal == 1, 1.0 - p_cal, p_cal), args.alpha)
    q0 = conformal_quantile(p_cal[y_cal == 0], args.alpha)
    q1 = conformal_quantile(1.0 - p_cal[y_cal == 1], args.alpha_pos or args.alpha)

    res_marg = evaluate_prediction_sets("marginal", "Split Conformal (marginal)", p_test <= q_m, (1.0 - p_test) <= q_m, y_test)
    res_mond = evaluate_prediction_sets("mondrian", "Mondrian Conformal (class-conditional)", p_test <= q0, (1.0 - p_test) <= q1, y_test)

    payload = {
        "alpha": args.alpha,
        "alpha_pos": args.alpha_pos or args.alpha,
        "quantiles": {"q_marginal": round(q_m, 4), "q0": round(q0, 4), "q1": round(q1, 4)},
        "marginal": res_marg,
        "mondrian": res_mond,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Marginal : cov={res_marg['marginal_coverage']*100:.1f}% (y0={res_marg['non_default_coverage_y0']*100:.1f}%, y1={res_marg['default_coverage_y1']*100:.1f}%) esc={res_marg['escalation_rate']*100:.1f}%")
        print(f"Mondrian : cov={res_mond['marginal_coverage']*100:.1f}% (y0={res_mond['non_default_coverage_y0']*100:.1f}%, y1={res_mond['default_coverage_y1']*100:.1f}%) esc={res_mond['escalation_rate']*100:.1f}%")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="confgate", description="Conformal prediction human-in-the-loop gate benchmark & CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    p_d = sub.add_parser("download", help="Download UCI Credit Default (30k) and verify SHA-256.")
    p_d.add_argument("--data-dir", default="data")
    p_d.add_argument("--force", action="store_true")
    p_d.set_defaults(func=_cmd_download)

    p_r = sub.add_parser("run", help="Run full benchmark and write results/metrics.json.")
    p_r.add_argument("--data-dir", default="data")
    p_r.add_argument("--results-dir", default="results")
    p_r.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report", help="Print benchmark summary table.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.set_defaults(func=_cmd_report)

    p_pl = sub.add_parser("plot", help="Generate assets/conformal_oversight_overview.png.")
    p_pl.add_argument("--results-dir", default="results")
    p_pl.add_argument("--output", default="assets/conformal_oversight_overview.png")
    p_pl.set_defaults(func=_cmd_plot)

    p_c = sub.add_parser("check", help="Compare marginal vs Mondrian conformal on any calibration/test probability CSVs.")
    p_c.add_argument("cal_csv")
    p_c.add_argument("test_csv")
    p_c.add_argument("--target-col", default="y")
    p_c.add_argument("--prob-col", default="p_hat")
    p_c.add_argument("--alpha", type=float, default=0.10)
    p_c.add_argument("--alpha-pos", type=float, default=None)
    p_c.add_argument("--json", action="store_true")
    p_c.set_defaults(func=_cmd_check)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
