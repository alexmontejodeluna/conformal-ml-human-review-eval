"""Unit, conformal-guarantee, CLI, and exact reproducibility tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from confgate.cli import main as cli_main
from confgate.conformal import conformal_quantile, run_adaptive_mondrian_aci, run_full_benchmark
from confgate.data import load_credit_default, xls_path_in

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "metrics.json"


def _dataset_present() -> bool:
    p = xls_path_in(REPO_ROOT / "data")
    alt = REPO_ROOT / "data" / "raw" / "default of credit card clients.xls"
    return p.exists() or alt.exists()


def test_split_conformal_finite_sample_coverage_on_exchangeable_scores() -> None:
    rng = np.random.default_rng(123)
    # 2,000 exchangeable calibration scores, 2,000 test scores from identical distribution
    cal_p = rng.beta(1.5, 4.0, size=2000)
    cal_y = (rng.random(2000) < cal_p).astype(int)
    test_p = rng.beta(1.5, 4.0, size=2000)
    test_y = (rng.random(2000) < test_p).astype(int)

    q_m = conformal_quantile(np.where(cal_y == 1, 1.0 - cal_p, cal_p), 0.10)
    cov_m = np.where(test_y == 1, (1.0 - test_p) <= q_m, test_p <= q_m).mean()
    assert 0.87 <= cov_m <= 0.93

    q0 = conformal_quantile(cal_p[cal_y == 0], 0.10)
    q1 = conformal_quantile(1.0 - cal_p[cal_y == 1], 0.10)
    cov0 = (test_p[test_y == 0] <= q0).mean()
    cov1 = ((1.0 - test_p[test_y == 1]) <= q1).mean()
    assert cov0 >= 0.87
    assert cov1 >= 0.85


def test_adaptive_mondrian_aci_recovers_coverage_under_shifted_stream() -> None:
    rng = np.random.default_rng(7)
    cal_s0 = rng.beta(1.0, 8.0, size=1000)
    cal_s1 = rng.beta(2.0, 3.0, size=400)
    # Shifted stream where positive probabilities are biased upwards
    n = 2500
    y = (rng.random(n) < 0.30).astype(int)
    p = np.where(y == 1, rng.beta(4.0, 2.0, size=n), rng.beta(2.5, 5.0, size=n))

    i0, i1 = run_adaptive_mondrian_aci(cal_s0, cal_s1, p, y, alpha_target=0.10, gamma=0.01)
    # After initial adaptation warmup (last 1,500 rows), class-conditional coverage should sit near 90%
    assert 0.85 <= i0[1000:][y[1000:] == 0].mean() <= 0.95
    assert 0.85 <= i1[1000:][y[1000:] == 1].mean() <= 0.95


def test_cli_check_on_csv_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(5)
    for name in ("cal.csv", "test.csv"):
        p = rng.beta(1.5, 5.0, size=600)
        y = (rng.random(600) < p).astype(int)
        pd.DataFrame({"y": y, "p_hat": p}).to_csv(tmp_path / name, index=False)

    rc = cli_main(["check", str(tmp_path / "cal.csv"), str(tmp_path / "test.csv"), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mondrian"]["default_coverage_y1"] >= payload["marginal"]["default_coverage_y1"]


@pytest.mark.skipif(not _dataset_present(), reason="UCI Credit Default dataset not downloaded")
def test_exact_reproducibility_against_committed_metrics() -> None:
    assert RESULTS_JSON.exists(), "results/metrics.json must be committed"
    committed = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    df = load_credit_default(xls_path_in(REPO_ROOT / "data"))
    assert len(df) == 30_000

    recomputed = run_full_benchmark(df)
    assert recomputed["in_distribution_policies"] == committed["in_distribution_policies"]
    assert recomputed["cross_variable_subgroups_limit_x_pay0"] == committed["cross_variable_subgroups_limit_x_pay0"]
    assert recomputed["domain_shift_limit_ge_140k_to_lt_140k"] == committed["domain_shift_limit_ge_140k_to_lt_140k"]

    pols = {p["id"]: p for p in recomputed["in_distribution_policies"]}
    # Marginal hides minority-class failure (<65% defaulter coverage), Mondrian fixes it (>=88%) and lowers expected loss
    assert pols["split_conformal_marginal"]["default_coverage_y1"] < 0.65
    assert pols["mondrian_conformal_10_10"]["default_coverage_y1"] >= 0.88
    assert pols["mondrian_conformal_10_10"]["expected_loss_eur"] < pols["split_conformal_marginal"]["expected_loss_eur"]
