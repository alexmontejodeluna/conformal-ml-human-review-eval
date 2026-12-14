# When should a production ML model ask a human?

[![tests](https://github.com/alexmontejodeluna/conformal-ml-human-review-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/conformal-ml-human-review-eval/actions/workflows/tests.yml)

High-stakes business models—such as creditworthiness scoring (listed under Annex III, point 5(b) of the EU AI Act, where Article 14 requires effective human oversight)—should not force an automated accept/reject verdict on borderline applicants. Teams usually escalate cases using an ad-hoc probability band (`0.20 ≤ p < 0.55`) or standard **Split Conformal Prediction** targeting `90%` coverage (`α = 0.10`).

This repository measures both—against **Class-Conditional (Mondrian) Conformal**, **Group-Conditional Mondrian**, and **Online Adaptive Conformal Inference (ACI)**—on **30,000 real credit card clients** (UCI Default of Credit Card Clients, Yeh & Lien 2009, CC BY 4.0, **zero synthetic rows**), running 100% locally on CPU in pure NumPy. It also audits **cross-variable subgroup intersections (`LIMIT_BAL × PAY_0`)** and **real domain shift (`LIMIT_BAL ≥ 140k → < 140k`, 14,541 clients)**.

- **Base model (100% pure NumPy, deterministic across OS):** L2-regularised Newton-IRLS logistic regression over 26 engineered credit-utilization, payment-ratio, and delinquency-history features (`17,999` train / `6,000` calibration / `6,001` test; test `ROC-AUC = 0.775`, `PR-AUC = 0.544`, `Brier = 0.1351`, `ECE = 0.0137`).
- **Prediction sets as operational routing:** `{0} → AUTO_APPROVE`, `{1} → AUTO_REJECT`, `{0, 1}` or `{}` → `ESCALATE_HUMAN`.
- **Unit economics & sensitivity:** baseline `€500` per missed default (`FN`), `€80` per false auto-decline (`FP`), `€20` per human review—tested across review costs from `€5` to `€100` and default losses from `€250` to `€1,000`.

![Conformal human-oversight loss, defaulter coverage, and cross-variable subgroup audit](assets/conformal_oversight_overview.png)

## Results

Every number below comes from [`results/metrics.json`](results/metrics.json) (exact reproducibility verified by `pytest`).

### 1. In-distribution selective automation (`6,001` real held-out clients, `22.1%` default rate, target `α = 0.10`)

| Policy | Overall cov | Non-default (`y=0`) cov | Defaulter (`y=1`) cov | Automated | Escalated | Missed defaults (`FN`) | False declines (`FP`) | Expected loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always auto (`p ≥ 0.50`) | 82.1% | 95.8% | 33.9% | 100.0% | 0.0% | 878 | 196 | €454,680 |
| Cost threshold (`p ≥ 0.16`, 0% review) | 68.5% | 67.5% | 71.7% | 100.0% | 0.0% | 376 | 1,517 | €309,360 |
| Ad-hoc band (`0.20 ≤ p < 0.55`) | 89.5% | 96.5% | 64.9% | 78.1% | 21.9% | 466 | 166 | €272,540 |
| **Split Conformal marginal (`α = 0.10`)** | **89.9%** | **99.0%** | **57.8%** | 78.7% | 21.3% | **560** | 46 | **€309,280** |
| **Mondrian Conformal (`α0=0.10, α1=0.10`)** | **90.8%** | **91.0%** | **90.0%** | 46.8% | 53.2% | **133** | 418 | **€163,760** |
| Group-Mondrian (`y × PAY_0≥1`, `α = 0.10`) | 90.4% | 90.5% | 90.1% | 35.3% | 64.7% | 131 | 446 | €178,800 |
| Mondrian Risk-Asym (`α0=0.10, α1=0.05`) | 91.8% | 91.0% | 94.6% | 35.2% | 64.8% | 72 | 418 | €147,200 |

Paired bootstrap over the 6,001 clients (1,000 resamples): **Mondrian Conformal (`α0=0.10, α1=0.10`)** cuts expected loss by **−€145,520** vs Marginal Split Conformal (`95% CI: [−€165,242, −€126,593]`, `p < 0.001`) and by **−€290,920** vs always-auto (`p < 0.001`).

### 2. Cross-variable subgroup audit (`LIMIT_BAL × PAY_0`)

Checking joint feature intersections—not just overall coverage or single columns—exposes blind spots in *both* Marginal and plain Class-Conditional Mondrian:

| Subgroup (`LIMIT_BAL × PAY_0`, `n = 6,001`) | Default rate | Marginal `y=1` cov | Mondrian `y=1` cov | Mondrian `y=0` cov | Group-Mondrian `y=1` cov | Group-Mondrian `y=0` cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low limit (`<100k`) & On-time (`PAY_0 ≤ 0`, `n=1,607`) | 18.4% | **23.6%** | 97.6% | 97.4% | 99.0% | 81.6% |
| Low limit (`<100k`) & Late (`PAY_0 ≥ 1`, `n=671`) | 55.9% | 99.5% | 100.0% | **15.9%** | 97.6% | **87.2%** |
| High limit (`≥100k`) & On-time (`PAY_0 ≤ 0`, `n=3,075`) | 11.6% | **13.2%** | **64.7%** | 99.7% | **81.2%** | 94.6% |
| High limit (`≥100k`) & Late (`PAY_0 ≥ 1`, `n=648`) | 46.3% | 92.7% | 100.0% | 63.5% | 82.7% | 94.5% |

### 3. Real domain shift (`LIMIT_BAL ≥ 140k → < 140k`, `14,541` shifted clients)

Training and calibrating on higher-limit clients (`15,459` rows, `16.1%` default rate) and scoring lower-limit clients (`14,541` rows, `28.6%` default rate) breaks static exchangeability:

| Shifted-stream policy (`n = 14,541`, target `90%`) | Overall cov | `y=0` cov | `y=1` cov | Missed defaults (`FN`) | False declines (`FP`) | Auto error | Expected loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Split Conformal (marginal `α = 0.10`) | 85.5% | 96.0% | **59.1%** | 1,699 | 415 | 18.2% | €941,640 |
| Static Mondrian Conformal (`α = 0.10`) | 82.5% | **76.4%** | 97.5% | 102 | **2,448** | **41.3%** | €414,120 |
| **Online Adaptive Mondrian ACI (`γ = 0.005`)** | **90.2%** | **89.8%** | **90.9%** | 377 | **1,054** | **22.8%** | €438,320 |

## What I found

**Standard "90% coverage" Split Conformal failed on the exact class that costs money.** Marginal Split Conformal hit `89.9%` overall coverage on the nose—by covering `99.0%` of non-defaulters and **only `57.8%` of real defaulters**. It silently auto-approved `560` defaulters and ended at `€309,280` expected loss, indistinguishable from a zero-review cost threshold (`€309,360`).

**Class-Conditional (Mondrian) Conformal cut expected loss by 47.1% (`€309,280 → €163,760`).** Calibrating separate nonconformity quantiles per class (`q0 = 0.3302`, `q1 = 0.8958`) hit `91.0%` on non-defaulters and `90.0%` on defaulters, cutting missed defaulters **76.3%** (`560 → 133`). Risk-asymmetric Mondrian (`α1 = 0.05`) pushed missed defaulters down to `72` (`€147,200` loss) at `64.8%` human review.

**Checking cross-variable intersections caught a failure even inside Mondrian.** Plain Mondrian auto-rejected `84.1%` of non-defaulters inside `Low limit × Late` (`y0` coverage collapsed to `15.9%`) while leaving `High limit × On-time` defaulters at `64.7%`. Stratifying calibration on `(y × PAY_0 ≥ 1)` (**Group-Mondrian**) rescued `Low limit × Late` non-defaulter coverage from `15.9% → 87.2%` and raised `High limit × On-time` defaulter coverage to `81.2%`—at the cost of `+11.5` points more human reviews (`53.2% → 64.7%`).

**Where Mondrian stops paying off (cost sensitivity):**

| Unit-economics scenario (`6,001` clients) | Always auto | Marginal Conformal | Mondrian (`α=0.10`) | Group-Mondrian | Mondrian (`α1=0.05`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Review `€5` / FN `€500` | €454,680 | €290,080 | €115,895 | €120,585 | **€88,880** |
| Review `€20` / FN `€500` (baseline) | €454,680 | €309,280 | €163,760 | €178,800 | **€147,200** |
| Review `€50` / FN `€500` | €454,680 | €347,680 | **€259,490** | €295,230 | €263,840 |
| Review `€100` / FN `€500` | €454,680 | **€411,680** | €419,040 | €489,280 | €458,240 |
| Review `€20` / FN `€1,000` | €893,680 | €589,280 | €230,260 | €244,300 | **€183,200** |

Mondrian strictly dominates when human review costs up to `~€95` per case (for a `€500` missed-default cost); above that break-even point, escalating 53% of volume costs more than the errors saved.

**Under real domain shift, static conformal breaks and Online ACI restores coverage without retraining.** Moving from `LIMIT_BAL ≥ 140k` to `< 140k` dropped Static Mondrian `y0` coverage to `76.4%` (`2,448` false auto-declines). Online Adaptive Mondrian ACI (`γ = 0.005`) restored `89.8%` `y0` and `90.9%` `y1` coverage and cut false declines by **57%** (`2,448 → 1,054`).

## Audit your own model's probability CSVs

```bash
pip install -e .
confgate check calibration_probs.csv test_probs.csv --target-col y --prob-col p_hat --alpha 0.10 --alpha-pos 0.05
```

## Reproduce

```bash
pip install -e ".[dev]"
python -m confgate.cli download   # downloads UCI Credit Default (30,000 rows) & verifies SHA-256
python -m confgate.cli run        # writes results/metrics.json (~1 second on CPU)
python -m confgate.cli report
python -m confgate.cli plot
python -m pytest -q
```

## Limitations

- **Human reviewer accuracy assumption:** the expected-loss formula treats escalated human reviews as resolving the case at fixed cost (`€20`). Real credit analysts also make errors and have throughput caps; production queues should rank escalated cases by expected value of review (`p × FN_cost`).
- **One dataset and one base classifier:** UCI Default of Credit Card Clients (Taiwan, 2005) uses a single pure-NumPy L2-IRLS logistic model (`AUC 0.775`). Stronger tree models shrink conformal prediction sets (fewer escalations) without changing the mathematical contrast between marginal and class-conditional coverage.
- **ACI label delay:** the domain-shift ACI stream updates `α_t` immediately after each observation; in credit workflows where defaults settle after 30–90 days, ACI must operate on delayed label batches.
- **Regulatory note:** EU AI Act Annex III high-risk creditworthiness systems have compliance extended to December 2, 2027 under Regulation (EU) 2026/1744; conformal abstention is a technical building block for Article 14 human oversight, not legal compliance on its own.

## References

- Yeh, I.-C., & Lien, C.-H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients*. Expert Systems with Applications, 36(2), 2473–2480. Dataset: UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H (CC BY 4.0).
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World* (Mondrian conformal prediction).
- Gibbs, I., & Candès, E. (2021). *Adaptive Conformal Inference Under Distribution Shift*. NeurIPS.

## Licence

Code: MIT. Real dataset: UCI Default of Credit Card Clients, CC BY 4.0; details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
