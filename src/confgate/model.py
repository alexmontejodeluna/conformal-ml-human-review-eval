"""Pure-NumPy feature engineering, L2-regularized Newton-IRLS classifier, and probabilistic metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IRLSModel:
    weights: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xs = np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])
        z = np.clip(xs @ self.weights, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


def build_credit_features(frame: pd.DataFrame) -> np.ndarray:
    """Domain-engineered numeric, utilization, payment-ratio, and delinquency-history features."""
    limit = np.maximum(frame["LIMIT_BAL"].to_numpy(float), 1.0)
    pay_mat = frame[["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]].to_numpy(float)
    bill_mat = frame[["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]].to_numpy(float)
    pamt_mat = frame[["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]].to_numpy(float)

    pay0 = pay_mat[:, 0]
    util1 = np.clip(bill_mat[:, 0] / limit, -0.5, 2.0)
    util_mean = np.clip(bill_mat.mean(axis=1) / limit, -0.5, 2.0)
    pay_ratio1 = np.clip(pamt_mat[:, 0] / (np.maximum(bill_mat[:, 0], 0.0) + 100.0), 0.0, 2.0)
    max_delay = pay_mat.max(axis=1)
    n_delay_1m = (pay_mat >= 1).sum(axis=1).astype(float)
    n_delay_2m = (pay_mat >= 2).sum(axis=1).astype(float)
    pay_trend = pay_mat[:, 0] - pay_mat[:, 5]

    return np.column_stack([
        np.log1p(limit),
        frame["AGE"].to_numpy(float),
        (frame["SEX"].to_numpy(int) == 2).astype(float),
        (frame["EDUCATION"].to_numpy(int) == 1).astype(float),
        (frame["EDUCATION"].to_numpy(int) == 2).astype(float),
        (frame["EDUCATION"].to_numpy(int) == 3).astype(float),
        (frame["MARRIAGE"].to_numpy(int) == 1).astype(float),
        pay0,
        (pay0 == 1).astype(float),
        (pay0 == 2).astype(float),
        (pay0 >= 3).astype(float),
        (pay0 <= 0).astype(float),
        pay_mat[:, 1],
        pay_mat[:, 2],
        max_delay,
        n_delay_1m,
        n_delay_2m,
        pay_trend,
        util1,
        util_mean,
        pay_ratio1,
        np.log1p(np.maximum(bill_mat[:, 0], 0.0)),
        np.log1p(np.maximum(pamt_mat[:, 0], 0.0)),
        np.log1p(np.maximum(pamt_mat.mean(axis=1), 0.0)),
        (pay0 >= 2).astype(float) * util1,
        n_delay_2m * np.log1p(limit),
    ])


def fit_irls_logreg(x: np.ndarray, y: np.ndarray, l2: float = 10.0, max_iter: int = 25) -> IRLSModel:
    """Deterministic L2-regularized logistic regression via Newton-Raphson / IRLS."""
    mu = x.mean(axis=0)
    sd = np.where(x.std(axis=0) > 1e-8, x.std(axis=0), 1.0)
    xs = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    w = np.zeros(xs.shape[1], dtype=float)
    reg = np.eye(xs.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(xs @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = xs.T @ (p - y) + reg @ w
        hess = (xs.T * wt) @ xs + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return IRLSModel(weights=w, mean=mu, std=sd)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    ys = y_true[order]
    n_pos = int(ys.sum())
    n_neg = len(ys) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(ys) + 1, dtype=float)
    _, idx, counts = np.unique(y_score[order], return_index=True, return_counts=True)
    for start, cnt in zip(idx, counts):
        if cnt > 1:
            ranks[start : start + cnt] = ranks[start : start + cnt].mean()
    return float((ranks[ys == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    ys = y_true[order]
    n_pos = int(ys.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1, dtype=float)
    return float((prec * ys).sum() / n_pos)


def brier_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def ece_score_np(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_prob[mask]) - np.mean(y_true[mask])))
    return float(ece)
