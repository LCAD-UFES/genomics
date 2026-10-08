"""Association tests and online error control, numpy only.

* :func:`association` regresses the phenotype on an allele dosage plus covariates (ancestry PCs, sex):
  logistic (IRLS) for a binary phenotype, ordinary least squares for a quantitative one. The p-value
  is the two-sided Wald test of the dosage coefficient.
* :class:`AlphaInvesting` (Foster & Stine, JRSS-B 2008) controls the marginal FDR of a *sequence* of
  tests whose number is not fixed in advance: each test spends part of an alpha-wealth, each discovery
  earns a payout. Starting from ``W0 = alpha * (1 - alpha)`` with payout ``alpha``, mFDR <= alpha.
  The verifier tests a hypothesis' biomarkers in the order the policy ranked them, so a policy that
  puts weak guesses first runs out of wealth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


def normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _design(dosage: np.ndarray, covariates: Optional[np.ndarray]) -> np.ndarray:
    cols = [np.ones_like(dosage, dtype=float), dosage.astype(float)]
    if covariates is not None and covariates.size:
        cols.extend(np.asarray(covariates, float).T)
    return np.column_stack(cols)


def association(phenotype: np.ndarray, dosage: np.ndarray, covariates: Optional[np.ndarray] = None,
                binary: bool = True, max_iter: int = 30) -> Dict[str, float]:
    """{beta, se, z, p, n, maf} of the dosage term; ``p`` is 1.0 when the test cannot be run."""
    y = np.asarray(phenotype, float)
    g = np.asarray(dosage, float)
    keep = np.isfinite(y) & np.isfinite(g)
    if covariates is not None:
        covariates = np.asarray(covariates, float)
        keep &= np.all(np.isfinite(covariates), axis=1)
        covariates = covariates[keep]
    y, g = y[keep], g[keep]
    n = int(y.size)
    af = float(g.mean() / 2.0) if n else 0.0
    out = {"beta": 0.0, "se": float("inf"), "z": 0.0, "p": 1.0, "n": n, "maf": min(af, 1.0 - af)}
    if n < 20 or g.std() == 0 or (binary and (y.min() == y.max())):
        return out
    X = _design(g, covariates)
    try:
        if binary:
            beta = np.zeros(X.shape[1])
            for _ in range(max_iter):
                eta = np.clip(X @ beta, -30, 30)
                mu = 1.0 / (1.0 + np.exp(-eta))
                w = np.maximum(mu * (1 - mu), 1e-10)
                step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - mu))
                beta = beta + step
                if np.max(np.abs(step)) < 1e-8:
                    break
            eta = np.clip(X @ beta, -30, 30)
            mu = 1.0 / (1.0 + np.exp(-eta))
            cov = np.linalg.inv(X.T @ (X * np.maximum(mu * (1 - mu), 1e-10)[:, None]))
        else:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            sigma2 = float(resid @ resid) / max(n - X.shape[1], 1)
            cov = sigma2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return out
    se = float(math.sqrt(max(cov[1, 1], 0.0)))
    if not np.isfinite(beta[1]) or se == 0 or not np.isfinite(se):
        return out
    z = float(beta[1] / se)
    out.update(beta=float(beta[1]), se=se, z=z, p=normal_two_sided_p(z))
    return out


def score_tests(phenotype: np.ndarray, dosages: np.ndarray, covariates: Optional[np.ndarray] = None, binary: bool = True) -> Dict[str, np.ndarray]:
    """Score tests of many variants at once (one null fit): {z, p, beta} per row of ``dosages``.

    ``beta`` is the one-step estimate U / V (log-odds per allele for a binary phenotype), close to the
    Wald estimate for small effects. Used for scans; the verifier uses :func:`association`.
    """
    y = np.asarray(phenotype, float)
    G = np.asarray(dosages, float)
    n = y.size
    X = np.column_stack([np.ones(n)] + ([np.asarray(covariates, float)] if covariates is not None and covariates.size else []))
    if binary:
        beta = np.zeros(X.shape[1])
        for _ in range(30):
            mu = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
            w = np.maximum(mu * (1 - mu), 1e-10)
            step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - mu))
            beta += step
            if np.max(np.abs(step)) < 1e-8:
                break
        mu = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = np.maximum(mu * (1 - mu), 1e-10)
        resid, scale = y - mu, 1.0
    else:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        w = np.ones(n)
        scale = float(resid @ resid) / max(n - X.shape[1], 1)
    XtWX_inv = np.linalg.inv(X.T @ (X * w[:, None]))
    U = G @ resid
    GW = G * w[None, :]
    V = scale * (np.einsum("ij,ij->i", GW, G) - np.einsum("ij,jk,ik->i", GW @ X, XtWX_inv, GW @ X))
    V = np.maximum(V, 1e-12)
    z = U / np.sqrt(V)
    p = np.asarray([normal_two_sided_p(float(v)) for v in z])
    return {"z": z, "p": p, "beta": U / V * (1.0 if binary else scale)}


@dataclass
class AlphaInvesting:
    alpha: float = 0.05
    spend_fraction: float = 0.5   # each test spends this share of the current wealth
    wealth: float = field(default=-1.0)
    history: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.wealth < 0:
            self.wealth = self.alpha * (1.0 - self.alpha)

    @property
    def exhausted(self) -> bool:
        return self.wealth <= 1e-12

    def next_level(self) -> float:
        """The level of the next test: alpha_j / (1 - alpha_j) <= wealth always holds, and alpha_j <= alpha."""
        if self.exhausted:
            return 0.0
        spend = self.spend_fraction * self.wealth
        return min(self.alpha, spend / (1.0 + spend))  # capped: never laxer than a single test at alpha

    def test(self, p: float) -> bool:
        level = self.next_level()
        reject = level > 0 and p <= level
        if reject:
            self.wealth += self.alpha
        elif level > 0:
            self.wealth -= level / (1.0 - level)
        self.history.append({"p": float(p), "level": level, "reject": float(reject), "wealth": self.wealth})
        return reject
