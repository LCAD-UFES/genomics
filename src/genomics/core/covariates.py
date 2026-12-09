"""Per-sample covariates (age, sex, cohort, ancestry...) as a design matrix.

Shared by the covariate controls of the genotype predictor: the covariate-only baseline
(:mod:`genomics.predictors.genotype_based.analysis.covariate_baseline`) and residualized targets
(``output.residualized_targets``). Covariates are fields of each sample's metadata
(``dataset_metadata.json`` -> ``individuals_pedigree``): numeric fields enter as they are,
text fields as indicator columns with the first level (in sorted order) as reference.

Only standard numeric types are accepted as numbers; everything else (``None``, ``"NA"``,
``"x"``...) is missing, and a sample missing any covariate is dropped by :func:`design_matrix`.
pandas is imported lazily so importing this module stays cheap.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def numeric(value: Any) -> Optional[float]:
    """``value`` as a finite float, else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def design_matrix(
    records: Mapping[str, Mapping[str, Any]],
    covariates: Sequence[str],
    sample_ids: Optional[Iterable[str]] = None,
    levels: Optional[Mapping[str, Sequence[str]]] = None,
) -> Tuple[Any, Dict[str, List[str]]]:
    """Design matrix (DataFrame, one row per complete sample, no intercept) and its levels.

    ``records`` maps sample id -> metadata. A covariate is numeric when every present value of
    it is numeric, categorical otherwise. ``levels`` (as returned by a previous call) fixes the
    categories, so a matrix for validation / test samples gets the training columns: unseen
    categories become all-zero rows of the indicators.
    """
    import pandas as pd

    ids = list(sample_ids) if sample_ids is not None else list(records)
    raw = pd.DataFrame({c: [records.get(s, {}).get(c) for s in ids] for c in covariates}, index=ids)
    levels = {k: list(v) for k, v in (levels or {}).items()}
    columns: Dict[str, Any] = {}
    complete = pd.Series(True, index=ids)
    for name in covariates:
        values = raw[name]
        present = values.notna() & (values.astype(str).str.strip() != "")
        as_numbers = values.map(numeric)
        if name not in levels and as_numbers[present].notna().all():
            columns[name] = as_numbers.astype(float)
            complete &= as_numbers.notna()
            continue
        text = values.where(present).map(lambda v: None if pd.isna(v) else str(v))
        if name not in levels:
            levels[name] = sorted({v for v in text if v is not None})
        complete &= text.notna()
        for level in levels[name][1:]:  # first level is the reference
            columns[f"{name}={level}"] = (text == level).astype(float)
    matrix = pd.DataFrame(columns, index=ids)
    return matrix[complete.values], levels


def target_values(records: Mapping[str, Mapping[str, Any]], field: str, sample_ids: Iterable[str]) -> Dict[str, float]:
    """``{sample: numeric value of field}`` for the samples where it is numeric."""
    out = {}
    for sample in sample_ids:
        value = numeric(records.get(sample, {}).get(field))
        if value is not None:
            out[sample] = value
    return out


RESIDUAL_CLASSES = ("low", "high")


def residualize(
    records: Mapping[str, Mapping[str, Any]],
    field: str,
    covariates: Sequence[str],
    train_ids: Iterable[str],
    sample_ids: Iterable[str],
    transform: str = "none",
) -> Dict[str, Any]:
    """Residualize a numeric ``field`` on ``covariates``, fitted on the training samples only.

    Ordinary least squares (scikit-learn) of the (optionally ``log``-transformed) field on the
    covariates, fitted on ``train_ids``; every sample of ``sample_ids`` with the field and all
    covariates gets its residual, and the class ``high`` when the residual is above the median
    of the *training* residuals, else ``low``. Nothing about the validation / test samples
    enters the fit or the threshold. This is the Frisch-Waugh-Lovell idea: what is left of the
    trait once age, sex, cohort and ancestry are accounted for.

    Returns ``{"labels", "residuals", "threshold", "coefficients", "intercept", "levels",
    "n_train", "r2_train"}``.
    """
    from sklearn.linear_model import LinearRegression

    if transform not in ("none", "log"):
        raise ValueError(f"unknown transform {transform!r} (none, log)")

    def values(ids: Iterable[str]) -> Dict[str, float]:
        out = target_values(records, field, ids)
        if transform == "log":
            out = {s: math.log(v) for s, v in out.items() if v > 0}
        return out

    train_y = values(train_ids)
    X_train, levels = design_matrix(records, covariates, list(train_y))
    if len(X_train) < X_train.shape[1] + 2:
        raise ValueError(f"only {len(X_train)} training samples with {field!r} and every covariate")
    y_train = [train_y[s] for s in X_train.index]
    model = LinearRegression().fit(X_train.to_numpy(dtype=float), y_train)
    train_resid = [y - p for y, p in zip(y_train, model.predict(X_train.to_numpy(dtype=float)))]
    threshold = float(statistics.median(train_resid))

    all_y = values(sample_ids)
    X_all, _ = design_matrix(records, covariates, list(all_y), levels=levels)
    pred = model.predict(X_all.to_numpy(dtype=float)) if len(X_all) else []
    residuals = {s: float(all_y[s] - p) for s, p in zip(X_all.index, pred)}
    return {
        "labels": {s: RESIDUAL_CLASSES[1] if r > threshold else RESIDUAL_CLASSES[0] for s, r in residuals.items()},
        "residuals": residuals,
        "threshold": threshold,
        "coefficients": dict(zip(X_train.columns, (float(c) for c in model.coef_))),
        "intercept": float(model.intercept_),
        "levels": levels,
        "n_train": len(X_train),
        "r2_train": float(model.score(X_train.to_numpy(dtype=float), y_train)),
    }


def _present(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return value is not None
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return str(value).strip() != ""


def residualizable(record: Mapping[str, Any], field: str, covariates: Sequence[str], transform: str = "none") -> bool:
    """Whether a sample has a usable numeric ``field`` and a value for every covariate."""
    value = numeric(record.get(field))
    if value is None or (transform == "log" and value <= 0):
        return False
    return all(_present(record.get(c)) for c in covariates)
