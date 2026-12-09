"""Option 4 of the covariate controls: evaluate within strata (cohort, ancestry tertile...).

A model that only recognises the stratum of a sample (its ancestry, its cohort) and the
stratum's prevalence of the target scores above chance overall without learning anything about
individuals. This module splits the test predictions (``<split>_predictions.csv`` from the
evaluation) by strata of sample metadata and reports

* the metrics overall and inside each stratum (n, class counts, AUC, accuracy);
* the **stratified AUC**: the n-weighted mean of the within-stratum AUCs (strata where the AUC
  is undefined -- a single class -- are skipped);
* a **within-strata permutation test**: labels are shuffled inside each stratum, which keeps
  every stratum's class mix -- so whatever the model gains from the strata alone survives --
  and breaks the link between a sample and its label inside the stratum. The mean null AUC is
  what the strata give "for free"; the p-value is how often the null reaches the observed AUC.

Strata are metadata fields: text as is, numbers in tertiles (``--bins``).

    python -m genomics.predictors.genotype_based.analysis.stratified_evaluation \\
        --dataset-dir DATA --predictions RUN/test_predictions.csv --strata cohort,anc_afr \\
        --output RUN/stratified_evaluation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


def _auc(y: np.ndarray, proba: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        return float("nan")
    if proba.shape[1] == 2:
        return float(roc_auc_score(y, proba[:, 1]))
    present = np.unique(y)
    if len(present) < proba.shape[1]:
        return float("nan")
    return float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))


def stratified_evaluation(
    records: Mapping[str, Mapping[str, Any]],
    sample_ids: Sequence[str],
    labels: Sequence[str],
    proba: np.ndarray,
    classes: Sequence[str],
    strata_fields: Sequence[str],
    bins: int = 3,
    n_permutations: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    from genomics.predictors.genotype_based.data.splitting import sample_strata

    index = {c: i for i, c in enumerate(classes)}
    keep = [i for i, lab in enumerate(labels) if lab in index]
    ids = [sample_ids[i] for i in keep]
    y = np.array([index[labels[i]] for i in keep])
    proba = np.asarray(proba, dtype=float)[keep]
    strata = sample_strata(dict(records), ids, list(strata_fields), bins)
    s = np.array([strata[i] for i in ids])

    overall = {"n": int(len(y)), "auc": _auc(y, proba), "accuracy": float(np.mean(proba.argmax(1) == y))}
    per = {}
    weighted, weight = 0.0, 0
    for stratum in sorted(set(s.tolist())):
        m = s == stratum
        auc = _auc(y[m], proba[m])
        per[stratum] = {
            "n": int(m.sum()),
            "class_counts": {classes[k]: int((y[m] == k).sum()) for k in range(len(classes))},
            "auc": auc,
            "accuracy": float(np.mean(proba[m].argmax(1) == y[m])),
        }
        if not np.isnan(auc):
            weighted += auc * m.sum()
            weight += int(m.sum())

    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_permutations):
        perm = y.copy()
        for stratum in np.unique(s):
            m = np.where(s == stratum)[0]
            perm[m] = perm[rng.permutation(m)]
        null.append(_auc(perm, proba))
    null = np.array(null, dtype=float)
    valid = null[~np.isnan(null)]
    return {
        "classes": list(classes),
        "strata_fields": list(strata_fields),
        "overall": overall,
        "stratified_auc": float(weighted / weight) if weight else float("nan"),
        "strata": per,
        "within_strata_permutation": {
            "n_permutations": n_permutations,
            "null_auc_mean": float(valid.mean()) if len(valid) else float("nan"),
            "null_auc_95": float(np.percentile(valid, 95)) if len(valid) else float("nan"),
            "p_value": float((1 + np.sum(valid >= overall["auc"])) / (1 + len(valid))) if len(valid) else float("nan"),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    from genomics.predictors.genotype_based.analysis.covariate_baseline import load_predictions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True, help="<split>_predictions.csv from the evaluation")
    ap.add_argument("--strata", required=True, help="comma-separated metadata fields")
    ap.add_argument("--bins", type=int, default=3, help="quantile bins of numeric fields (default: tertiles)")
    ap.add_argument("--n-permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    meta = json.loads((args.dataset_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    pred = load_predictions(args.predictions)
    ids = list(pred["rows"])
    labels = [pred["rows"][s][0] for s in ids]
    proba = np.exp(np.stack([pred["rows"][s][1] for s in ids]))
    result = stratified_evaluation(
        meta.get("individuals_pedigree", {}), ids, labels, proba / proba.sum(1, keepdims=True), pred["classes"],
        [f.strip() for f in args.strata.split(",") if f.strip()], args.bins, args.n_permutations, args.seed,
    )
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
