"""Does model A predict better than model B on the same test samples? Paired comparison.

The question it answers for the AlphaGenome arms: does a network that sees AlphaGenome tracks
(A, e.g. ``feature_mode: signals_and_masks``) beat the same network that sees only the
genotype (B, ``masks_only``), trained on the same split? Two comparisons, on the test samples
both models scored:

* **raw** -- A's probabilities against B's;
* **adjusted** (with ``--dataset-dir``, ``--split-index``, ``--covariates`` and both models'
  validation predictions) -- "covariates + A" against "covariates + B", each built as in
  :mod:`covariate_baseline` (covariates fitted on train, recalibrated with the network's
  log-probabilities on validation). This is the comparison that says whether A adds anything
  beyond B *and* the covariates.

For each: the AUC (macro one-vs-rest for more than two classes), log loss and accuracy of both,
their difference A - B with a paired bootstrap 95% interval over test samples, and a paired
permutation p-value for the AUC: every sample's A and B predictions are swapped at random, which
is the null of two exchangeable models.

    python -m genomics.predictors.genotype_based.analysis.compare_models \\
        --a RUN_A/test_best_accuracy_predictions.csv --b RUN_B/test_best_accuracy_predictions.csv \\
        --a-val RUN_A/val_best_accuracy_predictions.csv --b-val RUN_B/val_best_accuracy_predictions.csv \\
        --dataset-dir DATA --split-index CACHE/split_index.json --target TARGET \\
        --covariates age,sex,cohort,anc_afr,anc_nam,anc_eas --output compare.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from genomics.predictors.genotype_based.analysis.covariate_baseline import _metrics, load_predictions


def paired_comparison(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    classes: Sequence[str],
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Metrics of A and B on the same samples and the paired difference A - B."""
    y, proba_a, proba_b = np.asarray(y), np.asarray(proba_a, float), np.asarray(proba_b, float)
    a, b = _metrics(y, proba_a, classes), _metrics(y, proba_b, classes)
    keys = ("auc", "log_loss", "accuracy")
    diff = {k: a[k] - b[k] for k in keys}
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = {k: [] for k in keys}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        ma, mb = _metrics(y[idx], proba_a[idx], classes), _metrics(y[idx], proba_b[idx], classes)
        for k in keys:
            boot[k].append(ma[k] - mb[k])
    null = []
    for _ in range(n_permutations):
        swap = rng.random(n) < 0.5
        pa = np.where(swap[:, None], proba_b, proba_a)
        pb = np.where(swap[:, None], proba_a, proba_b)
        null.append(_metrics(y, pa, classes)["auc"] - _metrics(y, pb, classes)["auc"])
    null = np.array(null, dtype=float)
    out = {"n": int(n), "a": a, "b": b, "a_minus_b": {}}
    for k in keys:
        entry = {"estimate": float(diff[k])}
        if n_bootstrap:
            entry["ci95"] = [float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5))]
        out["a_minus_b"][k] = entry
    if n_permutations:
        # two-sided: how often swapping the models moves the AUC difference this far from 0
        out["a_minus_b"]["auc"]["permutation_p"] = float(
            (1 + np.sum(np.abs(null) >= abs(diff["auc"]))) / (1 + len(null))
        )
    return out


def compare_predictions(pred_a: Dict[str, Any], pred_b: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """Raw comparison of two prediction tables on their common, labelled samples."""
    if pred_a["classes"] != pred_b["classes"]:
        raise ValueError(f"the two models have different classes: {pred_a['classes']} vs {pred_b['classes']}")
    classes = pred_a["classes"]
    index = {c: i for i, c in enumerate(classes)}
    ids = [s for s in pred_a["rows"] if s in pred_b["rows"] and pred_a["rows"][s][0] in index]
    if any(pred_a["rows"][s][0] != pred_b["rows"][s][0] for s in ids):
        raise ValueError("the two prediction tables disagree on true labels: not the same target")
    y = np.array([index[pred_a["rows"][s][0]] for s in ids])
    pa = np.exp(np.stack([pred_a["rows"][s][1] for s in ids]))
    pb = np.exp(np.stack([pred_b["rows"][s][1] for s in ids]))
    return paired_comparison(y, pa / pa.sum(1, keepdims=True), pb / pb.sum(1, keepdims=True), classes, **kwargs)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True, help="test predictions CSV of model A")
    ap.add_argument("--b", type=Path, required=True, help="test predictions CSV of model B")
    ap.add_argument("--a-val", type=Path, help="validation predictions CSV of model A (adjusted comparison)")
    ap.add_argument("--b-val", type=Path, help="validation predictions CSV of model B (adjusted comparison)")
    ap.add_argument("--dataset-dir", type=Path)
    ap.add_argument("--split-index", type=Path, help="split_index.json shared by both runs")
    ap.add_argument("--target", help="metadata field holding the class (or --labels)")
    ap.add_argument("--labels", type=Path, help="JSON {sample: class} or residualized_target.json")
    ap.add_argument("--covariates", help="comma-separated metadata fields for the adjusted comparison")
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--n-permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    pred_a, pred_b = load_predictions(args.a), load_predictions(args.b)
    opts = {"n_bootstrap": args.n_bootstrap, "n_permutations": args.n_permutations, "seed": args.seed}
    result: Dict[str, Any] = {"a": str(args.a), "b": str(args.b), "raw": compare_predictions(pred_a, pred_b, **opts)}

    if args.covariates and args.a_val and args.b_val and args.dataset_dir and args.split_index:
        from genomics.predictors.genotype_based.analysis.covariate_baseline import covariate_baseline

        meta = json.loads((args.dataset_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
        records = meta.get("individuals_pedigree", {})
        if args.labels:
            payload = json.loads(args.labels.read_text(encoding="utf-8"))
            labels = {str(k): str(v) for k, v in payload.get("labels", payload).items()}
        elif args.target:
            labels = {s: str(r[args.target]) for s, r in records.items() if r.get(args.target) is not None}
        else:
            ap.error("the adjusted comparison needs --target or --labels")
        splits = json.loads(args.split_index.read_text(encoding="utf-8"))
        covs = [c.strip() for c in args.covariates.split(",") if c.strip()]
        fits = [covariate_baseline(records, labels, splits, covs, load_predictions(v), load_predictions(t),
                                   n_bootstrap=0, n_permutations=0, seed=args.seed, return_test_proba=True)
                for v, t in ((args.a_val, args.a), (args.b_val, args.b))]
        ta, tb = fits[0]["test_proba"], fits[1]["test_proba"]
        common = [s for s in ta["sample_ids"] if s in set(tb["sample_ids"])]
        ia = {s: i for i, s in enumerate(ta["sample_ids"])}
        ib = {s: i for i, s in enumerate(tb["sample_ids"])}
        y = np.array([ta["y"][ia[s]] for s in common])
        pa = np.array([ta["covariates_plus_genetic"][ia[s]] for s in common])
        pb = np.array([tb["covariates_plus_genetic"][ib[s]] for s in common])
        result["adjusted"] = paired_comparison(y, pa, pb, fits[0]["classes"], **opts)
        result["adjusted"]["covariates"] = covs
        result["adjusted"]["covariates_only_auc"] = fits[0]["covariates_only"]["auc"]

    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
