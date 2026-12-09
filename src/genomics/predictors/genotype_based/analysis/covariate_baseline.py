"""Option 1 of the covariate controls: does the genetic model add anything beyond the covariates?

A model of AlphaGenome tracks can reach a good score through a shortcut: the tracks carry the
sample's ancestry, and ancestry (or age, sex, cohort) may predict the target by itself. This
module measures the genetic model against a covariate-only baseline on the same split:

* **covariates only** -- logistic regression on the covariates (age, sex, cohort, ancestry
  fractions...), fitted on the *training* samples;
* **genetic only** -- the trained network's own probabilities;
* **covariates + genetic** -- a logistic regression fitted on the *validation* samples (which
  the network never trained on) with two kinds of inputs: the covariate model's linear
  predictor and the network's log-probabilities. The covariate-only reference is recalibrated
  on the same validation samples, so the two differ only by the genetic score.

All three are scored on the *test* samples (AUC -- one-vs-rest macro for more than two classes
--, log loss, accuracy). The increment is reported with a paired bootstrap interval over test
samples and a permutation p-value: the genetic score is shuffled among test samples, which keeps
the fitted model and the covariates and breaks only the link between a sample's genetics and
its label.

Inputs: the dataset (covariates; labels from a metadata field or a ``--labels`` JSON), the
processed cache's ``split_index.json`` and the ``<split>_predictions.csv`` files the evaluation
writes. Run with only the covariates (no predictions) to get the baseline alone.

    python -m genomics.predictors.genotype_based.analysis.covariate_baseline \\
        --dataset-dir DATA --split-index CACHE/split_index.json --target hipertensao_c_4 \\
        --covariates age,sex,cohort,anc_afr,anc_nam,anc_eas \\
        --val-predictions RUN/val_best_loss_predictions.csv --test-predictions RUN/test_predictions.csv \\
        --output RUN/covariate_baseline.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from genomics.core.covariates import design_matrix


def load_predictions(path: Path) -> Dict[str, Any]:
    """``{"classes": [...], "rows": {sample: (label, log-probs array)}}`` from a predictions CSV."""
    import pandas as pd

    table = pd.read_csv(path, dtype={"sample_id": str, "target": str})
    prob_cols = [c for c in table.columns if c.startswith("prob_")]
    classes = [c[len("prob_"):] for c in prob_cols]
    probs = np.clip(table[prob_cols].to_numpy(dtype=float), 1e-12, 1.0)
    return {
        "classes": classes,
        "rows": {sid: (label, np.log(p)) for sid, label, p in zip(table["sample_id"], table["target"], probs)},
    }


def _scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Linear predictor(s) of a fitted logistic regression: (n, 1) for two classes, else (n, k)."""
    scores = model.decision_function(X)
    return scores.reshape(-1, 1) if scores.ndim == 1 else scores


def _metrics(y: np.ndarray, proba: np.ndarray, classes: Sequence[str]) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    labels = list(range(len(classes)))
    out = {
        "log_loss": float(log_loss(y, proba, labels=labels)),
        "accuracy": float(accuracy_score(y, proba.argmax(axis=1))),
        "n": int(len(y)),
    }
    try:
        if len(classes) == 2:
            out["auc"] = float(roc_auc_score(y, proba[:, 1]))
        else:
            out["auc"] = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=labels))
    except ValueError:  # a single class present in y
        out["auc"] = float("nan")
    return out


def _fit_logistic(X: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed)).fit(X, y)


def covariate_baseline(
    records: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
    splits: Mapping[str, Sequence[str]],
    covariates: Sequence[str],
    val_predictions: Optional[Dict[str, Any]] = None,
    test_predictions: Optional[Dict[str, Any]] = None,
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    seed: int = 0,
    return_test_proba: bool = False,
) -> Dict[str, Any]:
    """Baseline and increment; see the module docstring. ``labels`` maps sample -> class.

    ``return_test_proba`` adds ``"test_proba"``: the test sample ids, class indices and the
    probabilities of the covariate-only and covariate + genetic models (for model comparisons).
    """
    classes = (val_predictions or test_predictions or {}).get("classes") or sorted({str(v) for v in labels.values()})
    index = {c: i for i, c in enumerate(classes)}

    def subset(split: str):
        ids = [s for s in splits.get(split, []) if s in labels and labels[s] in index]
        X, levels_ = design_matrix(records, covariates, ids, levels=fitted_levels)
        kept = list(X.index)
        return kept, X.to_numpy(dtype=float), np.array([index[labels[s]] for s in kept])

    fitted_levels = None
    train_ids, X_train, y_train = subset("train")
    _, fitted_levels = design_matrix(records, covariates, train_ids)
    train_ids, X_train, y_train = subset("train")
    if len(set(y_train.tolist())) < 2:
        raise ValueError("the training split needs at least two classes with complete covariates")
    cov_model = _fit_logistic(X_train, y_train, seed)
    result: Dict[str, Any] = {
        "classes": list(classes),
        "covariates": list(covariates),
        "covariate_columns": list(design_matrix(records, covariates, train_ids, levels=fitted_levels)[0].columns),
        "n_train": len(train_ids),
    }
    test_ids, X_test, y_test = subset("test")
    proba_cov_train_fit = np.zeros((len(test_ids), len(classes)))
    proba_cov_train_fit[:, cov_model[-1].classes_] = cov_model.predict_proba(X_test)
    result["covariates_only_fit_on_train"] = _metrics(y_test, proba_cov_train_fit, classes)

    if val_predictions is None or test_predictions is None:
        return result

    val_ids, X_val, y_val = subset("val")
    val_ids = [s for s in val_ids if s in val_predictions["rows"]]
    test_keep = [i for i, s in enumerate(test_ids) if s in test_predictions["rows"]]
    test_ids = [test_ids[i] for i in test_keep]
    X_test, y_test = X_test[test_keep], y_test[test_keep]
    X_val = design_matrix(records, covariates, val_ids, levels=fitted_levels)[0].to_numpy(dtype=float)
    y_val = np.array([index[labels[s]] for s in val_ids])

    def genetic(rows, ids):
        lp = np.stack([rows[s][1] for s in ids])
        return lp[:, 1:] - lp[:, :1]  # log-odds of every class against the first

    g_val, g_test = genetic(val_predictions["rows"], val_ids), genetic(test_predictions["rows"], test_ids)
    eta_val, eta_test = _scores(cov_model, X_val), _scores(cov_model, X_test)

    ref = _fit_logistic(eta_val, y_val, seed)                       # covariates, recalibrated on val
    full = _fit_logistic(np.hstack([eta_val, g_val]), y_val, seed)  # covariates + genetic score

    def proba(model, X):
        out = np.zeros((len(X), len(classes)))
        out[:, model[-1].classes_] = model.predict_proba(X)
        return out

    p_ref = proba(ref, eta_test)
    p_full = proba(full, np.hstack([eta_test, g_test]))
    p_gen = np.exp(np.stack([test_predictions["rows"][s][1] for s in test_ids]))
    result.update({
        "n_val": len(val_ids),
        "covariates_only": _metrics(y_test, p_ref, classes),
        "genetic_only": _metrics(y_test, p_gen / p_gen.sum(axis=1, keepdims=True), classes),
        "covariates_plus_genetic": _metrics(y_test, p_full, classes),
    })
    observed = {k: result["covariates_plus_genetic"][k] - result["covariates_only"][k] for k in ("auc", "log_loss", "accuracy")}
    if return_test_proba:
        result["test_proba"] = {"sample_ids": list(test_ids), "y": y_test.tolist(),
                                "covariates_only": p_ref.tolist(), "covariates_plus_genetic": p_full.tolist()}
    if n_bootstrap <= 0 and n_permutations <= 0:
        return result

    rng = np.random.default_rng(seed)
    boot = {k: [] for k in observed}
    n = len(y_test)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        a, b = _metrics(y_test[idx], p_full[idx], classes), _metrics(y_test[idx], p_ref[idx], classes)
        for k in boot:
            boot[k].append(a[k] - b[k])
    null_auc = []
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        p_perm = proba(full, np.hstack([eta_test, g_test[perm]]))
        null_auc.append(_metrics(y_test, p_perm, classes)["auc"] - result["covariates_only"]["auc"])
    null_auc = np.array(null_auc)
    result["increment"] = {
        k: {
            "estimate": float(observed[k]),
            "ci95": [float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5))],
        }
        for k in observed
    }
    result["increment"]["auc"]["permutation_p"] = float((1 + np.sum(null_auc >= observed["auc"])) / (1 + len(null_auc)))
    result["n_bootstrap"], result["n_permutations"] = n_bootstrap, n_permutations
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--split-index", type=Path, required=True, help="split_index.json of the processed cache")
    ap.add_argument("--target", help="metadata field holding the class (or use --labels)")
    ap.add_argument("--labels", type=Path, help="JSON {sample: class}, e.g. residualized_target.json's 'labels'")
    ap.add_argument("--covariates", required=True, help="comma-separated metadata fields")
    ap.add_argument("--val-predictions", type=Path)
    ap.add_argument("--test-predictions", type=Path)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--n-permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)

    meta = json.loads((args.dataset_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    records = meta.get("individuals_pedigree", {})
    if args.labels:
        payload = json.loads(args.labels.read_text(encoding="utf-8"))
        labels = {str(k): str(v) for k, v in (payload.get("labels", payload)).items()}
    elif args.target:
        labels = {s: str(r[args.target]) for s, r in records.items() if r.get(args.target) is not None}
    else:
        ap.error("give --target or --labels")
    splits = json.loads(args.split_index.read_text(encoding="utf-8"))
    result = covariate_baseline(
        records, labels, splits, [c.strip() for c in args.covariates.split(",") if c.strip()],
        load_predictions(args.val_predictions) if args.val_predictions else None,
        load_predictions(args.test_predictions) if args.test_predictions else None,
        args.n_bootstrap, args.n_permutations, args.seed,
    )
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
