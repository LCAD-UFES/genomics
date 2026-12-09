"""Covariate controls of the genotype predictor: the covariate design matrix, residualized
targets (option 2: fitted on training samples only) and the covariate-only baseline (option 1).

Synthetic cohorts only: no dataset, no AlphaGenome, no network.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from genomics.core.covariates import RESIDUAL_CLASSES, design_matrix, residualizable, residualize

pytest.importorskip("pandas")
pytest.importorskip("sklearn")


def _cohort(n=400, seed=0):
    """age, sex, cohort and ancestry drive 'urea'; 'urea' is otherwise noise."""
    rng = np.random.default_rng(seed)
    records = {}
    for i in range(n):
        age = float(rng.uniform(60, 90))
        sex = int(rng.integers(1, 3))
        cohort = ["A-00", "B-06", "C-10"][i % 3]
        afr = float(rng.uniform(0, 1))
        urea = 10 + 0.5 * age + 4 * (sex == 1) + 3 * (cohort == "C-10") + 8 * afr + float(rng.normal(0, 2))
        records[f"S{i:03d}"] = {"age": age, "sex": sex, "cohort": cohort, "anc_afr": afr, "ureia": urea}
    return records


COVS = ["age", "sex", "cohort", "anc_afr"]


# ---------------------------------------------------------------------------
# design matrix
# ---------------------------------------------------------------------------

def test_design_matrix_numeric_categorical_and_missing():
    records = {
        "a": {"age": 70, "cohort": "A-00"},
        "b": {"age": "71.5", "cohort": "B-06"},
        "c": {"age": None, "cohort": "B-06"},        # missing age -> dropped
        "d": {"age": 80, "cohort": float("nan")},     # missing cohort -> dropped
    }
    X, levels = design_matrix(records, ["age", "cohort"])
    assert list(X.index) == ["a", "b"]
    assert list(X.columns) == ["age", "cohort=B-06"]  # A-00 is the reference level
    assert X.loc["b", "age"] == 71.5
    assert levels == {"cohort": ["A-00", "B-06"]}
    # fixed levels: a category unseen in training becomes an all-zero row of the indicators
    X2, _ = design_matrix({"e": {"age": 60, "cohort": "Z-99"}}, ["age", "cohort"], levels=levels)
    assert list(X2.columns) == ["age", "cohort=B-06"] and X2.loc["e", "cohort=B-06"] == 0.0


def test_residualizable():
    assert residualizable({"ureia": 30, "age": 70, "cohort": "A-00"}, "ureia", ["age", "cohort"])
    assert not residualizable({"ureia": "x", "age": 70}, "ureia", ["age"])
    assert not residualizable({"ureia": 30, "age": float("nan")}, "ureia", ["age"])
    assert not residualizable({"ureia": 0, "age": 70}, "ureia", ["age"], transform="log")


# ---------------------------------------------------------------------------
# option 2: residualization fitted on training samples only
# ---------------------------------------------------------------------------

def test_residualize_recovers_effects_and_uses_train_only():
    records = _cohort()
    ids = sorted(records)
    train, rest = ids[:280], ids[280:]
    fit = residualize(records, "ureia", COVS, train, ids)
    coef = fit["coefficients"]
    assert coef["age"] == pytest.approx(0.5, abs=0.05)
    assert coef["anc_afr"] == pytest.approx(8, abs=1.0)
    assert coef["cohort=C-10"] == pytest.approx(3, abs=1.0)
    assert fit["n_train"] == 280 and fit["r2_train"] > 0.8

    # the threshold is the training median: training labels split half/half
    train_labels = [fit["labels"][s] for s in train]
    assert abs(train_labels.count("high") - train_labels.count("low")) <= 1
    assert set(fit["labels"].values()) <= set(RESIDUAL_CLASSES)
    assert set(fit["labels"]) == set(ids)

    # validation/test values do not move the fit: corrupt them and nothing changes
    corrupted = {s: (dict(r, ureia=r["ureia"] * 100) if s in rest else r) for s, r in records.items()}
    fit2 = residualize(corrupted, "ureia", COVS, train, ids)
    assert fit2["coefficients"] == fit["coefficients"] and fit2["threshold"] == fit["threshold"]
    assert all(fit2["labels"][s] == fit["labels"][s] for s in train)


def test_residual_is_independent_of_covariates():
    records = _cohort(seed=3)
    ids = sorted(records)
    fit = residualize(records, "ureia", COVS, ids, ids)
    resid = np.array([fit["residuals"][s] for s in ids])
    afr = np.array([records[s]["anc_afr"] for s in ids])
    age = np.array([records[s]["age"] for s in ids])
    # OLS residuals are orthogonal to the regressors (Frisch-Waugh-Lovell)
    assert abs(np.corrcoef(resid, afr)[0, 1]) < 1e-8
    assert abs(np.corrcoef(resid, age)[0, 1]) < 1e-8


def test_log_transform_requires_positive_values():
    records = _cohort()
    records["S000"]["ureia"] = -1.0
    ids = sorted(records)
    fit = residualize(records, "ureia", COVS, ids[:300], ids, transform="log")
    assert "S000" not in fit["labels"]


# ---------------------------------------------------------------------------
# config and processed dataset
# ---------------------------------------------------------------------------

def _config(tmp_path, **extra):
    from genomics.predictors.genotype_based.config import PipelineConfig

    payload = {
        "dataset_input": {"dataset_dir": str(tmp_path), "alphagenome_outputs": ["rna_seq"], "tensor_layout": "raw_center_crop"},
        "output": {
            "prediction_target": "ureia_resid",
            "residualized_targets": {"ureia_resid": {"source_field": "ureia", "covariates": COVS}},
        },
    }
    payload.update(extra)
    return PipelineConfig.model_validate(payload)


def test_config_residualized_target(tmp_path):
    pytest.importorskip("pydantic")
    from genomics.predictors.genotype_based.config import get_dataset_cache_dir

    config = _config(tmp_path)
    assert config.output.known_classes == ["low", "high"]
    with pytest.raises(ValueError, match="label_permutation"):
        _config(tmp_path, label_permutation={"enabled": True})
    # the residualization spec is part of the processed-view cache key
    other = _config(tmp_path)
    other.output.residualized_targets["ureia_resid"].covariates = ["age"]
    assert get_dataset_cache_dir(config) != get_dataset_cache_dir(other)


class _Base:
    def __init__(self, records):
        self.dataset_metadata = {"individuals": sorted(records), "individuals_pedigree": records}

    def __len__(self):
        return len(self.dataset_metadata["individuals"])

    def __getitem__(self, idx):
        sid = self.dataset_metadata["individuals"][idx]
        return {}, self.dataset_metadata["individuals_pedigree"][sid]


def test_processed_dataset_and_pipeline_assign_residual_labels(tmp_path):
    torch = pytest.importorskip("torch")
    from genomics.predictors.genotype_based.data.pipeline import _apply_residualized_target
    from genomics.predictors.genotype_based.data.processed_dataset import ProcessedGenomicDataset

    records = _cohort(n=90)
    records["S001"]["ureia"] = None  # no trait -> not a valid sample
    base = _Base(records)
    config = _config(tmp_path)
    ds = ProcessedGenomicDataset(base, config, normalization_params={"mean": 0.0, "std": 1.0}, compute_normalization=False)
    assert len(ds.valid_sample_indices) == 89
    # before the fit no sample has a class
    assert int(ds._build_target_tensor({}, torch.zeros(1), sample_id="S000")) == -1

    valid = ds.valid_sample_indices
    fit = _apply_residualized_target(config, ds, base, train_base=valid[:60], valid_base=valid)
    assert fit["n_train"] == 60 and len(fit["train_samples"]) == 60
    for sid, label in list(fit["labels"].items())[:10]:
        assert int(ds._build_target_tensor({}, torch.zeros(1), sample_id=sid)) == ds.target_to_idx[label]
    json.dumps(fit)  # written to residualized_target.json


# ---------------------------------------------------------------------------
# option 1: covariate-only baseline and the genetic increment
# ---------------------------------------------------------------------------

def _baseline_inputs(tmp_path, informative: bool, seed=0):
    """Binary label from a covariate plus a 'genetic' score; predictions CSVs as written by
    the evaluation. ``informative=False`` makes the network's score pure noise."""
    rng = np.random.default_rng(seed)
    records, labels, genetic = {}, {}, {}
    for i in range(900):
        sid = f"S{i:03d}"
        age, g = float(rng.normal(75, 8)), float(rng.normal())
        logit = 0.08 * (age - 75) + 1.5 * g
        labels[sid] = "1" if rng.random() < 1 / (1 + np.exp(-logit)) else "0"
        records[sid] = {"age": age, "sex": int(rng.integers(1, 3))}
        genetic[sid] = g if informative else float(rng.normal())
    ids = sorted(records)
    splits = {"train": ids[:500], "val": ids[500:700], "test": ids[700:]}

    def write(name, split):
        path = tmp_path / name
        with open(path, "w", encoding="utf-8") as f:
            f.write("sample_id,target,predicted,prob_0,prob_1\n")
            for s in splits[split]:
                p1 = 1 / (1 + np.exp(-genetic[s]))
                f.write(f"{s},{labels[s]},{int(p1 > 0.5)},{1 - p1},{p1}\n")
        return path

    return records, labels, splits, write("val.csv", "val"), write("test.csv", "test")


@pytest.mark.parametrize("informative", [True, False])
def test_covariate_baseline_increment(tmp_path, informative):
    from genomics.predictors.genotype_based.analysis.covariate_baseline import covariate_baseline, load_predictions

    records, labels, splits, val_csv, test_csv = _baseline_inputs(tmp_path, informative)
    out = covariate_baseline(records, labels, splits, ["age", "sex"], load_predictions(val_csv),
                             load_predictions(test_csv), n_bootstrap=200, n_permutations=200)
    assert out["n_train"] == 500 and out["n_val"] == 200 and out["covariates_only"]["n"] == 200
    assert out["covariates_only"]["auc"] > 0.55  # age carries signal by itself
    inc = out["increment"]["auc"]
    if informative:
        assert inc["estimate"] > 0.1 and inc["ci95"][0] > 0 and inc["permutation_p"] < 0.01
    else:
        assert abs(inc["estimate"]) < 0.05 and inc["permutation_p"] > 0.05
    json.dumps(out)


def test_covariate_baseline_without_predictions_is_the_baseline_alone(tmp_path):
    from genomics.predictors.genotype_based.analysis.covariate_baseline import covariate_baseline

    records, labels, splits, _, _ = _baseline_inputs(tmp_path, True)
    out = covariate_baseline(records, labels, splits, ["age", "sex"])
    assert "covariates_only_fit_on_train" in out and "increment" not in out


# ---------------------------------------------------------------------------
# paired comparison of two models (AlphaGenome arm vs genotype-only arm)
# ---------------------------------------------------------------------------

def _write_preds(path, ids, labels, score):
    with open(path, "w", encoding="utf-8") as f:
        f.write("sample_id,target,predicted,prob_0,prob_1\n")
        for s in ids:
            p1 = 1 / (1 + np.exp(-score[s]))
            f.write(f"{s},{labels[s]},{int(p1 > 0.5)},{1 - p1},{p1}\n")
    return path


def test_compare_models_raw_and_adjusted(tmp_path):
    from genomics.predictors.genotype_based.analysis.compare_models import compare_predictions, main
    from genomics.predictors.genotype_based.analysis.covariate_baseline import load_predictions

    records, labels, splits, _, _ = _baseline_inputs(tmp_path, True)
    rng = np.random.default_rng(5)
    # recover the informative genetic score from the label-generating process: refit it here
    ids = sorted(records)
    good = {s: (2.0 if labels[s] == "1" else -2.0) + float(rng.normal(0, 1.5)) for s in ids}
    noise = {s: float(rng.normal()) for s in ids}
    a = _write_preds(tmp_path / "a_test.csv", splits["test"], labels, good)
    b = _write_preds(tmp_path / "b_test.csv", splits["test"], labels, noise)
    av = _write_preds(tmp_path / "a_val.csv", splits["val"], labels, good)
    bv = _write_preds(tmp_path / "b_val.csv", splits["val"], labels, noise)

    raw = compare_predictions(load_predictions(a), load_predictions(b), n_bootstrap=200, n_permutations=200)
    assert raw["a_minus_b"]["auc"]["estimate"] > 0.2
    assert raw["a_minus_b"]["auc"]["ci95"][0] > 0 and raw["a_minus_b"]["auc"]["permutation_p"] < 0.01
    same = compare_predictions(load_predictions(a), load_predictions(a), n_bootstrap=50, n_permutations=50)
    assert same["a_minus_b"]["auc"]["estimate"] == 0 and same["a_minus_b"]["auc"]["permutation_p"] == 1.0

    # adjusted: covariates + A vs covariates + B, through the command line
    meta_dir = tmp_path / "ds"
    meta_dir.mkdir()
    (meta_dir / "dataset_metadata.json").write_text(json.dumps({"individuals_pedigree": records}), encoding="utf-8")
    (tmp_path / "split.json").write_text(json.dumps(splits), encoding="utf-8")
    (tmp_path / "labels.json").write_text(json.dumps({"labels": labels}), encoding="utf-8")
    out = tmp_path / "cmp.json"
    main(["--a", str(a), "--b", str(b), "--a-val", str(av), "--b-val", str(bv), "--dataset-dir", str(meta_dir),
          "--split-index", str(tmp_path / "split.json"), "--labels", str(tmp_path / "labels.json"),
          "--covariates", "age,sex", "--n-bootstrap", "100", "--n-permutations", "100", "--output", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    adj = result["adjusted"]["a_minus_b"]["auc"]
    assert adj["estimate"] > 0.1 and adj["permutation_p"] < 0.05
    assert result["adjusted"]["covariates"] == ["age", "sex"]
