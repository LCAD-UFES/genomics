"""Covariate controls, options 3-5: covariates as model input, gradient reversal against
covariates in the embedding, stratified split and within-strata evaluation.

Synthetic data and tiny models only.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from torch import nn  # noqa: E402

from genomics.predictors.genotype_based.models.covariate_controls import (  # noqa: E402
    CovariateAwareModel,
    CovariateBatcher,
    CovariateTable,
    gradient_reversal,
)


def _records(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return {f"S{i:03d}": {"age": float(rng.normal(75, 8)), "cohort": ["A", "B"][i % 2],
                          "anc_afr": float(rng.uniform())} for i in range(n)}


# ---------------------------------------------------------------------------
# covariate table and gradient reversal
# ---------------------------------------------------------------------------

def test_covariate_table_standardizes_with_training_samples():
    records = _records()
    ids = sorted(records)
    records["S199"]["age"] = None  # incomplete -> zero vector (training mean)
    table = CovariateTable(records, ["age", "cohort", "anc_afr"], ids[:100])
    assert table.columns == ["age", "cohort=B", "anc_afr"] and table.dim == 3
    train = table.lookup(ids[:100]).numpy()
    np.testing.assert_allclose(train.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(train.std(0), 1, atol=1e-4)
    assert table.lookup(["S199", None, "missing"]).abs().sum() == 0


def test_gradient_reversal_flips_and_scales_the_gradient():
    x = torch.ones(3, requires_grad=True)
    gradient_reversal(x, 2.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -2.5))


# ---------------------------------------------------------------------------
# option 3: covariates as input
# ---------------------------------------------------------------------------

def _base(in_dim=6, emb=8, classes=2):
    return nn.Sequential(nn.Linear(in_dim, emb), nn.ReLU(), nn.Linear(emb, classes))


def test_input_covariates_add_a_linear_term_to_the_logits():
    torch.manual_seed(0)
    base = _base()
    model = CovariateAwareModel(base, num_classes=2, input_dim=3)
    x, c = torch.randn(5, 6), torch.randn(5, 3)
    expected = base(x) + model.covariate_head(c)
    assert torch.allclose(model(x, covariates=c), expected)
    # without covariates (e.g. attribution tools) the training mean is used: covariates = 0
    assert torch.allclose(model(x), base(x) + model.covariate_head.bias)


def test_covariate_input_absorbs_a_covariate_effect():
    """Label driven by the covariate only: with the covariate as input the model fits it."""
    torch.manual_seed(0)
    n = 600
    x = torch.randn(n, 6)
    c = torch.randn(n, 1)
    y = (c[:, 0] > 0).long()
    model = CovariateAwareModel(_base(), num_classes=2, input_dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x, covariates=c), y).backward()
        opt.step()
    acc = (model(x, covariates=c).argmax(1) == y).float().mean().item()
    assert acc > 0.95


# ---------------------------------------------------------------------------
# option 5: gradient reversal against the covariate
# ---------------------------------------------------------------------------

def _probe_r2(model, x, c):
    """How well a linear probe recovers the covariate from the embedding."""
    from sklearn.linear_model import LinearRegression

    with torch.no_grad():
        model(x)
        emb = model._embedding.numpy()
    return LinearRegression().fit(emb, c[:, 0].numpy()).score(emb, c[:, 0].numpy())


def _train(weight, seed=0):
    torch.manual_seed(seed)
    n = 800
    c = torch.randn(n, 1)                   # "ancestry"
    signal = torch.randn(n, 1)
    x = torch.cat([c * 3, signal, torch.randn(n, 4)], dim=1)   # inputs carry the covariate strongly
    y = ((signal[:, 0] + 0.8 * c[:, 0]) > 0).long()           # label partly confounded by it
    model = CovariateAwareModel(_base(emb=16), num_classes=2, adversary_dim=1, adversary_hidden=16,
                                adversarial_weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(400):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x, adversary_targets=c), y)
        if weight > 0:
            loss = loss + model.last_adversary_loss
        loss.backward()
        opt.step()
    return model, x, c


def test_adversary_loss_is_reported():
    model, x, c = _train(0.0)
    model(x, adversary_targets=c)
    assert model.last_adversary_loss is not None and model.last_adversary_loss.item() >= 0
    model(x)  # no targets -> no adversary loss
    assert model.last_adversary_loss is None


def test_gradient_reversal_removes_the_covariate_from_the_embedding():
    plain, x, c = _train(0.0)
    adversarial, _, _ = _train(3.0)
    r2_plain, r2_adv = _probe_r2(plain, x, c), _probe_r2(adversarial, x, c)
    assert r2_plain > 0.9
    assert r2_adv < r2_plain - 0.2


# ---------------------------------------------------------------------------
# batcher: sample ids from batch indices
# ---------------------------------------------------------------------------

class _Cached(torch.utils.data.Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return torch.zeros(6), torch.tensor(0), i

    def get_sample_id(self, i):
        return self.ids[i]


def test_batcher_uses_the_inner_dataset_index():
    from genomics.predictors.genotype_based.models.covariate_controls import loader_sample_ids

    records = _records(20)
    ids = sorted(records)
    table = CovariateTable(records, ["age"], ids)
    batcher = CovariateBatcher(table, None)
    subset = torch.utils.data.Subset(_Cached(ids), [5, 7, 9])
    loader = torch.utils.data.DataLoader(subset, batch_size=3)
    _, _, idx = next(iter(loader))
    assert idx.tolist() == [5, 7, 9]  # the inner index travels with the item
    assert CovariateBatcher.sample_ids(loader, idx) == ["S005", "S007", "S009"]
    assert torch.allclose(batcher.kwargs(loader, idx, None)["covariates"], table.lookup(["S005", "S007", "S009"]))
    assert loader_sample_ids(loader) == ["S005", "S007", "S009"]


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def _config(tmp_path, model):
    from genomics.predictors.genotype_based.config import PipelineConfig

    return PipelineConfig.model_validate({
        "dataset_input": {"dataset_dir": str(tmp_path), "alphagenome_outputs": ["rna_seq"], "tensor_layout": "raw_center_crop"},
        "output": {"prediction_target": "superpopulation", "known_classes": ["A", "B"]},
        "model": model,
    })


def test_config_covariate_controls(tmp_path):
    from genomics.predictors.genotype_based.config import generate_experiment_name

    cfg = _config(tmp_path, {"type": "CNN2", "covariate_controls": {"input_covariates": ["age"], "adversarial_covariates": ["anc_afr"], "adversarial_weight": 0.5}})
    assert cfg.model.covariate_controls.enabled
    name = generate_experiment_name(cfg)
    assert "_covin-age" in name and "_adv0.5-anc_afr" in name
    with pytest.raises(ValueError, match="PyTorch"):
        _config(tmp_path, {"type": "RF", "covariate_controls": {"input_covariates": ["age"]}})


# ---------------------------------------------------------------------------
# option 4: stratified split and within-strata evaluation
# ---------------------------------------------------------------------------

def test_sample_strata_text_and_tertiles():
    from genomics.predictors.genotype_based.data.splitting import sample_strata

    records = {f"S{i}": {"cohort": "A" if i < 6 else "B", "anc": float(i)} for i in range(9)}
    records["S8"]["anc"] = None
    strata = sample_strata(records, sorted(records), ["cohort", "anc"])
    assert strata["S0"] == "cohort=A|anc=q1" and strata["S8"] == "cohort=B|anc=NA"
    assert {strata[f"S{i}"].split("|")[1] for i in range(8)} == {"anc=q1", "anc=q2", "anc=q3"}


def test_stratified_group_split_keeps_proportions_per_stratum():
    from genomics.predictors.genotype_based.data.splitting import stratified_group_split

    group_strata = ["X"] * 100 + ["Y"] * 40
    train, val, test = stratified_group_split(group_strata, (0.7, 0.15), seed=42)
    assert sorted(train + val + test) == list(range(140))
    for stratum, size in (("X", 100), ("Y", 40)):
        members = {i for i, s in enumerate(group_strata) if s == stratum}
        assert len(members & set(train)) == round(0.7 * size)
        assert len(members & set(val)) == round(0.15 * size)
    assert stratified_group_split(group_strata, (0.7, 0.15), seed=42) == (train, val, test)


def test_within_strata_permutation_separates_strata_from_individual_signal():
    from genomics.predictors.genotype_based.analysis.stratified_evaluation import stratified_evaluation

    rng = np.random.default_rng(0)
    n = 600
    ids = [f"S{i}" for i in range(n)]
    group = np.array(["high"] * (n // 2) + ["low"] * (n // 2))
    records = {s: {"anc": g} for s, g in zip(ids, group)}
    y = np.where(group == "high", rng.random(n) < 0.8, rng.random(n) < 0.2).astype(int)
    labels = [str(v) for v in y]
    # model A only knows the stratum; model B also knows the individual
    p_stratum = np.where(group == "high", 0.8, 0.2)
    p_indiv = np.clip(p_stratum + 0.3 * (y - p_stratum) + rng.normal(0, 0.05, n), 0.01, 0.99)
    for proba, expect_signal in ((p_stratum, False), (p_indiv, True)):
        out = stratified_evaluation(records, ids, labels, np.column_stack([1 - proba, proba]), ["0", "1"], ["anc"],
                                    n_permutations=200)
        assert out["overall"]["auc"] > 0.7
        perm = out["within_strata_permutation"]
        if expect_signal:
            assert perm["p_value"] < 0.01 and out["stratified_auc"] > 0.8
        else:
            assert perm["p_value"] > 0.05 and abs(perm["null_auc_mean"] - out["overall"]["auc"]) < 0.05
