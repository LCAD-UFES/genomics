"""Covariate controls inside the network: covariates as input (option 3) and an adversary that
removes them from the embedding through gradient reversal (option 5).

:class:`CovariateAwareModel` wraps any of the PyTorch predictors (NN, CNN, CNN2) without
touching their architecture:

* **input covariates** -- ``logits = base(x) + W·c``: a linear term of the standardized
  covariates added to the class logits. It is the network-side analogue of adjusting a
  logistic regression for covariates: the genetic part only has to explain what the
  covariates do not.
* **adversarial covariates** -- the embedding is the input of the base model's last
  ``nn.Linear`` (captured by a forward hook). A small head predicts the covariates (e.g. the
  ancestry fractions) from it through a gradient-reversal layer (Ganin & Lempitsky 2015): the
  head learns to predict ancestry, while the reversed gradient pushes the embedding to stop
  carrying it. The adversary's mean squared error, times ``adversarial_weight``, is added to the
  training loss; its value on held-out data shows how much ancestry is left in the embedding.

Covariates come from the sample metadata (:class:`CovariateTable`), standardized with the
mean / standard deviation of the training samples; a missing value becomes 0 (the training mean).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn


class CovariateTable:
    """Standardized covariate vectors per sample, fitted on the training samples."""

    def __init__(self, records: Mapping[str, Mapping[str, Any]], fields: Sequence[str], train_ids: Sequence[str]):
        from genomics.core.covariates import design_matrix

        self.fields = list(fields)
        train, self.levels = design_matrix(records, self.fields, list(train_ids))
        if not len(train):
            raise ValueError(f"no training sample has every covariate of {self.fields}")
        self.columns = list(train.columns)
        self.mean = train.mean().to_numpy(dtype=float)
        std = train.std(ddof=0).to_numpy(dtype=float)
        self.std = np.where(std > 0, std, 1.0)
        everyone, _ = design_matrix(records, self.fields, [str(k) for k in records], levels=self.levels)
        everyone = everyone.reindex(columns=self.columns, fill_value=0.0).to_numpy(dtype=float)
        standardized = ((everyone - self.mean) / self.std).astype(np.float32)
        complete = design_matrix(records, self.fields, [str(k) for k in records], levels=self.levels)[0].index
        self.vectors: Dict[str, np.ndarray] = {str(s): standardized[i] for i, s in enumerate(complete)}
        self.dim = len(self.columns)

    def lookup(self, sample_ids: Sequence[Optional[str]], device: Any = None) -> torch.Tensor:
        zero = np.zeros(self.dim, dtype=np.float32)
        rows = [self.vectors.get(str(s), zero) if s is not None else zero for s in sample_ids]
        return torch.as_tensor(np.stack(rows) if rows else np.zeros((0, self.dim), np.float32), device=device)

    def describe(self) -> Dict[str, Any]:
        return {"fields": self.fields, "columns": self.columns, "levels": self.levels,
                "mean": self.mean.tolist(), "std": self.std.tolist(), "samples": len(self.vectors)}


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.weight * grad_output, None


def gradient_reversal(x: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
    """Identity forward, gradient multiplied by ``-weight`` backward."""
    return _GradientReversal.apply(x, weight)


def _last_linear(module: nn.Module) -> nn.Linear:
    last = None
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            last = sub
    if last is None:
        raise ValueError("the base model has no nn.Linear layer to take the embedding from")
    return last


class CovariateAwareModel(nn.Module):
    """``base`` plus covariate input (option 3) and/or an adversarial covariate head (option 5)."""

    def __init__(
        self,
        base: nn.Module,
        num_classes: int,
        input_dim: int = 0,
        adversary_dim: int = 0,
        adversary_hidden: int = 64,
        adversarial_weight: float = 1.0,
    ):
        super().__init__()
        self.base = base
        self.input_dim = int(input_dim)
        self.adversary_dim = int(adversary_dim)
        self.adversarial_weight = float(adversarial_weight)
        self.covariate_head = nn.Linear(self.input_dim, num_classes) if self.input_dim else None
        self.adversary = None
        self._embedding: Optional[torch.Tensor] = None
        self.last_adversary_loss: Optional[torch.Tensor] = None
        if self.adversary_dim:
            head = _last_linear(base)
            head.register_forward_hook(self._capture)
            self.adversary = nn.Sequential(
                nn.Linear(head.in_features, adversary_hidden), nn.ReLU(), nn.Linear(adversary_hidden, self.adversary_dim)
            )

    def _capture(self, _module, inputs, _output):
        self._embedding = inputs[0]

    def forward(
        self,
        x: torch.Tensor,
        covariates: Optional[torch.Tensor] = None,
        adversary_targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.base(x)
        if self.covariate_head is not None:
            if covariates is None:  # e.g. attribution tools: the training mean of every covariate
                covariates = torch.zeros(x.shape[0], self.input_dim, device=logits.device, dtype=logits.dtype)
            logits = logits + self.covariate_head(covariates.to(logits.dtype))
        self.last_adversary_loss = None
        if self.adversary is not None and adversary_targets is not None and self._embedding is not None:
            emb = self._embedding.reshape(self._embedding.shape[0], -1)
            pred = self.adversary(gradient_reversal(emb, self.adversarial_weight))
            self.last_adversary_loss = nn.functional.mse_loss(pred, adversary_targets.to(pred.dtype))
        return logits


class CovariateBatcher:
    """Covariate tensors for a batch, from the dataset indices the loaders yield."""

    def __init__(self, inputs: Optional[CovariateTable], adversary: Optional[CovariateTable]):
        self.inputs = inputs
        self.adversary = adversary

    @staticmethod
    def _source(dataset: Any) -> Any:
        while not hasattr(dataset, "get_sample_id") and hasattr(dataset, "dataset"):
            dataset = dataset.dataset
        return dataset if hasattr(dataset, "get_sample_id") else None

    @classmethod
    def sample_ids(cls, loader: Any, batch_idx: Any) -> List[Optional[str]]:
        """Sample ids of a batch. The index a batch carries is the one the innermost dataset
        (CachedProcessedDataset) returned with the item, so a Subset around it is not mapped."""
        ids = batch_idx.tolist() if hasattr(batch_idx, "tolist") else list(batch_idx)
        source = cls._source(loader.dataset)
        return [str(source.get_sample_id(int(i))) if source is not None else None for i in ids]

    def kwargs(self, loader: Any, batch_idx: Any, device: Any) -> Dict[str, torch.Tensor]:
        if batch_idx is None:
            return {}
        sids = self.sample_ids(loader, batch_idx)
        out = {}
        if self.inputs is not None:
            out["covariates"] = self.inputs.lookup(sids, device)
        if self.adversary is not None:
            out["adversary_targets"] = self.adversary.lookup(sids, device)
        return out


def loader_sample_ids(loader: Any) -> List[str]:
    """Every sample id of a loader's dataset, mapping Subset positions to the inner dataset."""
    dataset, positions = loader.dataset, list(range(len(loader.dataset)))
    while not hasattr(dataset, "get_sample_id") and hasattr(dataset, "dataset"):
        if hasattr(dataset, "indices"):
            positions = [int(dataset.indices[p]) for p in positions]
        dataset = dataset.dataset
    if not hasattr(dataset, "get_sample_id"):
        return []
    return [str(dataset.get_sample_id(p)) for p in positions]


def wrap_with_covariate_controls(base: nn.Module, config: Any, num_classes: int, records: Mapping[str, Mapping[str, Any]],
                                 train_ids: Sequence[str], experiment_dir: Optional[Path] = None):
    """``(model, batcher)``: ``base`` wrapped as configured in ``model.covariate_controls``, or
    ``(base, None)`` when no control is enabled. Writes ``covariate_controls.json`` (fields,
    levels, training mean / std) to ``experiment_dir``."""
    cc = config.model.covariate_controls
    if not cc.input_covariates and not cc.adversarial_covariates:
        return base, None
    inputs = CovariateTable(records, cc.input_covariates, train_ids) if cc.input_covariates else None
    adversary = CovariateTable(records, cc.adversarial_covariates, train_ids) if cc.adversarial_covariates else None
    model = CovariateAwareModel(
        base, num_classes,
        input_dim=inputs.dim if inputs else 0,
        adversary_dim=adversary.dim if adversary else 0,
        adversary_hidden=cc.adversary_hidden,
        adversarial_weight=cc.adversarial_weight,
    )
    if experiment_dir is not None:
        Path(experiment_dir).mkdir(parents=True, exist_ok=True)
        payload = {"input": inputs.describe() if inputs else None,
                   "adversary": adversary.describe() if adversary else None,
                   "adversarial_weight": cc.adversarial_weight, "train_samples": len(train_ids)}
        (Path(experiment_dir) / "covariate_controls.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return model, CovariateBatcher(inputs, adversary)


def build_covariate_controls(base: nn.Module, config: Any, full_dataset: Any, train_loader: Any,
                             experiment_dir: Optional[Path] = None):
    """:func:`wrap_with_covariate_controls` with the records of the configured dataset and the
    training samples of ``train_loader``."""
    if not config.model.covariate_controls.enabled:
        return base, None
    meta_path = Path(config.dataset_input.dataset_dir) / "dataset_metadata.json"
    records = json.loads(meta_path.read_text(encoding="utf-8")).get("individuals_pedigree", {})
    train_ids = loader_sample_ids(train_loader)
    num_classes = full_dataset.get_num_classes()
    return wrap_with_covariate_controls(base, config, num_classes, records, train_ids, experiment_dir)
