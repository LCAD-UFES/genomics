# -*- coding: utf-8 -*-
"""
data_pipeline.py — Orquestra cache, DataLoaders e prepare_data().
"""
from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from torch.utils.data import DataLoader, Sampler, Subset

from genomics.predictors.genotype_based.config import PipelineConfig, get_dataset_cache_dir, generate_dataset_name
from genomics.predictors.genotype_based.data.cache_report import save_cache_report
from genomics.predictors.genotype_based.data.processed_dataset import CachedProcessedDataset, ProcessedGenomicDataset
from genomics.predictors.genotype_based.data.layout import is_dataset_dir
from genomics.predictors.genotype_based.data.splitting import (
    build_family_aware_sample_groups,
    build_valid_sample_index_map,
)
from genomics.predictors.genotype_based.utils import worker_init_fn
from genomics.core.data_loading import dataloader_kwargs, make_data_loader_generator

console = Console()
DEFAULT_SHARD_SIZE = 64
MAX_CACHE_BUILD_WORKERS = int(os.environ.get("GENOTYPE_CACHE_BUILD_WORKERS", "4"))


class ShardedShuffleSampler(Sampler[int]):
    """Shuffle mantendo leituras agrupadas por shard do cache."""

    def __init__(self, dataset, seed: int):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        shard_index = getattr(self.dataset, "_shard_index", None)
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1

        if not shard_index:
            yield from torch.randperm(len(self.dataset), generator=generator).tolist()
            return

        shard_size = int(shard_index["shard_size"])
        num_samples = len(self.dataset)
        shard_count = len(shard_index.get("shards", []))
        for shard_id in torch.randperm(shard_count, generator=generator).tolist():
            start = shard_id * shard_size
            stop = min(start + shard_size, num_samples)
            if start >= stop:
                continue
            for local_idx in torch.randperm(stop - start, generator=generator).tolist():
                yield start + local_idx

    def __len__(self):
        return len(self.dataset)


def _materialize_cache_chunk(
    config_dict: Dict[str, Any],
    split_indices: list[int],
    normalization_params: Dict[str, Any],
    shard_path: str,
    alignment_sample_ids: list[str],
    target_overrides: Optional[Dict[str, str]] = None,
):
    import contextlib
    import io

    from genomics.predictors.genotype_based.config import PipelineConfig
    from genomics.predictors.genotype_based.data.processed_dataset import ProcessedGenomicDataset

    # Worker processes otherwise interleave Rich progress bars and dataset init logs
    # with the parent progress display, making long cache builds unreadable.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        config = PipelineConfig.model_validate(config_dict)
        runtime_dataset_dir = _resolve_runtime_dataset_dir(config)
        base_dataset = _load_base_dataset(runtime_dataset_dir, config.dataset_input.predictions_dir_suffix)
        processed_dataset = ProcessedGenomicDataset(
            base_dataset,
            config,
            normalization_params=normalization_params,
            compute_normalization=False,
        )
        if target_overrides:  # residualized target: labels fitted in the parent after the split
            processed_dataset.target_overrides = dict(target_overrides)
        shard_sample_ids = _sample_ids_for_processed_indices(processed_dataset, split_indices)
        if config.dataset_input.tensor_layout == "haplotype_channels":
            processed_dataset.prepare_alignment_cache(alignment_sample_ids, entry_sample_ids=shard_sample_ids)

        items = processed_dataset.get_items_bulk(split_indices)
        torch.save(items, shard_path)
    return {
        "shard_path": shard_path,
        "num_items": len(items),
        "profile_stats": processed_dataset.profile_stats,
        "aligner_profile_stats": processed_dataset.dynamic_indel_aligner.profile_stats,
        "chain_mapper_profile_stats": processed_dataset.bcftools_chain_mapper.profile_stats if processed_dataset.bcftools_chain_mapper else {},
    }


def _retry_materialize_cache_chunk_serial(
    config_dict: Dict[str, Any],
    split_name: str,
    batch_id: int,
    batch_indices: list[int],
    normalization_params: Dict[str, Any],
    temp_dir: Path,
    alignment_sample_ids: list[str],
):
    retry_path = str(temp_dir / f"{split_name}_data_shard_{batch_id:05d}_retry.pt")
    console.print(
        f"[yellow]Retentando batch_id={batch_id} de {split_name} em modo serial: "
        f"{len(batch_indices)} amostras[/yellow]"
    )
    return _materialize_cache_chunk(
        config_dict,
        batch_indices,
        normalization_params,
        retry_path,
        alignment_sample_ids,
    )


def _load_external_normalization_params(config: PipelineConfig) -> Optional[Dict]:
    norm_path = config.dataset_input.normalization_params_path
    if not norm_path:
        return None
    norm_file = Path(norm_path)
    if not norm_file.exists():
        raise FileNotFoundError(f"normalization_params.json não encontrado: {norm_file}")
    with open(norm_file) as f:
        params = json.load(f)
    console.print(f"[green]Usando normalização pré-computada:[/green] {norm_file}")
    return params


def _build_view_definition(config: PipelineConfig) -> Dict[str, Any]:
    di = config.dataset_input
    view = {
        "dataset_dir": str(Path(di.dataset_dir).resolve()),
        "sample_ids": di.sample_ids,
        "sample_ids_path": di.sample_ids_path,
        "superpopulations_to_use": di.superpopulations_to_use,
        "populations_to_use": di.populations_to_use,
        "genes_to_use": di.genes_to_use,
        "alphagenome_outputs": di.alphagenome_outputs,
        "ontology_terms": di.ontology_terms,
        "haplotype_mode": di.haplotype_mode,
        "window_center_size": di.window_center_size,
        "downsample_factor": di.downsample_factor,
        "normalization_method": di.normalization_method,
        "normalization_fit_splits": di.normalization_fit_splits,
        "normalization_fit_sample_fraction": di.normalization_fit_sample_fraction,
        "normalization_fit_min_samples": di.normalization_fit_min_samples,
        "normalization_fit_min_samples_per_class": di.normalization_fit_min_samples_per_class,
        "normalization_fit_random_seed": di.normalization_fit_random_seed,
        "normalization_fit_stratify": di.normalization_fit_stratify,
        "selected_track_index": di.selected_track_index,
        "indel_include_valid_mask": di.indel_include_valid_mask,
        "alignment_mapping": di.alignment_mapping,
        "alignment_axis_splits": di.alignment_axis_splits,
        "consensus_dataset_dir": di.consensus_dataset_dir,
        "tensor_layout": di.tensor_layout,
    }
    if di.feature_mode != "signals_and_masks":
        view["feature_mode"] = di.feature_mode
    if di.alphagenome_signal_variant_mask:
        view["alphagenome_signal_variant_mask"] = di.alphagenome_signal_variant_mask
    if di.alphagenome_signal_transform != "absolute":
        view["alphagenome_signal_transform"] = di.alphagenome_signal_transform
        view["reference_predictions_dataset_dir"] = str(Path(di.reference_predictions_dataset_dir).resolve()) if di.reference_predictions_dataset_dir else None
        view["reference_predictions_sample_id"] = di.reference_predictions_sample_id
    if di.indel_include_snp_mask:
        view["indel_include_snp_mask"] = di.indel_include_snp_mask
    if di.indel_mask_positive_value != 1.0:
        view["indel_mask_positive_value"] = di.indel_mask_positive_value
    # Only when set: an unconditional key would change every existing v1 view and invalidate
    # processed caches that take days to rebuild.
    if di.predictions_dir_suffix:
        view["predictions_dir_suffix"] = di.predictions_dir_suffix
    if di.alphagenome_api_version != "1":
        view["alphagenome_api_version"] = di.alphagenome_api_version
    return view


def _target_definition(config: PipelineConfig) -> Dict[str, Any]:
    return {
        "prediction_target": config.output.prediction_target,
        "known_classes": config.output.known_classes,
        "derived_targets": {
            name: target.model_dump(mode="python")
            for name, target in config.output.derived_targets.items()
        },
        "label_permutation": config.label_permutation.model_dump(mode="python"),
    }


def _build_resolved_view_definition(config: PipelineConfig, processed_dataset: ProcessedGenomicDataset) -> Dict[str, Any]:
    view = _build_view_definition(config)
    sample_ids = []
    for base_idx in processed_dataset.valid_sample_indices:
        sample_id = processed_dataset._sample_id_for_base_index(base_idx)
        if sample_id:
            sample_ids.append(sample_id)
    view["resolved_sample_ids"] = sample_ids
    view["resolved_genes"] = sorted(processed_dataset.genes_to_use) if processed_dataset.genes_to_use else None
    return view


def _sample_ids_for_processed_indices(processed_dataset: ProcessedGenomicDataset, indices) -> list[str]:
    sample_ids = []
    for proc_idx in indices:
        if 0 <= proc_idx < len(processed_dataset.valid_sample_indices):
            base_idx = processed_dataset.valid_sample_indices[proc_idx]
            sample_id = processed_dataset._sample_id_for_base_index(base_idx)
            if sample_id:
                sample_ids.append(sample_id)
    return sample_ids


def _alignment_indices_from_splits(config: PipelineConfig, train_indices, val_indices, test_indices) -> list[int]:
    split_indices_by_name = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }
    alignment_indices = []
    for split_name in config.dataset_input.alignment_axis_splits:
        alignment_indices.extend(split_indices_by_name[split_name])
    if not alignment_indices:
        raise ValueError(
            "alignment_axis_splits nao selecionou nenhuma amostra para construir o eixo global: "
            f"{config.dataset_input.alignment_axis_splits}"
        )
    return alignment_indices


def _alignment_cache_signature(processed_dataset: ProcessedGenomicDataset) -> Dict[str, Any]:
    if processed_dataset.config.dataset_input.tensor_layout == "raw_center_crop":
        return {"layout": "raw_center_crop", "alignment": "not_used"}
    signature = {}
    for gene_name in sorted(processed_dataset.genes_to_use):
        try:
            axis = processed_dataset.dynamic_indel_aligner.get_alignment_axis(gene_name)
            signature[gene_name] = {
                "algorithm_version": axis.get("algorithm_version"),
                "sample_set_key": axis.get("sample_set_key"),
                "cache_dir": axis.get("cache_dir"),
                "expanded_length": axis.get("expanded_length"),
                "ref_length": axis.get("ref_length"),
                "fingerprints": axis.get("fingerprints"),
            }
        except Exception as exc:
            signature[gene_name] = {"error": str(exc)}
    return signature


def _count_alignment_entries(processed_dataset: ProcessedGenomicDataset) -> Optional[int]:
    if processed_dataset.config.dataset_input.tensor_layout != "haplotype_channels":
        return None
    total = 0
    for gene_name in sorted(processed_dataset.genes_to_use):
        try:
            axis = processed_dataset.dynamic_indel_aligner.get_alignment_axis(gene_name)
            cache_dir = Path(str(axis.get("cache_dir", "")))
            axis_key = (
                f"expanded_{int(axis.get('expanded_length', 0))}"
                f"_ref_{int(axis.get('ref_length', 0))}"
                f"_offset_{int(axis.get('ref_start_offset', 0))}"
                f"_{axis.get('sample_set_key', 'samples') }"
            )
            entries_dir = cache_dir / "entries" / axis_key
            if entries_dir.exists():
                total += sum(1 for _ in entries_dir.glob("*/*.entry.json"))
        except Exception:
            continue
    return total


def _normalization_fit_base_indices(
    config: PipelineConfig,
    processed_dataset: ProcessedGenomicDataset,
    split_base_indices: Dict[str, list[int]],
) -> list[int]:
    from genomics.core.sklearn_pca_cache import _stratified_fit_indices

    selected_base_indices: list[int] = []
    for split_name in config.dataset_input.normalization_fit_splits:
        selected_base_indices.extend(split_base_indices.get(split_name, []))
    selected_base_indices = list(dict.fromkeys(selected_base_indices))
    if not selected_base_indices:
        raise ValueError("normalization_fit_splits não selecionou nenhuma amostra")

    di = config.dataset_input
    fraction = float(di.normalization_fit_sample_fraction)
    min_samples = int(di.normalization_fit_min_samples or 0)
    min_per_class = int(di.normalization_fit_min_samples_per_class or 0)
    if fraction >= 1.0 and min_samples <= 0 and min_per_class <= 0:
        return selected_base_indices

    labels = []
    pedigree = processed_dataset.dataset_metadata.get("individuals_pedigree", {}) or {}
    for base_idx in selected_base_indices:
        sample_id = processed_dataset._sample_id_for_base_index(base_idx)
        target_text = None
        if sample_id and sample_id in pedigree:
            target_text = processed_dataset._get_target_value(pedigree.get(sample_id, {}))
        if target_text is None:
            try:
                _data, output = processed_dataset.base_dataset[base_idx]
                target_text = processed_dataset._get_target_value(output)
            except Exception:
                target_text = None
        labels.append(processed_dataset.target_to_idx.get(target_text, -1))
    valid_pairs = [(idx, label) for idx, label in zip(selected_base_indices, labels) if label >= 0]
    if not valid_pairs:
        raise ValueError("Não foi possível obter targets para subamostragem de normalização")
    selected_base_indices = [idx for idx, _label in valid_pairs]
    labels = [label for _idx, label in valid_pairs]
    fit_local_indices = _stratified_fit_indices(
        np.asarray(labels, dtype=np.int64),
        fraction=fraction,
        min_samples=min_samples,
        min_samples_per_class=min_per_class,
        random_seed=di.normalization_fit_random_seed,
        stratify=di.normalization_fit_stratify,
    )
    fit_base_indices = [selected_base_indices[idx] for idx in fit_local_indices]
    console.print(
        f"[cyan]Normalization fit subset: {len(fit_base_indices)}/{len(selected_base_indices)} "
        f"amostras (splits={di.normalization_fit_splits}, fraction={fraction}, "
        f"stratify={di.normalization_fit_stratify})[/cyan]"
    )
    return fit_base_indices


def _resolve_runtime_dataset_dir(config: PipelineConfig) -> Path:
    dataset_dir = Path(config.dataset_input.dataset_dir)
    if is_dataset_dir(dataset_dir):
        return dataset_dir

    raise FileNotFoundError(
        f"dataset_input.dataset_dir deve apontar para um dataset válido: {dataset_dir}"
    )


def _load_base_dataset(runtime_dataset_dir: Path, predictions_dir_suffix: str = ""):
    if not is_dataset_dir(runtime_dataset_dir):
        raise FileNotFoundError(f"Dataset inválido: {runtime_dataset_dir}")

    from genomics.predictors.genotype_based.data.genomic_dataset import GenomicDataset

    return GenomicDataset(
        dataset_dir=runtime_dataset_dir,
        load_predictions=True,
        load_sequences=False,
        cache_sequences=False,
        predictions_dir_suffix=predictions_dir_suffix,
    )


# ---------------------------------------------------------------------------
# Cache validation
# ---------------------------------------------------------------------------

def validate_cache(cache_dir: Path, config: PipelineConfig) -> bool:
    """Verifica se o cache é válido e compatível com a configuração atual."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        return False

    if config.debug.taint_at_cache_save and config.mode == "train":
        console.print("[yellow]Cache recriado: taint_at_cache_save=True[/yellow]")
        return False

    if not (cache_dir / ".cache_complete").exists():
        console.print("[yellow]Cache incompleto (processo interrompido)[/yellow]")
        return False

    required_files = ["metadata.json", "normalization_params.json", "split_index.json", "view_definition.json"]
    if config.dataset_input.cache_processed_tensors:
        required_files.append("shards_index.json")
    for f in required_files:
        if not (cache_dir / f).exists():
            console.print(f"[yellow]Cache incompleto: falta {f}[/yellow]")
            return False

    try:
        with open(cache_dir / "metadata.json") as f:
            meta = json.load(f)

        if meta.get("format_version", 1) < 2:
            console.print("[yellow]Cache legado (v1) — recriando...[/yellow]")
            return False

        with open(cache_dir / "view_definition.json") as f:
            cache_view = json.load(f)
        stored_view = dict(cache_view.get("requested_view") or {})
        current_view = _build_view_definition(config)
        # indel_mask_positive_value was added after some caches were built (and briefly written
        # unconditionally by an intermediate version of this code); treat "absent" and "present
        # with the default 1.0" as equivalent so those caches don't spuriously invalidate.
        for _view in (stored_view, current_view):
            if _view.get("indel_mask_positive_value", 1.0) == 1.0:
                _view.pop("indel_mask_positive_value", None)
        if stored_view != current_view:
            console.print("[yellow]Cache inválido: definição lógica da view mudou[/yellow]")
            return False

        pp = meta.get("processing_params", {})
        requested_view = cache_view.get("requested_view", {})
        checks = {
            "alphagenome_outputs": config.dataset_input.alphagenome_outputs,
            "haplotype_mode": config.dataset_input.haplotype_mode,
            "window_center_size": config.dataset_input.window_center_size,
            "downsample_factor": config.dataset_input.downsample_factor,
            "normalization_method": config.dataset_input.normalization_method,
            "normalization_fit_splits": config.dataset_input.normalization_fit_splits,
            "normalization_fit_sample_fraction": config.dataset_input.normalization_fit_sample_fraction,
            "normalization_fit_min_samples": config.dataset_input.normalization_fit_min_samples,
            "normalization_fit_min_samples_per_class": config.dataset_input.normalization_fit_min_samples_per_class,
            "normalization_fit_random_seed": config.dataset_input.normalization_fit_random_seed,
            "normalization_fit_stratify": config.dataset_input.normalization_fit_stratify,
            "selected_track_index": config.dataset_input.selected_track_index,
            "indel_include_valid_mask": config.dataset_input.indel_include_valid_mask,
            "alignment_mapping": config.dataset_input.alignment_mapping,
            "alignment_axis_splits": config.dataset_input.alignment_axis_splits,
            "consensus_dataset_dir": config.dataset_input.consensus_dataset_dir,
            "tensor_layout": config.dataset_input.tensor_layout,
            "prediction_target": config.output.prediction_target,
            "known_classes": config.output.known_classes,
            "derived_targets": _target_definition(config)["derived_targets"],
            "label_permutation": config.label_permutation.model_dump(mode="python"),
            "input_shape": "2D_raw_center_crop" if config.dataset_input.tensor_layout == "raw_center_crop" else "3D_haplotype_channels",
            "center_window_policy": "raw_array_center_crop" if config.dataset_input.tensor_layout == "raw_center_crop" else "reference_center_to_expanded_axis",
            "mask_normalization_policy": "preserve_binary_masks_v1",
            "strand_track_policy": "include_both_strands_v1",
            "normalization_track_policy": "haplotype_rows_v1",
        }
        view_fallback_keys = {"alignment_mapping", "alignment_axis_splits", "consensus_dataset_dir", "tensor_layout"}
        for k, v in checks.items():
            cached_value = pp.get(k)
            if cached_value is None and k in view_fallback_keys:
                cached_value = requested_view.get(k)
            if cached_value is None and k == "derived_targets":
                cached_value = {}
            if cached_value is None and k == "label_permutation":
                cached_value = {
                    "enabled": False,
                    "random_seed": 13,
                    "preserve_class_distribution": True,
                }
            if cached_value != v:
                console.print(f"[yellow]Cache inválido: {k} mudou ({cached_value} → {v})[/yellow]")
                return False

        cached_feature_mode = pp.get("feature_mode", requested_view.get("feature_mode", "signals_and_masks"))
        if cached_feature_mode != config.dataset_input.feature_mode:
            console.print(
                f"[yellow]Cache inválido: feature_mode mudou ({cached_feature_mode} → {config.dataset_input.feature_mode})[/yellow]"
            )
            return False

        cached_variant_mask = pp.get(
            "alphagenome_signal_variant_mask",
            requested_view.get("alphagenome_signal_variant_mask", False),
        )
        if cached_variant_mask != config.dataset_input.alphagenome_signal_variant_mask:
            console.print(
                f"[yellow]Cache inválido: alphagenome_signal_variant_mask mudou ({cached_variant_mask} → {config.dataset_input.alphagenome_signal_variant_mask})[/yellow]"
            )
            return False

        requested_ref_dir = (
            str(Path(config.dataset_input.reference_predictions_dataset_dir).resolve())
            if config.dataset_input.reference_predictions_dataset_dir
            else None
        )
        cached_signal_transform = pp.get("alphagenome_signal_transform", requested_view.get("alphagenome_signal_transform", "absolute"))
        cached_ref_dir = pp.get("reference_predictions_dataset_dir", requested_view.get("reference_predictions_dataset_dir"))
        cached_ref_sample = pp.get("reference_predictions_sample_id", requested_view.get("reference_predictions_sample_id"))
        if (
            cached_signal_transform != config.dataset_input.alphagenome_signal_transform
            or cached_ref_dir != requested_ref_dir
            or cached_ref_sample != config.dataset_input.reference_predictions_sample_id
        ):
            console.print("[yellow]Cache inválido: transformação AlphaGenome/reference dataset mudou[/yellow]")
            return False

        cached_snp_mask = pp.get("indel_include_snp_mask", requested_view.get("indel_include_snp_mask", False))
        if cached_snp_mask != config.dataset_input.indel_include_snp_mask:
            console.print(
                f"[yellow]Cache inválido: indel_include_snp_mask mudou ({cached_snp_mask} → {config.dataset_input.indel_include_snp_mask})[/yellow]"
            )
            return False

        cached_mask_positive_value = pp.get("indel_mask_positive_value", requested_view.get("indel_mask_positive_value", 1.0))
        if cached_mask_positive_value != config.dataset_input.indel_mask_positive_value:
            console.print(
                f"[yellow]Cache inválido: indel_mask_positive_value mudou ({cached_mask_positive_value} → {config.dataset_input.indel_mask_positive_value})[/yellow]"
            )
            return False

        cached_cache_tensors = pp.get("cache_processed_tensors", True)
        if cached_cache_tensors != config.dataset_input.cache_processed_tensors:
            console.print(
                f"[yellow]Cache inválido: cache_processed_tensors mudou ({cached_cache_tensors} → {config.dataset_input.cache_processed_tensors})[/yellow]"
            )
            return False

        if meta.get("splits", {}).get("random_seed") != config.data_split.random_seed:
            console.print("[yellow]Cache inválido: random_seed diferente[/yellow]")
            return False

        if not meta.get("alignment_cache_signature"):
            console.print("[yellow]Cache inválido: sem assinatura da cache de alinhamento compartilhada[/yellow]")
            return False

        console.print("[green]✓ Cache válido e compatível[/green]")
        return True
    except Exception as e:
        console.print(f"[yellow]Erro ao validar cache: {e}[/yellow]")
        return False


# ---------------------------------------------------------------------------
# Gene window metadata
# ---------------------------------------------------------------------------

def get_gene_window_metadata(dataset_dir: Path, gene_order: list, window_center_size: int) -> Optional[Dict]:
    """Obtém metadados das janelas genômicas ajustados para window_center_size."""
    dataset_dir = Path(dataset_dir)
    ref_dataset_meta = dataset_dir / "dataset_metadata.json"
    if ref_dataset_meta.exists():
        try:
            with open(ref_dataset_meta) as f:
                dataset_meta = json.load(f)
            if dataset_meta.get("window_catalog"):
                catalog = dataset_meta.get("window_catalog", {})
                result = {}
                for gene in gene_order:
                    gm = catalog.get(gene)
                    if not gm:
                        continue
                    orig_start = gm.get("start", 0)
                    orig_size = gm.get("window_size", 0)
                    chrom = gm.get("chromosome", "")
                    center = orig_start + (orig_size + 1) // 2
                    half = window_center_size // 2
                    new_start = center - half
                    new_end = center + half - 1
                    result[gene] = {"chromosome": chrom, "start": new_start, "end": new_end, "window_size": new_end - new_start}
                if result:
                    return result
        except Exception:
            pass

    individuals_dir = dataset_dir / "individuals"
    if not individuals_dir.exists():
        return None

    individual_dirs = [d for d in individuals_dir.iterdir() if d.is_dir()]
    if not individual_dirs:
        return None

    meta_file = individual_dirs[0] / "individual_metadata.json"
    if not meta_file.exists():
        return None

    try:
        with open(meta_file) as f:
            ind_meta = json.load(f)
        window_metadata = ind_meta.get("window_metadata", {})
        result = {}
        for gene in gene_order:
            if gene not in window_metadata:
                continue
            gm = window_metadata[gene]
            orig_start = gm.get("start", 0)
            orig_size = gm.get("window_size", 0)
            chrom = gm.get("chromosome", "")
            center = orig_start + (orig_size + 1) // 2
            half = window_center_size // 2
            new_start = center - half
            new_end = center + half - 1
            result[gene] = {"chromosome": chrom, "start": new_start, "end": new_end, "window_size": new_end - new_start}
        return result
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Save / load cache
# ---------------------------------------------------------------------------

def save_processed_dataset(cache_dir: Path, processed_dataset: ProcessedGenomicDataset,
                           train_indices, val_indices, test_indices, config: PipelineConfig):
    """Salva dataset processado em cache com organização estratificada."""
    import random as _random
    cache_dir = Path(cache_dir)
    random_seed = config.data_split.random_seed
    temp_dir = cache_dir.parent / f"{cache_dir.name}_tmp_{os.getpid()}"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)

    console.print(f"\n[bold cyan]💾 Salvando cache: {cache_dir.name}[/bold cyan]")

    dataset_dir = Path(config.dataset_input.dataset_dir)
    with open(dataset_dir / "dataset_metadata.json") as f:
        src_meta = json.load(f)

    individuals = src_meta.get("individuals", [])
    pedigree = src_meta.get("individuals_pedigree", {})
    if config.dataset_input.tensor_layout == "haplotype_channels":
        alignment_indices = _alignment_indices_from_splits(config, train_indices, val_indices, test_indices)
        alignment_sample_ids = _sample_ids_for_processed_indices(processed_dataset, alignment_indices)
    else:
        alignment_sample_ids = []

    # Desativar taint_at_runtime durante o salvamento
    original_taint = processed_dataset.config.debug.taint_at_runtime
    processed_dataset.config.debug.taint_at_runtime = False

    try:
        class_names = {str(i): t for i, t in processed_dataset.idx_to_target.items()}
        gene_order = None
        try:
            sample_data, _ = processed_dataset.base_dataset[0]
            gene_order = list(sample_data["windows"].keys())
        except Exception:
            pass

        gene_window_metadata = None
        if gene_order:
            gene_window_metadata = get_gene_window_metadata(
                dataset_dir, gene_order, config.dataset_input.window_center_size)

        cache_tensors = config.dataset_input.cache_processed_tensors
        splits_meta = {"format_version": 2}
        split_index = {"format_version": 3}
        shards_index = {}
        total_samples = 0

        for split_name, indices, filename in [
            ("train", train_indices, "train_data.pt"),
            ("val", val_indices, "val_data.pt"),
            ("test", test_indices, "test_data.pt"),
        ]:
            split_sample_meta = []
            shard_names = []

            with Progress(
                SpinnerColumn(),
                TextColumn(f"[{split_name}]"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                console=console,
                transient=False,
            ) as progress:
                task = progress.add_task(split_name, total=len(indices))
                split_t0 = time.perf_counter()
                config_dict = config.model_dump(mode="python")

                shard_size = int(getattr(config.data_loading, "processed_shard_size", DEFAULT_SHARD_SIZE) or DEFAULT_SHARD_SIZE)
                batches = [indices[i:i + shard_size] for i in range(0, len(indices), shard_size)]
                ds_profile_totals = {"base_fetch_s": 0.0, "window_process_s": 0.0, "normalization_s": 0.0, "getitem_calls": 0}
                align_profile_totals = {"bcftools_query_s": 0.0, "entry_build_s": 0.0, "query_calls": 0, "entry_build_calls": 0}
                chain_profile_totals = {
                    "entry_memory_hits": 0,
                    "entry_disk_hits": 0,
                    "entry_misses": 0,
                    "entry_builds": 0,
                    "entry_disk_read_s": 0.0,
                    "entry_build_s": 0.0,
                }

                if cache_tensors:
                    with ProcessPoolExecutor(max_workers=MAX_CACHE_BUILD_WORKERS) as executor:
                        future_to_batch = {
                            executor.submit(
                                _materialize_cache_chunk,
                                config_dict,
                                batch_indices,
                                processed_dataset.normalization_params,
                                str(temp_dir / f"{split_name}_data_shard_{batch_id:05d}.pt"),
                                alignment_sample_ids,
                                getattr(processed_dataset, "target_overrides", None) or None,
                            ): (batch_id, batch_indices)
                            for batch_id, batch_indices in enumerate(batches)
                        }

                        batch_results: Dict[int, Any] = {}
                        completed_samples = 0
                        batch_errors = []
                        pending = set(future_to_batch)
                        last_heartbeat = split_t0
                        while pending:
                            done, pending = wait(pending, timeout=30.0, return_when=FIRST_COMPLETED)
                            if not done:
                                elapsed = time.perf_counter() - split_t0
                                entry_count = _count_alignment_entries(processed_dataset)
                                entry_text = f" | alignment_entries={entry_count}" if entry_count is not None else ""
                                console.print(
                                    f"[cyan][profile {split_name} waiting][/cyan] "
                                    f"elapsed={elapsed:.1f}s | completed={completed_samples}/{len(indices)} | "
                                    f"finished_shards={len(batch_results)}/{len(batches)} | pending_shards={len(pending)}"
                                    f"{entry_text}"
                                )
                                last_heartbeat = time.perf_counter()
                                continue
                            for future in done:
                                batch_id, batch_indices = future_to_batch[future]
                                try:
                                    result = future.result()
                                    batch_results[batch_id] = result
                                    completed_samples += len(batch_indices)
                                    progress.advance(task, advance=len(batch_indices))
                                    for key in ds_profile_totals:
                                        ds_profile_totals[key] += result["profile_stats"].get(key, 0)
                                    for key in align_profile_totals:
                                        align_profile_totals[key] += result["aligner_profile_stats"].get(key, 0)
                                    for key in chain_profile_totals:
                                        chain_profile_totals[key] += result.get("chain_mapper_profile_stats", {}).get(key, 0)
                                    if batch_id == 0 or len(batch_results) % 4 == 0:
                                        elapsed = time.perf_counter() - split_t0
                                        console.print(
                                            f"[cyan][profile {split_name} {completed_samples}/{len(indices)}][/cyan] "
                                            f"elapsed={elapsed:.1f}s | "
                                            f"base_fetch={ds_profile_totals['base_fetch_s']:.1f}s | "
                                            f"window_process={ds_profile_totals['window_process_s']:.1f}s | "
                                            f"normalize={ds_profile_totals['normalization_s']:.1f}s | "
                                            f"bcftools={align_profile_totals['bcftools_query_s']:.1f}s/{align_profile_totals['query_calls']} | "
                                            f"legacy_entry_build={align_profile_totals['entry_build_s']:.1f}s/{align_profile_totals['entry_build_calls']} | "
                                            f"chain_entries mem={chain_profile_totals['entry_memory_hits']} "
                                            f"disk={chain_profile_totals['entry_disk_hits']} "
                                            f"miss={chain_profile_totals['entry_misses']} "
                                            f"build={chain_profile_totals['entry_builds']} "
                                            f"read={chain_profile_totals['entry_disk_read_s']:.1f}s "
                                            f"build_s={chain_profile_totals['entry_build_s']:.1f}s"
                                        )
                                except Exception as e:
                                    console.print(f"[yellow]Erro ao processar batch_id={batch_id}: {e}[/yellow]")
                                    try:
                                        result = _retry_materialize_cache_chunk_serial(
                                            config_dict,
                                            split_name,
                                            batch_id,
                                            batch_indices,
                                            processed_dataset.normalization_params,
                                            temp_dir,
                                            alignment_sample_ids,
                                        )
                                        batch_results[batch_id] = result
                                        completed_samples += len(batch_indices)
                                        progress.advance(task, advance=len(batch_indices))
                                        for key in ds_profile_totals:
                                            ds_profile_totals[key] += result["profile_stats"].get(key, 0)
                                        for key in align_profile_totals:
                                            align_profile_totals[key] += result["aligner_profile_stats"].get(key, 0)
                                        for key in chain_profile_totals:
                                            chain_profile_totals[key] += result.get("chain_mapper_profile_stats", {}).get(key, 0)
                                        console.print(f"[green]✓ batch_id={batch_id} recuperado em modo serial[/green]")
                                    except Exception as retry_error:
                                        console.print(
                                            f"[red]Retry serial falhou para batch_id={batch_id}: {retry_error}[/red]"
                                        )
                                        batch_errors.append((batch_id, retry_error))

                        if batch_errors:
                            first_batch_id, first_error = batch_errors[0]
                            raise RuntimeError(
                                f"Falha ao materializar {len(batch_errors)} batch(es) do split {split_name}; "
                                f"primeiro batch_id={first_batch_id}: {first_error}"
                            )

                        for batch_id, batch_indices in enumerate(batches):
                            result = batch_results.get(batch_id)
                            if result is None:
                                raise RuntimeError(f"Batch ausente apos materializacao: split={split_name} batch_id={batch_id}")
                            shard_names.append(Path(result["shard_path"]).name)

                            for idx in batch_indices:
                                base_idx = processed_dataset.valid_sample_indices[idx]
                                sid = processed_dataset._sample_id_for_base_index(base_idx) or f"sample_{base_idx}"
                                ped = pedigree.get(sid, {})
                                split_sample_meta.append({
                                    "sample_id": sid,
                                    "superpopulation": ped.get("superpopulation", "UNK"),
                                    "population": ped.get("population", "UNK"),
                                    "sex": ped.get("sex", 0),
                                })
                else:
                    for batch_id, batch_indices in enumerate(batches):
                        for idx in batch_indices:
                            base_idx = processed_dataset.valid_sample_indices[idx]
                            sid = processed_dataset._sample_id_for_base_index(base_idx) or f"sample_{base_idx}"
                            ped = pedigree.get(sid, {})
                            split_sample_meta.append({
                                "sample_id": sid,
                                "superpopulation": ped.get("superpopulation", "UNK"),
                                "population": ped.get("population", "UNK"),
                                "sex": ped.get("sex", 0),
                            })
                            progress.advance(task)

            if cache_tensors:
                shards_index[split_name] = {
                    "shard_size": shard_size,
                    "num_samples": len(split_sample_meta),
                    "shards": sorted(shard_names),
                }
                if len(indices) > 0 and len(split_sample_meta) != len(indices):
                    raise RuntimeError(
                        f"Cache inconsistente para split={split_name}: esperava {len(indices)} amostras, "
                        f"salvou {len(split_sample_meta)}"
                    )
            splits_meta[split_name] = split_sample_meta
            split_index[split_name] = [item["sample_id"] for item in split_sample_meta]
            total_samples += len(split_sample_meta)
            if cache_tensors:
                console.print(f"  ✓ {split_name}: {len(split_sample_meta)} amostras salvas")
            else:
                console.print(f"  ✓ {split_name}: {len(split_sample_meta)} amostras indexadas (sem .pt)")

        if config.dataset_input.keep_split_metadata:
            with open(temp_dir / "splits_metadata.json", "w") as f:
                json.dump(splits_meta, f, indent=2)
        with open(temp_dir / "split_index.json", "w") as f:
            json.dump(split_index, f, indent=2)
        if cache_tensors:
            with open(temp_dir / "shards_index.json", "w") as f:
                json.dump(shards_index, f, indent=2)

        # Calcular normalization_params
        norm_params = processed_dataset.normalization_params
        with open(temp_dir / "normalization_params.json", "w") as f:
            json.dump(norm_params, f, indent=2)
        with open(temp_dir / "view_definition.json", "w") as f:
            json.dump({
                "requested_view": _build_view_definition(config),
                "target_definition": _target_definition(config),
                "resolved_view": _build_resolved_view_definition(config, processed_dataset),
            }, f, indent=2)

        # Salvar metadata.json
        meta = {
            "creation_date": datetime.now().isoformat(),
            "format_version": 2,
            "total_samples": total_samples,
            "num_classes": processed_dataset.get_num_classes(),
            "class_names": class_names,
            "model_input_shape": list(processed_dataset.get_input_shape()),
            "dataset_dir": str(dataset_dir.resolve()),
            "gene_order": gene_order,
            "tracks_per_gene": processed_dataset._rows_per_gene(),
            "gene_window_metadata": gene_window_metadata,
            "alignment_cache_signature": _alignment_cache_signature(processed_dataset),
            "processing_params": {
                "alphagenome_outputs": config.dataset_input.alphagenome_outputs,
                "haplotype_mode": config.dataset_input.haplotype_mode,
                "window_center_size": config.dataset_input.window_center_size,
                "downsample_factor": config.dataset_input.downsample_factor,
                "normalization_method": config.dataset_input.normalization_method,
                "normalization_fit_splits": config.dataset_input.normalization_fit_splits,
                "normalization_fit_sample_fraction": config.dataset_input.normalization_fit_sample_fraction,
                "normalization_fit_min_samples": config.dataset_input.normalization_fit_min_samples,
                "normalization_fit_min_samples_per_class": config.dataset_input.normalization_fit_min_samples_per_class,
                "normalization_fit_random_seed": config.dataset_input.normalization_fit_random_seed,
                "normalization_fit_stratify": config.dataset_input.normalization_fit_stratify,
                "selected_track_index": config.dataset_input.selected_track_index,
                "indel_include_valid_mask": config.dataset_input.indel_include_valid_mask,
                "indel_include_snp_mask": config.dataset_input.indel_include_snp_mask,
                "indel_mask_positive_value": config.dataset_input.indel_mask_positive_value,
                "alignment_mapping": config.dataset_input.alignment_mapping,
                "alignment_axis_splits": config.dataset_input.alignment_axis_splits,
                "consensus_dataset_dir": config.dataset_input.consensus_dataset_dir,
                "indel_neutral_value": config.dataset_input.indel_neutral_value,
                "tensor_layout": config.dataset_input.tensor_layout,
                "feature_mode": config.dataset_input.feature_mode,
                "alphagenome_signal_variant_mask": config.dataset_input.alphagenome_signal_variant_mask,
                "alphagenome_signal_transform": config.dataset_input.alphagenome_signal_transform,
                "reference_predictions_dataset_dir": str(Path(config.dataset_input.reference_predictions_dataset_dir).resolve()) if config.dataset_input.reference_predictions_dataset_dir else None,
                "reference_predictions_sample_id": config.dataset_input.reference_predictions_sample_id,
                "cache_processed_tensors": config.dataset_input.cache_processed_tensors,
                "processed_shard_size": config.data_loading.processed_shard_size,
                "runtime_dataset_dir": str(dataset_dir.resolve()),
                "family_split_mode": config.data_split.family_split_mode,
                "balancing_strategy": config.data_split.balancing_strategy,
                "dataset_dir": str(dataset_dir.resolve()),
                "prediction_target": config.output.prediction_target,
                "known_classes": config.output.known_classes,
                "derived_targets": _target_definition(config)["derived_targets"],
                "label_permutation": config.label_permutation.model_dump(mode="python"),
                "input_shape": "2D_raw_center_crop" if config.dataset_input.tensor_layout == "raw_center_crop" else "3D_haplotype_channels",
                "center_window_policy": "raw_array_center_crop" if config.dataset_input.tensor_layout == "raw_center_crop" else "reference_center_to_expanded_axis",
                "mask_normalization_policy": "preserve_binary_masks_v1",
                "strand_track_policy": "include_both_strands_v1",
                "normalization_track_policy": "haplotype_rows_v1",
            },
            "splits": {
                "train_size": len(splits_meta.get("train", [])),
                "val_size": len(splits_meta.get("val", [])),
                "test_size": len(splits_meta.get("test", [])),
                "random_seed": config.data_split.random_seed,
            },
        }
        with open(temp_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        (temp_dir / ".cache_complete").touch()

        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        temp_dir.rename(cache_dir)
        console.print(f"[bold green]✓ Cache salvo em {cache_dir}[/bold green]")

    finally:
        processed_dataset.config.debug.taint_at_runtime = original_taint


def _collate_fn(batch):
    if len(batch[0]) == 2:
        features_list, targets_list = zip(*batch)
        indices_list = tuple(range(len(batch)))
    else:
        features_list, targets_list, indices_list = zip(*batch)
    return (
        torch.stack(features_list),
        torch.stack(targets_list),
        torch.tensor(indices_list, dtype=torch.long),
    )


def _repack_processed_shards(cache_dir: Path, config: PipelineConfig) -> None:
    if not config.dataset_input.cache_processed_tensors:
        return
    shard_index_file = cache_dir / "shards_index.json"
    if not shard_index_file.exists():
        return
    with open(shard_index_file) as f:
        shards_index = json.load(f)

    target_shard_size = int(getattr(config.data_loading, "processed_shard_size", DEFAULT_SHARD_SIZE) or DEFAULT_SHARD_SIZE)
    changed = False
    for split_name, split_index in shards_index.items():
        current_shard_size = int(split_index.get("shard_size", 0) or 0)
        shard_names = list(split_index.get("shards", []))
        if not shard_names or current_shard_size >= target_shard_size:
            continue

        console.print(
            f"[cyan]Reempacotando shards de {split_name}: "
            f"{current_shard_size} → {target_shard_size} samples/shard[/cyan]"
        )
        new_names = []
        batch_id = 0
        num_samples = 0
        items_buffer = []
        for shard_name in shard_names:
            shard_items = torch.load(cache_dir / shard_name)
            num_samples += len(shard_items)
            items_buffer.extend(shard_items)
            while len(items_buffer) >= target_shard_size:
                new_name = f"{split_name}_data_repacked_{batch_id:05d}.pt"
                torch.save(items_buffer[:target_shard_size], cache_dir / new_name)
                del items_buffer[:target_shard_size]
                new_names.append(new_name)
                batch_id += 1
        if items_buffer:
            new_name = f"{split_name}_data_repacked_{batch_id:05d}.pt"
            torch.save(items_buffer, cache_dir / new_name)
            new_names.append(new_name)

        stale_names = set(shard_names) - set(new_names)
        for shard_name in stale_names:
            stale_path = cache_dir / shard_name
            if stale_path.exists():
                stale_path.unlink()

        split_index["shard_size"] = target_shard_size
        split_index["shards"] = new_names
        split_index["num_samples"] = num_samples
        changed = True

    if changed:
        with open(shard_index_file, "w") as f:
            json.dump(shards_index, f, indent=2)


def _make_data_loaders(train_ds, val_ds, test_ds, config: PipelineConfig):
    """Cria DataLoaders para train/val/test."""
    batch_size = config.training.batch_size
    if config.debug.enable_visualization:
        batch_size = 1

    from genomics.predictors.genotype_based.models import SKLEARN_BASELINE_TYPES
    model_type = config.model.type.upper()
    use_sklearn = model_type in SKLEARN_BASELINE_TYPES
    lazy = config.data_loading.loading_strategy.lower() == "lazy"
    pin_mem = (not use_sklearn) and (not lazy)

    if lazy or use_sklearn:
        train_w = val_w = 0
        persistent = False
    else:
        train_w = config.data_loading.train_num_workers
        val_w = config.data_loading.val_num_workers
        train_w = 4 if train_w is None else train_w
        val_w = 2 if val_w is None else val_w
        persistent = True

    gen = make_data_loader_generator(config.data_split.random_seed)
    prefetch = config.data_loading.prefetch_factor
    train_sampler = None
    train_shuffle = True
    if lazy and getattr(train_ds, "_shard_index", None):
        train_sampler = ShardedShuffleSampler(train_ds, config.data_split.random_seed)
        train_shuffle = False

    train_kwargs = dataloader_kwargs(
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=train_w,
        pin_memory=pin_mem,
        collate_fn=_collate_fn,
        persistent_workers=persistent,
        generator=gen,
        worker_init_fn=worker_init_fn,
        prefetch_factor=prefetch,
    )
    if train_sampler is not None:
        train_kwargs["sampler"] = train_sampler
    val_kwargs = dataloader_kwargs(
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_w,
        pin_memory=pin_mem,
        collate_fn=_collate_fn,
        persistent_workers=persistent,
        worker_init_fn=worker_init_fn,
        prefetch_factor=prefetch,
    )

    train_loader = DataLoader(train_ds, **train_kwargs)
    val_loader = DataLoader(val_ds, **val_kwargs)
    test_loader = DataLoader(test_ds, **val_kwargs)
    return train_loader, val_loader, test_loader


def _load_normalization_params(cache_dir: Path) -> Dict:
    with open(cache_dir / "normalization_params.json") as f:
        return json.load(f)


def _load_split_index(cache_dir: Path) -> Dict[str, Any]:
    with open(cache_dir / "split_index.json") as f:
        return json.load(f)


def _make_runtime_processed_datasets(runtime_dataset_dir: Path, cache_dir: Path, config: PipelineConfig):
    base_dataset = _load_base_dataset(runtime_dataset_dir, config.dataset_input.predictions_dir_suffix)
    norm_params = _load_normalization_params(cache_dir)
    processed_ds = ProcessedGenomicDataset(
        base_dataset,
        config,
        normalization_params=norm_params,
        compute_normalization=False,
    )
    resid_path = Path(cache_dir) / RESIDUALIZATION_FILE
    if resid_path.exists():  # residualized target: the labels fitted when the cache was built
        with open(resid_path, encoding="utf-8") as handle:
            processed_ds.target_overrides = dict(json.load(handle).get("labels", {}))

    split_index = _load_split_index(cache_dir)
    sample_to_processed_idx = {}
    for proc_idx, base_idx in enumerate(processed_ds.valid_sample_indices):
        sample_id = processed_ds._sample_id_for_base_index(base_idx)
        if sample_id:
            sample_to_processed_idx[sample_id] = proc_idx

    train_indices = [sample_to_processed_idx[sid] for sid in split_index.get("train", []) if sid in sample_to_processed_idx]
    val_indices = [sample_to_processed_idx[sid] for sid in split_index.get("val", []) if sid in sample_to_processed_idx]
    test_indices = [sample_to_processed_idx[sid] for sid in split_index.get("test", []) if sid in sample_to_processed_idx]
    if config.dataset_input.tensor_layout == "haplotype_channels":
        alignment_indices = _alignment_indices_from_splits(config, train_indices, val_indices, test_indices)
        alignment_sample_ids = _sample_ids_for_processed_indices(processed_ds, alignment_indices)
        processed_ds.prepare_alignment_cache(alignment_sample_ids, entry_sample_ids=[])

    train_ds = Subset(processed_ds, train_indices)
    val_ds = Subset(processed_ds, val_indices)
    test_ds = Subset(processed_ds, test_indices)
    return processed_ds, train_ds, val_ds, test_ds


def load_processed_dataset(cache_dir: Path, config: PipelineConfig):
    """Carrega dataset processado do cache e cria DataLoaders."""
    cache_dir = Path(cache_dir)
    with open(cache_dir / "metadata.json") as f:
        meta = json.load(f)

    console.print(f"[green]Cache: {meta['creation_date']} | {meta['total_samples']} amostras[/green]")

    class_names = meta.get("class_names", {})
    idx_to_target = {int(k): v for k, v in class_names.items()}
    target_to_idx = {v: int(k) for k, v in idx_to_target.items()}

    if not meta.get("processing_params", {}).get("cache_processed_tensors", True):
        runtime_dataset_dir = Path(
            meta.get("processing_params", {}).get("runtime_dataset_dir")
            or config.dataset_input.dataset_dir
        )
        full_ds, train_ds, val_ds, test_ds = _make_runtime_processed_datasets(runtime_dataset_dir, cache_dir, config)
        train_l, val_l, test_l = _make_data_loaders(train_ds, val_ds, test_ds, config)
        console.print(f"[green]✓ Train:{len(train_ds)} Val:{len(val_ds)} Test:{len(test_ds)} (runtime)[/green]")
        return full_ds, train_l, val_l, test_l, meta

    split_sizes = meta.get("splits", {})
    kwargs = dict(target_to_idx=target_to_idx, idx_to_target=idx_to_target, config=config)
    train_ds = CachedProcessedDataset(cache_dir / "train_data.pt", split_name="train",
                                      length_hint=split_sizes.get("train_size"), **kwargs)
    val_ds = CachedProcessedDataset(cache_dir / "val_data.pt", split_name="val",
                                    length_hint=split_sizes.get("val_size"), **kwargs)
    test_ds = CachedProcessedDataset(cache_dir / "test_data.pt", split_name="test",
                                     length_hint=split_sizes.get("test_size"), **kwargs)

    train_l, val_l, test_l = _make_data_loaders(train_ds, val_ds, test_ds, config)
    console.print(f"[green]✓ Train:{len(train_ds)} Val:{len(val_ds)} Test:{len(test_ds)}[/green]")
    return train_ds, train_l, val_l, test_l, meta


# ---------------------------------------------------------------------------
# prepare_data
# ---------------------------------------------------------------------------

def prepare_data(config: PipelineConfig, experiment_dir: Path):
    """
    Ponto de entrada principal para preparação de dados.

    Tenta carregar do cache. Se não existir ou for inválido, processa
    do zero e salva o cache para reutilização futura.

    Normalização é computada apenas com os splits configurados em
    dataset_input.normalization_fit_splits para evitar data leakage.
    """
    runtime_dataset_dir = _resolve_runtime_dataset_dir(config)

    cache_dir = get_dataset_cache_dir(config)
    cache_path = Path(cache_dir)

    if cache_path.exists() and validate_cache(cache_path, config):
        console.print(f"[bold green]Cache encontrado: {cache_path.name}[/bold green]")
        _repack_processed_shards(cache_path, config)
        full_ds, train_l, val_l, test_l, cache_meta = load_processed_dataset(cache_path, config)
        if cache_meta.get("gene_order"):
            config.dataset_input.gene_order = cache_meta["gene_order"]
        if cache_meta.get("gene_window_metadata"):
            config.dataset_input.gene_window_metadata = cache_meta["gene_window_metadata"]
        (experiment_dir / "models").mkdir(exist_ok=True)
        norm_src = cache_path / "normalization_params.json"
        norm_dst = experiment_dir / "models" / "normalization_params.json"
        if norm_src.exists() and not norm_dst.exists():
            shutil.copyfile(norm_src, norm_dst)
        resid_src = cache_path / RESIDUALIZATION_FILE
        if resid_src.exists() and not (experiment_dir / RESIDUALIZATION_FILE).exists():
            shutil.copyfile(resid_src, experiment_dir / RESIDUALIZATION_FILE)
        save_cache_report(cache_path, console)
        return full_ds, train_l, val_l, test_l

    # Processar do zero
    console.print("[bold cyan]Processando dataset do zero...[/bold cyan]")
    base_dataset = _load_base_dataset(runtime_dataset_dir, config.dataset_input.predictions_dir_suffix)

    valid_base_indices = build_valid_sample_index_map(base_dataset, config)
    valid_set = set(valid_base_indices)
    proc_idx_by_base = {bi: pi for pi, bi in enumerate(valid_base_indices)}

    all_groups, fam_info = build_family_aware_sample_groups(base_dataset, config)
    sample_groups = [[base_idx for base_idx in group if base_idx in valid_set] for group in all_groups]
    sample_groups = [g for g in sample_groups if g]

    n_groups = len(sample_groups)
    n_train = int(config.data_split.train_split * n_groups)
    n_val = int(config.data_split.val_split * n_groups)
    indices = list(range(n_groups))

    seed = config.data_split.random_seed
    if seed is not None and seed != -1:
        np.random.seed(seed)
        np.random.shuffle(indices)

    train_g = indices[:n_train]
    val_g = indices[n_train:n_train + n_val]
    test_g = indices[n_train + n_val:]
    if config.data_split.stratify_fields:
        # option 4: every stratum (cohort, ancestry tertile...) in the same proportions in each split
        from genomics.predictors.genotype_based.data.splitting import sample_strata, stratified_group_split

        records = (getattr(base_dataset, "dataset_metadata", {}) or {}).get("individuals_pedigree", {})
        individuals = (getattr(base_dataset, "dataset_metadata", {}) or {}).get("individuals", [])
        sid_of = lambda bi: individuals[bi] if bi < len(individuals) else str(bi)  # noqa: E731
        strata = sample_strata(records, [sid_of(bi) for g in sample_groups for bi in g], list(config.data_split.stratify_fields))
        group_strata = [strata[sid_of(g[0])] for g in sample_groups]
        train_g, val_g, test_g = stratified_group_split(
            group_strata, (config.data_split.train_split, config.data_split.val_split), seed
        )
        console.print(f"[cyan]Split estratificado por {', '.join(config.data_split.stratify_fields)}: "
                      f"{len(set(group_strata))} estratos[/cyan]")

    def flatten(group_idxs):
        return [proc_idx_by_base[bi] for gi in group_idxs for bi in sample_groups[gi]]

    train_idx, val_idx, test_idx = flatten(train_g), flatten(val_g), flatten(test_g)

    # Normalização apenas com train/val configurados, a menos que um arquivo compatível já exista.
    norm_params = _load_external_normalization_params(config)
    if norm_params is None:
        split_base_indices = {
            "train": [bi for gi in train_g for bi in sample_groups[gi]],
            "val": [bi for gi in val_g for bi in sample_groups[gi]],
        }
        probe_ds = ProcessedGenomicDataset(base_dataset, config, normalization_params={"mean": 0.0, "std": 1.0}, compute_normalization=False)
        normalization_base = _normalization_fit_base_indices(config, probe_ds, split_base_indices)
        tv_subset = Subset(base_dataset, normalization_base)
        temp_ds = ProcessedGenomicDataset(tv_subset, config, normalization_params=None, compute_normalization=True)
        norm_params = temp_ds.normalization_params

    processed_ds = ProcessedGenomicDataset(base_dataset, config, normalization_params=norm_params, compute_normalization=False)
    residualization = _apply_residualized_target(
        config, processed_ds, base_dataset,
        train_base=[bi for gi in train_g for bi in sample_groups[gi]],
        valid_base=valid_base_indices,
    )
    if residualization is not None:
        _write_residualization(residualization, experiment_dir)
    if config.dataset_input.tensor_layout == "haplotype_channels":
        alignment_idx = _alignment_indices_from_splits(config, train_idx, val_idx, test_idx)
        alignment_sample_ids = _sample_ids_for_processed_indices(processed_ds, alignment_idx)
        processed_ds.prepare_alignment_cache(alignment_sample_ids, entry_sample_ids=[])

    norm_path = experiment_dir / "models" / "normalization_params.json"
    norm_path.parent.mkdir(parents=True, exist_ok=True)
    with open(norm_path, "w") as f:
        json.dump(norm_params, f, indent=2)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_processed_dataset(cache_path, processed_ds, train_idx, val_idx, test_idx, config)

    full_ds, train_l, val_l, test_l, cache_meta = load_processed_dataset(cache_path, config)
    if cache_meta.get("gene_order"):
        config.dataset_input.gene_order = cache_meta["gene_order"]
    if cache_meta.get("gene_window_metadata"):
        config.dataset_input.gene_window_metadata = cache_meta["gene_window_metadata"]

    shutil.copyfile(cache_path / "normalization_params.json", norm_path)
    if residualization is not None:
        _write_residualization(residualization, cache_path)
    save_cache_report(cache_path, console)
    return full_ds, train_l, val_l, test_l


RESIDUALIZATION_FILE = "residualized_target.json"


def _apply_residualized_target(config, processed_ds, base_dataset, train_base, valid_base):
    """Option 2 of the covariate controls: fit the residualization on the training samples only
    and give every valid sample its class (``processed_ds.target_overrides``).

    Returns the fit (coefficients, threshold, per-sample residuals and labels) or ``None`` when
    the target is not residualized.
    """
    from genomics.core.covariates import residualize

    spec = config.output.residualized_targets.get(config.output.prediction_target)
    if spec is None:
        return None
    records = (getattr(base_dataset, "dataset_metadata", {}) or {}).get("individuals_pedigree", {})
    sid = processed_ds._sample_id_for_base_index
    train_ids = [s for s in (sid(bi) for bi in train_base) if s]
    all_ids = [s for s in (sid(bi) for bi in valid_base) if s]
    fit = residualize(records, spec.source_field, spec.covariates, train_ids, all_ids, spec.transform)
    processed_ds.target_overrides = dict(fit["labels"])
    missing = len(all_ids) - len(fit["labels"])
    console.print(
        f"[cyan]Target residualizado '{config.output.prediction_target}': {spec.source_field} ~ "
        f"{' + '.join(spec.covariates)} (OLS em {fit['n_train']} amostras de treino, R²={fit['r2_train']:.3f}); "
        f"limiar = mediana dos resíduos de treino ({fit['threshold']:.4g})"
        + (f"; {missing} amostras sem classe" if missing else "") + "[/cyan]"
    )
    return {"prediction_target": config.output.prediction_target, "spec": spec.model_dump(mode="python"),
            "train_samples": train_ids, **fit}


def _write_residualization(fit, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with open(Path(directory) / RESIDUALIZATION_FILE, "w", encoding="utf-8") as handle:
        json.dump(fit, handle, indent=2)


def prepare_cache_only(config: PipelineConfig, experiment_dir: Path) -> Path:
    """Idempotently materialize/validate the processed dataset cache and reports."""
    prepare_data(config, experiment_dir)
    cache_path = Path(get_dataset_cache_dir(config))
    return cache_path
