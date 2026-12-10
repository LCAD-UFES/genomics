# -*- coding: utf-8 -*-
"""
dataset.py — ProcessedGenomicDataset e CachedProcessedDataset.
"""

import hashlib
import json
import math
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from torch.utils.data import Dataset

from genomics.predictors.genotype_based.config import PipelineConfig
from genomics.predictors.genotype_based.alignment.bcftools_chain_mapper import BcftoolsChainMapper
from genomics.predictors.genotype_based.alignment.dynamic_indel_alignment import DynamicIndelAligner
from genomics.predictors.genotype_based.alignment.indel_tensor_builder import build_aligned_haplotype_tensor
from genomics.predictors.genotype_based.alignment.reference_realign_mapper import ReferenceRealignMapper
from genomics.predictors.genotype_based.data.normalization import (
    apply_normalization,
    log_normalize,
    minmax_keep_zero,
    zscore_normalize,
)
from genomics.predictors.genotype_based.utils import taint_sample
from genomics.core.targets import (
    build_class_maps,
    classes_from_distribution,
    classes_from_known,
    classes_from_records,
    target_value,
)

console = Console()


# ===========================================================================
# ProcessedGenomicDataset
# ===========================================================================

_ONEHOT_LUT = None


def onehot_encode(sequence: str) -> np.ndarray:
    """(len, 4) float32 one-hot in A, C, G, T order (case-insensitive); anything else -> zeros."""
    global _ONEHOT_LUT
    if _ONEHOT_LUT is None:
        lut = np.full(256, -1, dtype=np.int8)
        for i, base in enumerate("ACGT"):
            lut[ord(base)] = i
            lut[ord(base.lower())] = i
        _ONEHOT_LUT = lut
    codes = _ONEHOT_LUT[np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)]
    out = np.zeros((len(codes), 4), dtype=np.float32)
    known = codes >= 0
    out[np.nonzero(known)[0], codes[known]] = 1.0
    return out


class ProcessedGenomicDataset(Dataset):
    """
    Dataset que processa dados brutos on-the-fly.

    Aplica extração de centro de janela, downsampling, combinação de
    haplótipos e normalização. Os parâmetros de normalização são
    computados apenas sobre treino+validação para evitar data leakage.

    Parameters
    ----------
    base_dataset : GenomicLongevityDataset
        Dataset base.
    config : PipelineConfig
        Configuração validada do experimento.
    normalization_params : Optional[Dict]
        Parâmetros pré-computados. Se None e ``compute_normalization=True``,
        serão calculados varrendo o dataset.
    compute_normalization : bool
        Se True, computa parâmetros varrendo todo o dataset.
    """

    def __init__(
        self,
        base_dataset: Any,
        config: PipelineConfig,
        normalization_params: Optional[Dict] = None,
        compute_normalization: bool = True,
    ):
        self.base_dataset = base_dataset
        self.config = config

        di = config.dataset_input
        self.alphagenome_outputs = di.alphagenome_outputs
        self.ontology_terms = di.ontology_terms
        self.track_strands = getattr(di, "track_strands", None)
        self.gene_track_strands = getattr(di, "gene_track_strands", None)
        if self.gene_track_strands:
            missing = [g for g in (di.genes_to_use or []) if g not in self.gene_track_strands]
            if missing:
                raise ValueError(
                    f"gene_track_strands nao cobre {missing}. Um gene sem strand declarado "
                    f"cairia no track_strands global e receberia a fita errada sem erro.")
            bad = {g: s for g, s in self.gene_track_strands.items() if s not in ("+", "-")}
            if bad:
                raise ValueError(f"gene_track_strands com valores invalidos: {bad}")
        self.haplotype_mode = di.haplotype_mode
        self.window_center_size = di.window_center_size
        self.downsample_factor = di.downsample_factor
        self.normalization_method = di.normalization_method
        self.normalization_value = di.normalization_value
        self.selected_track_index = di.selected_track_index
        self.feature_mode = di.feature_mode
        self.alphagenome_signal_variant_mask = di.alphagenome_signal_variant_mask
        self.alphagenome_signal_transform = di.alphagenome_signal_transform
        self.signal_source = di.signal_source
        self.reference_predictions_dataset_dir = Path(di.reference_predictions_dataset_dir) if di.reference_predictions_dataset_dir else None
        self.reference_predictions_sample_id = di.reference_predictions_sample_id
        self.genes_to_use = set(di.genes_to_use or [])
        self.indel_neutral_value = di.indel_neutral_value
        self.indel_include_valid_mask = di.indel_include_valid_mask
        self.indel_include_snp_mask = di.indel_include_snp_mask
        self.indel_mask_positive_value = di.indel_mask_positive_value
        self.alignment_mapping = di.alignment_mapping
        self.consensus_dataset_dir = Path(di.consensus_dataset_dir) if di.consensus_dataset_dir else None
        out = config.output
        self.prediction_target = out.prediction_target
        self.derived_targets = out.derived_targets
        self._derived_target_config = self.derived_targets.get(self.prediction_target)
        #: residualized target (covariate control, option 2): its labels exist only after the
        #: split, so they are set later by the pipeline (``target_overrides``, sample -> class)
        self._residualized_config = out.residualized_targets.get(self.prediction_target)
        self.target_overrides: Dict[str, str] = {}
        self.dataset_metadata = getattr(self.base_dataset, "dataset_metadata", {}) or {}
        if not self.dataset_metadata and hasattr(self.base_dataset, "dataset"):
            self.dataset_metadata = getattr(self.base_dataset.dataset, "dataset_metadata", {}) or {}
        self.dataset_dir = Path(di.dataset_dir)
        self.individuals = self.dataset_metadata.get("individuals", [])
        self.selected_sample_ids = self._resolve_selected_sample_ids()
        self.dynamic_indel_aligner = DynamicIndelAligner(
            Path(di.dataset_dir),
            selected_sample_ids=self.selected_sample_ids,
            center_window_size=di.window_center_size,
        )
        self.bcftools_chain_mapper: Optional[BcftoolsChainMapper] = None
        self.reference_realign_mapper: Optional[ReferenceRealignMapper] = None
        if di.tensor_layout == "haplotype_channels":
            if self.consensus_dataset_dir is None:
                raise ValueError(
                    f"dataset_input.consensus_dataset_dir é obrigatório para alignment_mapping='{self.alignment_mapping}'"
                )
            if self.alignment_mapping == "bcftools_chain":
                self.bcftools_chain_mapper = BcftoolsChainMapper(
                    dataset_dir=Path(di.dataset_dir),
                    consensus_dataset_dir=self.consensus_dataset_dir,
                    aligner=self.dynamic_indel_aligner,
                )
            elif self.alignment_mapping == "reference_realign":
                self.reference_realign_mapper = ReferenceRealignMapper(
                    dataset_dir=Path(di.dataset_dir),
                    consensus_dataset_dir=self.consensus_dataset_dir,
                    window_center_size=di.window_center_size,
                )
            else:
                raise ValueError(f"alignment_mapping desconhecido: {self.alignment_mapping}")
        self._base_item_cache: OrderedDict[int, Tuple[Any, Any]] = OrderedDict()
        self._base_item_cache_limit = 4
        self._processed_item_cache: OrderedDict[int, Tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._processed_item_cache_limit = 8
        self._global_variation_mask_cache: Dict[str, np.ndarray] = {}
        self._reference_prediction_cache: Dict[Tuple[str, str, int], np.ndarray] = {}
        self._reference_prediction_metadata_cache: Dict[Tuple[str, str], Optional[List[Dict]]] = {}
        self._expanded_slice_cache: Dict[str, Tuple[int, int]] = {}
        self._normalization_tensor_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}
        self._normalization_mask_cache: Dict[Tuple[Any, ...], Tuple[torch.Tensor, List[Dict]]] = {}
        self._global_variation_mask_cache_dir = self.dataset_dir / "alignment_cache" / "global_variation_masks_v1"
        self.profile_stats = {
            "base_fetch_s": 0.0,
            "window_process_s": 0.0,
            "normalization_s": 0.0,
            "getitem_calls": 0,
        }

        self.valid_sample_indices: List[int] = list(range(len(self.base_dataset)))
        self._valid_sample_index_set = set(self.valid_sample_indices)
        self.target_to_idx: Dict[str, int] = {}
        self.idx_to_target: Dict[int, str] = {}
        self.permuted_targets_by_sample_id: Dict[str, str] = {}

        if normalization_params is not None:
            self.normalization_params = normalization_params
        elif compute_normalization:
            self.normalization_params = self._compute_normalization_params()
        else:
            self.normalization_params = {"method": self.normalization_method, "mean": 0.0, "std": 1.0}

        self._create_target_mappings()
        self._create_label_permutation_mapping()

    def _resolve_selected_sample_ids(self) -> Optional[Set[str]]:
        di = self.config.dataset_input
        selected = set(di.sample_ids or [])

        if di.sample_ids_path:
            sample_ids_path = Path(di.sample_ids_path)
            with open(sample_ids_path) as f:
                if sample_ids_path.suffix.lower() == ".json":
                    payload = json.load(f)
                    if isinstance(payload, list):
                        selected.update(str(item) for item in payload)
                    else:
                        selected.update(str(item) for item in payload.get("sample_ids", []))
                else:
                    selected.update(line.strip() for line in f if line.strip())

        if not selected and not di.superpopulations_to_use and not di.populations_to_use:
            return None
        return selected

    def _source_index_for_base_index(self, base_idx: int) -> int:
        indices = getattr(self.base_dataset, "indices", None)
        if indices is not None and 0 <= base_idx < len(indices):
            return int(indices[base_idx])
        return int(base_idx)

    def _sample_id_for_base_index(self, base_idx: int) -> Optional[str]:
        source_idx = self._source_index_for_base_index(base_idx)
        if 0 <= source_idx < len(self.individuals):
            return str(self.individuals[source_idx])
        return None

    def _global_variation_sample_ids(self) -> List[str]:
        if self.selected_sample_ids:
            return sorted(str(sample_id) for sample_id in self.selected_sample_ids)

        di = self.config.dataset_input
        superpops = set(di.superpopulations_to_use or [])
        pops = set(di.populations_to_use or [])
        pedigree = self.dataset_metadata.get("individuals_pedigree", {}) or {}
        if superpops or pops:
            sample_ids = []
            for sample_id in self.individuals:
                ped = pedigree.get(sample_id, {})
                if superpops and ped.get("superpopulation") not in superpops:
                    continue
                if pops and ped.get("population") not in pops:
                    continue
                sample_ids.append(str(sample_id))
            return sample_ids

        return [str(sample_id) for sample_id in self.individuals]

    def prepare_alignment_cache(
        self,
        sample_ids: Optional[List[str]] = None,
        entry_sample_ids: Optional[List[str]] = None,
    ) -> None:
        if sample_ids is None:
            sample_ids = []
            for base_idx in self.valid_sample_indices:
                sample_id = self._sample_id_for_base_index(base_idx)
                if sample_id:
                    sample_ids.append(sample_id)
        sample_ids = [str(sample_id) for sample_id in sample_ids if sample_id]
        if self.alphagenome_signal_variant_mask:
            sample_ids = list(dict.fromkeys(sample_ids + self._global_variation_sample_ids()))
        if not sample_ids:
            return
        if self.alignment_mapping != "bcftools_chain":
            # reference_realign needs no cohort-wide axis / per-sample entry precompute -- each
            # sample+gene+haplotype is realigned independently, on the fly, in get_haplotype_track.
            return
        if entry_sample_ids is None:
            entry_sample_ids = sample_ids
        entry_sample_ids = [str(sample_id) for sample_id in entry_sample_ids if sample_id]
        self.dynamic_indel_aligner.selected_sample_ids = set(sample_ids)
        for gene_name in sorted(self.genes_to_use):
            self.dynamic_indel_aligner.build_alignment_axis_for_gene(gene_name, sample_ids)
        if not entry_sample_ids:
            return
        total = len(entry_sample_ids) * len(self.genes_to_use) * 2
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Preparando bcftools_chain entries ({len(entry_sample_ids)} samples x {len(self.genes_to_use)} genes x 2 haps)...",
                total=total,
            )
            for gene_name in sorted(self.genes_to_use):
                for sample_id in entry_sample_ids:
                    self.bcftools_chain_mapper.get_haplotype_entry(gene_name, sample_id, "H1")
                    progress.update(task, advance=1)
                    self.bcftools_chain_mapper.get_haplotype_entry(gene_name, sample_id, "H2")
                    progress.update(task, advance=1)
                self.bcftools_chain_mapper.clear_memory_cache()
                cache = self.dynamic_indel_aligner._sample_entry_cache.get(gene_name)
                if cache is not None:
                    cache.clear()

    # ------------------------------------------------------------------
    # Normalização
    # ------------------------------------------------------------------

    def _compute_normalization_params(self) -> Dict:
        if self.feature_mode == "masks_only":
            return {"method": "none", "per_track": False, "mean": 0.0, "std": 1.0}

        if self.alphagenome_signal_variant_mask and self.config.dataset_input.tensor_layout == "haplotype_channels":
            self.prepare_alignment_cache(self._global_variation_sample_ids(), entry_sample_ids=[])

        if self.normalization_method in {"log", "minmax_keep_zero"} and self.normalization_value not in (0, 0.0, None):
            if self.config.dataset_input.tensor_layout == "raw_center_crop":
                num_tracks = 0
                for idx in range(min(64, len(self.base_dataset))):
                    try:
                        input_data, _ = self.base_dataset[idx]
                        processed = self._process_windows(input_data["windows"])
                        if processed.size > 0:
                            num_tracks = int(processed.shape[0])
                            break
                    except Exception:
                        continue
                if num_tracks <= 0:
                    num_tracks = 1
            else:
                num_genes = len(self.config.dataset_input.genes_to_use or []) or 1
                num_tracks = self._rows_per_gene() * num_genes
            if self.normalization_method == "log":
                track_params = [{"log_max": float(self.normalization_value)} for _ in range(num_tracks)]
            else:
                track_params = [{"max": float(self.normalization_value)} for _ in range(num_tracks)]

            console.print(
                f"[green]✓ Normalização rápida: usando normalization_value={self.normalization_value} para {num_tracks} tracks[/green]"
            )
            return {
                "method": self.normalization_method,
                "per_track": True,
                "num_tracks": len(track_params),
                "track_params": track_params,
            }

        track_max: Optional[np.ndarray] = None
        track_count: Optional[np.ndarray] = None
        track_mean: Optional[np.ndarray] = None
        track_M2: Optional[np.ndarray] = None
        num_processed = 0
        fit_failures = 0
        first_fit_error: Optional[str] = None
        fit_haplotypes = 0
        fit_channels = 0

        console.print(f"[cyan]Computando normalização ({self.normalization_method})...[/cyan]")

        with Progress(
            SpinnerColumn(), TextColumn("{task.description}"),
            BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            task = progress.add_task("Coletando valores...", total=len(self.base_dataset))

            for idx in range(len(self.base_dataset)):
                try:
                    input_data, _ = self.base_dataset[idx]
                    # The haplotype_channels assembly is per-individual: it resolves that
                    # individual's own INDEL chain, so it needs the sample id and raises
                    # without one. Swallowed by the except below, that raise left every
                    # track_max unset on every DITA arm ever fitted, and the function
                    # returned per_track=False -- which apply_normalization reads as
                    # log_max=1.0, i.e. plain log1p with no divisor at all.
                    sample_id = self._infer_sample_id_from_input(input_data)
                    if sample_id is None:
                        sample_id = self._sample_id_for_base_index(idx)
                    if sample_id is not None:
                        self._inject_sample_id_into_windows(input_data, sample_id)
                    processed = self._process_windows(input_data["windows"], sample_id=sample_id)
                    # haplotype_channels returns (haplotypes, channels, L). Flatten to
                    # (rows, L) in exactly the order _normalize_features_tensor uses when
                    # it indexes track_params (features_tensor.view(-1, L)), so a fitted
                    # divisor lands on the row it was fitted from.
                    if processed.ndim == 3:
                        fit_haplotypes, fit_channels = processed.shape[0], processed.shape[1]
                        processed = processed.reshape(-1, processed.shape[-1])
                    if processed.size > 0:
                        num_tracks = processed.shape[0]
                        if self.normalization_method == "zscore":
                            if track_count is None:
                                track_count = np.zeros(num_tracks, dtype=np.float64)
                                track_mean = np.zeros(num_tracks, dtype=np.float64)
                                track_M2 = np.zeros(num_tracks, dtype=np.float64)
                            for ti in range(num_tracks):
                                row = processed[ti].astype(np.float64)
                                n = row.size
                                if n == 0:
                                    continue
                                batch_mean = row.mean()
                                batch_var = row.var()
                                old_count = track_count[ti]
                                new_count = old_count + n
                                delta = batch_mean - track_mean[ti]
                                track_mean[ti] += delta * n / new_count
                                track_M2[ti] += batch_var * n + delta * delta * old_count * n / new_count
                                track_count[ti] = new_count
                        else:
                            if track_max is None:
                                track_max = np.zeros(num_tracks, dtype=np.float64)
                            for ti in range(num_tracks):
                                row = processed[ti]
                                nz = row[row > 0]
                                if len(nz) > 0:
                                    track_max[ti] = max(track_max[ti], float(nz.max()))
                        num_processed += 1
                except Exception as exc:
                    # Keep the FIRST failure. A bare `pass` here is what let the
                    # haplotype_channels fit degrade to no normalisation at all for
                    # months: the loop reported success while dropping every sample.
                    if first_fit_error is None:
                        first_fit_error = traceback.format_exc()
                    fit_failures += 1
                progress.update(task, advance=1)

        if track_max is None and track_count is None:
            # Refuse rather than degrade. This branch used to return a divisor of 1.0,
            # which is a silent no-op normalisation indistinguishable in the output JSON
            # from a deliberate choice; it is how every haplotype_channels arm ended up
            # unnormalised. An empty dataset is the only legitimate way to get here.
            if len(self.base_dataset) > 0:
                raise RuntimeError(
                    "Ajuste da normalizacao nao processou nenhuma das "
                    f"{len(self.base_dataset)} amostras do split de ajuste "
                    f"(tensor_layout={self.config.dataset_input.tensor_layout}, "
                    f"metodo={self.normalization_method}, falhas={fit_failures}). "
                    "Retornar per_track=False aqui equivaleria a dividir por 1.0 sem "
                    f"aviso. Primeira falha:\n{first_fit_error}"
                )
            return {"method": self.normalization_method, "per_track": False, "mean": 0.0, "std": 1.0}

        # Haplotypes are exchangeable. Which of an individual's two phased haplotypes is
        # labelled H1 is not anchored to parent of origin, so fitting one divisor on H1's
        # rows and another on H2's imposes a scale difference between the two channels that
        # carries no biological content -- measured at up to 2.5x on a melanocyte track
        # (MFSD12, strand +) across the raw single-gene arms. Pool the fitted maximum over
        # the haplotype axis so both channels of an (ontology, strand) pair share one
        # divisor. Flat row order is haplotype-major, matching how _normalize_features_tensor
        # indexes track_params. Restricted to haplotype_channels: the raw_center_crop arms
        # of the published panel were fitted unpooled and must stay reproducible. Only the
        # track_max path is pooled; pooling running zscore statistics is not implemented.
        if (
            track_max is not None
            and self.config.dataset_input.tensor_layout == "haplotype_channels"
            and fit_haplotypes > 1
            and fit_channels > 0
            and len(track_max) == fit_haplotypes * fit_channels
        ):
            pooled = track_max.reshape(fit_haplotypes, fit_channels).max(axis=0)
            track_max = np.tile(pooled, fit_haplotypes)
            console.print(
                f"[green]✓ log_max agrupado entre {fit_haplotypes} haplótipos "
                f"({fit_channels} canais)[/green]"
            )

        track_params: List[Dict] = []
        num_tracks = len(track_count) if track_count is not None else len(track_max)
        for ti in range(num_tracks):
            if self.normalization_method == "zscore":
                mean = float(track_mean[ti])
                variance = float(track_M2[ti] / track_count[ti]) if track_count[ti] > 0 else 0.0
                std = float(max(np.sqrt(variance), 1e-8))
                track_params.append({"mean": mean, "std": std})
            elif self.normalization_method == "minmax_keep_zero":
                xmax = float(track_max[ti]) if track_max[ti] > 0 else 1.0
                track_params.append({"max": xmax})
            elif self.normalization_method == "log":
                xmax = float(track_max[ti]) if track_max[ti] > 0 else 1.0
                track_params.append({"log_max": float(np.log1p(xmax))})
            else:
                mean = float(track_mean[ti]) if track_mean is not None else 0.0
                variance = float(track_M2[ti] / track_count[ti]) if track_count is not None and track_count[ti] > 0 else 0.0
                std = float(max(np.sqrt(variance), 1e-8))
                track_params.append({"mean": mean, "std": std})

        console.print(f"[green]✓ Normalização: {num_processed} amostras, {len(track_params)} tracks[/green]")
        return {
            "method": self.normalization_method,
            "per_track": True,
            "num_tracks": len(track_params),
            "track_params": track_params,
        }

    # ------------------------------------------------------------------
    # Target mappings
    # ------------------------------------------------------------------

    def _create_target_mappings(self):
        known = classes_from_known(self.config.output.known_classes)
        if known:
            self.target_to_idx, self.idx_to_target = build_class_maps(known)
            self._discover_valid_sample_indices()
            return

        # Tentar carregar do metadata.json do dataset
        dataset_metadata = getattr(self.base_dataset, "dataset_metadata", None)
        if dataset_metadata is None:
            meta_file = Path(self.config.dataset_input.dataset_dir) / "dataset_metadata.json"
            if meta_file.exists():
                with open(meta_file) as f:
                    dataset_metadata = json.load(f)

        classes_from_metadata: Optional[List[str]] = None
        if dataset_metadata:
            pt = self.prediction_target
            classes_from_metadata = classes_from_distribution(dataset_metadata, pt)
            if classes_from_metadata is None and pt in self.derived_targets:
                pedigree = dataset_metadata.get("individuals_pedigree", {})
                classes_from_metadata = classes_from_records(pedigree.values(), pt, self.derived_targets)

        if classes_from_metadata:
            self.target_to_idx, self.idx_to_target = build_class_maps(classes_from_metadata)
            self._discover_valid_sample_indices()
            console.print(f"[green]✓ Classes: {classes_from_metadata}[/green]")
            return

        # Fallback: varrer dataset
        console.print("[yellow]Varrendo dataset para descobrir classes...[/yellow]")
        unique_targets: set = set()
        for idx in range(len(self.base_dataset)):
            try:
                _, out = self.base_dataset[idx]
                t = self._get_target_value(out)
                if t is not None:
                    unique_targets.add(t)
            except Exception:
                pass
        sorted_t = sorted(unique_targets)
        self.target_to_idx, self.idx_to_target = build_class_maps(sorted_t)
        self._discover_valid_sample_indices()
        console.print(f"[green]✓ Classes encontradas: {sorted_t}[/green]")

    def _discover_valid_sample_indices(self):
        if self.prediction_target == "frog_likelihood":
            self.valid_sample_indices = list(range(len(self.base_dataset)))
            self._valid_sample_index_set = set(self.valid_sample_indices)
            return

        dataset_metadata = getattr(self.base_dataset, "dataset_metadata", None)
        if dataset_metadata is None:
            meta_file = Path(self.config.dataset_input.dataset_dir) / "dataset_metadata.json"
            if meta_file.exists():
                with open(meta_file) as f:
                    dataset_metadata = json.load(f)

        if dataset_metadata:
            individuals = dataset_metadata.get("individuals", [])
            pedigree = dataset_metadata.get("individuals_pedigree", {})
            if individuals and pedigree:
                valid = []
                with Progress(
                    SpinnerColumn(), TextColumn("{task.description}"),
                    BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(), console=console,
                ) as prog:
                    task = prog.add_task(
                        f"Filtrando para '{self.prediction_target}'...",
                        total=len(individuals),
                    )
                    for idx, sid in enumerate(individuals):
                        if not self._sample_matches_logical_view(sid, pedigree.get(sid, {})):
                            prog.update(task, advance=1)
                            continue
                        t = self._get_target_value(pedigree.get(sid, {}))
                        if t in self.target_to_idx:
                            valid.append(idx)
                        prog.update(task, advance=1)
                self.valid_sample_indices = valid
                self._valid_sample_index_set = set(valid)
                return

        # Fallback
        valid = []
        for idx in range(len(self.base_dataset)):
            try:
                _, out = self.base_dataset[idx]
                sample_id = self.individuals[idx] if idx < len(self.individuals) else None
                if sample_id and not self._sample_matches_logical_view(sample_id, out):
                    continue
                if self._get_target_value(out) in self.target_to_idx:
                    valid.append(idx)
            except Exception:
                pass
        self.valid_sample_indices = valid
        self._valid_sample_index_set = set(valid)

    def _sample_matches_logical_view(self, sample_id: str, metadata: Dict) -> bool:
        di = self.config.dataset_input
        if self.selected_sample_ids is not None and sample_id not in self.selected_sample_ids:
            return False
        if di.superpopulations_to_use and metadata.get("superpopulation") not in set(di.superpopulations_to_use):
            return False
        if di.populations_to_use and metadata.get("population") not in set(di.populations_to_use):
            return False
        return True

    def _get_target_value(self, output_data: Dict) -> Optional[str]:
        if self._residualized_config is not None:
            # validity only: a sample counts when it has the trait and every covariate; its
            # class comes from target_overrides once the training-only fit is done
            from genomics.core.covariates import RESIDUAL_CLASSES, residualizable

            rc = self._residualized_config
            ok = residualizable(output_data, rc.source_field, rc.covariates, rc.transform)
            return RESIDUAL_CLASSES[0] if ok else None
        value = target_value(output_data, self.prediction_target, self.derived_targets)
        if value is None and self.prediction_target not in {"frog_likelihood", *self.derived_targets.keys()} and self.prediction_target not in output_data:
            raise ValueError(f"prediction_target inválido: {self.prediction_target}")
        return value

    def _create_label_permutation_mapping(self) -> None:
        lp = self.config.label_permutation
        if not lp.enabled:
            return
        if self.prediction_target == "frog_likelihood":
            raise ValueError("label_permutation não é suportado para prediction_target='frog_likelihood'")

        # (sample_id, label, estrato): sem stratify_field todos caem no mesmo estrato.
        triples: List[Tuple[str, str, str]] = []
        for base_idx in self.valid_sample_indices:
            sample_id = self._sample_id_for_base_index(base_idx)
            if not sample_id:
                continue
            target_text = None
            pedigree = self.dataset_metadata.get("individuals_pedigree", {}) or {}
            record = pedigree.get(sample_id, {}) or {}
            if sample_id in pedigree:
                target_text = self._get_target_value(record)
            if target_text is None:
                try:
                    _input_data, output_data = self.base_dataset[base_idx]
                    target_text = self._get_target_value(output_data)
                    if not record:
                        record = output_data or {}
                except Exception:
                    target_text = None
            if target_text in self.target_to_idx:
                stratum = ""
                if lp.stratify_field:
                    value = record.get(lp.stratify_field)
                    if value is None:
                        raise ValueError(
                            f"label_permutation.stratify_field='{lp.stratify_field}' ausente para a amostra {sample_id}"
                        )
                    stratum = str(value)
                triples.append((sample_id, str(target_text), stratum))

        if not triples:
            raise ValueError("label_permutation não encontrou labels válidos para permutar")

        rng = np.random.default_rng(lp.random_seed)
        mapping: Dict[str, str] = {}
        # Permuta dentro de cada estrato, em ordem determinística dos estratos.
        by_stratum: Dict[str, List[Tuple[str, str]]] = {}
        for sample_id, target_text, stratum in triples:
            by_stratum.setdefault(stratum, []).append((sample_id, target_text))
        singletons = []
        for stratum in sorted(by_stratum):
            members = by_stratum[stratum]
            permuted = list(rng.permutation([label for _sid, label in members]))
            if len(members) == 1:
                singletons.append(stratum)
            mapping.update({sid: str(label) for (sid, _old), label in zip(members, permuted)})
        self.permuted_targets_by_sample_id = mapping
        scope = (
            f"dentro de {len(by_stratum)} grupos de '{lp.stratify_field}'"
            if lp.stratify_field
            else "globalmente"
        )
        console.print(
            f"[yellow]Label permutation ativo: {len(mapping)} labels permutados {scope} "
            f"(seed={lp.random_seed})[/yellow]"
        )
        if singletons:
            # Um estrato com uma amostra devolve o label original: a permutação não o altera.
            console.print(
                f"[yellow]  {len(singletons)} grupo(s) com uma única amostra mantêm o label original: "
                f"{', '.join(sorted(singletons)[:5])}[/yellow]"
            )

    def _get_derived_target_value(self, output_data: Dict) -> Optional[str]:
        return target_value(output_data, self.prediction_target, self.derived_targets)

    # ------------------------------------------------------------------
    # Processamento de janelas
    # ------------------------------------------------------------------

    def _extract_center_raw(self, array: np.ndarray) -> np.ndarray:
        if self.window_center_size <= 0 or self.window_center_size >= len(array):
            return array
        center = len(array) // 2
        half = self.window_center_size // 2
        start = max(0, center - half)
        end = min(len(array), start + self.window_center_size)
        if end - start < self.window_center_size:
            start = max(0, end - self.window_center_size)
        return array[start:end]

    def _process_haplotype_raw_center_crop(
        self,
        predictions: Dict,
        prediction_metadata: Optional[Dict] = None,
    ) -> Optional[np.ndarray]:
        rows = []
        for output_type in self.alphagenome_outputs:
            if output_type not in predictions:
                continue
            array = predictions[output_type]
            track_meta = prediction_metadata.get(output_type) if prediction_metadata else None
            if array.ndim == 2 and array.shape[1] > 1:
                if track_meta:
                    track_indices = self._filter_track_indices(output_type, track_meta)
                elif self.ontology_terms or self.track_strands:
                    # Refuse rather than fall back. This branch used to silently take EVERY
                    # track when the metadata was absent, so a config asking for one ontology
                    # trained on all six -- with the right cache key, the right resolved
                    # config and the wrong tensor. Nothing downstream could detect it.
                    raise ValueError(
                        f"Restricao de tracks pedida (ontology_terms={self.ontology_terms}, "
                        f"track_strands={self.track_strands}) mas {output_type} nao trouxe "
                        "metadata por track. Sem ela a selecao por ontologia/strand e "
                        "impossivel e o tensor sairia com todas as tracks."
                    )
                else:
                    track_indices = list(range(array.shape[1]))
                for track_idx in track_indices:
                    if not (0 <= track_idx < array.shape[1]):
                        raise ValueError(f"track_index={track_idx} fora do limite para {output_type} com shape={array.shape}")
                    row = np.asarray(array[:, track_idx], dtype=np.float32)
                    row = self._extract_center_raw(row)
                    if self.downsample_factor > 1:
                        row = row[::self.downsample_factor]
                    rows.append(row)
            else:
                row = np.asarray(array.flatten() if array.ndim > 1 else array, dtype=np.float32)
                row = self._extract_center_raw(row)
                if self.downsample_factor > 1:
                    row = row[::self.downsample_factor]
                rows.append(row)

        if not rows:
            return None
        return np.vstack([row.reshape(1, -1) for row in rows])

    def _process_windows_raw_center_crop(self, windows: Dict) -> np.ndarray:
        processed_rows = []
        gene_names = list(self.config.dataset_input.genes_to_use or windows.keys())
        for gene_name in gene_names:
            window_data = windows.get(gene_name)
            if window_data is None:
                continue
            if self.haplotype_mode in {"H1", "H1+H2"}:
                h1_rows = self._process_haplotype_raw_center_crop(
                    window_data.get("predictions_h1", {}),
                    window_data.get("prediction_metadata_h1"),
                )
                if h1_rows is not None:
                    processed_rows.append(h1_rows)
            if self.haplotype_mode in {"H2", "H1+H2"}:
                h2_rows = self._process_haplotype_raw_center_crop(
                    window_data.get("predictions_h2", {}),
                    window_data.get("prediction_metadata_h2"),
                )
                if h2_rows is not None:
                    processed_rows.append(h2_rows)
        if not processed_rows:
            return np.array([[]], dtype=np.float32).reshape(0, 0)
        return np.vstack(processed_rows).astype(np.float32, copy=False)

    def _process_window_haplotype_channels(
        self,
        sample_id: str,
        window_name: str,
        haplotype: str,
        predictions: Dict,
        prediction_metadata: Optional[Dict] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if len(self.alphagenome_outputs) != 1:
            raise ValueError("tensor_layout='haplotype_channels' atualmente requer exatamente um alphagenome_output")

        output_type = self.alphagenome_outputs[0]
        if self.signal_source == "onehot_sequence":
            # the haplotype's own sequence as 4 A/C/G/T "tracks" on the FASTA AlphaGenome was given
            array = self._onehot_haplotype(sample_id, window_name, haplotype)
            if array is None:
                return None
            track_meta = None
        else:
            if output_type not in predictions:
                return None
            array = predictions[output_type]
            track_meta = prediction_metadata.get(output_type) if prediction_metadata else None
            if track_meta is None and array.ndim == 2:
                track_meta = self._load_prediction_track_metadata(sample_id, window_name, haplotype, output_type)
        if self.downsample_factor != 1:
            raise ValueError("tensor_layout='haplotype_channels' nao suporta downsample_factor diferente de 1")
        if self.window_center_size <= 0:
            raise ValueError("tensor_layout='haplotype_channels' requer window_center_size > 0")
        if self.feature_mode == "masks_only" and not self.indel_include_valid_mask:
            raise ValueError("feature_mode='masks_only' requer indel_include_valid_mask=true para produzir 3 mascaras")

        if self.alignment_mapping == "reference_realign":
            return self._process_window_reference_realign(
                sample_id, window_name, haplotype, array, track_meta, output_type,
            )
        return self._process_window_bcftools_chain(
            sample_id, window_name, haplotype, array, track_meta, output_type,
        )

    def _process_window_reference_realign(
        self,
        sample_id: str,
        window_name: str,
        haplotype: str,
        array: np.ndarray,
        track_meta: Optional[List[Dict]],
        output_type: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.reference_realign_mapper is None:
            raise ValueError("tensor_layout='haplotype_channels' requer um mapper para alignment_mapping='reference_realign'")

        signal_rows = []
        if array.ndim == 2:
            if track_meta:
                track_indices = self._filter_track_indices(output_type, track_meta, window_name)
            else:
                track_indices = [self.selected_track_index]
            for track_index in track_indices:
                if not (0 <= track_index < array.shape[1]):
                    raise ValueError(f"selected_track_index={track_index} fora do limite para {output_type} com shape={array.shape}")
                row = np.asarray(array[:, track_index], dtype=np.float32)
                signal_row = self.reference_realign_mapper.get_haplotype_track(window_name, sample_id, haplotype, row)
                if signal_row is None:
                    return None
                signal_rows.append(signal_row[None, :])
        else:
            row = np.asarray(array.flatten() if array.ndim > 1 else array, dtype=np.float32)
            signal_row = self.reference_realign_mapper.get_haplotype_track(window_name, sample_id, haplotype, row)
            if signal_row is None:
                return None
            signal_rows.append(signal_row[None, :])

        if not signal_rows:
            return None

        signals = np.concatenate(signal_rows, axis=0)
        # feature_mode is enforced to 'signals_only' for this method (config.py validator), so this
        # mask block is never actually consumed -- kept only to satisfy the (signals, masks) shape
        # contract shared with the bcftools_chain path.
        shared_masks = np.zeros((3, self.window_center_size), dtype=np.float32)
        return signals, shared_masks

    def _process_window_bcftools_chain(
        self,
        sample_id: str,
        window_name: str,
        haplotype: str,
        array: np.ndarray,
        track_meta: Optional[List[Dict]],
        output_type: str,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.bcftools_chain_mapper is None:
            raise ValueError("tensor_layout='haplotype_channels' requer alignment_mapping='bcftools_chain'")
        entry = self.bcftools_chain_mapper.get_haplotype_entry(window_name, sample_id, haplotype)
        if entry is None:
            return None

        axis = self.dynamic_indel_aligner.get_alignment_axis(window_name)
        expanded_length = int(axis["expanded_length"])
        expanded_slice = self._expanded_slice_for_gene(window_name)
        signal_rows = []
        shared_masks = None
        onehot = self.signal_source == "onehot_sequence"
        if array.ndim == 2:
            if onehot:
                track_indices = list(range(array.shape[1]))  # A, C, G, T
            elif track_meta:
                track_indices = self._filter_track_indices(output_type, track_meta, window_name)
            else:
                track_indices = [self.selected_track_index]
            for track_position, track_index in enumerate(track_indices):
                if not (0 <= track_index < array.shape[1]):
                    raise ValueError(f"selected_track_index={track_index} fora do limite para {output_type} com shape={array.shape}")
                row = np.asarray(array[:, track_index], dtype=np.float32)
                aligned = build_aligned_haplotype_tensor(
                    row=row,
                    entry=entry,
                    expanded_length=expanded_length,
                    # one-hot: a position with no base in this haplotype is all-zero
                    neutral_value=0.0 if onehot else self.indel_neutral_value,
                    include_valid_mask=True,
                    include_snp_mask=self.indel_include_snp_mask,
                    expanded_slice=expanded_slice,
                    mask_positive_value=self.indel_mask_positive_value,
                )
                signal_row = aligned[0]
                if self.alphagenome_signal_transform == "delta_reference":
                    reference_row = self._aligned_reference_signal_row(
                        window_name=window_name,
                        output_type=output_type,
                        track_index=track_index,
                        filtered_position=track_position,
                        expanded_length=expanded_length,
                        expanded_slice=expanded_slice,
                    )
                    signal_row = signal_row - reference_row
                signal_rows.append(signal_row[None, :])
                if shared_masks is None:
                    shared_masks = aligned[1:, :]
        else:
            row = np.asarray(array.flatten() if array.ndim > 1 else array, dtype=np.float32)
            aligned = build_aligned_haplotype_tensor(
                row=row,
                entry=entry,
                expanded_length=expanded_length,
                neutral_value=self.indel_neutral_value,
                include_valid_mask=True,
                include_snp_mask=self.indel_include_snp_mask,
                expanded_slice=expanded_slice,
                mask_positive_value=self.indel_mask_positive_value,
            )
            signal_row = aligned[0]
            if self.alphagenome_signal_transform == "delta_reference":
                reference_row = self._aligned_reference_signal_row(
                    window_name=window_name,
                    output_type=output_type,
                    track_index=self.selected_track_index,
                    filtered_position=0,
                    expanded_length=expanded_length,
                    expanded_slice=expanded_slice,
                )
                signal_row = signal_row - reference_row
            signal_rows.append(signal_row[None, :])
            shared_masks = aligned[1:, :]

        if not signal_rows or shared_masks is None:
            return None

        signals = np.concatenate(signal_rows, axis=0)
        return signals, shared_masks

    def _entry_variation_mask(self, entry: Dict[str, object], expanded_slice: Tuple[int, int]) -> np.ndarray:
        slice_start, slice_end = expanded_slice
        variation = np.zeros(max(int(slice_end) - int(slice_start), 0), dtype=bool)
        for key in ("insertion_indices", "deletion_indices", "snp_indices"):
            for target_idx in entry.get(key, []):
                target_idx = int(target_idx)
                if slice_start <= target_idx < slice_end:
                    variation[target_idx - slice_start] = True
        return variation

    def _global_variation_mask_for_gene(self, gene_name: str, expanded_slice: Tuple[int, int]) -> np.ndarray:
        cached = self._global_variation_mask_cache.get(gene_name)
        if cached is not None and cached.shape[0] == max(int(expanded_slice[1]) - int(expanded_slice[0]), 0):
            return cached

        sample_ids = self._global_variation_sample_ids()
        cache_path = self._global_variation_mask_cache_path(gene_name, expanded_slice, sample_ids)
        if cache_path.exists():
            variation = np.load(cache_path).astype(bool)
            self._global_variation_mask_cache[gene_name] = variation
            return variation

        variation = np.zeros(max(int(expanded_slice[1]) - int(expanded_slice[0]), 0), dtype=bool)
        if self.bcftools_chain_mapper is None:
            raise ValueError("Mascara global de variacao requer alignment_mapping='bcftools_chain'")
        for sample_id in sample_ids:
            for haplotype in ("H1", "H2"):
                entry = self.bcftools_chain_mapper.get_haplotype_entry(gene_name, sample_id, haplotype)
                if entry is not None:
                    variation |= self._entry_variation_mask(entry, expanded_slice)

        self._global_variation_mask_cache[gene_name] = variation
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + f".tmp.{time.time_ns()}")
        np.save(tmp_path, variation)
        saved_tmp_path = tmp_path if tmp_path.exists() else tmp_path.with_suffix(tmp_path.suffix + ".npy")
        saved_tmp_path.replace(cache_path)
        return variation

    def _global_variation_mask_cache_path(
        self,
        gene_name: str,
        expanded_slice: Tuple[int, int],
        sample_ids: List[str],
    ) -> Path:
        payload = {
            "alignment_mapping": self.alignment_mapping,
            "consensus_dataset_dir": str(self.consensus_dataset_dir.resolve()) if self.consensus_dataset_dir else None,
            "gene_name": gene_name,
            "sample_ids": sorted(str(sample_id) for sample_id in sample_ids),
            "expanded_slice": [int(expanded_slice[0]), int(expanded_slice[1])],
            "window_center_size": int(self.window_center_size),
            "mask_kind": "snp_indel_union_v1",
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return self._global_variation_mask_cache_dir / self.alignment_mapping / gene_name / f"{digest}.npy"

    def _filter_track_indices(self, output_type: str, track_metadata: List[Dict],
                              gene_name: Optional[str] = None) -> List[int]:
        """Colunas a manter, por ontologia e/ou por strand.

        AlphaGenome devolve uma coluna por (ontologia, strand) -- para as tres ontologias
        de melanocito/foliculo isso e 6 colunas, na ordem
        [CL:0000346 +, CL:1000458 +, CL:2000092 +, CL:0000346 -, CL:1000458 -, CL:2000092 -].
        A selecao e feita por ontology_curie e strand lidos da metadata, NUNCA por indice
        fixo: a ordem e uma propriedade do arquivo, nao do contrato.
        """
        strands = self.track_strands
        if self.gene_track_strands:
            if gene_name is None:
                raise ValueError(
                    "gene_track_strands exige o nome do gene para resolver o strand, e este "
                    "caminho nao o recebe. tensor_layout='raw_center_crop' processa os "
                    "haplotipos sem identificar a janela, portanto nao suporta strand por "
                    "gene; use tensor_layout='haplotype_channels'.")
            if gene_name not in self.gene_track_strands:
                raise ValueError(f"gene_track_strands nao declara strand para {gene_name!r}")
            strands = [self.gene_track_strands[gene_name]]
        if not self.ontology_terms and not strands:
            return list(range(len(track_metadata)))
        indices = list(range(len(track_metadata)))
        if self.ontology_terms:
            requested = set(self.ontology_terms)
            # v1 names the biosample column ontology_curie, AlphaGenome 2 biosample_curie
            curie = lambda m: m.get("ontology_curie") or m.get("biosample_curie")  # noqa: E731
            indices = [i for i in indices if curie(track_metadata[i]) in requested]
            if not indices:
                available = sorted({curie(m) or "" for m in track_metadata})
                raise ValueError(f"Nenhuma track para {sorted(requested)} em {output_type}. Disponíveis: {available}")
        if strands:
            wanted = set(strands)
            indices = [i for i in indices if track_metadata[i].get("strand") in wanted]
            if not indices:
                available = sorted({str(m.get("strand", "")) for m in track_metadata})
                raise ValueError(f"Nenhuma track para strand {sorted(wanted)} em {output_type}. "
                                 f"Disponíveis: {available}")
        return indices

    def _onehot_haplotype(self, sample_id: str, window_name: str, haplotype: str) -> Optional[np.ndarray]:
        """(L, 4) one-hot A/C/G/T of ``<sample>.<haplotype>.window.fixed.fa``: the sequence
        AlphaGenome was given, whose positions the bcftools-chain mapping indexes. Any other
        character (N, gaps) is all-zero."""
        from genomics.predictors.genotype_based.alignment.bcftools_chain_mapper import read_fasta_sequence

        mapper = self.bcftools_chain_mapper
        if mapper is None:
            raise ValueError("signal_source='onehot_sequence' requer alignment_mapping='bcftools_chain'")
        path = mapper._case_dir(window_name, sample_id) / f"{sample_id}.{haplotype}.window.fixed.fa"
        if not path.exists():
            return None
        return onehot_encode(read_fasta_sequence(path))

    def _expanded_slice_for_gene(self, gene_name: str) -> Tuple[int, int]:
        cached = self._expanded_slice_cache.get(gene_name)
        if cached is not None:
            return cached
        center_slice = self.dynamic_indel_aligner.get_reference_centered_expanded_slice(gene_name, self.window_center_size)
        cached = (int(center_slice["expanded_start"]), int(center_slice["expanded_end"]))
        self._expanded_slice_cache[gene_name] = cached
        return cached

    def _load_prediction_track_metadata(
        self,
        sample_id: str,
        window_name: str,
        haplotype: str,
        output_type: str,
    ) -> Optional[List[Dict]]:
        metadata_path = (
            self.dataset_dir
            / "individuals"
            / sample_id
            / "windows"
            / window_name
            / f"predictions_{haplotype}{self.config.dataset_input.predictions_dir_suffix or ''}"
            / f"{output_type}_metadata.json"
        )
        if not metadata_path.exists():
            return None
        try:
            with open(metadata_path) as f:
                payload = json.load(f)
        except Exception:
            return None
        metadata = payload.get("metadata")
        return metadata if isinstance(metadata, list) else None

    def _resolve_reference_sample_id(self) -> str:
        if self.reference_predictions_sample_id:
            return self.reference_predictions_sample_id
        if self.reference_predictions_dataset_dir is None:
            raise ValueError("reference_predictions_dataset_dir nao configurado")
        individuals_dir = self.reference_predictions_dataset_dir / "individuals"
        if not individuals_dir.exists():
            raise FileNotFoundError(f"Diretorio de individuos da referencia nao encontrado: {individuals_dir}")
        sample_dirs = sorted(path.name for path in individuals_dir.iterdir() if path.is_dir())
        if not sample_dirs:
            raise FileNotFoundError(f"Nenhum individuo encontrado em {individuals_dir}")
        self.reference_predictions_sample_id = sample_dirs[0]
        return self.reference_predictions_sample_id

    def _load_reference_prediction_array(self, window_name: str, output_type: str) -> np.ndarray:
        if self.reference_predictions_dataset_dir is None:
            raise ValueError("reference_predictions_dataset_dir nao configurado para delta_reference")
        sample_id = self._resolve_reference_sample_id()
        pred_path = (
            self.reference_predictions_dataset_dir
            / "individuals"
            / sample_id
            / "windows"
            / window_name
            / "predictions_H1"
            / f"{output_type}.npz"
        )
        if not pred_path.exists():
            raise FileNotFoundError(f"Predicao de referencia nao encontrada: {pred_path}")
        with np.load(pred_path) as data:
            if "values" in data:
                return np.asarray(data["values"], dtype=np.float32)
            keys = list(data.keys())
            if not keys:
                raise ValueError(f"Arquivo de predicao de referencia sem arrays: {pred_path}")
            return np.asarray(data[keys[0]], dtype=np.float32)

    def _load_reference_track_metadata(self, window_name: str, output_type: str) -> Optional[List[Dict]]:
        cache_key = (window_name, output_type)
        if cache_key in self._reference_prediction_metadata_cache:
            return self._reference_prediction_metadata_cache[cache_key]
        if self.reference_predictions_dataset_dir is None:
            return None
        sample_id = self._resolve_reference_sample_id()
        meta_path = (
            self.reference_predictions_dataset_dir
            / "individuals"
            / sample_id
            / "windows"
            / window_name
            / "predictions_H1"
            / f"{output_type}_metadata.json"
        )
        metadata = None
        if meta_path.exists():
            with open(meta_path) as f:
                payload = json.load(f)
            loaded = payload.get("metadata")
            metadata = loaded if isinstance(loaded, list) else None
        self._reference_prediction_metadata_cache[cache_key] = metadata
        return metadata

    def _reference_track_index(self, window_name: str, output_type: str, sample_track_index: int, filtered_position: int = 0) -> int:
        if not self.ontology_terms:
            return sample_track_index
        ref_meta = self._load_reference_track_metadata(window_name, output_type)
        if not ref_meta:
            return sample_track_index
        indices = self._filter_track_indices(output_type, ref_meta, window_name)
        if 0 <= filtered_position < len(indices):
            return indices[filtered_position]
        return indices[0]

    def _aligned_reference_signal_row(
        self,
        *,
        window_name: str,
        output_type: str,
        track_index: int,
        filtered_position: int,
        expanded_length: int,
        expanded_slice: Tuple[int, int],
    ) -> np.ndarray:
        cache_key = (window_name, output_type, int(track_index))
        cached = self._reference_prediction_cache.get(cache_key)
        if cached is not None:
            return cached
        ref_array = self._load_reference_prediction_array(window_name, output_type)
        if ref_array.ndim == 2:
            ref_track_index = self._reference_track_index(window_name, output_type, track_index, filtered_position)
            if not (0 <= ref_track_index < ref_array.shape[1]):
                raise ValueError(f"track de referencia {ref_track_index} fora do limite para {output_type} shape={ref_array.shape}")
            row = np.asarray(ref_array[:, ref_track_index], dtype=np.float32)
        else:
            row = np.asarray(ref_array.flatten() if ref_array.ndim > 1 else ref_array, dtype=np.float32)
        axis = self.dynamic_indel_aligner.get_alignment_axis(window_name)
        ref_start_offset = int(axis.get("ref_start_offset", 0))
        ref_length = int(axis.get("ref_length", 0))
        expanded_index_map = {int(k): int(v) for k, v in axis.get("expanded_index_map", {}).items()}
        reference_entry = {
            "copy_from_indices": [ref_start_offset + ref_idx for ref_idx in range(ref_length) if ref_idx in expanded_index_map],
            "expanded_indices": [expanded_index_map[ref_idx] for ref_idx in range(ref_length) if ref_idx in expanded_index_map],
            "insertion_indices": [],
            "deletion_indices": [],
            "snp_indices": [],
        }
        aligned = build_aligned_haplotype_tensor(
            row=row,
            entry=reference_entry,
            expanded_length=expanded_length,
            neutral_value=self.indel_neutral_value,
            include_valid_mask=False,
            include_snp_mask=False,
            expanded_slice=expanded_slice,
        )[0]
        self._reference_prediction_cache[cache_key] = aligned
        return aligned

    def _process_windows(self, windows: Dict, sample_id: Optional[str] = None) -> np.ndarray:
        if self.config.dataset_input.tensor_layout == "raw_center_crop":
            return self._process_windows_raw_center_crop(windows)
        if self.config.dataset_input.tensor_layout != "haplotype_channels":
            raise ValueError(f"tensor_layout inválido: {self.config.dataset_input.tensor_layout}")
        return self._process_windows_haplotype_channels(windows, sample_id=sample_id)

    def _process_windows_haplotype_channels(self, windows: Dict, sample_id: Optional[str] = None) -> np.ndarray:
        if self.haplotype_mode != "H1+H2":
            raise ValueError("tensor_layout='haplotype_channels' requer haplotype_mode='H1+H2'")
        gene_names = list(self.config.dataset_input.genes_to_use or windows.keys())
        if not gene_names:
            return np.array([]).reshape(2, 4, 0)

        h1_rows = []
        h2_rows = []

        for gene_name in gene_names:
            window_data = windows.get(gene_name)
            if window_data is None:
                continue

            window_sample_id = sample_id or self._infer_sample_id_from_window(window_data)
            if window_sample_id is None:
                raise ValueError("Nao foi possivel inferir sample_id para tensor_layout='haplotype_channels'")

            h1 = self._process_window_haplotype_channels(
                window_sample_id,
                gene_name,
                "H1",
                window_data.get("predictions_h1", {}),
                window_data.get("prediction_metadata_h1"),
            )
            h2 = self._process_window_haplotype_channels(
                window_sample_id,
                gene_name,
                "H2",
                window_data.get("predictions_h2", {}),
                window_data.get("prediction_metadata_h2"),
            )
            if h1 is None or h2 is None:
                continue

            h1_signals, h1_masks = h1
            h2_signals, h2_masks = h2
            if self.alphagenome_signal_variant_mask and self.feature_mode != "masks_only":
                expanded_slice = self._expanded_slice_for_gene(gene_name)
                variant_positions = self._global_variation_mask_for_gene(gene_name, expanded_slice)
                if variant_positions.shape[0] != h1_signals.shape[1]:
                    raise ValueError(
                        f"Mascara global de variacao para {gene_name} tem tamanho {variant_positions.shape[0]}, "
                        f"mas sinais AlphaGenome tem tamanho {h1_signals.shape[1]}"
                    )
                h1_signals = h1_signals.copy()
                h2_signals = h2_signals.copy()
                h1_signals[:, ~variant_positions] = 0.0
                h2_signals[:, ~variant_positions] = 0.0
            if self.feature_mode == "masks_only":
                h1_rows.append(h1_masks)
                h2_rows.append(h2_masks)
            elif self.feature_mode == "signals_only":
                h1_rows.append(h1_signals)
                h2_rows.append(h2_signals)
            else:
                h1_rows.append(np.concatenate([h1_signals, h1_masks], axis=0))
                h2_rows.append(np.concatenate([h2_signals, h2_masks], axis=0))

        if not h1_rows or not h2_rows:
            return np.array([]).reshape(2, 4, 0)

        return np.stack([
            np.concatenate(h1_rows, axis=0),
            np.concatenate(h2_rows, axis=0),
        ], axis=0)

    def _infer_sample_id_from_window(self, window_data: Dict) -> Optional[str]:
        window_meta = window_data.get("window_metadata") or {}
        sample_id = window_meta.get("sample_id") or window_meta.get("individual_id")
        if sample_id:
            return sample_id
        return None

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.valid_sample_indices)

    def _load_base_item(self, base_idx: int) -> Tuple[Any, Any]:
        base_cached = self._base_item_cache.get(base_idx)
        if base_cached is not None:
            self._base_item_cache.move_to_end(base_idx)
            return base_cached

        t0 = time.perf_counter()
        input_data, output_data = self.base_dataset[base_idx]
        self.profile_stats["base_fetch_s"] += time.perf_counter() - t0
        self._base_item_cache[base_idx] = (input_data, output_data)
        while len(self._base_item_cache) > self._base_item_cache_limit:
            self._base_item_cache.popitem(last=False)
        return input_data, output_data

    def _normalize_features_tensor(self, features_tensor: torch.Tensor) -> torch.Tensor:
        if self.feature_mode == "masks_only":
            return features_tensor

        def param_tensor(
            cache_key: Tuple[Any, ...],
            params: List[Dict],
            field: str,
            default: float,
            clamp_min: Optional[float] = None,
        ) -> torch.Tensor:
            key = cache_key + (field, str(features_tensor.dtype), str(features_tensor.device))
            cached = self._normalization_tensor_cache.get(key)
            if cached is None:
                cached = torch.tensor(
                    [p.get(field, default) for p in params],
                    dtype=features_tensor.dtype,
                    device=features_tensor.device,
                ).view(-1, 1)
                if clamp_min is not None:
                    cached = cached.clamp_min(clamp_min)
                self._normalization_tensor_cache[key] = cached
            return cached

        if self.config.dataset_input.tensor_layout == "raw_center_crop":
            method = self.normalization_params.get("method", "zscore")
            per_track = self.normalization_params.get("per_track", False)
            if per_track:
                t0 = time.perf_counter()
                track_params = self.normalization_params["track_params"]
                cache_key = ("raw", int(features_tensor.shape[0]))
                params = self._normalization_mask_cache.get(cache_key)
                if params is None:
                    params = [track_params[ti] if ti < len(track_params) else track_params[ti % len(track_params)] for ti in range(features_tensor.shape[0])]
                    self._normalization_mask_cache[cache_key] = (torch.empty(0), params)
                else:
                    params = params[1]
                if method == "zscore":
                    mean = param_tensor(cache_key, params, "mean", 0.0)
                    std = param_tensor(cache_key, params, "std", 1.0, clamp_min=1e-8)
                    features_tensor = (features_tensor - mean) / std
                elif method == "minmax_keep_zero":
                    xmax = param_tensor(cache_key, params, "max", 1.0, clamp_min=1e-8)
                    features_tensor = features_tensor / xmax
                elif method == "log":
                    log_max = param_tensor(cache_key, params, "log_max", 1.0, clamp_min=1e-8)
                    features_tensor = torch.log1p(features_tensor) / log_max
                else:
                    features_tensor = apply_normalization(features_tensor, self.normalization_params)
                self.profile_stats["normalization_s"] += time.perf_counter() - t0
                return features_tensor
            return apply_normalization(features_tensor, self.normalization_params)

        method = self.normalization_params.get("method", "zscore")
        per_track = self.normalization_params.get("per_track", False)
        mask_channels_per_gene = self._mask_channels_per_gene()
        _strands = self._strands_per_gene()
        signal_channels_per_gene = 0 if self.feature_mode == "masks_only" else (
            _strands * len(self.ontology_terms) if self.ontology_terms else 1)
        if self.feature_mode == "signals_only":
            mask_channels_per_gene = 0
        channels_per_gene = signal_channels_per_gene + mask_channels_per_gene

        if features_tensor.ndim != 3:
            raise ValueError(f"Esperado tensor 3D (2,4,L), recebido shape={tuple(features_tensor.shape)}")
        if per_track:
            t0 = time.perf_counter()
            flat = features_tensor.view(-1, features_tensor.shape[-1])
            track_params = self.normalization_params["track_params"]
            cache_key = (
                "haplotype",
                int(flat.shape[0]),
                int(features_tensor.shape[1]),
                int(channels_per_gene),
                int(signal_channels_per_gene),
            )
            mask_entry = self._normalization_mask_cache.get(cache_key + (str(features_tensor.device),))
            if mask_entry is None:
                params = []
                normalize_rows = []
                for ti in range(flat.shape[0]):
                    channel_idx = ti % features_tensor.shape[1]
                    gene_channel_idx = channel_idx % channels_per_gene if channels_per_gene > 0 else channel_idx
                    is_mask_channel = gene_channel_idx >= signal_channels_per_gene
                    normalize_rows.append(not is_mask_channel)
                    params.append(track_params[ti] if ti < len(track_params) else track_params[ti % len(track_params)])
                row_mask = torch.tensor(normalize_rows, dtype=torch.bool, device=features_tensor.device)
                selected_params = [p for p, keep in zip(params, normalize_rows) if keep]
                self._normalization_mask_cache[cache_key + (str(features_tensor.device),)] = (row_mask, selected_params)
            else:
                row_mask, selected_params = mask_entry
            if row_mask.any():
                normalized = flat.clone()
                if method == "zscore":
                    mean = param_tensor(cache_key, selected_params, "mean", 0.0)
                    std = param_tensor(cache_key, selected_params, "std", 1.0, clamp_min=1e-8)
                    normalized[row_mask] = (flat[row_mask] - mean) / std
                elif method == "minmax_keep_zero":
                    xmax = param_tensor(cache_key, selected_params, "max", 1.0, clamp_min=1e-8)
                    normalized[row_mask] = flat[row_mask] / xmax
                elif method == "log":
                    log_max = param_tensor(cache_key, selected_params, "log_max", 1.0, clamp_min=1e-8)
                    normalized[row_mask] = torch.log1p(flat[row_mask]) / log_max
                else:
                    normalized[row_mask] = apply_normalization(flat[row_mask], self.normalization_params)
                features_tensor = normalized.view_as(features_tensor)
            self.profile_stats["normalization_s"] += time.perf_counter() - t0
            return features_tensor

        t0 = time.perf_counter()
        normalized = features_tensor.clone()
        channel_mask = []
        for channel_idx in range(features_tensor.shape[1]):
            gene_channel_idx = channel_idx % channels_per_gene if channels_per_gene > 0 else channel_idx
            channel_mask.append(gene_channel_idx < signal_channels_per_gene)
        if any(channel_mask):
            normalized[:, channel_mask, :] = apply_normalization(features_tensor[:, channel_mask, :], self.normalization_params)
        features_tensor = normalized
        self.profile_stats["normalization_s"] += time.perf_counter() - t0
        return features_tensor

    def _build_target_tensor(
        self,
        output_data: Dict,
        features_tensor: torch.Tensor,
        sample_id: Optional[str] = None,
    ) -> torch.Tensor:
        if self.prediction_target == "frog_likelihood":
            return torch.FloatTensor(output_data.get("frog_likelihood", np.zeros(150)))

        target_value = self._get_target_value(output_data)
        if self._residualized_config is not None:
            target_value = self.target_overrides.get(str(sample_id)) if sample_id is not None else None
        if self.config.label_permutation.enabled:
            if sample_id is None or sample_id not in self.permuted_targets_by_sample_id:
                return torch.tensor(-1, dtype=torch.long)
            target_value = self.permuted_targets_by_sample_id[sample_id]
        if target_value in self.target_to_idx:
            target_idx = self.target_to_idx[target_value]
            target_tensor = torch.tensor(target_idx, dtype=torch.long)
            if self.config.debug.taint_at_runtime:
                d = self.config.debug
                features_tensor = taint_sample(
                    features_tensor, target_idx, len(self.target_to_idx),
                    taint_type=d.taint_type,
                    taint_value=d.taint_value,
                    taint_horizontal_size=d.taint_horizontal_size,
                    taint_vertical_size=d.taint_vertical_size,
                    taint_horizontal_step=d.taint_horizontal_step,
                    taint_vertical_step=d.taint_vertical_step,
                )
            return target_tensor

        return torch.tensor(-1, dtype=torch.long)

    def _process_single_index(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        base_idx = self.valid_sample_indices[idx]
        input_data, output_data = self._load_base_item(base_idx)

        sample_id = self._infer_sample_id_from_input(input_data)
        if sample_id is None:
            sample_id = self._sample_id_for_base_index(base_idx)
        if sample_id is not None:
            self._inject_sample_id_into_windows(input_data, sample_id)

        t0 = time.perf_counter()
        features = self._process_windows(input_data["windows"], sample_id=sample_id)
        self.profile_stats["window_process_s"] += time.perf_counter() - t0
        features_tensor = self._normalize_features_tensor(torch.FloatTensor(features))
        target_tensor = self._build_target_tensor(output_data, features_tensor, sample_id=sample_id)
        self.profile_stats["getitem_calls"] += 1
        return features_tensor, target_tensor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cached = self._processed_item_cache.get(idx)
        if cached is not None:
            self._processed_item_cache.move_to_end(idx)
            return cached

        features_tensor, target_tensor = self._process_single_index(idx)

        self._processed_item_cache[idx] = (features_tensor, target_tensor)
        while len(self._processed_item_cache) > self._processed_item_cache_limit:
            self._processed_item_cache.popitem(last=False)

        return features_tensor, target_tensor

    def get_items_bulk(self, indices: List[int]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        items: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx in indices:
            cached = self._processed_item_cache.get(idx)
            if cached is not None:
                self._processed_item_cache.move_to_end(idx)
                items.append(cached)
                continue

            item = self._process_single_index(idx)
            self._processed_item_cache[idx] = item
            while len(self._processed_item_cache) > self._processed_item_cache_limit:
                self._processed_item_cache.popitem(last=False)
            items.append(item)
        return items

    def _infer_sample_id_from_input(self, input_data: Dict) -> Optional[str]:
        windows = input_data.get("windows", {})
        for window_data in windows.values():
            sample_id = self._infer_sample_id_from_window(window_data)
            if sample_id:
                return sample_id
        return None

    def _inject_sample_id_into_windows(self, input_data: Dict, sample_id: str) -> None:
        for window_data in input_data.get("windows", {}).values():
            window_meta = window_data.setdefault("window_metadata", {})
            window_meta.setdefault("sample_id", sample_id)

    def get_num_classes(self) -> int:
        return len(self.target_to_idx)

    def get_class_names(self) -> List[str]:
        return [self.idx_to_target[i] for i in range(len(self.idx_to_target))]

    def _rows_per_gene(self) -> int:
        if self.config.dataset_input.tensor_layout == "raw_center_crop":
            num_haplotypes = 2 if self.haplotype_mode == "H1+H2" else 1
            num_ontologies = len(self.ontology_terms) if self.ontology_terms else 1
            # AlphaGenome emits one column per (ontology, strand); both strands are kept
            # unless track_strands narrows them.
            num_strands = self._strands_per_gene()
            num_tracks = num_ontologies * num_strands
            return num_haplotypes * len(self.alphagenome_outputs) * num_tracks
        if self.feature_mode == "masks_only":
            return self._mask_channels_per_gene()
        num_ontologies = len(self.ontology_terms) if self.ontology_terms else 1
        # One signal row per (ontology, strand); track_strands narrows the strands, and
        # gene_track_strands narrows them to exactly one (this gene's sense strand).
        num_strands = self._strands_per_gene()
        signal_rows = num_strands * num_ontologies
        if self.feature_mode == "signals_only":
            return signal_rows
        mask_channels = self._mask_channels_per_gene()
        return signal_rows + mask_channels

    def _strands_per_gene(self) -> int:
        """Colunas de strand que cada gene contribui por ontologia."""
        if self.gene_track_strands:
            return 1
        return len(self.track_strands) if self.track_strands else 2

    def _mask_channels_per_gene(self) -> int:
        return 2 + (1 if self.indel_include_valid_mask else 0) + (1 if self.indel_include_snp_mask else 0)

    def get_input_shape(self) -> Tuple[int, int]:
        if self.config.dataset_input.tensor_layout == "raw_center_crop":
            for idx in range(min(64, len(self))):
                try:
                    f, _ = self[idx]
                    s = f.shape
                    if len(s) == 2:
                        return (s[0], s[1])
                    if len(s) == 3:
                        return (s[0] * s[1], s[2])
                except Exception:
                    continue
            effective = self.window_center_size // max(self.downsample_factor, 1)
            num_genes = len(self.config.dataset_input.genes_to_use or []) or 1
            return (self._rows_per_gene() * num_genes, effective)

        if self.config.dataset_input.tensor_layout == "haplotype_channels":
            if self.config.dataset_input.alphagenome_api_version != "1" or self.signal_source != "alphagenome":
                # AlphaGenome 2 answers several tracks per (condition, strand) -- assay title x
                # endedness x pipeline -- so the row count cannot be derived from the config:
                # read it from a real sample
                for idx in range(min(8, len(self))):
                    try:
                        f, _ = self[idx]
                    except Exception:
                        continue
                    s = f.shape
                    return (s[0] * s[1], s[2]) if len(s) == 3 else (s[0], s[1])
            effective = self.window_center_size // max(self.downsample_factor, 1)
            num_genes = len(self.config.dataset_input.genes_to_use or []) or 1
            num_haplotypes = 2 if self.haplotype_mode == "H1+H2" else 1
            return (num_haplotypes * self._rows_per_gene() * num_genes, effective)

        for idx in range(min(64, len(self))):
            try:
                f, _ = self[idx]
                s = f.shape
                if len(s) != 3:
                    raise ValueError(f"Esperado shape 3D canônico (2,4,L), recebido {tuple(s)}")
                return (s[0] * s[1], s[2])
            except Exception:
                continue
        effective = self.window_center_size // max(self.downsample_factor, 1)
        num_genes = len(self.config.dataset_input.genes_to_use or []) or 1
        return (self._rows_per_gene() * num_genes, effective)

    def get_input_size(self) -> int:
        r, c = self.get_input_shape()
        return r * c


# ===========================================================================
# CachedProcessedDataset
# ===========================================================================

class CachedProcessedDataset(Dataset):
    """
    Dataset que carrega dados pré-processados do cache em disco (``.pt``).

    Modos de carregamento
    ---------------------
    ``preload``
        Carrega tudo em RAM na inicialização (rápido, usa mais memória).
    ``lazy``
        Carrega sob demanda com LRU cache em memória.

    Parameters
    ----------
    data_file : Path
        Arquivo ``.pt`` com lista de tuplas ``(features_tensor, target_tensor)``.
    target_to_idx : Dict[str, int]
    idx_to_target : Dict[int, str]
    config : PipelineConfig
    split_name : Optional[str]
    length_hint : Optional[int]
    """

    def __init__(
        self,
        data_file: Path,
        target_to_idx: Dict[str, int],
        idx_to_target: Dict[int, str],
        config: PipelineConfig,
        split_name: Optional[str] = None,
        length_hint: Optional[int] = None,
    ):
        self.data_file = data_file
        self.target_to_idx = target_to_idx
        self.idx_to_target = idx_to_target
        self.config = config
        self.split_name = (split_name or self._infer_split_name()).lower()
        self._length_hint = length_hint
        self._sample_metadata = self._load_sample_metadata()
        self._shard_index = self._load_shard_index()

        self.loading_strategy = config.data_loading.loading_strategy
        self.cache_size = 0 if self._shard_index is not None else config.data_loading.cache_size
        self.shard_cache_size = int(getattr(config.data_loading, "shard_cache_size", 4) or 0)
        self._input_shape_hint: Optional[Tuple[int, int]] = self._load_input_shape_hint()
        self.profile_stats = {
            "getitem_calls": 0,
            "item_cache_hits": 0,
            "item_cache_misses": 0,
            "shard_cache_hits": 0,
            "shard_cache_misses": 0,
            "shard_load_calls": 0,
            "shard_load_s": 0.0,
        }

        console.print(f"[cyan]Preparando {data_file.name}...[/cyan]")
        if self.loading_strategy == "preload" and self._shard_index is None:
            self.data = torch.load(data_file)
            self._length = len(self.data)
            self._data_loaded = True
            console.print(f"[green]✓ {self._length} samples (preload)[/green]")
        elif self.loading_strategy == "preload" and self._shard_index is not None:
            self.data = self._load_all_shards()
            self._length = len(self.data)
            self._data_loaded = True
            self._cache = {}
            self._cache_order = []
            self._loaded_shard_path = None
            self._shard_cache: OrderedDict[Path, List[Tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()
            console.print(f"[green]✓ {self._length} samples (sharded preload)[/green]")
        elif self.loading_strategy == "lazy":
            self._length = self._determine_length()
            self._data_loaded = False
            self.data = None
            self._cache: Dict[int, Tuple] = {}
            self._cache_order: List[int] = []
            self._loaded_shard_path = None
            self._shard_cache: OrderedDict[Path, List[Tuple[torch.Tensor, torch.Tensor]]] = OrderedDict()
            console.print(f"[green]✓ {self._length} samples (lazy)[/green]")
        else:
            raise ValueError(f"loading_strategy inválida: {self.loading_strategy}")

    def _infer_split_name(self) -> str:
        stem = self.data_file.stem.lower()
        for key, val in {"train": "train", "val": "val", "validation": "val", "test": "test"}.items():
            if key in stem:
                return val
        return "train"

    def _determine_length(self) -> int:
        if self._length_hint is not None:
            return self._length_hint
        meta_path = self.data_file.parent / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            sz = meta.get("splits", {}).get(f"{self.split_name}_size")
            if sz:
                return sz
        raise RuntimeError(f"Não foi possível determinar tamanho de {self.data_file.name}")

    def _load_sample_metadata(self) -> Optional[List[Dict]]:
        try:
            split_index_file = self.data_file.parent / "split_index.json"
            if split_index_file.exists():
                with open(split_index_file) as f:
                    split_index = json.load(f)
                sample_ids = split_index.get(self.split_name, []) or []
                if sample_ids:
                    return [{"sample_id": sid} for sid in sample_ids]

            splits_file = self.data_file.parent / "splits_metadata.json"
            if not splits_file.exists():
                return None
            with open(splits_file) as f:
                splits = json.load(f)
            if splits.get("format_version", 1) >= 2:
                return splits.get(self.split_name, []) or None
        except Exception:
            return None
        return None

    def _load_shard_index(self) -> Optional[Dict]:
        shard_index_file = self.data_file.parent / "shards_index.json"
        if not shard_index_file.exists():
            return None
        with open(shard_index_file) as f:
            index = json.load(f)
        return index.get(self.split_name)

    def _load_input_shape_hint(self) -> Optional[Tuple[int, int]]:
        meta_path = self.data_file.parent / "metadata.json"
        if not meta_path.exists():
            return None
        if self.config.dataset_input.alphagenome_api_version != "1" or self.config.dataset_input.signal_source != "alphagenome":
            # v2's row count is not predictable from the config (several tracks per condition),
            # so neither the stored hint nor the expected shape can be trusted: read a sample
            return None
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            shape = meta.get("model_input_shape") or meta.get("feature_shape")
            if isinstance(shape, list) and len(shape) == 2:
                hint = (int(shape[0]), int(shape[1]))
                expected = self._expected_model_input_shape()
                if expected is not None and hint != expected:
                    return None
                return hint
        except Exception:
            return None
        return None

    def _expected_model_input_shape(self) -> Optional[Tuple[int, int]]:
        di = self.config.dataset_input
        effective = int(di.window_center_size) // max(int(di.downsample_factor), 1)
        num_genes = len(di.genes_to_use or []) or 1
        if di.tensor_layout == "haplotype_channels":
            mask_channels = 2 + int(di.indel_include_valid_mask) + int(di.indel_include_snp_mask)
            if di.feature_mode == "masks_only":
                rows_per_gene_per_hap = mask_channels
            elif di.feature_mode == "signals_only":
                rows_per_gene_per_hap = len(di.ontology_terms or []) or 1
            else:
                rows_per_gene_per_hap = (len(di.ontology_terms or []) or 1) + mask_channels
            num_haplotypes = 2 if di.haplotype_mode == "H1+H2" else 1
            return num_haplotypes * rows_per_gene_per_hap * num_genes, effective
        if di.tensor_layout == "raw_center_crop":
            return None
        return None

    def get_sample_id(self, idx: int) -> str:
        if self._sample_metadata and idx < len(self._sample_metadata):
            return self._sample_metadata[idx].get("sample_id", f"#{idx + 1}")
        return f"#{idx + 1}"

    def get_sample_metadata(self, idx: int) -> Dict:
        if self._sample_metadata and idx < len(self._sample_metadata):
            return self._sample_metadata[idx]
        return {"sample_id": f"#{idx + 1}", "superpopulation": "UNK", "population": "UNK", "sex": 0}

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        self.profile_stats["getitem_calls"] += 1
        if self.loading_strategy == "preload":
            if self._shard_index is None:
                features, target = self.data[idx]
            else:
                features, target = self._get_item_from_shards(idx)
        else:
            if idx in self._cache:
                self.profile_stats["item_cache_hits"] += 1
                features, target = self._cache[idx]
            else:
                self.profile_stats["item_cache_misses"] += 1
                if self._shard_index is None:
                    if not self._data_loaded or self.data is None:
                        t0 = time.perf_counter()
                        self.data = torch.load(self.data_file)
                        self.profile_stats["shard_load_s"] += time.perf_counter() - t0
                        self.profile_stats["shard_load_calls"] += 1
                        self._data_loaded = True
                    features, target = self.data[idx]
                else:
                    features, target = self._get_item_from_shards(idx)
                if self.cache_size > 0:
                    if len(self._cache) >= self.cache_size:
                        oldest = self._cache_order.pop(0)
                        del self._cache[oldest]
                    self._cache[idx] = (features, target)
                    self._cache_order.append(idx)

        if (
            self.config.debug.taint_at_runtime
            and self.config.output.prediction_target != "frog_likelihood"
        ):
            d = self.config.debug
            target_class = target.item() if target.ndim == 0 else target[0].item()
            features = taint_sample(
                features, target_class, len(self.target_to_idx),
                taint_type=d.taint_type,
                taint_value=d.taint_value,
                taint_horizontal_size=d.taint_horizontal_size,
                taint_vertical_size=d.taint_vertical_size,
                taint_horizontal_step=d.taint_horizontal_step,
                taint_vertical_step=d.taint_vertical_step,
            )

        return features, target, idx

    def unload_data(self):
        if self.loading_strategy == "lazy" and self.data is not None:
            import gc
            del self.data
            self.data = None
            self._data_loaded = False
            self._loaded_shard_path = None
            self._shard_cache.clear()
            gc.collect()

    def get_num_classes(self) -> int:
        return len(self.target_to_idx)

    def get_class_names(self) -> List[str]:
        return [self.idx_to_target[i] for i in range(len(self.idx_to_target))]

    def get_input_shape(self) -> Tuple[int, int]:
        if self._input_shape_hint is not None:
            return self._input_shape_hint
        if self._shard_index is not None and self._length > 0:
            features, _target, _idx = self[0]
            s = features.shape
            if len(s) == 3:
                return (s[0] * s[1], s[2])
            if len(s) == 2:
                return (s[0], s[1])
            return (1, s[0])

        if self.loading_strategy == "lazy" and not self._data_loaded:
            self.data = torch.load(self.data_file)
            self._data_loaded = True
        if self.data and len(self.data) > 0:
            s = self.data[0][0].shape
            if len(s) == 3:
                return (s[0] * s[1], s[2])
            if len(s) == 2:
                return (s[0], s[1])
            return (1, s[0])
        return (0, 0)

    def _get_item_from_shards(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._shard_index is None:
            raise RuntimeError("Shard index ausente")

        shard_size = self._shard_index["shard_size"]
        shard_id = idx // shard_size
        item_offset = idx % shard_size
        shard_name = self._shard_index["shards"][shard_id]
        shard_path = self.data_file.parent / shard_name

        if self._loaded_shard_path != shard_path or self.data is None:
            cached_shard = self._shard_cache.get(shard_path)
            if cached_shard is not None:
                self.profile_stats["shard_cache_hits"] += 1
                self._shard_cache.move_to_end(shard_path)
                self.data = cached_shard
            else:
                self.profile_stats["shard_cache_misses"] += 1
                t0 = time.perf_counter()
                self.data = torch.load(shard_path)
                self.profile_stats["shard_load_s"] += time.perf_counter() - t0
                self.profile_stats["shard_load_calls"] += 1
                if self.shard_cache_size > 0:
                    self._shard_cache[shard_path] = self.data
                    self._shard_cache.move_to_end(shard_path)
                    while len(self._shard_cache) > self.shard_cache_size:
                        self._shard_cache.popitem(last=False)
            self._data_loaded = True
            self._loaded_shard_path = shard_path

        return self.data[item_offset]

    def _load_all_shards(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        if self._shard_index is None:
            raise RuntimeError("Shard index ausente")

        items: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for shard_name in self._shard_index["shards"]:
            shard_path = self.data_file.parent / shard_name
            items.extend(torch.load(shard_path))

        expected = self._determine_length()
        if len(items) != expected:
            raise RuntimeError(
                f"Cache sharded inconsistente para {self.split_name}: "
                f"esperado {expected}, carregado {len(items)}"
            )
        return items

    def get_input_size(self) -> int:
        r, c = self.get_input_shape()
        return r * c
