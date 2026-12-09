# -*- coding: utf-8 -*-
"""
data_splitting.py
=================

Funções para divisão de dados em conjuntos de treino/validação/teste com
consciência de grupos familiares (family-aware splitting).

O objetivo é garantir que indivíduos da mesma família permaneçam no mesmo
split, evitando data leakage por similaridade genética entre parentes.

Funções
-------
build_family_aware_sample_groups : Agrupa amostras por família
build_valid_sample_index_map     : Filtra amostras sem target válido
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from genomics.core.splitting import build_family_groups
from genomics.predictors.genotype_based.config import PipelineConfig


def _extract_family_links(pedigree: Dict) -> List[str]:
    from genomics.core.splitting import extract_family_links

    return extract_family_links(pedigree)


def build_family_aware_sample_groups(
    base_dataset: Any,
    config: PipelineConfig,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """
    Constrói grupos de amostras que devem permanecer no mesmo split.

    Tenta identificar grupos familiares através de três estratégias, em
    ordem de prioridade:
    1. `family_id` presente em `individual_metadata.json` (mais direto)
    2. Links de pedigree (father/mother/etc.) via union-find
    3. Fallback: cada indivíduo é seu próprio grupo (singleton)

    O parâmetro `family_split_mode` no config controla o comportamento:
    - ``'family_aware'`` (padrão): agrupa por família
    - ``'ignore'``: trata cada indivíduo como grupo independente

    Parameters
    ----------
    base_dataset : GenomicLongevityDataset
        Dataset base com atributo `dataset_metadata` e `dataset_dir`.
    config : PipelineConfig
        Configuração completa do experimento.

    Returns
    -------
    Tuple[List[List[int]], Dict[str, Any]]
        - Lista de grupos, onde cada grupo é uma lista de índices de amostras
          que devem permanecer juntos no mesmo split.
        - Dicionário com informações sobre o agrupamento (para logging).
    """
    dataset_metadata = getattr(base_dataset, "dataset_metadata", {}) or {}
    individuals = dataset_metadata.get("individuals", [])
    pedigree_map = dataset_metadata.get("individuals_pedigree", {})
    if not individuals:
        individuals = [str(idx) for idx in range(len(base_dataset))]
    return build_family_groups(
        sample_ids=individuals,
        pedigree_map=pedigree_map,
        individuals_dir=Path(base_dataset.dataset_dir) / "individuals",
        family_split_mode=config.data_split.family_split_mode,
    )


def build_valid_sample_index_map(base_dataset: Any, config: PipelineConfig) -> List[int]:
    """
    Retorna os índices do dataset base que têm um target válido para a
    tarefa de predição configurada.

    Utiliza `ProcessedGenomicDataset` em modo "probe" (sem normalização)
    apenas para descobrir quais amostras têm target válido, sem processar
    os dados de predição.

    Parameters
    ----------
    base_dataset : GenomicLongevityDataset
        Dataset base.
    config : PipelineConfig
        Configuração completa do experimento.

    Returns
    -------
    List[int]
        Lista de índices no dataset base com target válido.
    """
    from genomics.predictors.genotype_based.data.processed_dataset import ProcessedGenomicDataset

    probe_dataset = ProcessedGenomicDataset(
        base_dataset=base_dataset,
        config=config,
        normalization_params={"mean": 0.0, "std": 1.0},
        compute_normalization=False,
    )
    return list(probe_dataset.valid_sample_indices)


def sample_strata(records: Dict[str, Dict[str, Any]], sample_ids: List[str], fields: List[str], bins: int = 3) -> Dict[str, str]:
    """Stratum label per sample from ``fields``: text as is, numbers in ``bins`` quantile bins
    (cut points over the given samples -- no labels involved). A missing value is its own level."""
    from genomics.core.covariates import numeric

    parts: Dict[str, List[str]] = {s: [] for s in sample_ids}
    for field in fields:
        values = {s: records.get(s, {}).get(field) for s in sample_ids}
        nums = {s: numeric(v) for s, v in values.items()}
        present = [v for v in nums.values() if v is not None]
        numeric_field = present and all(nums[s] is not None for s, v in values.items() if v is not None and str(v).strip() != "")
        if numeric_field:
            ordered = sorted(present)
            cuts = [ordered[min(len(ordered) - 1, (len(ordered) * k) // bins)] for k in range(1, bins)]
            for s in sample_ids:
                v = nums[s]
                parts[s].append(f"{field}=NA" if v is None else f"{field}=q{sum(v >= c for c in cuts) + 1}")
        else:
            for s in sample_ids:
                v = values[s]
                parts[s].append(f"{field}={'NA' if v is None or str(v).strip() == '' else v}")
    return {s: "|".join(p) for s, p in parts.items()}


def stratified_group_split(
    group_strata: List[str], fractions: Tuple[float, float], seed: Optional[int]
) -> Tuple[List[int], List[int], List[int]]:
    """Train / val / test group indices with every stratum split in the same proportions.

    ``group_strata[i]`` is the stratum of group ``i``; within each stratum (sorted for
    determinism) groups are shuffled with ``seed`` and cut by ``fractions = (train, val)``.
    """
    import random

    rng = random.Random(seed)
    by_stratum: Dict[str, List[int]] = {}
    for index, stratum in enumerate(group_strata):
        by_stratum.setdefault(stratum, []).append(index)
    train: List[int] = []
    val: List[int] = []
    test: List[int] = []
    for stratum in sorted(by_stratum):
        members = by_stratum[stratum]
        if seed is not None and seed != -1:
            rng.shuffle(members)
        n_train = int(round(fractions[0] * len(members)))
        n_val = int(round(fractions[1] * len(members)))
        train += members[:n_train]
        val += members[n_train:n_train + n_val]
        test += members[n_train + n_val:]
    return train, val, test
