# -*- coding: utf-8 -*-
"""
interpretability.py
===================

Ferramentas de interpretabilidade para modelos genômicos.

Classes
-------
GradCAM   : Gradient-weighted Class Activation Mapping (Selvaraju et al., 2017)
DeepLIFT  : Deep Learning Important Features (Shrikumar et al., 2017) — regra Rescale via captum

Funções
-------
extract_dna_sequence         : Extrai sequência FASTA de uma região genômica
deeplift_completeness_check  : Verifica sum(attribution) == output(x) - output(baseline)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from captum.attr import DeepLift as _CaptumDeepLift
from rich.console import Console

console = Console()


MASK_TRACK_NAMES = ("ins_mask", "del_mask", "valid_mask")


def _mask_track_names(config: Any) -> List[str]:
    di = config.dataset_input
    names = ["ins_mask", "del_mask"]
    if getattr(di, "indel_include_valid_mask", False):
        names.append("valid_mask")
    if getattr(di, "indel_include_snp_mask", False):
        names.append("snp_mask")
    return names


def _unpack_dataset_item(item: Any) -> Tuple[torch.Tensor, Any, Optional[Any]]:
    if isinstance(item, (tuple, list)):
        if len(item) >= 3:
            return item[0], item[1], item[2]
        if len(item) == 2:
            return item[0], item[1], None
    raise ValueError("Dataset item deve ser (features, target) ou (features, target, metadata/index)")


def _target_as_int(target: Any) -> Optional[int]:
    if isinstance(target, torch.Tensor):
        if target.numel() != 1:
            return None
        return int(target.item())
    try:
        return int(target)
    except Exception:
        return None


def _track_curie(record: Dict) -> Optional[str]:
    """The biosample CURIE of a track record, whichever AlphaGenome generation wrote it.

    v2 renamed the column ``ontology_curie`` -> ``biosample_curie``, so reading only the v1 name
    labels every v2 track ``None``.
    """
    for column in ("ontology_curie", "biosample_curie"):
        value = record.get(column)
        if value:
            return str(value)
    return None


def _filter_signal_track_metadata(config: Any, track_metadata: Optional[List[Dict]]) -> Optional[List[Dict]]:
    if not track_metadata:
        return None
    requested = set(config.dataset_input.ontology_terms or [])
    if not requested:
        return list(track_metadata)
    return [m for m in track_metadata if _track_curie(m) in requested]


def build_haplotype_track_layout(
    config: Any,
    track_metadata: Optional[List[Dict]] = None,
) -> List[Dict[str, Any]]:
    """Return row metadata mapping tensor rows to (gene, haplotype, track).

    For ``tensor_layout="haplotype_channels"``, haplotype is an explicit tensor
    axis (``(haplotype, row, position)``), so this returns row metadata for one
    haplotype's worth of tracks -- rows ordered as ``gene_1 tracks, gene_2
    tracks, ...`` -- with no ``"haplotype"`` key (the caller applies the same
    row indices to each haplotype slice).

    For ``tensor_layout="raw_center_crop"``, there is no explicit haplotype
    axis: `ProcessedGenomicDataset._process_windows_raw_center_crop` stacks each
    haplotype's tracks as extra rows per gene (``gene_1-H1 tracks, gene_1-H2
    tracks, gene_2-H1 tracks, ...`` when ``haplotype_mode="H1+H2"``). This
    returns one entry per (gene, haplotype, track) with a ``"haplotype"`` key
    (``"H1"``/``"H2"``) and ``row_index`` already accounting for that
    haplotype-major-within-gene layout, so it directly indexes the flat
    ``(row, position)`` tensor.

    For each gene, signal tracks come first, followed by the INDEL masks. The
    masks are deliberately returned as normal tracks so downstream ranking
    treats them exactly like RNA-seq tracks.
    """
    di = config.dataset_input
    genes = list(di.genes_to_use or di.gene_order or [])
    if not genes:
        raise ValueError("genes_to_use/gene_order vazio; nao e possivel mapear linhas")

    signal_metadata = _filter_signal_track_metadata(config, track_metadata)
    if di.track_strands:
        strands_per_track = len(di.track_strands)
    elif di.gene_track_strands:
        strands_per_track = 1
    else:
        strands_per_track = 2
    signal_count = strands_per_track * len(di.ontology_terms) if di.ontology_terms else 1
    if signal_metadata and len(signal_metadata) == signal_count:
        signal_tracks = []
        for signal_idx, meta in enumerate(signal_metadata):
            strand = meta.get("strand")
            ontology = _track_curie(meta)
            name = meta.get("name") or ontology or f"signal_{signal_idx}"
            signal_tracks.append({
                "track_type": "signal",
                "track_name": name,
                "signal_index": signal_idx,
                "ontology_curie": ontology,
                "strand": strand,
                "biosample_name": meta.get("biosample_name"),
                "metadata": meta,
            })
    else:
        ontology_terms = list(di.ontology_terms or [None])
        signal_tracks = []
        # AlphaGenome RNA-seq metadata is normally ordered as all + strands,
        # then all - strands. This is only a fallback when metadata is absent.
        for strand in (["+", "-"] if di.ontology_terms else [None]):
            for ontology in ontology_terms:
                if len(signal_tracks) >= signal_count:
                    break
                signal_idx = len(signal_tracks)
                label = f"{ontology}:{strand}" if ontology and strand else f"signal_{signal_idx}"
                signal_tracks.append({
                    "track_type": "signal",
                    "track_name": label,
                    "signal_index": signal_idx,
                    "ontology_curie": ontology,
                    "strand": strand,
                    "biosample_name": None,
                    "metadata": None,
                })

    feature_mode = getattr(di, "feature_mode", "signals_and_masks")
    if feature_mode == "masks_only":
        per_gene_tracks = []
    else:
        per_gene_tracks = list(signal_tracks)

    if feature_mode != "signals_only":
        for mask_idx, mask_name in enumerate(_mask_track_names(config)):
            per_gene_tracks.append({
                "track_type": "mask",
                "track_name": mask_name,
                "mask_index": mask_idx,
                "ontology_curie": None,
                "strand": None,
                "biosample_name": None,
                "metadata": None,
            })

    tracks_per_gene = len(per_gene_tracks)
    tensor_layout = getattr(di, "tensor_layout", "haplotype_channels")
    haplotype_mode = getattr(di, "haplotype_mode", "H1+H2")
    haplotypes: List[Optional[str]]
    if tensor_layout == "raw_center_crop":
        haplotypes = ["H1", "H2"] if haplotype_mode == "H1+H2" else [haplotype_mode]
    else:
        haplotypes = [None]
    stride_per_gene = tracks_per_gene * len(haplotypes)

    layout: List[Dict[str, Any]] = []
    for gene_idx, gene_name in enumerate(genes):
        for hap_idx, haplotype in enumerate(haplotypes):
            for track_idx, track in enumerate(per_gene_tracks):
                row_index = gene_idx * stride_per_gene + hap_idx * tracks_per_gene + track_idx
                entry = {
                    "row_index": row_index,
                    "gene_index": gene_idx,
                    "gene_name": gene_name,
                    "track_index_in_gene": track_idx,
                    **track,
                }
                if haplotype is not None:
                    entry["haplotype"] = haplotype
                layout.append(entry)
    return layout


def iter_track_attribution_rows(attrs: torch.Tensor, layout: List[Dict[str, Any]]):
    """Yield ``(row_meta, row_tensor)`` for every (haplotype, track) row in ``attrs``.

    Handles both canonical layouts from `build_haplotype_track_layout`: when haplotype is an
    explicit tensor axis (``layout`` rows carry no ``"haplotype"`` key), this loops
    ``attrs.shape[0]`` haplotypes and pairs each with the same per-haplotype ``layout``, adding a
    ``"haplotype"`` key. When haplotype is already folded into ``row_index`` (``layout`` rows
    already carry ``"haplotype"``, i.e. ``tensor_layout="raw_center_crop"``), ``attrs.shape[0]``
    is 1 and this iterates ``layout`` directly.
    """
    if layout and "haplotype" in layout[0]:
        for row_meta in layout:
            if row_meta["row_index"] >= attrs.shape[1]:
                continue
            yield row_meta, attrs[0, row_meta["row_index"]]
    else:
        hap_names = ["H1", "H2"] if attrs.shape[0] == 2 else [f"H{i + 1}" for i in range(attrs.shape[0])]
        for hap_idx, hap_name in enumerate(hap_names):
            for row_meta in layout[: attrs.shape[1]]:
                yield {"haplotype": hap_name, **row_meta}, attrs[hap_idx, row_meta["row_index"]]


def summarize_deeplift_by_track(
    attributions: torch.Tensor,
    config: Any,
    track_metadata: Optional[List[Dict]] = None,
) -> List[Dict[str, Any]]:
    """Summarize DeepLIFT attribution per haplotype/gene/track.

    Accepts attribution maps with shape ``[2, rows, L]`` (new canonical layout)
    or ``[rows, L]``. Masks are not filtered or down-weighted; they receive the
    same statistics as signal tracks.
    """
    attrs = attributions.detach().cpu()
    if attrs.ndim == 2:
        attrs = attrs.unsqueeze(0)
    if attrs.ndim != 3:
        raise ValueError(f"Esperado attributions [hap,row,L] ou [row,L], recebido {tuple(attrs.shape)}")

    layout = build_haplotype_track_layout(config, track_metadata=track_metadata)
    rows: List[Dict[str, Any]] = []
    for row_meta, row in iter_track_attribution_rows(attrs, layout):
        abs_row = row.abs()
        rows.append({
            **row_meta,
            "mean_abs_attr": float(abs_row.mean().item()),
            "sum_abs_attr": float(abs_row.sum().item()),
            "max_abs_attr": float(abs_row.max().item()),
            "mean_signed_attr": float(row.mean().item()),
            "sum_signed_attr": float(row.sum().item()),
        })
    rows.sort(key=lambda r: r["mean_abs_attr"], reverse=True)
    return rows


def find_top_deeplift_windows(
    attributions: torch.Tensor,
    config: Any,
    track_metadata: Optional[List[Dict]] = None,
    window_size: int = 512,
    top_k: int = 20,
) -> List[Dict[str, Any]]:
    """Find top attribution windows per haplotype/gene/track.

    Window ranking uses mean absolute attribution. Signal tracks and mask tracks
    are scanned in the same loop with the same scoring rule.
    """
    if window_size < 1:
        raise ValueError("window_size deve ser >= 1")
    attrs = attributions.detach().cpu()
    if attrs.ndim == 2:
        attrs = attrs.unsqueeze(0)
    if attrs.ndim != 3:
        raise ValueError(f"Esperado attributions [hap,row,L] ou [row,L], recebido {tuple(attrs.shape)}")

    layout = build_haplotype_track_layout(config, track_metadata=track_metadata)
    length = attrs.shape[-1]
    actual_window = min(window_size, length)
    windows: List[Dict[str, Any]] = []

    for row_meta, row_tensor in iter_track_attribution_rows(attrs, layout):
        row = row_tensor.abs().view(1, 1, -1)
        scores = nn.functional.avg_pool1d(row, kernel_size=actual_window, stride=1).view(-1)
        if scores.numel() == 0:
            continue
        take = min(top_k, scores.numel())
        values, starts = torch.topk(scores, k=take)
        for value, start in zip(values.tolist(), starts.tolist()):
            windows.append({
                **row_meta,
                "window_start": int(start),
                "window_end": int(start + actual_window),
                "window_center": int(start + actual_window // 2),
                "window_size": int(actual_window),
                "mean_abs_attr": float(value),
            })

    windows.sort(key=lambda r: r["mean_abs_attr"], reverse=True)
    return windows[:top_k]


class GradCAM:
    """
    Grad-CAM para CNNs genômicas (CNNAncestryPredictor / CNN2AncestryPredictor).

    Registra hooks na última camada convolucional e calcula a combinação
    ponderada das ativações pelos gradientes médios por canal.

    Parâmetros
    ----------
    model : nn.Module
        Modelo CNN com atributo `conv` (CNN) ou `stage3` (CNN2).
    target_layer : str
        'auto' — detecta automaticamente.
    """

    def __init__(self, model: nn.Module, target_layer: str = "auto"):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._hooks: list = []
        self._setup_hooks()

    def _setup_hooks(self):
        model_type = type(self.model).__name__
        if model_type == "CNNAncestryPredictor":
            target = self.model.conv
            self._layer_name = "conv"
        elif model_type == "CNN2AncestryPredictor":
            # Stage 3 é o último bloco convolucional: Sequential(Conv2d, BN, ReLU)
            # O Conv2d é o primeiro elemento
            target = self.model.stage3[0]
            self._layer_name = "stage3[0]"
        else:
            raise ValueError(f"Grad-CAM não suportado para {model_type}")

        self._hooks.append(target.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach())
        ))
        self._hooks.append(target.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach())
        ))
        console.print(f"[cyan]Grad-CAM: camada alvo = {self._layer_name}[/cyan]")

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> Tuple[torch.Tensor, int]:
        """
        Gera mapa de ativação Grad-CAM.

        Parameters
        ----------
        input_tensor : torch.Tensor
            Tensor [batch, rows, cols].
        target_class : int, optional
            Classe alvo. Se None, usa a predita.

        Returns
        -------
        Tuple[torch.Tensor, int]
            (cam_resized [rows, cols], target_class_idx)
        """
        was_training = self.model.training
        self.model.eval()

        inp = input_tensor.clone().requires_grad_(True)
        output = self.model(inp)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        n_cls = output.shape[1]
        grad = torch.ones_like(output) / max(n_cls - 1, 1)
        grad[0, target_class] = 0.0
        output.backward(gradient=grad, retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze()

        target_h = len(self.model.rows_to_use) if hasattr(self.model, "rows_to_use") else input_tensor.shape[1]
        target_w = input_tensor.shape[2]

        cam_resized = nn.functional.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze()

        if was_training:
            self.model.train()
        return cam_resized.cpu(), target_class

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class DeepLIFT:
    """
    DeepLIFT via captum (regra Rescale genuína, não a aproximação gradiente × input).

    captum.attr.DeepLift propaga multiplicadores discretos por cada não-linearidade
    do modelo (substituindo o gradiente pontual por (f(x) - f(x0)) / (x - x0), com
    fallback para o gradiente quando x - x0 ≈ 0), o que evita que a atribuição
    colapse para gradiente(x) * x e fique proporcional à magnitude bruta do input --
    ver `deeplift_completeness_check` para validar a implementação numa amostra.

    Requer que as não-linearidades do modelo sejam módulos (`nn.ReLU()` etc.), não
    chamadas funcionais soltas no `forward` -- é o caso de CNN2AncestryPredictor.

    Parâmetros
    ----------
    model : nn.Module
        Qualquer modelo (NN, CNN, CNN2).
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._captum_dl = _CaptumDeepLift(model)
        self._baseline_cache: Optional[torch.Tensor] = None
        self._class_mean_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        self._class_input_mean_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, int]] = {}

    def _get_baseline(self, input_tensor: torch.Tensor, baseline_type: str, dataset=None) -> torch.Tensor:
        if baseline_type == "zeros":
            return torch.zeros_like(input_tensor)
        elif baseline_type == "mean":
            if self._baseline_cache is None:
                if dataset is None:
                    return torch.zeros_like(input_tensor)
                console.print("[cyan]Calculando baseline (média do dataset)...[/cyan]")
                samples = [_unpack_dataset_item(dataset[i])[0] for i in range(min(len(dataset), 10000))]
                # Mantém a dimensão de batch (tamanho 1) no cache -- captum exige que o shape do
                # baseline bata com o input ou tenha batch=1 para fazer broadcast; a subtração de
                # tensores usada antes do captum fazia esse broadcast silenciosamente, mascarando
                # a falta dessa dimensão aqui.
                self._baseline_cache = torch.stack(samples).mean(dim=0).unsqueeze(0)
            return self._baseline_cache.to(input_tensor.device)
        raise ValueError(f"baseline_type inválido: {baseline_type}")

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None,
                 baseline_type: str = "zeros", dataset=None) -> Tuple[torch.Tensor, int]:
        """
        Gera atribuições DeepLIFT (regra Rescale, via captum).

        Returns
        -------
        Tuple[torch.Tensor, int]
            (atribuições sem dimensão de batch, target_class_idx). No layout
            atual isso é [haplotypes, rows, cols].
        """
        was_training = self.model.training
        self.model.eval()

        baseline = self._get_baseline(input_tensor, baseline_type, dataset)

        if target_class is None:
            with torch.no_grad():
                target_class = self.model(input_tensor).argmax(dim=1).item()

        attributions = self._captum_dl.attribute(input_tensor, baselines=baseline, target=target_class)

        if was_training:
            self.model.train()
        return attributions.detach().squeeze(0).cpu(), target_class

    def generate_class_mean(self, target_class_idx: int, dataset: Any,
                            baseline_type: str = "zeros") -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """
        Calcula a média das atribuições DeepLIFT para todas as amostras de uma classe,
        cada uma atribuída em relação à saída dessa mesma classe.

        Returns
        -------
        Tuple[mean_attributions, mean_input, num_samples]
        """
        return self.generate_class_mean_cross(target_class_idx, target_class_idx, dataset,
                                               baseline_type=baseline_type)

    def generate_class_mean_cross(self, sample_class_idx: int, target_class_idx: int, dataset: Any,
                                  baseline_type: str = "zeros") -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
        """
        Generalização de `generate_class_mean`: seleciona amostras pelo rótulo verdadeiro
        (`sample_class_idx`) mas atribui cada uma em relação à saída `target_class_idx` do
        modelo -- as duas classes podem ser diferentes, permitindo explicações cruzadas
        (ex.: por que amostras da classe A não pendem para a classe B).

        Returns
        -------
        Tuple[mean_attributions, mean_input, num_samples]
        """
        cache_key = (sample_class_idx, target_class_idx)
        if cache_key in self._class_mean_cache:
            mean_input, n = self._class_input_mean_cache[cache_key]
            return self._class_mean_cache[cache_key], mean_input, n

        device = next(self.model.parameters()).device
        samples = []
        for i in range(len(dataset)):
            sample, target, _meta = _unpack_dataset_item(dataset[i])
            if _target_as_int(target) == sample_class_idx:
                samples.append(sample)
        if not samples:
            return None, None, 0

        mean_input = torch.stack(samples).mean(dim=0)
        attrs = []
        for s in samples:
            a, _ = self.generate(s.unsqueeze(0).to(device), target_class=target_class_idx,
                                 baseline_type=baseline_type, dataset=dataset)
            attrs.append(a)

        mean_attr = torch.stack(attrs).mean(dim=0)
        self._class_mean_cache[cache_key] = mean_attr
        self._class_input_mean_cache[cache_key] = (mean_input, len(samples))
        return mean_attr, mean_input, len(samples)


def deeplift_completeness_check(
    deeplift: DeepLIFT,
    input_tensor: torch.Tensor,
    target_class: int,
    baseline_type: str = "zeros",
    dataset: Any = None,
) -> Tuple[float, float]:
    """
    Verifica a propriedade de completeness do DeepLIFT numa amostra: sum(attribution)
    deve bater com output(x) - output(baseline) na classe alvo. Gradiente×input (a
    aproximação antiga) não satisfaz essa igualdade em geral; a regra Rescale sim, a
    menos de erro numérico -- um desvio grande indica baseline incompatível, camada
    não suportada pelo captum, ou outro problema de setup.

    Returns
    -------
    Tuple[float, float]
        (attr_sum, output_diff) -- devem ficar próximos.
    """
    attrs, _ = deeplift.generate(input_tensor, target_class=target_class,
                                  baseline_type=baseline_type, dataset=dataset)
    baseline = deeplift._get_baseline(input_tensor, baseline_type, dataset)
    was_training = deeplift.model.training
    deeplift.model.eval()
    with torch.no_grad():
        output_diff = (deeplift.model(input_tensor) - deeplift.model(baseline))[0, target_class].item()
    if was_training:
        deeplift.model.train()
    return float(attrs.sum().item()), output_diff


def extract_dna_sequence(dataset_dir: Path, sample_id: str, gene_name: str,
                         center_position: int, window_center_size: int,
                         sequence_length: int = 1000, haplotype: str = "H1") -> Optional[Tuple[str, str]]:
    """
    Extrai sequência de DNA centrada numa posição genômica de um arquivo FASTA individual.

    Parameters
    ----------
    dataset_dir : Path
        Diretório raiz do dataset.
    sample_id : str
        ID do indivíduo (ex: HG02635).
    gene_name : str
        Nome do gene (ex: DDB1).
    center_position : int
        Posição genômica central (para o header FASTA).
    window_center_size : int
        Tamanho da janela central usada no processamento.
    sequence_length : int
        Comprimento da sequência a extrair em bp.
    haplotype : str
        'H1' ou 'H2'.

    Returns
    -------
    Optional[Tuple[str, str]]
        (header, sequence) ou None se não encontrado.
    """
    fasta_path = (Path(dataset_dir) / "individuals" / sample_id / "windows" / gene_name
                  / f"{sample_id}.{haplotype}.window.fixed.fa")
    if not fasta_path.exists():
        console.print(f"[yellow]⚠ FASTA não encontrado: {fasta_path}[/yellow]")
        return None
    try:
        with open(fasta_path) as f:
            lines = f.readlines()
        if len(lines) < 2:
            return None
        sequence = "".join(l.strip() for l in lines[1:])
        center = len(sequence) // 2
        half = sequence_length // 2
        seq = sequence[max(0, center - half): min(len(sequence), center + half)]
        header = f">{sample_id}_{haplotype}_{gene_name}_center_{center_position}"
        return header, seq
    except Exception as e:
        console.print(f"[yellow]⚠ Erro ao ler FASTA: {e}[/yellow]")
        return None
