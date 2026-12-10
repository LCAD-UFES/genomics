"""Track selection on AlphaGenome 2 predictions: v2 names the biosample column
``biosample_curie`` (v1: ``ontology_curie``) and a condition answers several tracks per strand."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from genomics.predictors.genotype_based.config import PipelineConfig  # noqa: E402
from genomics.predictors.genotype_based.data.processed_dataset import ProcessedGenomicDataset  # noqa: E402


class _Base:
    dataset_metadata = {"individuals": ["S1"], "individuals_pedigree": {"S1": {"superpopulation": "A"}}}

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {}, {"superpopulation": "A"}


V2_RNA = [  # as predict-dataset --api-version 2 --track-filter observed stores them
    {"biosample_curie": "UBERON:0002113", "strand": "+", "Assay title": "polyA plus RNA-seq"},
    {"biosample_curie": "UBERON:0002113", "strand": "-", "Assay title": "polyA plus RNA-seq"},
    {"biosample_curie": "UBERON:0002113", "strand": "-", "Assay title": "total RNA-seq"},
    {"biosample_curie": "UBERON:0002113", "strand": ".", "Assay title": "polyA plus RNA-seq"},
    {"biosample_curie": "UBERON:0002107", "strand": "-", "Assay title": "total RNA-seq"},
]


def _dataset(tmp_path, **dataset_input):
    config = PipelineConfig.model_validate({
        "dataset_input": {"dataset_dir": str(tmp_path), "alphagenome_outputs": ["rna_seq"],
                          "tensor_layout": "raw_center_crop", **dataset_input},
        "output": {"prediction_target": "superpopulation", "known_classes": ["A"]},
    })
    return ProcessedGenomicDataset(_Base(), config, normalization_params={"mean": 0.0, "std": 1.0},
                                   compute_normalization=False)


def test_ontology_filter_reads_v2_biosample_curie(tmp_path):
    ds = _dataset(tmp_path, ontology_terms=["UBERON:0002113"], track_strands=["-"], alphagenome_api_version="2",
                  predictions_dir_suffix="_v2")
    assert ds._filter_track_indices("rna_seq", V2_RNA) == [1, 2]
    ds = _dataset(tmp_path, ontology_terms=["UBERON:0002107", "UBERON:0002113"])
    assert ds._filter_track_indices("rna_seq", V2_RNA) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="Nenhuma track"):
        _dataset(tmp_path, ontology_terms=["CL:9999999"])._filter_track_indices("rna_seq", V2_RNA)


def test_v1_metadata_still_selected(tmp_path):
    v1 = [{"ontology_curie": "CL:1", "strand": "+"}, {"ontology_curie": "CL:2", "strand": "+"}]
    assert _dataset(tmp_path, ontology_terms=["CL:2"])._filter_track_indices("rna_seq", v1) == [1]


def test_fallback_metadata_path_uses_predictions_suffix(tmp_path):
    import json

    d = tmp_path / "individuals" / "S1" / "windows" / "G" / "predictions_H1_v2"
    d.mkdir(parents=True)
    (d / "rna_seq_metadata.json").write_text(json.dumps({"metadata": V2_RNA}), encoding="utf-8")
    ds = _dataset(tmp_path, predictions_dir_suffix="_v2", alphagenome_api_version="2")
    assert ds._load_prediction_track_metadata("S1", "G", "H1", "rna_seq") == V2_RNA


def test_v2_input_shape_comes_from_a_real_sample(tmp_path, monkeypatch):
    """v2 answers several tracks per (condition, strand): 5 conditions gave 10 RNA-seq rows per
    haplotype on ABraOM, so a shape computed as one row per condition built a CNN for half the
    input. The shape must be read from an actual processed sample."""
    import torch

    config = PipelineConfig.model_validate({
        "dataset_input": {"dataset_dir": str(tmp_path), "consensus_dataset_dir": str(tmp_path),
                          "alphagenome_outputs": ["rna_seq"], "tensor_layout": "haplotype_channels",
                          "feature_mode": "signals_only", "alphagenome_api_version": "2",
                          "predictions_dir_suffix": "_v2", "genes_to_use": ["G"],
                          "ontology_terms": ["UBERON:1", "UBERON:2", "UBERON:3", "UBERON:4", "UBERON:5"],
                          "gene_track_strands": {"G": "-"}, "window_center_size": 64},
        "output": {"prediction_target": "superpopulation", "known_classes": ["A"]},
    })
    try:
        ds = ProcessedGenomicDataset(_Base(), config, normalization_params={"mean": 0.0, "std": 1.0},
                                     compute_normalization=False)
    except Exception as exc:  # the haplotype_channels mappers need dataset files
        pytest.skip(f"cannot build a haplotype_channels dataset here: {exc}")
    monkeypatch.setattr(ProcessedGenomicDataset, "__len__", lambda self: 1)
    monkeypatch.setattr(ProcessedGenomicDataset, "__getitem__", lambda self, i: (torch.zeros(2, 10, 64), torch.tensor(0)))
    assert ds.get_input_shape() == (20, 64)


# ---------------------------------------------------------------------------
# signal_source: onehot_sequence -- the haplotype's own sequence instead of AlphaGenome tracks
# ---------------------------------------------------------------------------

def test_onehot_encode():
    import numpy as np

    from genomics.predictors.genotype_based.data.processed_dataset import onehot_encode

    out = onehot_encode("ACgtN-")
    assert out.shape == (6, 4)
    np.testing.assert_array_equal(out[:4], np.eye(4, dtype=np.float32))
    assert out[4:].sum() == 0  # N and gaps carry no base


def _onehot_config(tmp_path, feature_mode="signals_and_masks", **extra):
    return PipelineConfig.model_validate({
        "dataset_input": {"dataset_dir": str(tmp_path), "consensus_dataset_dir": str(tmp_path),
                          "alphagenome_outputs": ["rna_seq"], "tensor_layout": "haplotype_channels",
                          "feature_mode": feature_mode, "signal_source": "onehot_sequence",
                          "indel_include_valid_mask": True, "indel_include_snp_mask": True,
                          "genes_to_use": ["G"], "window_center_size": 8, **extra},
        "output": {"prediction_target": "superpopulation", "known_classes": ["A"]},
    })


def test_onehot_config_rules_and_names(tmp_path):
    from genomics.predictors.genotype_based.config import generate_experiment_name, get_dataset_cache_dir

    cfg = _onehot_config(tmp_path)
    assert "_onehot" in generate_experiment_name(cfg)
    ag = PipelineConfig.model_validate({**cfg.model_dump(mode="python"),
                                        "dataset_input": {**cfg.dataset_input.model_dump(mode="python"), "signal_source": "alphagenome"}})
    assert get_dataset_cache_dir(cfg) != get_dataset_cache_dir(ag)
    with pytest.raises(ValueError, match="haplotype_channels"):
        _onehot_config(tmp_path, tensor_layout="raw_center_crop")
    with pytest.raises(ValueError, match="delta_reference"):
        _onehot_config(tmp_path, alphagenome_signal_transform="delta_reference")


def test_onehot_rows_are_aligned_like_alphagenome_tracks(tmp_path, monkeypatch):
    """The FASTA AlphaGenome was given is one-hot encoded and mapped through the same
    bcftools-chain entry: a deleted reference position becomes all-zero in the 4 rows."""
    import numpy as np

    case = tmp_path / "individuals" / "S1" / "windows" / "G"
    case.mkdir(parents=True)
    (case / "S1.H1.window.fixed.fa").write_text(">S1\nACGTAC\n", encoding="utf-8")
    try:
        ds = ProcessedGenomicDataset(_Base(), _onehot_config(tmp_path),
                                     normalization_params={"mean": 0.0, "std": 1.0}, compute_normalization=False)
    except Exception as exc:
        pytest.skip(f"cannot build a haplotype_channels dataset here: {exc}")

    # haplotype positions 0..5 go to axis 0,1,2, (3 deleted), 4,5,6; axis has 8 positions
    entry = {"copy_from_indices": [0, 1, 2, 3, 4, 5], "expanded_indices": [0, 1, 2, 4, 5, 6],
             "insertion_indices": [], "deletion_indices": [3], "snp_indices": [1]}
    monkeypatch.setattr(ds.bcftools_chain_mapper, "get_haplotype_entry", lambda g, s, h: entry)
    monkeypatch.setattr(ds.dynamic_indel_aligner, "get_alignment_axis", lambda g: {"expanded_length": 8})
    monkeypatch.setattr(ds, "_expanded_slice_for_gene", lambda g: (0, 8))

    signals, masks = ds._process_window_haplotype_channels("S1", "G", "H1", predictions={})
    assert signals.shape == (4, 8)  # A, C, G, T
    expected = np.zeros((4, 8), dtype=np.float32)
    for axis_pos, base in zip([0, 1, 2, 4, 5, 6], "ACGTAC"):
        expected["ACGT".index(base), axis_pos] = 1.0
    np.testing.assert_array_equal(signals, expected)
    assert signals[:, 3].sum() == 0 and signals[:, 7].sum() == 0   # deletion / no base
    assert masks.shape[0] == 4                                     # ins, del, valid, snp
    assert masks[1, 3] == 1 and masks[3, 1] == 1                   # deletion and SNP marked


def test_model_row_check_accepts_v2_and_onehot_layouts(tmp_path):
    from genomics.predictors.genotype_based.models.nn_model import _resolve_gene_rows

    def cfg(**di):
        return PipelineConfig.model_validate({
            "dataset_input": {"dataset_dir": str(tmp_path), "consensus_dataset_dir": str(tmp_path),
                              "alphagenome_outputs": ["rna_seq"], "tensor_layout": "haplotype_channels",
                              "genes_to_use": ["G"], "window_center_size": 64, **di},
            "output": {"prediction_target": "superpopulation", "known_classes": ["A"]},
        })

    v2 = cfg(alphagenome_api_version="2", feature_mode="signals_only", ontology_terms=["U:1", "U:2", "U:3", "U:4", "U:5"],
             gene_track_strands={"G": "-"})
    assert _resolve_gene_rows(v2, (20, 64))[1] == list(range(20))   # 10 tracks per haplotype
    with pytest.raises(ValueError, match="AlphaGenome 2"):
        _resolve_gene_rows(v2, (21, 64))
    v2m = cfg(alphagenome_api_version="2", feature_mode="signals_and_masks", indel_include_valid_mask=True,
              indel_include_snp_mask=True, ontology_terms=["U:1"])
    assert len(_resolve_gene_rows(v2m, (28, 64))[1]) == 28          # 10 tracks + 4 masks per haplotype
    with pytest.raises(ValueError):
        _resolve_gene_rows(v2m, (8, 64))                            # masks alone: no signal row
    onehot = cfg(signal_source="onehot_sequence", feature_mode="signals_and_masks", indel_include_valid_mask=True,
                 indel_include_snp_mask=True)
    assert len(_resolve_gene_rows(onehot, (16, 64))[1]) == 16       # (4 one-hot + 4 masks) x 2
    with pytest.raises(ValueError):
        _resolve_gene_rows(onehot, (20, 64))
