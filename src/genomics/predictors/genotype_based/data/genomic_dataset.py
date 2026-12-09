"""Dataset reader for the on-disk layout consumed by this package."""

from __future__ import annotations

import json
from typing import Any, Dict


def _load_genomic_longevity_dataset_class():
    from genomics.workflows.dataset_builders.non_longevous.genomic_dataset import GenomicLongevityDataset

    return GenomicLongevityDataset


GenomicLongevityDataset = _load_genomic_longevity_dataset_class()


class GenomicDataset(GenomicLongevityDataset):
    """Compatibility reader for the package dataset layout.

    ``predictions_dir_suffix`` selects which prediction directory of a window is read:
    ``predictions_H1`` by default, ``predictions_H1_v2`` for an arm predicted with AlphaGenome 2
    (see :mod:`genomics.workflows.alphagenome.predict_dataset`). The two arms share the dataset's
    FASTAs and differ only in this directory, so one dataset can hold both.
    """

    def __init__(self, *args, predictions_dir_suffix: str = "", **kwargs):
        self.predictions_dir_suffix = str(predictions_dir_suffix or "")
        super().__init__(*args, **kwargs)

    def _predictions_dir(self, window_dir, haplotype: str):
        return window_dir / f"predictions_{haplotype}{self.predictions_dir_suffix}"

    def _load_window_data(self, sample_id: str, window_name: str) -> Dict:
        window_dir = self.dataset_dir / "individuals" / sample_id / "windows" / window_name
        ref_window_dir = self.dataset_dir / "references" / "windows" / window_name

        window_data: Dict[str, Any] = {}

        if self.load_sequences:
            ref_fasta = ref_window_dir / "ref.window.fa"
            h1_fasta = window_dir / f"{sample_id}.H1.window.fixed.fa"
            h2_fasta = window_dir / f"{sample_id}.H2.window.fixed.fa"

            try:
                window_data["ref_sequence"] = self._load_fasta_sequence(ref_fasta)
            except FileNotFoundError:
                window_data["ref_sequence"] = None

            try:
                window_data["h1_sequence"] = self._load_fasta_sequence(h1_fasta)
            except FileNotFoundError:
                window_data["h1_sequence"] = None

            try:
                window_data["h2_sequence"] = self._load_fasta_sequence(h2_fasta)
            except FileNotFoundError:
                window_data["h2_sequence"] = None

        if self.load_predictions:
            h1_dir = self._predictions_dir(window_dir, "H1")
            h2_dir = self._predictions_dir(window_dir, "H2")
            window_data["predictions_h1"] = self._load_predictions(h1_dir)
            window_data["predictions_h2"] = self._load_predictions(h2_dir)
            # Track metadata travels with the arrays: without it a request to restrict by
            # ontology or strand has no way to map a curie to a column index.
            window_data["prediction_metadata_h1"] = self._load_prediction_metadata(h1_dir)
            window_data["prediction_metadata_h2"] = self._load_prediction_metadata(h2_dir)

        meta_path = ref_window_dir / "window_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                window_data["window_metadata"] = json.load(f)

        return window_data
