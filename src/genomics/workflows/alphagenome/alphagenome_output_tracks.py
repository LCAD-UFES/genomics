"""Export every AlphaGenome output track (one row per track) to CSV.

AlphaGenome 1 answers ``output_metadata()``. AlphaGenome 2 answers ``observed_metadata()`` (the
tracks seen in training) and, with ``--conditions-output``, also ``supported_conditions()``:
every condition with the imputation mode of each output type, i.e. what v2 can predict for a
tissue that has no observed track. On v2 the ``ontology_curie`` column is a copy of v2's
``biosample_curie`` so readers written for v1 still find the tissue.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd


OUTPUT_METADATA_ATTRS = [
    "rna_seq",
    "cage",
    "dnase",
    "atac",
    "chip_histone",
    "chip_tf",
    "splice_sites",
    "splice_junctions",
    "splice_site_usage",
    "procap",
    "contact_maps",
    # AlphaGenome 2 only
    "sc_gene_expression",
    "sc_atac",
    "methylation",
]


def tracks_table(metadata) -> pd.DataFrame:
    """One row per track from an ``OutputMetadata`` of either generation."""
    frames = []
    for attr in OUTPUT_METADATA_ATTRS:
        df = getattr(metadata, attr, None)
        if df is None:
            continue
        df = pd.DataFrame(df).copy()
        df["output_type"] = attr.upper()
        frames.append(df)
    if not frames:
        raise RuntimeError("No AlphaGenome output metadata frames were returned")
    table = pd.concat(frames, ignore_index=True)
    if "ontology_curie" not in table.columns and "biosample_curie" in table.columns:
        table["ontology_curie"] = table["biosample_curie"]
    return table


def export_tracks(
    api_key: Optional[str],
    output: Path,
    api_version: Optional[str] = None,
    conditions_output: Optional[Path] = None,
) -> pd.DataFrame:
    from genomics.core.alphagenome_connection import create_dna_client
    from genomics.workflows.alphagenome.api import load_client_module, normalize_api_version

    version = normalize_api_version(api_version)
    dna_client = load_client_module(version)
    model = create_dna_client(api_key=api_key, api_version=version)
    organism = dna_client.Organism.HOMO_SAPIENS
    if version == "2":
        metadata = model.observed_metadata(organism)
    else:
        metadata = model.output_metadata(organism=organism)

    all_tracks = tracks_table(metadata)
    all_tracks.to_csv(output, index=False)
    if conditions_output is not None:
        if version != "2":
            raise ValueError("--conditions-output needs --api-version 2 (v1 has no supported_conditions)")
        model.supported_conditions(organism).to_csv(conditions_output, index=False)
    return all_tracks


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export AlphaGenome output metadata tracks to CSV")
    parser.add_argument("--api-key", default=os.environ.get("ALPHAGENOME_API_KEY"))
    parser.add_argument("--output", type=Path, default=Path("alpha_genome_all_tracks.csv"))
    parser.add_argument("--api-version", default=None,
                        help="AlphaGenome generation, 1 or 2 (default: ALPHAGENOME_API_VERSION, else 1)")
    parser.add_argument("--conditions-output", type=Path, default=None,
                        help="v2 only: also write supported_conditions() (one row per condition, imputation mode per output)")
    args = parser.parse_args(argv)

    from genomics.core.alphagenome_connection import backend_configured

    if not backend_configured(args.api_key):
        parser.error("--api-key is required (or set ALPHAGENOME_API_KEY, or ALPHAGENOME_ADDRESS for a self-hosted server)")

    tracks = export_tracks(args.api_key, args.output, args.api_version, args.conditions_output)
    print(f"Saved {len(tracks)} AlphaGenome tracks to {args.output}")
    if args.conditions_output:
        print(f"Saved supported conditions to {args.conditions_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
