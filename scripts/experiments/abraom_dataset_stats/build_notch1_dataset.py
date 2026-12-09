#!/usr/bin/env python3
"""Build the ABraOM/SABE NOTCH1 dataset in the canonical layout, ready for AlphaGenome predictions.

1. writes a per-sample metadata table (``sample_metadata.tsv``) keyed by the VCF sample names:
   sex, age, SABE cohort, global ancestry (EUR/AFR/NAM/EAS) and every clinical trait of the
   association scan -- the covariates and targets of the genotype-based pipeline;
2. writes the ``vcf-import`` spec: one window of --window-size bp centred on NOTCH1, built from
   the phased, REF/ALT-corrected VCF of ``phase_region.py`` and the full GRCh38 FASTA. The VCF
   only covers NOTCH1 +-50 kb (~160 kb), so the rest of a 524 kb window is reference sequence;
3. runs ``genomics dataset-builders vcf-import`` with that spec (unless --spec-only).

Everything is written under --out-dir (default data/abraom/notch1_dataset, git-ignored).

Usage:
    python scripts/experiments/abraom_dataset_stats/build_notch1_dataset.py \\
        --reference /dados/GENOMICS_DATA/references/GRCh38_full_analysis_set_plus_decoy_hla.fa
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pysam

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from notch1_association_scan import BINARY, CARDIO_SUBTYPES, CONTINUOUS, load_people, pick  # noqa: E402

ALPHAGENOME_LENGTHS = (16384, 131072, 524288, 1048576)


def slug(text: str) -> str:
    """ASCII snake_case column name for a trait label."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()


def sample_table(vcf: Path, phen: Path, anc: Path) -> pd.DataFrame:
    """One row per VCF sample with covariates and traits (NaN where unknown)."""
    names = list(pysam.VariantFile(str(vcf)).header.samples)
    people = load_people(phen, anc)
    ids = pd.Series(names, index=names).str.split("_").str[0]
    table = pd.DataFrame({"sample": names, "participant_id": ids.values})
    table = table.join(people, on="participant_id")
    out = pd.DataFrame({
        "sample": table["sample"],
        "sex": table["male"].map({1.0: "male", 0.0: "female"}),
        "age": (table["age10"] * 10).round(2),
        "cohort": table["cohort"],
        "anc_eur": table["EUR"], "anc_afr": table["AFR"], "anc_nam": table["NAM"], "anc_eas": table["EAS"],
    })
    for label, col in CONTINUOUS.items():
        out[slug(label)] = table[col]
    for label in BINARY:
        out[slug(label)] = table[label]
    for sub in CARDIO_SUBTYPES:
        out[slug(f"cardio {sub}")] = table[f"Cardio: {sub}"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/abraom"))
    ap.add_argument("--vcf", type=Path, help="phased VCF (default data/abraom/phased/1kgp/abraom_notch1.phased.vcf.gz)")
    ap.add_argument("--reference", type=Path, required=True, help="GRCh38 FASTA with chr-prefixed contigs (+ .fai)")
    ap.add_argument("--gtf", type=Path, help="gene table for the window centre (default: the vcf-import default)")
    ap.add_argument("--gene", default="NOTCH1")
    ap.add_argument("--window-size", type=int, default=524288, choices=ALPHAGENOME_LENGTHS)
    ap.add_argument("--out-dir", type=Path, default=Path("data/abraom/notch1_dataset"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--spec-only", action="store_true", help="write metadata and spec, do not import")
    args = ap.parse_args()

    vcf = args.vcf or args.data_dir / "phased" / "1kgp" / "abraom_notch1.phased.vcf.gz"
    if not vcf.exists():
        sys.exit(f"{vcf} not found: run phase_region.py first")
    phen = pick(args.data_dir, None, "FENOTIPOS*.xlsx", "phenotype spreadsheet")
    anc = pick(args.data_dir, None, "Ancestr*.xlsx", "ancestry spreadsheet")

    work = args.out_dir.parent / f"{args.out_dir.name}_inputs"
    work.mkdir(parents=True, exist_ok=True)
    meta = sample_table(vcf, phen, anc)
    meta_path = work / "sample_metadata.tsv"
    meta.to_csv(meta_path, sep="\t", index=False)
    print(f"{len(meta)} samples; {meta['age'].notna().sum()} with age, {meta['anc_afr'].notna().sum()} with ancestry -> {meta_path}")

    spec = {
        "name": f"abraom_sabe_{args.gene.lower()}_w{args.window_size // 1024}k",
        "output_dir": str(args.out_dir.resolve()),
        "vcf": str(vcf.resolve()),
        "reference_fasta": str(args.reference),
        "window_size": args.window_size,
        "genes": [args.gene],
        "metadata_file": str(meta_path.resolve()),
        "id_column": "sample",
        "sex_column": "sex",
        "workers": args.workers,
    }
    if args.gtf:
        spec["gtf"] = str(args.gtf)
    spec_path = work / "vcf_import_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"spec -> {spec_path}")
    if args.spec_only:
        return
    cmd = [sys.executable, "-m", "genomics", "dataset-builders", "vcf-import", "--spec", str(spec_path)]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
