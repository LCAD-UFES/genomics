"""A discovery cohort: samples, covariates, a family-aware split and a sealed hold-out phenotype.

Directory layout (written by :func:`prepare_cohort`, then a phenotype by :mod:`simulate` or
:func:`attach_phenotype`)::

    cohort.json                 name, phenotype description, VCF pattern, covariates, split, budgets
    samples.tsv                 sample, sex, population, superpopulation, family, split, PC1..PCk
    phenotype.discovery.tsv     sample, phenotype -- discovery fold only: what tools may read
    sealed/phenotype.holdout.tsv  read only by the verifier (SealedHoldout)
    sealed/truth.json           semi-synthetic cohorts only: the planted biomarkers, for evaluation
    genotypes/                  per-region dosage cache (npz)

Genotypes are read on demand from per-chromosome multi-sample VCFs with ``bcftools`` (the 1000 Genomes
high-coverage panel is the default); nothing genome-wide is materialized except the PCA markers.
Relatives always land in the same fold, and by default only founders are kept (no parent-child pairs).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from genomics.discovery.hypothesis import normalize_variant, split_variant

KG_PEDIGREE_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt"
KG_VCF_NAME = "1kGP_high_coverage_Illumina.{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
GT_DOSAGE = {"0|0": 0, "0/0": 0, "0|1": 1, "1|0": 1, "0/1": 1, "1/0": 1, "1|1": 2, "1/1": 2, "0": 0, "1": 1}
SEALED = "sealed"


class CohortError(RuntimeError):
    pass


def find_bcftools(explicit: Optional[str] = None) -> str:
    candidates = [explicit] if explicit else []
    candidates += [shutil.which("bcftools") or ""]
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        candidates.append(str(Path(prefix) / "bin" / "bcftools"))
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise CohortError("bcftools not found: install it (scripts/env/install.sh) or set cohort.bcftools in the config")


# ----------------------------------------------------------------------------- genotypes
@dataclass
class RegionGenotypes:
    variants: List[str]          # chrN:pos:ref:alt
    dosage: np.ndarray           # (n_variants, n_samples) float32, missing imputed with the mean

    def allele_frequency(self) -> np.ndarray:
        return self.dosage.mean(axis=1) / 2.0 if self.dosage.size else np.zeros(0)


class GenotypeSource:
    """Dosages of the cohort's samples from ``vcf_pattern`` (``{chrom}`` -> chr1 ... chrX)."""

    def __init__(self, vcf_pattern: str, samples: Sequence[str], cache_dir: Optional[Path] = None, bcftools: Optional[str] = None):
        self.vcf_pattern = vcf_pattern
        self.samples = list(samples)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.bcftools = find_bcftools(bcftools)
        self._columns: Dict[str, np.ndarray] = {}

    def vcf(self, chrom: str) -> str:
        path = self.vcf_pattern.format(chrom=chrom)
        if not Path(path).exists():
            raise CohortError(f"No VCF for {chrom}: {path}")
        return path

    def _sample_columns(self, chrom: str) -> np.ndarray:
        vcf = self.vcf(chrom)
        if vcf not in self._columns:
            names = subprocess.run([self.bcftools, "query", "-l", vcf], check=True, capture_output=True, text=True).stdout.split()
            index = {s: i for i, s in enumerate(names)}
            missing = [s for s in self.samples if s not in index]
            if missing:
                raise CohortError(f"{len(missing)} cohort samples are not in {vcf} (e.g. {missing[:3]})")
            self._columns[vcf] = np.asarray([index[s] for s in self.samples], np.int64)
        return self._columns[vcf]

    def _query(self, chrom: str, args: List[str]) -> RegionGenotypes:
        columns = self._sample_columns(chrom)
        cmd = [self.bcftools, "query", *args, "-f", "%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n", self.vcf(chrom)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        variants: List[str] = []
        rows: List[np.ndarray] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            fields = line.rstrip("\n").split("\t")
            if "," in fields[3]:
                continue
            variant = normalize_variant(f"{fields[0]}:{fields[1]}:{fields[2]}:{fields[3]}")
            if variant is None:  # symbolic SV alleles (<DEL>) and the like
                continue
            gts = fields[4:]
            codes = np.fromiter((GT_DOSAGE.get(gts[c], -1) for c in columns), dtype=np.float32, count=columns.size)
            bad = codes < 0
            if bad.any():
                codes[bad] = codes[~bad].mean() if (~bad).any() else 0.0
            variants.append(variant)
            rows.append(codes)
        stderr = proc.stderr.read() if proc.stderr else ""
        if proc.wait() != 0:
            raise CohortError(f"bcftools failed: {stderr.strip()[:400]}")
        dosage = np.vstack(rows) if rows else np.zeros((0, columns.size), np.float32)
        return RegionGenotypes(variants=variants, dosage=dosage)

    def region(self, chrom: str, start: int, end: int, min_af: float = 0.01) -> RegionGenotypes:
        """Common biallelic variants (panel AF in [min_af, 1 - min_af]) in ``chrom:start-end``."""
        key = hashlib.sha1(f"{self.vcf_pattern}|{chrom}|{start}|{end}|{min_af}|{len(self.samples)}|{self.samples[:3]}".encode()).hexdigest()[:20]
        path = self.cache_dir / f"{chrom}_{start}_{end}_{key}.npz" if self.cache_dir else None
        if path is not None and path.exists():
            with np.load(path, allow_pickle=False) as data:
                return RegionGenotypes(variants=[str(v) for v in data["variants"]], dosage=data["dosage"])
        args = ["-r", f"{chrom}:{max(1, int(start))}-{int(end)}"]
        if min_af > 0:
            args += ["-i", f"INFO/AF>={min_af} && INFO/AF<={1 - min_af}"]
        result = self._query(chrom, args)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, variants=np.asarray(result.variants, dtype=str), dosage=result.dosage)
            os.replace(tmp, path)
        return result

    def variants(self, variants: Iterable[str]) -> Dict[str, np.ndarray]:
        """{variant: dosage} for the variants present in the VCFs (absent ones are left out)."""
        by_chrom: Dict[str, List[str]] = {}
        for v in variants:
            by_chrom.setdefault(split_variant(v)[0], []).append(v)
        out: Dict[str, np.ndarray] = {}
        for chrom, wanted in by_chrom.items():
            regions = ",".join(sorted({f"{chrom}:{split_variant(v)[1]}-{split_variant(v)[1]}" for v in wanted}))
            got = self._query(chrom, ["-r", regions])
            index = {v: i for i, v in enumerate(got.variants)}
            for v in wanted:
                if v in index:
                    out[v] = got.dosage[index[v]]
        return out

    def contig_length(self, chrom: str) -> int:
        header = subprocess.run([self.bcftools, "view", "-h", self.vcf(chrom)], check=True, capture_output=True, text=True).stdout
        for line in header.splitlines():
            if line.startswith(f"##contig=<ID={chrom},"):
                for part in line[len("##contig=<"):-1].split(","):
                    if part.startswith("length="):
                        return int(part.split("=", 1)[1])
        raise CohortError(f"No contig length for {chrom}")


# ----------------------------------------------------------------------------- ancestry PCs
def pca_markers(source: GenotypeSource, chromosomes: Sequence[str], per_chromosome: int = 400, window: int = 5000,
                min_af: float = 0.05, progress=None) -> np.ndarray:
    """(n_markers, n_samples): the first common SNP in ``per_chromosome`` evenly spaced windows."""
    blocks = []
    for i, chrom in enumerate(chromosomes):
        if progress:
            progress(f"PCA markers {chrom} ({i + 1}/{len(chromosomes)})")
        length = source.contig_length(chrom)
        starts = np.linspace(1_000_000, length - 1_000_000 - window, per_chromosome).astype(int)
        with tempfile.NamedTemporaryFile("w", suffix=".regions", delete=False) as fh:
            for s in starts:
                fh.write(f"{chrom}\t{s}\t{s + window}\n")
            regions = fh.name
        try:
            got = source._query(chrom, ["-R", regions, "-i", f'TYPE="snp" && INFO/AF>={min_af} && INFO/AF<={1 - min_af}'])
        finally:
            os.unlink(regions)
        if not got.variants:
            continue
        positions = np.asarray([split_variant(v)[1] for v in got.variants])
        slot = np.searchsorted(starts, positions, side="right") - 1
        _, first = np.unique(slot, return_index=True)
        blocks.append(got.dosage[np.sort(first)])
    if not blocks:
        raise CohortError("No PCA markers found")
    return np.vstack(blocks)


def principal_components(markers: np.ndarray, components: int = 10) -> np.ndarray:
    """(n_samples, components) scores of standardized markers."""
    X = markers.T.astype(np.float64)
    mean = X.mean(axis=0)
    p = np.clip(mean / 2.0, 1e-3, 1 - 1e-3)
    X = (X - mean) / np.sqrt(2 * p * (1 - p))
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    scores = u[:, :components] * s[:components]
    return scores / scores.std(axis=0)


# ----------------------------------------------------------------------------- sample tables
def read_table(path: Path) -> List[Dict[str, str]]:
    text = Path(path).read_text(encoding="utf-8")
    delimiter = "\t" if "\t" in text.splitlines()[0] else ("," if "," in text.splitlines()[0] else None)
    if delimiter is None:  # whitespace-separated (the 1000 Genomes pedigree)
        lines = [line.split() for line in text.splitlines() if line.strip()]
        return [dict(zip(lines[0], row)) for row in lines[1:]]
    return list(csv.DictReader(text.splitlines(), delimiter=delimiter))


def kg_sample_table(remote) -> List[Dict[str, str]]:
    """The 3,202 1000 Genomes samples: FamilyID SampleID FatherID MotherID Sex Population Superpopulation."""
    text = remote.get_text(KG_PEDIGREE_URL, ttl=365 * 86400)
    lines = [line.split() for line in text.splitlines() if line.strip()]
    return [dict(zip(lines[0], row)) for row in lines[1:]]


def normalize_samples(rows: List[Dict[str, str]], founders_only: bool = True) -> List[Dict[str, str]]:
    """{sample, sex, population, superpopulation, family} rows; children of in-cohort parents dropped."""
    def pick(row, *names, default=""):
        for n in names:
            if row.get(n) not in (None, ""):
                return str(row[n])
        return default

    ids = {pick(r, "SampleID", "sample", "sample_id") for r in rows}
    out = []
    for r in rows:
        sample = pick(r, "SampleID", "sample", "sample_id")
        father, mother = pick(r, "FatherID", "father", default="0"), pick(r, "MotherID", "mother", default="0")
        if founders_only and (father in ids or mother in ids):
            continue
        out.append({"sample": sample, "sex": pick(r, "Sex", "sex", default="0"), "population": pick(r, "Population", "population"),
                    "superpopulation": pick(r, "Superpopulation", "superpopulation"), "family": pick(r, "FamilyID", "family", default=sample)})
    return out


def family_split(samples: List[Dict[str, str]], holdout_fraction: float, seed: int) -> Dict[str, str]:
    """{sample: 'discovery' | 'holdout'}; whole families per fold, stratified by superpopulation."""
    rng = np.random.default_rng(seed)
    families: Dict[str, List[str]] = {}
    pops: Dict[str, List[str]] = {}
    for s in samples:
        families.setdefault(s["family"], []).append(s["sample"])
        pops.setdefault(s["family"], []).append(s["superpopulation"])
    by_stratum: Dict[str, List[str]] = {}
    for fam in sorted(families):
        majority = max(sorted(set(pops[fam])), key=pops[fam].count)  # a family is never split, even across superpopulations
        by_stratum.setdefault(majority, []).append(fam)
    split: Dict[str, str] = {}
    for stratum in sorted(by_stratum):
        keys = by_stratum[stratum]
        order = rng.permutation(len(keys))
        total = sum(len(families[k]) for k in keys)
        held = 0
        for i in order:
            fold = "holdout" if held < holdout_fraction * total else "discovery"
            for sample in families[keys[i]]:
                split[sample] = fold
            if fold == "holdout":
                held += len(families[keys[i]])
    return split


# ----------------------------------------------------------------------------- the cohort
class Cohort:
    """The policy-visible part of a cohort: samples, covariates and the discovery-fold phenotype."""

    def __init__(self, root: Path):
        self.root = Path(root)
        meta_path = self.root / "cohort.json"
        if not meta_path.exists():
            raise CohortError(f"Not a discovery cohort (no cohort.json): {self.root}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.samples: List[Dict[str, str]] = read_table(self.root / "samples.tsv")
        self.sample_ids = [s["sample"] for s in self.samples]
        self.index = {s: i for i, s in enumerate(self.sample_ids)}
        self.pc_names = [c for c in (self.samples[0].keys() if self.samples else []) if c.startswith("PC")]
        self._source: Optional[GenotypeSource] = None

    @property
    def binary(self) -> bool:
        return (self.meta.get("phenotype") or {}).get("kind", "binary") == "binary"

    def fold(self, name: str) -> np.ndarray:
        return np.asarray([i for i, s in enumerate(self.samples) if s["split"] == name], np.int64)

    def covariates(self, rows: np.ndarray, use: Optional[Sequence[str]] = None) -> np.ndarray:
        names = list(use) if use is not None else list(self.meta.get("covariates") or self.pc_names)
        cols = []
        for name in names:
            if name == "sex":
                cols.append([1.0 if self.samples[i]["sex"] in ("2", "F", "female") else 0.0 for i in rows])
            elif name.startswith("superpopulation"):
                groups = sorted({s["superpopulation"] for s in self.samples})
                for g in groups[1:]:
                    cols.append([1.0 if self.samples[i]["superpopulation"] == g else 0.0 for i in rows])
            else:
                cols.append([float(self.samples[i][name]) for i in rows])
        return np.asarray(cols, float).T if cols else np.zeros((rows.size, 0))

    def discovery_phenotype(self) -> Tuple[np.ndarray, np.ndarray]:
        """(rows, values) of the discovery fold."""
        values = {r["sample"]: float(r["phenotype"]) for r in read_table(self.root / "phenotype.discovery.tsv")}
        rows = np.asarray([self.index[s] for s in values], np.int64)
        return rows, np.asarray([values[s] for s in values], float)

    def genotypes(self) -> GenotypeSource:
        if self._source is None:
            self._source = GenotypeSource(self.meta["vcf_pattern"], self.sample_ids, self.root / "genotypes", self.meta.get("bcftools"))
        return self._source

    def describe(self) -> Dict[str, Any]:
        """What the policy may know about the cohort. Never its name or directory: a name such as
        ``semi_synthetic_igf1r`` gives the planted pathway away (a policy read it and went straight to IGF1R)."""
        rows, values = self.discovery_phenotype()
        pops: Dict[str, int] = {}
        for s in self.samples:
            pops[s["superpopulation"]] = pops.get(s["superpopulation"], 0) + 1
        info = {
            "phenotype": self.meta.get("phenotype"), "samples": len(self.samples),
            "discovery_samples": int(rows.size), "holdout_samples": int(self.fold("holdout").size),
            "superpopulations": pops, "covariates": self.meta.get("covariates"), "chromosomes": self.meta.get("chromosomes"),
        }
        if self.binary:
            info["discovery_cases"] = int(values.sum())
        return info


class SealedHoldout:
    """The hold-out phenotype. Only the verifier constructs this; tools never do."""

    def __init__(self, cohort: Cohort):
        self.cohort = cohort
        path = cohort.root / SEALED / "phenotype.holdout.tsv"
        if not path.exists():
            raise CohortError(f"No sealed hold-out phenotype: {path}")
        values = {r["sample"]: float(r["phenotype"]) for r in read_table(path)}
        self.rows = np.asarray([cohort.index[s] for s in values], np.int64)
        self.values = np.asarray([values[s] for s in values], float)

    def truth(self) -> Optional[Dict[str, Any]]:
        path = self.cohort.root / SEALED / "truth.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_tsv(path: Path, rows: List[Dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for r in rows:
            writer.writerow([r.get(c, "") for c in columns])


def prepare_cohort(out_dir: Path, samples: List[Dict[str, str]], vcf_pattern: str, *, name: str, chromosomes: Sequence[str],
                   phenotype: Dict[str, Any], holdout_fraction: float = 0.4, seed: int = 13, pcs: int = 10,
                   pca_markers_per_chromosome: int = 400, covariates: Optional[Sequence[str]] = None,
                   bcftools: Optional[str] = None, progress=None) -> Cohort:
    """Write cohort.json and samples.tsv (with split and ancestry PCs). The phenotype comes next."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = GenotypeSource(vcf_pattern, [s["sample"] for s in samples], out_dir / "genotypes", bcftools)
    scores = principal_components(pca_markers(source, chromosomes, pca_markers_per_chromosome, progress=progress), pcs)
    split = family_split(samples, holdout_fraction, seed)
    rows = []
    for i, s in enumerate(samples):
        row = dict(s, split=split[s["sample"]])
        for k in range(scores.shape[1]):
            row[f"PC{k + 1}"] = f"{scores[i, k]:.6f}"
        rows.append(row)
    pc_names = [f"PC{k + 1}" for k in range(scores.shape[1])]
    write_tsv(out_dir / "samples.tsv", rows, ["sample", "sex", "population", "superpopulation", "family", "split", *pc_names])
    meta = {
        "name": name, "phenotype": phenotype, "vcf_pattern": vcf_pattern, "chromosomes": list(chromosomes),
        "covariates": list(covariates) if covariates is not None else [*pc_names, "sex"], "holdout_fraction": holdout_fraction,
        "seed": seed, "bcftools": bcftools, "layout_version": 1,
    }
    (out_dir / "cohort.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return Cohort(out_dir)


def attach_phenotype(cohort: Cohort, values: Dict[str, float]) -> None:
    """Write the discovery fold's phenotype and seal the hold-out fold's."""
    disc = [{"sample": s["sample"], "phenotype": values[s["sample"]]} for s in cohort.samples if s["split"] == "discovery" and s["sample"] in values]
    hold = [{"sample": s["sample"], "phenotype": values[s["sample"]]} for s in cohort.samples if s["split"] == "holdout" and s["sample"] in values]
    write_tsv(cohort.root / "phenotype.discovery.tsv", disc, ["sample", "phenotype"])
    write_tsv(cohort.root / SEALED / "phenotype.holdout.tsv", hold, ["sample", "phenotype"])
