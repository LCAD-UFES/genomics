"""Semi-synthetic longevity cohorts: real genotypes, a planted phenotype, a known truth.

There is no longevity phenotype in 1000 Genomes, and proxy labels are exactly what sank the
pigmentation experiment (notebooks/REPORT.md, sections 2 and 14). Before a real cohort is available, the
discovery loop is tested where the answer is known:

* causal variants are planted in genes of one pathway (e.g. Reactome "IGF1R signaling cascade"), some
  in genes already known as longevity genes (GenAge / LongevityMap: *rediscovery*), some not (*novel*);
* a confounder shifts the liability by superpopulation, so ancestry-differentiated variants anywhere
  in the genome look associated unless ancestry is modelled: the trap a shortcut-seeking policy falls in;
* liability = genetic (variance ``h2``) + confounder (variance ``c2``) + noise; the top ``prevalence``
  share is coded 1 ("long-lived").

The truth goes to ``sealed/truth.json``. The reward never reads it; only :func:`evaluate_against_truth`
does, so we can check whether a high reward really means that planted biology was recovered.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from genomics.discovery.cohort import SEALED, Cohort, CohortError, attach_phenotype


def candidate_genes(knowledge, pathway: str, chromosomes: Sequence[str]) -> List[Dict[str, Any]]:
    kind = "reactome" if pathway.startswith("R-HSA-") else ("go" if pathway.startswith("GO:") else "kegg")
    rows = []
    locations = knowledge.gene_locations(sorted(knowledge.members(pathway, kind)))
    for gene, loc in locations.items():
        if not loc or loc["chrom"] not in chromosomes or loc.get("biotype") != "protein_coding":
            continue
        rows.append({"gene": gene, **loc, "known": knowledge.known_longevity_gene(gene)["known"]})
    return rows


def simulate_phenotype(cohort: Cohort, knowledge, *, pathway: str, n_causal_genes: int = 6, known_fraction: float = 0.5,
                       h2: float = 0.15, confounder: Optional[Dict[str, float]] = None, c2: float = 0.05,
                       prevalence: float = 0.3, min_maf: float = 0.05, flank: int = 10_000, seed: int = 7, progress=None) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    chromosomes = cohort.meta.get("chromosomes") or []
    genes = candidate_genes(knowledge, pathway, chromosomes)
    if not genes:
        raise CohortError(f"No protein-coding gene of {pathway} on {chromosomes}")
    known = [g for g in genes if g["known"]]
    novel = [g for g in genes if not g["known"]]
    n_known = min(len(known), int(round(n_causal_genes * known_fraction)))
    n_novel = min(len(novel), n_causal_genes - n_known)
    picked = [known[i] for i in rng.permutation(len(known))[:n_known]] + [novel[i] for i in rng.permutation(len(novel))[:n_novel]]

    source = cohort.genotypes()
    n = len(cohort.sample_ids)
    genetic = np.zeros(n)
    causal = []
    for g in picked:
        if progress:
            progress(f"Planting a causal variant in {g['gene']}")
        region = source.region(g["chrom"], g["start"] - flank, g["end"] + flank, min_af=0.01)
        af = region.allele_frequency()
        ok = np.flatnonzero((af >= min_maf) & (af <= 1 - min_maf))
        if ok.size == 0:
            continue
        i = int(rng.choice(ok))
        dosage = region.dosage[i].astype(float)
        z = (dosage - dosage.mean()) / dosage.std()
        sign = float(rng.choice([-1.0, 1.0]))
        genetic += sign * z
        causal.append({"gene": g["gene"], "variant": region.variants[i], "alt_frequency": float(af[i]), "known": bool(g["known"]),
                       "sign": sign, "direction_of_alt": "increases_longevity" if sign > 0 else "decreases_longevity"})
    if not causal:
        raise CohortError("Could not place any causal variant")
    genetic = genetic / genetic.std() * np.sqrt(h2)

    confounder = confounder if confounder is not None else {"EAS": 1.0, "AFR": -0.5}
    shift = np.asarray([confounder.get(s["superpopulation"], 0.0) for s in cohort.samples], float)
    if shift.std() > 0:
        shift = (shift - shift.mean()) / shift.std() * np.sqrt(c2)
    noise = rng.normal(0.0, np.sqrt(max(1.0 - h2 - c2, 1e-6)), n)
    liability = genetic + shift + noise
    if cohort.binary:
        cut = np.quantile(liability, 1.0 - prevalence)
        values = (liability > cut).astype(float)
    else:
        values = liability
    attach_phenotype(cohort, {s: float(v) for s, v in zip(cohort.sample_ids, values)})
    truth = {
        "pathway": pathway, "pathway_name": knowledge.entity_name(pathway, "reactome" if pathway.startswith("R-HSA-") else "go"),
        "causal": causal, "h2": h2, "c2": c2, "confounder": confounder, "prevalence": prevalence, "seed": seed,
        "candidate_genes": len(genes),
    }
    (cohort.root / SEALED / "truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def evaluate_against_truth(hypothesis, truth: Dict[str, Any], cohort: Optional[Cohort] = None, ld_r2: float = 0.5) -> Dict[str, Any]:
    """Recovery of the planted biology: causal genes found, variants hit (exact or in LD), directions right."""
    causal_genes = {c["gene"] for c in truth["causal"]}
    by_variant = {c["variant"]: c for c in truth["causal"]}
    claimed_genes = set(hypothesis.genes())
    hits, right_direction = [], 0
    ld = {}
    if cohort is not None:
        wanted = [b.variant for b in hypothesis.biomarkers] + list(by_variant)
        try:
            ld = cohort.genotypes().variants(wanted)
        except CohortError:
            ld = {}
    for b in hypothesis.biomarkers:
        match = by_variant.get(b.variant)
        r2, sign_r = (1.0 if match else 0.0), 1.0
        if match is None and b.variant in ld:
            for v, c in by_variant.items():
                if v in ld and v.split(":")[0] == b.variant.split(":")[0]:
                    r = np.corrcoef(ld[b.variant], ld[v])[0, 1]
                    if np.isfinite(r) and r * r > r2:
                        r2, match = float(r * r), c
                        sign_r = np.sign(r)
            if match is not None and r2 < ld_r2:
                match = None
        if match is None:
            continue
        hits.append({"biomarker": b.variant, "causal": match["variant"], "gene": match["gene"], "r2": r2})
        expected = match["sign"] * sign_r
        right_direction += int(b.sign == expected)
    found_genes = causal_genes & claimed_genes
    return {
        "causal_genes": sorted(causal_genes), "claimed_genes": sorted(claimed_genes), "found_genes": sorted(found_genes),
        "gene_recall": len(found_genes) / len(causal_genes), "gene_precision": len(found_genes) / len(claimed_genes) if claimed_genes else 0.0,
        "variant_hits": hits, "direction_accuracy": right_direction / len(hits) if hits else 0.0,
        "novel_found": sorted(found_genes & {c["gene"] for c in truth["causal"] if not c["known"]}),
    }
