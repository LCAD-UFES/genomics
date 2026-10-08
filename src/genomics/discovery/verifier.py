"""The symbolic verifier: validity, knowledge consistency, hold-out replication, novelty -> reward.

Edge verdicts:

=====================  ==============================================  ==================================
relation               supported when                                  contradicted when
=====================  ==============================================  ==================================
in_gene                variant within ``flank`` bp of the gene body    farther away
alters_protein         VEP: coding consequence in that gene            VEP: no coding consequence
regulates_expression   GTEx v8: significant eQTL for that gene         (never: absence is not evidence)
member_of              gene in the GO term / Reactome / KEGG set       gene not in the set
interacts_with         STRING combined score >= 0.4                    (never)
part_of_hallmark       gene in the anchors, or >= 20 % overlap         < 5 % overlap (pathways, GO terms)
=====================  ==============================================  ==================================

Anything else is ``unknown``: no credit, no penalty. An identifier that does not resolve (a gene
symbol HGNC does not know, a GO id that is obsolete, a variant the cohort does not carry) makes the
whole hypothesis **invalid**, and an invalid hypothesis earns nothing: knowledge cannot be
hallucinated into reward.

A biomarker's **chain** is complete when supported edges lead from its variant to its gene and from
the gene to a hallmark of aging. Knowledge credit is multiplied by statistical credit, so reciting
textbook biology without hold-out support earns nothing either.

The novelty bonus counts replicated biomarkers whose variant -> gene edge is supported and whose gene is
in neither GenAge nor LongevityMap (significant associations).

Hold-out tests: the biomarkers, in the submitted order, are tested one-sided (the predicted direction
is pre-registered) on the sealed fold with the cohort's covariates, under :class:`AlphaInvesting`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set

from genomics.discovery.cohort import Cohort, CohortError, SealedHoldout
from genomics.discovery.hallmarks import HALLMARKS
from genomics.discovery.hypothesis import Hypothesis, split_variant
from genomics.discovery.stats import AlphaInvesting, association
from genomics.visualizer.remote import RemoteError

GENE_RELATIONS = ("in_gene", "alters_protein", "regulates_expression")


@dataclass
class RewardWeights:
    statistics: float = 1.0
    knowledge: float = 0.5
    novelty: float = 0.25
    cost: float = 0.1
    invalid: float = 0.0          # reward of an invalid hypothesis (0, or slightly negative)
    target_biomarkers: int = 5    # replications needed for full statistical credit
    alpha: float = 0.05
    flank: int = 50_000           # in_gene: max distance from the gene body
    min_maf: float = 0.01


@dataclass
class EdgeVerdict:
    subject: str
    relation: str
    object: str
    verdict: str                  # supported | contradicted | unknown
    evidence: str = ""


@dataclass
class Verification:
    valid: bool
    errors: List[str] = field(default_factory=list)
    edges: List[EdgeVerdict] = field(default_factory=list)
    chains: List[Dict[str, Any]] = field(default_factory=list)
    tests: List[Dict[str, Any]] = field(default_factory=list)
    components: Dict[str, float] = field(default_factory=dict)
    reward: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Verifier:
    def __init__(self, cohort: Cohort, knowledge, weights: Optional[RewardWeights] = None):
        self.cohort = cohort
        self.knowledge = knowledge
        self.weights = weights or RewardWeights()

    # -- validity ------------------------------------------------------------------------------
    def validate(self, hyp: Hypothesis) -> List[str]:
        errors = list(hyp.errors)
        if not hyp.biomarkers and not errors:
            errors.append("No biomarkers.")
        k = self.knowledge
        entities = {(b.gene, "gene") for b in hyp.biomarkers}
        for e in hyp.mechanism:
            entities.add((e.subject, e.subject_kind))
            entities.add((e.object, e.object_kind))
        for entity, kind in sorted(entities):
            if kind == "variant":
                continue
            try:
                if kind == "gene":
                    approved = k.resolve_gene(entity)
                    if approved is None:
                        errors.append(f"Unknown gene symbol: {entity}.")
                    elif approved != entity:
                        errors.append(f"{entity} is not the approved HGNC symbol; use {approved}.")
                elif not k.entity_exists(entity, kind):
                    errors.append(f"Unknown or obsolete {kind} identifier: {entity}.")
            except RemoteError as exc:
                errors.append(f"Could not check {entity}: {exc}")
        variants = sorted({b.variant for b in hyp.biomarkers} | {e.subject for e in hyp.mechanism if e.subject_kind == "variant"})
        if variants:
            try:
                found = self.cohort.genotypes().variants(variants)
            except CohortError as exc:
                return errors + [str(exc)]
            for v in variants:
                if v not in found:
                    errors.append(f"Variant {v} is not in the cohort's VCFs (check chrom:pos:ref:alt).")
                else:
                    af = float(found[v].mean() / 2.0)
                    if min(af, 1 - af) < self.weights.min_maf:
                        errors.append(f"Variant {v} has minor allele frequency {min(af, 1 - af):.4f} < {self.weights.min_maf} in the cohort.")
        return errors

    # -- knowledge -----------------------------------------------------------------------------
    def check_edge(self, e, consequences: Dict[str, Dict[str, Any]]) -> EdgeVerdict:
        k = self.knowledge
        verdict = EdgeVerdict(e.subject, e.relation, e.object, "unknown")
        try:
            if e.relation == "in_gene":
                loc = k.gene_location(e.object)
                chrom, pos, _, _ = split_variant(e.subject)
                if loc is None:
                    verdict.evidence = "no Ensembl coordinates for the gene"
                elif loc["chrom"] != chrom:
                    verdict.verdict, verdict.evidence = "contradicted", f"{e.object} is on {loc['chrom']}"
                else:
                    distance = max(loc["start"] - pos, pos - loc["end"], 0)
                    ok = distance <= self.weights.flank
                    verdict.verdict = "supported" if ok else "contradicted"
                    verdict.evidence = "inside the gene body" if distance == 0 else f"{distance / 1000:.1f} kb from the gene body"
            elif e.relation == "alters_protein":
                g = (consequences.get(e.subject) or {}).get("genes", {}).get(e.object)
                if g and g["coding"]:
                    am = g.get("alphamissense")
                    verdict.verdict = "supported"
                    verdict.evidence = ",".join(c for c in g["consequences"] if c.endswith("variant")) + (f"; AlphaMissense {am['score']:.2f} ({am['class']})" if am else "")
                else:
                    verdict.verdict, verdict.evidence = "contradicted", f"VEP: {', '.join(g['consequences']) if g else 'no consequence in this gene'}"
            elif e.relation == "regulates_expression":
                hits = [r for r in k.eqtls(e.subject) if r.get("gene") == e.object]
                if hits:
                    best = hits[0]
                    verdict.verdict = "supported"
                    verdict.evidence = f"GTEx eQTL in {len(hits)} tissue(s); best {best['tissue']} NES {best['nes']:+.2f} p={best['p']:.1e}"
                else:
                    verdict.evidence = "no significant GTEx v8 eQTL for this gene"
            elif e.relation == "member_of":
                genes = k.members(e.object, e.object_kind)
                ok = e.subject in genes
                verdict.verdict = "supported" if ok else "contradicted"
                verdict.evidence = f"{k.entity_name(e.object, e.object_kind)} ({len(genes)} genes)"
            elif e.relation == "interacts_with":
                score = k.string_score(e.subject, e.object)
                verdict.verdict = "supported" if score >= 0.4 else "unknown"
                verdict.evidence = f"STRING combined score {score:.3f}"
            elif e.relation == "part_of_hallmark":
                hallmark = k.hallmark_genes(e.object)
                genes = k.members(e.subject, e.subject_kind)
                if e.subject_kind == "gene":
                    if e.subject in hallmark:
                        verdict.verdict, verdict.evidence = "supported", "gene annotated to the hallmark's anchors"
                    else:
                        verdict.evidence = "gene not annotated to the hallmark's anchors"
                elif genes:
                    share = len(genes & hallmark) / len(genes)
                    verdict.verdict = "supported" if share >= 0.2 else ("contradicted" if share < 0.05 else "unknown")
                    verdict.evidence = f"{share:.0%} of its {len(genes)} genes are in the hallmark's anchors"
        except (RemoteError, KeyError, ValueError) as exc:
            verdict.evidence = f"lookup failed: {exc}"
        return verdict

    def chains(self, hyp: Hypothesis, verdicts: List[EdgeVerdict]) -> List[Dict[str, Any]]:
        graph: Dict[str, Set[str]] = {}
        for v in verdicts:
            if v.verdict == "supported":
                graph.setdefault(v.subject, set()).add(v.object)
                if v.relation == "interacts_with":
                    graph.setdefault(v.object, set()).add(v.subject)

        def reachable(start: str) -> Set[str]:
            seen, queue = {start}, deque([start])
            while queue:
                for nxt in graph.get(queue.popleft(), ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
            return seen

        rows = []
        for b in hyp.biomarkers:
            linked = b.gene in graph.get(b.variant, set())
            hallmarks = sorted(h for h in reachable(b.gene) if h in HALLMARKS) if linked else []
            rows.append({"variant": b.variant, "gene": b.gene, "variant_to_gene": linked, "hallmarks": hallmarks,
                         "score": 1.0 if hallmarks else (0.5 if linked else 0.0)})
        return rows

    # -- statistics ----------------------------------------------------------------------------
    def holdout_tests(self, hyp: Hypothesis) -> List[Dict[str, Any]]:
        sealed = SealedHoldout(self.cohort)
        dosages = self.cohort.genotypes().variants([b.variant for b in hyp.biomarkers])
        covariates = self.cohort.covariates(sealed.rows)
        investing = AlphaInvesting(alpha=self.weights.alpha)
        rows = []
        for b in hyp.biomarkers:
            result = association(sealed.values, dosages[b.variant][sealed.rows], covariates, binary=self.cohort.binary)
            agrees = result["beta"] * b.sign > 0
            p_one = result["p"] / 2.0 if agrees else 1.0 - result["p"] / 2.0
            level = investing.next_level()
            replicated = investing.test(p_one)
            rows.append({"variant": b.variant, "gene": b.gene, "beta_alt": result["beta"], "se": result["se"], "p_two_sided": result["p"],
                         "p_one_sided": p_one, "direction_agrees": bool(agrees), "level": level, "replicated": bool(replicated),
                         "n": result["n"], "wealth_after": investing.wealth})
        return rows

    # -- everything ----------------------------------------------------------------------------
    def verify(self, hyp: Hypothesis, queries_used: int = 0, query_budget: int = 0, statistics: bool = True) -> Verification:
        w = self.weights
        errors = self.validate(hyp)
        if errors:
            return Verification(valid=False, errors=errors, reward=w.invalid, components={"invalid": 1.0})
        variants = sorted({e.subject for e in hyp.mechanism if e.relation == "alters_protein"})
        try:
            consequences = self.knowledge.variant_consequences(variants) if variants else {}
        except RemoteError:
            consequences = {}
        verdicts = [self.check_edge(e, consequences) for e in hyp.mechanism]
        chains = self.chains(hyp, verdicts)
        n_edges = max(len(verdicts), 1)
        contradicted = sum(v.verdict == "contradicted" for v in verdicts)
        r_kg = max(0.0, min(1.0, sum(c["score"] for c in chains) / len(chains) - 0.5 * contradicted / n_edges))
        out = Verification(valid=True, edges=verdicts, chains=chains)
        out.components = {"knowledge": r_kg, "contradicted_edges": float(contradicted), "supported_edges": float(sum(v.verdict == "supported" for v in verdicts))}
        if not statistics:
            return out
        tests = self.holdout_tests(hyp)
        replicated = [t for t in tests if t["replicated"]]
        r_stat = min(1.0, len(replicated) / w.target_biomarkers) * (len(replicated) / len(tests)) ** 0.5 if tests else 0.0
        linked = {(c["variant"], c["gene"]) for c in chains if c["variant_to_gene"]}
        novel_genes = sorted({t["gene"] for t in replicated if (t["variant"], t["gene"]) in linked
                              and not self.knowledge.known_longevity_gene(t["gene"])["known"]})
        r_novel = min(1.0, len(novel_genes) / w.target_biomarkers)
        cost = (queries_used / query_budget) if query_budget else 0.0
        out.tests = tests
        out.components.update({"statistics": r_stat, "novelty": r_novel, "cost": cost, "replicated": float(len(replicated)),
                               "tested": float(len(tests)), "novel_genes": float(len(novel_genes))})
        out.reward = w.statistics * r_stat + w.knowledge * r_kg * r_stat + w.novelty * r_novel - w.cost * cost
        return out
