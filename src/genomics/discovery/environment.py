"""The discovery environment: tools a policy may call, budgets, and the reward on submission.

An episode is one attempt to propose biomarkers for the cohort's phenotype. The policy sees only the
discovery fold. Every statistical query (``scan_gene``, ``scan_pathway``, ``test_variants``) spends
budget; when it runs out, only lookups and the submission remain. ``submit_hypothesis`` ends the
episode with the :class:`~genomics.discovery.verifier.Verifier`'s reward. Each step is logged, so
episodes can be replayed, filtered by reward (rejection-sampling SFT) or scored for RL (GRPO).

The tool schemas follow the OpenAI function-calling format, which vLLM, SGLang, Ollama and llama.cpp
servers all accept.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from genomics.discovery import hallmarks as hallmark_table
from genomics.discovery.cohort import Cohort, CohortError
from genomics.discovery.hypothesis import json_schema, normalize_variant, parse_hypothesis
from genomics.discovery.stats import score_tests
from genomics.discovery.verifier import RewardWeights, Verifier
from genomics.visualizer.remote import RemoteError

TASK = """You are a computational geneticist. Your goal is to propose genetic biomarkers of human longevity for the cohort below that
(1) replicate on a sealed hold-out fold you cannot see and (2) are consistent with prior biological knowledge.

Cohort: {cohort}

How you are scored when you call submit_hypothesis:
- Each biomarker is a cohort variant (chrN:pos:ref:alt) with its gene, an effect allele and a direction. They are tested on the
  hold-out fold, one-sided, in YOUR order, under alpha-investing: put the most confident first; weak guesses drain the budget.
- Your mechanism edges are checked against Ensembl, VEP/AlphaMissense, GTEx, Reactome, Gene Ontology, KEGG, STRING and the hallmarks of aging.
  A biomarker scores fully when supported edges lead variant -> gene -> (pathway or GO term) -> hallmark.
- Any identifier that does not resolve makes the whole hypothesis invalid (reward 0). Use check_hypothesis first.
- Knowledge credit only counts for biomarkers that replicate. Replicated genes absent from GenAge/LongevityMap earn a novelty bonus.
- Statistical queries cost budget ({budget} queries). Ancestry differs between cases and controls: keep adjust_for_ancestry on unless you
  are checking for confounding.
Think step by step, use the tools, and finish with submit_hypothesis."""


@dataclass
class EnvConfig:
    query_budget: int = 60
    max_check_calls: int = 6
    scan_min_maf: float = 0.05
    scan_flank: int = 10_000
    max_pathway_genes: int = 60
    max_list: int = 60
    weights: RewardWeights = field(default_factory=RewardWeights)


def _round(x: float, digits: int = 4) -> float:
    return float(f"{x:.{digits}g}")


class DiscoveryEnv:
    def __init__(self, cohort: Cohort, knowledge, config: Optional[EnvConfig] = None, log_path: Optional[Path] = None):
        self.cohort = cohort
        self.knowledge = knowledge
        self.config = config or EnvConfig()
        self.verifier = Verifier(cohort, knowledge, self.config.weights)
        self.log_path = Path(log_path) if log_path else None
        self._rows, self._values = cohort.discovery_phenotype()
        self._covariates = cohort.covariates(self._rows)
        self.reset()

    # -- episode -------------------------------------------------------------------------------
    def reset(self) -> str:
        self.queries_used = 0
        self.check_calls = 0
        self.done = False
        self.result: Optional[Dict[str, Any]] = None
        self.steps: List[Dict[str, Any]] = []
        return self.task()

    def task(self) -> str:
        return TASK.format(cohort=json.dumps(self.cohort.describe()), budget=self.config.query_budget)

    def tools(self) -> List[Dict[str, Any]]:
        def fn(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
            return {"type": "function", "function": {"name": name, "description": description,
                                                     "parameters": {"type": "object", "properties": properties, "required": required}}}
        s = {"type": "string"}
        return [
            fn("cohort_info", "Cohort size, phenotype, ancestry mix, chromosomes with genotypes, remaining budget.", {}, []),
            fn("search_genes", "Find approved HGNC gene symbols by symbol, alias or name.", {"query": s}, ["query"]),
            fn("gene_info", "Location, longevity-database status, Reactome/KEGG pathways, GO processes and hallmarks of a gene.", {"gene": s}, ["gene"]),
            fn("find_pathways", "Search Reactome and KEGG pathway names and GO terms by keyword.", {"query": s}, ["query"]),
            fn("pathway_genes", "Genes of a Reactome (R-HSA-...), KEGG (hsa.....) pathway or GO term (GO:.......).", {"pathway": s}, ["pathway"]),
            fn("hallmarks", "The hallmarks of aging and the GO/Reactome anchors used to verify them.", {}, []),
            fn("string_partners", "Top STRING interaction partners of a gene.", {"gene": s}, ["gene"]),
            fn("scan_gene", "Discovery-fold association of all common variants in a gene (+/- flank). Costs 1 query.",
               {"gene": s, "adjust_for_ancestry": {"type": "boolean"}, "top": {"type": "integer"}}, ["gene"]),
            fn("scan_pathway", "Gene-level discovery-fold scan of a pathway's genes (best variant per gene, Bonferroni within gene). Costs 1 query per gene scanned.",
               {"pathway": s, "max_genes": {"type": "integer"}}, ["pathway"]),
            fn("test_variants", "Discovery-fold association of specific variants, with allele frequency by superpopulation. Costs 1 query.",
               {"variants": {"type": "array", "items": s}, "adjust_for_ancestry": {"type": "boolean"}}, ["variants"]),
            fn("annotate_variants", "VEP consequences with AlphaMissense, GTEx eQTLs and rsIDs of up to 10 variants.",
               {"variants": {"type": "array", "items": s}}, ["variants"]),
            fn("check_hypothesis", "Validate a hypothesis and check its mechanism edges against the knowledge bases (no hold-out statistics).",
               {"hypothesis": json_schema()}, ["hypothesis"]),
            fn("submit_hypothesis", "Submit the final hypothesis. Ends the episode and returns the reward.",
               {"hypothesis": json_schema()}, ["hypothesis"]),
        ]

    def call(self, name: str, arguments: Any) -> Dict[str, Any]:
        """Run one tool. Errors come back as {"error": ...} so the policy can recover."""
        started = time.time()
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError as exc:
                arguments, result = {}, {"error": f"Arguments are not valid JSON: {exc}"}
                self._log(name, arguments, result, started)
                return result
        handler: Optional[Callable[..., Dict[str, Any]]] = getattr(self, f"tool_{name}", None)
        if self.done:
            result = {"error": "The episode is over."}
        elif handler is None:
            result = {"error": f"Unknown tool {name}."}
        else:
            try:
                result = handler(**(arguments or {}))
            except TypeError as exc:
                result = {"error": f"Bad arguments for {name}: {exc}"}
            except (CohortError, RemoteError, KeyError, ValueError) as exc:
                result = {"error": str(exc)}
        self._log(name, arguments, result, started)
        return result

    def _log(self, name: str, arguments: Any, result: Dict[str, Any], started: float) -> None:
        self.steps.append({"tool": name, "arguments": arguments, "result": result, "seconds": round(time.time() - started, 3)})

    def _record(self, extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {"cohort": self.cohort.meta.get("name"), "steps": self.steps, "result": self.result,
                "queries_used": self.queries_used, **(extra or {})}

    def checkpoint(self, extra: Optional[Dict[str, Any]] = None) -> None:
        """Overwrite ``<log>.partial.json`` with the episode so far (a killed episode is not lost)."""
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.log_path.with_suffix(".partial.json")
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._record(extra), default=str), encoding="utf-8")
        tmp.replace(partial)

    def save(self, extra: Optional[Dict[str, Any]] = None) -> None:
        """Append the finished episode to the JSONL log and drop its checkpoint."""
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(self._record(extra), default=str) + "\n")
        self.log_path.with_suffix(".partial.json").unlink(missing_ok=True)

    def _spend(self, n: int) -> None:
        if self.queries_used + n > self.config.query_budget:
            raise ValueError(f"Query budget exhausted ({self.queries_used}/{self.config.query_budget} used, this call needs {n}). Submit your hypothesis.")
        self.queries_used += n

    # -- lookup tools --------------------------------------------------------------------------
    def tool_cohort_info(self) -> Dict[str, Any]:
        return {**self.cohort.describe(), "queries_used": self.queries_used, "query_budget": self.config.query_budget}

    def tool_search_genes(self, query: str) -> Dict[str, Any]:
        return {"genes": self.knowledge.search_genes(query)}

    def tool_gene_info(self, gene: str) -> Dict[str, Any]:
        k = self.knowledge
        symbol = k.resolve_gene(gene)
        if symbol is None:
            return {"error": f"Unknown gene {gene}"}
        n = self.config.max_list // 4
        return {
            "gene": symbol, "name": k.entity_name(symbol, "gene"), "location": k.gene_location(symbol),
            "longevity_databases": k.known_longevity_gene(symbol),
            "reactome": [{"id": r["id"], "name": r["name"], "genes": r["size"]} for r in k.reactome_pathways_of(symbol)[:n]],
            "kegg": k.kegg_pathways_of(symbol)[:n],
            "go_biological_process": k.gene_go(symbol)[:n],
            "hallmarks": k.hallmarks_of(symbol),
        }

    def tool_find_pathways(self, query: str) -> Dict[str, Any]:
        q = query.lower().strip()
        k = self.knowledge
        reactome = [{"id": pid, "name": name, "genes": len(genes)} for pid, (name, genes) in k.reactome().items() if q in name.lower()]
        kegg = [{"id": pid, "name": name} for pid, name in k.kegg_names().items() if q in name.lower()]
        go = [{"id": t["id"], "name": t["name"], "aspect": t["aspect"]} for t in k.kb.go_search(query, limit=15)]
        n = self.config.max_list // 3
        return {"reactome": sorted(reactome, key=lambda r: r["genes"])[:n], "kegg": kegg[:n], "go": go[:n]}

    def _pathway_members(self, pathway: str):
        from genomics.discovery.hypothesis import entity_kind, normalize_entity

        kind = entity_kind(pathway)
        if kind not in ("reactome", "kegg", "go", "hallmark"):
            raise ValueError(f"{pathway} is not a Reactome, KEGG, GO or hallmark identifier")
        pid = normalize_entity(pathway, kind)
        return pid, kind, self.knowledge.members(pid, kind)

    def tool_pathway_genes(self, pathway: str) -> Dict[str, Any]:
        pid, kind, genes = self._pathway_members(pathway)
        listed = sorted(genes)
        return {"id": pid, "name": self.knowledge.entity_name(pid, kind), "size": len(listed), "genes": listed[:200], "truncated": len(listed) > 200}

    def tool_hallmarks(self) -> Dict[str, Any]:
        return {"hallmarks": hallmark_table.describe()}

    def tool_string_partners(self, gene: str) -> Dict[str, Any]:
        return {"gene": gene, "partners": self.knowledge.string_partners(gene, limit=15)}

    def tool_annotate_variants(self, variants: List[str]) -> Dict[str, Any]:
        clean = [normalize_variant(v) for v in variants[:10]]
        bad = [v for v, c in zip(variants, clean) if c is None]
        if bad:
            return {"error": f"Malformed variant ids: {bad}"}
        vep = self.knowledge.variant_consequences(clean)
        out = {}
        for v in clean:
            try:
                eqtls = self.knowledge.eqtls(v)[:5]
            except Exception as exc:  # GTEx unreachable or variant unknown to GTEx
                eqtls = [{"error": str(exc)[:200]}]
            item = vep.get(v, {})
            out[v] = {"most_severe": item.get("most_severe"), "rsids": item.get("rsids"), "genes": item.get("genes"), "gtex_eqtls": eqtls}
        return {"variants": out}

    # -- statistical tools (discovery fold only) ------------------------------------------------
    def _scan_region(self, gene: str, adjust: bool = True) -> Dict[str, Any]:
        loc = self.knowledge.gene_location(gene)
        if loc is None:
            raise ValueError(f"No coordinates for {gene}")
        if loc["chrom"] not in (self.cohort.meta.get("chromosomes") or []):
            raise ValueError(f"{gene} is on {loc['chrom']}, which has no genotypes in this cohort")
        flank = self.config.scan_flank
        region = self.cohort.genotypes().region(loc["chrom"], loc["start"] - flank, loc["end"] + flank, min_af=0.01)
        G = region.dosage[:, self._rows]
        af = G.mean(axis=1) / 2.0
        keep = np.flatnonzero(np.minimum(af, 1 - af) >= self.config.scan_min_maf)
        if keep.size == 0:
            return {"gene": gene, "variants_tested": 0, "hits": []}
        res = score_tests(self._values, G[keep], self._covariates if adjust else None, binary=self.cohort.binary)
        order = np.argsort(res["p"])
        hits = [{"variant": region.variants[keep[i]], "alt_frequency": _round(af[keep[i]], 3), "beta_alt": _round(res["beta"][i], 3),
                 "p": _round(res["p"][i], 3)} for i in order]
        min_p = float(res["p"][order[0]])
        return {"gene": gene, "location": loc, "variants_tested": int(keep.size), "gene_p_bonferroni": _round(min(1.0, min_p * keep.size), 3), "hits": hits}

    def tool_scan_gene(self, gene: str, adjust_for_ancestry: bool = True, top: int = 10) -> Dict[str, Any]:
        symbol = self.knowledge.resolve_gene(gene)
        if symbol is None:
            return {"error": f"Unknown gene {gene}"}
        self._spend(1)
        out = self._scan_region(symbol, adjust_for_ancestry)
        out["hits"] = out["hits"][:max(1, min(int(top), 30))]
        out["adjusted_for_ancestry"] = bool(adjust_for_ancestry)
        return out

    def tool_scan_pathway(self, pathway: str, max_genes: Optional[int] = None) -> Dict[str, Any]:
        pid, kind, genes = self._pathway_members(pathway)
        chromosomes = set(self.cohort.meta.get("chromosomes") or [])
        locations = self.knowledge.gene_locations(sorted(genes))
        # A fixed pseudo-random order (not alphabetical) decides which genes a truncated scan covers.
        located = sorted((g for g in genes if (locations.get(g) or {}).get("chrom") in chromosomes),
                         key=lambda g: hashlib.sha1(f"{pid}:{g}".encode()).hexdigest())
        limit = min(int(max_genes or self.config.max_pathway_genes), self.config.max_pathway_genes)
        chosen = located[:limit]
        self._spend(len(chosen))
        rows = []
        for gene in chosen:
            scan = self._scan_region(gene)
            if scan["hits"]:
                best = scan["hits"][0]
                rows.append({"gene": gene, "gene_p_bonferroni": scan["gene_p_bonferroni"], "variants_tested": scan["variants_tested"],
                             "best_variant": best["variant"], "best_p": best["p"], "beta_alt": best["beta_alt"]})
        rows.sort(key=lambda r: r["gene_p_bonferroni"])
        return {"id": pid, "name": self.knowledge.entity_name(pid, kind), "genes_in_pathway": len(genes), "genes_with_genotypes": len(located),
                "genes_scanned": len(chosen), "not_scanned": located[limit:limit + 50], "results": rows}

    def tool_test_variants(self, variants: List[str], adjust_for_ancestry: bool = True) -> Dict[str, Any]:
        clean = [normalize_variant(v) for v in variants[:20]]
        if any(c is None for c in clean):
            return {"error": "Variants must be chrN:pos:ref:alt"}
        self._spend(1)
        found = self.cohort.genotypes().variants(clean)
        pops = sorted({s["superpopulation"] for s in self.cohort.samples})
        rows = []
        for v in clean:
            if v not in found:
                rows.append({"variant": v, "error": "not in the cohort"})
                continue
            g = found[v][self._rows]
            res = score_tests(self._values, g[None, :], self._covariates if adjust_for_ancestry else None, binary=self.cohort.binary)
            by_pop = {}
            for pop in pops:
                idx = [i for i, r in enumerate(self._rows) if self.cohort.samples[r]["superpopulation"] == pop]
                by_pop[pop] = _round(float(g[idx].mean() / 2.0), 3) if idx else None
            rows.append({"variant": v, "alt_frequency": _round(float(g.mean() / 2.0), 3), "beta_alt": _round(float(res["beta"][0]), 3),
                         "p": _round(float(res["p"][0]), 3), "alt_frequency_by_superpopulation": by_pop})
        return {"adjusted_for_ancestry": bool(adjust_for_ancestry), "results": rows}

    # -- hypotheses ----------------------------------------------------------------------------
    def tool_check_hypothesis(self, hypothesis: Any) -> Dict[str, Any]:
        if self.check_calls >= self.config.max_check_calls:
            return {"error": f"check_hypothesis can be called {self.config.max_check_calls} times per episode."}
        self.check_calls += 1
        hyp = parse_hypothesis(_maybe_json(hypothesis))
        result = self.verifier.verify(hyp, statistics=False)
        return {"valid": result.valid, "errors": result.errors, "edges": [e.__dict__ for e in result.edges], "chains": result.chains,
                "knowledge_score": result.components.get("knowledge")}

    def tool_submit_hypothesis(self, hypothesis: Any) -> Dict[str, Any]:
        hyp = parse_hypothesis(_maybe_json(hypothesis))
        result = self.verifier.verify(hyp, queries_used=self.queries_used, query_budget=self.config.query_budget)
        self.done = True
        self.result = {"hypothesis": hyp.to_dict(), "verification": result.to_dict()}
        return {"reward": result.reward, "valid": result.valid, "errors": result.errors, "components": result.components,
                "replicated": [t["variant"] for t in result.tests if t["replicated"]]}


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value
