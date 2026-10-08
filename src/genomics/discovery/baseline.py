"""The conventional baseline: knowledge-guided gene scans, no reasoning.

It plays the same environment as an agent, with the same budget: scan the Reactome anchor pathways
of the hallmarks of aging (smallest first) until the budget runs out, keep genes that pass Benjamini-Hochberg (gene-level
p: best variant, Bonferroni within the gene) across all scanned genes, and submit them ranked by p-value, each with the chain
variant -in_gene-> gene -member_of-> pathway -part_of_hallmark-> hallmark.

This is what "statistics plus prior knowledge" already gives without an LLM; a policy is only
interesting if it beats it on reward and, in semi-synthetic cohorts, on recovery of the truth. Note
that when the planted pathway is itself a hallmark anchor, this baseline is favoured.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from genomics.discovery.hallmarks import HALLMARKS


def anchor_pathways(knowledge) -> List[Dict[str, Any]]:
    rows = []
    for hallmark, spec in HALLMARKS.items():
        for pid in spec.get("reactome", []):  # type: ignore[union-attr]
            rows.append({"pathway": pid, "hallmark": hallmark, "size": len(knowledge.members(pid, "reactome"))})
    return sorted(rows, key=lambda r: r["size"])


def run_baseline(env, gene_fdr: float = 0.1, max_biomarkers: int = 10, pathways: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    env.reset()
    scanned: Dict[str, Dict[str, Any]] = {}
    scanned_pathways = []
    for item in pathways or anchor_pathways(env.knowledge):
        remaining = env.config.query_budget - env.queries_used
        if remaining <= 0:
            break
        result = env.call("scan_pathway", {"pathway": item["pathway"], "max_genes": remaining})
        scanned_pathways.append(item["pathway"])
        for row in result.get("results", []):
            if row["gene"] not in scanned:
                scanned[row["gene"]] = {**row, "pathway": item["pathway"], "hallmark": item["hallmark"]}
    # Benjamini-Hochberg over every gene scanned (gene-level p: Bonferroni within the gene)
    rows = sorted(scanned.values(), key=lambda r: r["gene_p_bonferroni"])
    passed = 0
    for i, r in enumerate(rows, 1):
        if r["gene_p_bonferroni"] <= gene_fdr * i / len(rows):
            passed = i
    ranked = sorted(rows[:passed], key=lambda r: r["best_p"])[:max_biomarkers]
    if not ranked:
        return {"submitted": None, "scanned_pathways": scanned_pathways, "genes_scanned": len(rows),
                "result": {"reward": 0.0, "note": "no gene passed the discovery FDR"}}
    biomarkers, mechanism = [], []
    for r in ranked:
        alt = r["best_variant"].split(":")[3]
        biomarkers.append({"variant": r["best_variant"], "gene": r["gene"], "effect_allele": alt,
                           "direction": "increases_longevity" if r["beta_alt"] > 0 else "decreases_longevity",
                           "rationale": f"discovery p={r['best_p']:.2g}, gene-level Bonferroni p={r['gene_p_bonferroni']:.2g}"})
        mechanism += [
            {"subject": r["best_variant"], "relation": "in_gene", "object": r["gene"]},
            {"subject": r["gene"], "relation": "member_of", "object": r["pathway"]},
            {"subject": r["pathway"], "relation": "part_of_hallmark", "object": r["hallmark"]},
        ]
    unique = list({(e["subject"], e["relation"], e["object"]): e for e in mechanism}.values())
    hypothesis = {"title": "Knowledge-guided gene scan (baseline)", "biomarkers": biomarkers, "mechanism": unique}
    result = env.call("submit_hypothesis", {"hypothesis": hypothesis})
    return {"submitted": hypothesis, "scanned_pathways": scanned_pathways, "genes_scanned": len(rows), "result": result}
