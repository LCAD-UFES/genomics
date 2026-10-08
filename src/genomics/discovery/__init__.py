"""Neurosymbolic discovery of longevity biomarkers.

A policy (an LLM agent, or the scripted baseline) explores a genotyped cohort with tools and submits a
:class:`~genomics.discovery.hypothesis.Hypothesis`: biomarker variants with an allele direction, plus a
mechanism chain (variant -> gene -> pathway / GO term -> hallmark of aging). A deterministic verifier
scores it:

* **validity** (``hypothesis`` + ``verifier``): every identifier resolves (cohort variant, HGNC symbol,
  GO / Reactome / KEGG id, hallmark); an invalid hypothesis earns nothing;
* **knowledge** (``knowledge`` + ``verifier``): each mechanism edge is checked against Ensembl, VEP
  (with AlphaMissense), GTEx, Reactome, Gene Ontology, KEGG, STRING and the hallmark anchors;
* **statistics** (``cohort`` + ``stats``): each biomarker is tested on the sealed hold-out fold, which
  the policy never sees, under an alpha-investing budget (online mFDR control);
* **novelty**: replicated genes absent from GenAge / LongevityMap.

``simulate`` builds semi-synthetic cohorts (real 1000 Genomes genotypes, planted causal variants in a
known pathway plus an ancestry confounder) where the truth is known, to test the whole loop before a
real longevity cohort is available. ``environment`` exposes the tools and the reward to an agent
(``agent``: any OpenAI-compatible endpoint; ``baseline``: knowledge-guided GWAS).

Like :mod:`genomics.core`, nothing heavy is imported here.
"""
