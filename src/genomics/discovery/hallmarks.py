"""The twelve hallmarks of aging (López-Otín et al., Cell 2023) as symbolic anchors.

Each hallmark is anchored to Gene Ontology biological processes and Reactome pathways. A mechanism edge
``<gene | GO term | pathway> part_of_hallmark <hallmark>`` is supported when the subject's genes overlap
the union of the anchors' genes (see :mod:`genomics.discovery.verifier`). The table is deliberately
small and explicit: it is the part of the prior knowledge we curate by hand, so it should be reviewable
at a glance. Dysbiosis has no human-gene anchor and can never be supported.
"""
from __future__ import annotations

from typing import Dict, List

HALLMARKS: Dict[str, Dict[str, object]] = {
    "genomic_instability": {
        "label": "Genomic instability",
        "go": ["GO:0006281"],                    # DNA repair
        "reactome": ["R-HSA-73894"],             # DNA Repair
    },
    "telomere_attrition": {
        "label": "Telomere attrition",
        "go": ["GO:0000723"],                    # telomere maintenance
        "reactome": ["R-HSA-157579"],            # Telomere Maintenance
    },
    "epigenetic_alterations": {
        "label": "Epigenetic alterations",
        "go": ["GO:0040029", "GO:0006325"],      # epigenetic regulation of gene expression; chromatin organization
        "reactome": ["R-HSA-4839726"],           # Chromatin organization
    },
    "loss_of_proteostasis": {
        "label": "Loss of proteostasis",
        "go": ["GO:0006457", "GO:0043161"],      # protein folding; proteasome-mediated ubiquitin-dependent catabolism
        "reactome": ["R-HSA-3371556"],           # Cellular response to heat stress
    },
    "disabled_macroautophagy": {
        "label": "Disabled macroautophagy",
        "go": ["GO:0016236"],                    # macroautophagy
        "reactome": ["R-HSA-1632852"],           # Macroautophagy
    },
    "deregulated_nutrient_sensing": {
        "label": "Deregulated nutrient sensing",
        "go": ["GO:0008286", "GO:0048009", "GO:0031929"],  # insulin receptor / IGF receptor / TOR signaling
        "reactome": ["R-HSA-74752", "R-HSA-2428924", "R-HSA-165159"],  # Insulin receptor; IGF1R cascade; MTOR
    },
    "mitochondrial_dysfunction": {
        "label": "Mitochondrial dysfunction",
        "go": ["GO:0007005", "GO:0006119"],      # mitochondrion organization; oxidative phosphorylation
        "reactome": ["R-HSA-1592230"],           # Mitochondrial biogenesis
    },
    "cellular_senescence": {
        "label": "Cellular senescence",
        "go": ["GO:0090398"],                    # cellular senescence
        "reactome": ["R-HSA-2559583"],           # Cellular Senescence
    },
    "stem_cell_exhaustion": {
        "label": "Stem cell exhaustion",
        "go": ["GO:0019827"],                    # stem cell population maintenance
        "reactome": [],
    },
    "altered_intercellular_communication": {
        "label": "Altered intercellular communication",
        "go": ["GO:0007267"],                    # cell-cell signaling
        "reactome": [],
    },
    "chronic_inflammation": {
        "label": "Chronic inflammation",
        "go": ["GO:0006954"],                    # inflammatory response
        "reactome": ["R-HSA-622312"],            # Inflammasomes
    },
    "dysbiosis": {
        "label": "Dysbiosis",
        "go": [],
        "reactome": [],
    },
}


def hallmark_ids() -> List[str]:
    return list(HALLMARKS)


def describe() -> List[Dict[str, object]]:
    return [{"id": key, **value} for key, value in HALLMARKS.items()]
