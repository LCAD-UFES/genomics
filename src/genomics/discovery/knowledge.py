"""Prior knowledge for the verifier and the agent's lookup tools.

One facade over the public databases, all fetched through :class:`RemoteCache` (cached on disk, usable
offline once fetched):

* HGNC symbols and Gene Ontology (QuickGO), via :class:`genomics.visualizer.knowledge.KnowledgeBase`;
* Reactome pathway gene sets (``ReactomePathways.gmt``: a pathway includes its sub-pathways' genes);
* KEGG pathways (REST API; free for academic use only, see https://www.kegg.jp/kegg/legal.html);
* STRING protein-protein interactions (combined score);
* GenAge human genes and LongevityMap associations (HAGR);
* Ensembl gene coordinates and VEP consequences with AlphaMissense; GTEx v8 single-tissue eQTLs.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from genomics.discovery.hallmarks import HALLMARKS
from genomics.discovery.hypothesis import split_variant
from genomics.visualizer.remote import DAY, USER_AGENT, RemoteCache, RemoteError

REACTOME_GMT = "https://reactome.org/download/current/ReactomePathways.gmt.zip"
GENAGE_URL = "https://genomics.senescence.info/genes/human_genes.zip"
LONGEVITYMAP_URL = "https://genomics.senescence.info/longevity/longevity_genes.zip"
KEGG = "https://rest.kegg.jp"
STRING = "https://string-db.org/api/json"
ENSEMBL_LOOKUP = "https://rest.ensembl.org/lookup/symbol/homo_sapiens/{symbol}"
STRING_MIN_SCORE = 0.4  # STRING's "medium confidence"
CODING_CONSEQUENCES = {
    "missense_variant", "stop_gained", "stop_lost", "start_lost", "frameshift_variant", "inframe_insertion",
    "inframe_deletion", "protein_altering_variant", "splice_acceptor_variant", "splice_donor_variant",
}


def _zip_member(data: bytes, suffix: str) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name = next(n for n in archive.namelist() if n.endswith(suffix))
        return archive.read(name).decode("utf-8", "replace")


class LongevityKnowledge:
    def __init__(self, remote: RemoteCache, cache_dir: Optional[Path] = None):
        from genomics.visualizer.knowledge import KnowledgeBase
        from genomics.visualizer.variant_knowledge import VariantKnowledge

        self.remote = remote
        self.kb = KnowledgeBase(remote)
        self.variants = VariantKnowledge(remote, cache_dir)
        self._lock = threading.RLock()
        self._reactome: Optional[Dict[str, Tuple[str, Set[str]]]] = None
        self._reactome_by_gene: Dict[str, Set[str]] = {}
        self._genage: Optional[Dict[str, Dict[str, str]]] = None
        self._longevity_map: Optional[Dict[str, List[Dict[str, str]]]] = None
        self._kegg_names: Optional[Dict[str, str]] = None
        self._go_genes: Dict[str, Set[str]] = {}
        self._locations: Dict[str, Optional[Dict[str, Any]]] = {}
        self._hallmark_genes: Dict[str, Set[str]] = {}

    @classmethod
    def default(cls, cache_dir: Optional[Path] = None, offline: bool = False) -> "LongevityKnowledge":
        if cache_dir is None:
            from genomics.workspace import cache_path

            cache_dir = cache_path("discovery")
        return cls(RemoteCache(cache_dir, offline=offline), cache_dir)

    # -- genes ---------------------------------------------------------------------------------
    def resolve_gene(self, symbol: str) -> Optional[str]:
        """The approved HGNC symbol for a symbol, alias or previous symbol; None if unknown."""
        return self.kb.hgnc().resolve(symbol)

    def gene_record(self, symbol: str) -> Optional[Dict[str, Any]]:
        approved = self.resolve_gene(symbol)
        return self.kb.hgnc().get(approved) if approved else None

    def search_genes(self, query: str, limit: int = 15) -> List[Dict[str, str]]:
        return [{"symbol": rec["symbol"], "name": rec["name"], "match": why} for rec, why in self.kb.hgnc().search(query, limit)]

    def gene_location(self, symbol: str) -> Optional[Dict[str, Any]]:
        """{chrom: 'chr15', start, end (1-based, inclusive), strand, biotype} from Ensembl (GRCh38)."""
        with self._lock:
            if symbol in self._locations:
                return self._locations[symbol]
        try:
            data = self.remote.get_json(ENSEMBL_LOOKUP.format(symbol=urllib.parse.quote(symbol)), ttl=90 * DAY)
        except RemoteError:
            data = None
        loc = None
        if isinstance(data, dict) and data.get("seq_region_name"):
            loc = {"chrom": f"chr{data['seq_region_name']}", "start": int(data["start"]), "end": int(data["end"]),
                   "strand": int(data.get("strand") or 1), "biotype": data.get("biotype") or "", "ensembl_id": data.get("id")}
        with self._lock:
            self._locations[symbol] = loc
        return loc

    def gene_locations(self, symbols: Iterable[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        """:meth:`gene_location` for many genes, with batched Ensembl POST lookups (1,000 per request)."""
        symbols = list(dict.fromkeys(symbols))
        with self._lock:
            todo = [s for s in symbols if s not in self._locations]
        for i in range(0, len(todo), 1000):
            batch = todo[i:i + 1000]
            data = self._post_json(ENSEMBL_LOOKUP.rsplit("/", 1)[0], {"symbols": batch})
            with self._lock:
                for s in batch:
                    rec = (data or {}).get(s)
                    self._locations[s] = None if not rec or not rec.get("seq_region_name") else {
                        "chrom": f"chr{rec['seq_region_name']}", "start": int(rec["start"]), "end": int(rec["end"]),
                        "strand": int(rec.get("strand") or 1), "biotype": rec.get("biotype") or "", "ensembl_id": rec.get("id")}
        return {s: self._locations.get(s) for s in symbols}

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Any:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        path = self.variants.cache_dir.parent / "ensembl_post" / f"{hashlib.sha1(url.encode() + body).hexdigest()}.json" if self.variants.cache_dir else None
        if path is not None and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.remote.offline:
            raise RemoteError("Ensembl: not cached and remote lookups are disabled")
        request = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.remote.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RemoteError(f"Ensembl POST failed: {exc}") from exc
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        return data

    # -- Reactome ------------------------------------------------------------------------------
    def reactome(self) -> Dict[str, Tuple[str, Set[str]]]:
        with self._lock:
            if self._reactome is None:
                text = _zip_member(self.remote.get_bytes(REACTOME_GMT, ttl=30 * DAY), ".gmt")
                pathways: Dict[str, Tuple[str, Set[str]]] = {}
                for line in text.splitlines():
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3 and parts[1].startswith("R-HSA-"):
                        pathways[parts[1]] = (parts[0], set(p for p in parts[2:] if p))
                by_gene: Dict[str, Set[str]] = {}
                for pid, (_, genes) in pathways.items():
                    for g in genes:
                        by_gene.setdefault(g, set()).add(pid)
                self._reactome, self._reactome_by_gene = pathways, by_gene
            return self._reactome

    def reactome_pathways_of(self, symbol: str) -> List[Dict[str, Any]]:
        """The gene's Reactome pathways, most specific (smallest) first."""
        pathways = self.reactome()
        ids = self._reactome_by_gene.get(symbol, set())
        rows = [{"id": pid, "name": pathways[pid][0], "size": len(pathways[pid][1])} for pid in ids]
        return sorted(rows, key=lambda r: (r["size"], r["name"]))

    # -- Gene Ontology -------------------------------------------------------------------------
    def go_genes(self, go_id: str) -> Set[str]:
        """Human genes annotated to the GO term or its descendants (is_a / part_of / occurs_in)."""
        with self._lock:
            if go_id in self._go_genes:
                return self._go_genes[go_id]
        genes = {row["symbol"] for row in self.kb.go_genes(go_id)["genes"]}
        with self._lock:
            self._go_genes[go_id] = genes
        return genes

    def go_term(self, go_id: str) -> Optional[Dict[str, Any]]:
        return self.kb.go_term(go_id)

    def gene_go(self, symbol: str, aspect: str = "biological_process") -> List[Dict[str, str]]:
        data = self.kb.gene_go(symbol)
        for group in data["aspects"]:
            if group["aspect"] == aspect:
                return [{"id": t["id"], "name": t["name"]} for t in group["terms"] if not t["negated"]]
        return []

    # -- KEGG ----------------------------------------------------------------------------------
    def _entrez(self, symbol: str) -> Optional[str]:
        rec = self.gene_record(symbol)
        return rec["entrez_id"] if rec and rec.get("entrez_id") else None

    def kegg_names(self) -> Dict[str, str]:
        with self._lock:
            if self._kegg_names is None:
                text = self.remote.get_text(f"{KEGG}/list/pathway/hsa", ttl=30 * DAY)
                names = {}
                for line in text.splitlines():
                    pid, _, name = line.partition("\t")
                    names[pid.replace("path:", "").strip()] = name.replace(" - Homo sapiens (human)", "").strip()
                self._kegg_names = names
            return self._kegg_names

    def kegg_pathways_of(self, symbol: str) -> List[Dict[str, str]]:
        entrez = self._entrez(symbol)
        if not entrez:
            return []
        text = self.remote.get_text(f"{KEGG}/link/pathway/hsa:{entrez}", ttl=30 * DAY)
        names = self.kegg_names()
        ids = sorted({line.split("\t")[1].replace("path:", "") for line in text.splitlines() if "\t" in line})
        return [{"id": pid, "name": names.get(pid, "")} for pid in ids]

    def kegg_genes(self, pathway: str) -> Set[str]:
        text = self.remote.get_text(f"{KEGG}/link/hsa/{pathway}", ttl=30 * DAY)
        entrez = {line.split("\t")[1].replace("hsa:", "") for line in text.splitlines() if "\t" in line}
        table = self.kb.hgnc()
        by_entrez = {rec["entrez_id"]: sym for sym, rec in table.records.items() if rec.get("entrez_id")}
        return {by_entrez[e] for e in entrez if e in by_entrez}

    # -- membership / hallmarks ----------------------------------------------------------------
    def entity_exists(self, entity: str, kind: str) -> bool:
        if kind == "gene":
            return self.resolve_gene(entity) is not None
        if kind == "go":
            term = self.go_term(entity)
            return bool(term) and not term.get("obsolete")
        if kind == "reactome":
            return entity in self.reactome()
        if kind == "kegg":
            return entity in self.kegg_names()
        if kind == "hallmark":
            return entity in HALLMARKS
        return False

    def entity_name(self, entity: str, kind: str) -> str:
        try:
            if kind == "reactome":
                return self.reactome().get(entity, ("", set()))[0]
            if kind == "go":
                return (self.go_term(entity) or {}).get("name", "")
            if kind == "kegg":
                return self.kegg_names().get(entity, "")
            if kind == "hallmark":
                return str(HALLMARKS.get(entity, {}).get("label", ""))
            if kind == "gene":
                rec = self.gene_record(entity)
                return rec["name"] if rec else ""
        except RemoteError:
            pass
        return ""

    def members(self, entity: str, kind: str) -> Set[str]:
        """Genes of a GO term / Reactome pathway / KEGG pathway / hallmark (a gene: itself)."""
        if kind == "gene":
            return {entity}
        if kind == "go":
            return self.go_genes(entity)
        if kind == "reactome":
            return set(self.reactome().get(entity, ("", set()))[1])
        if kind == "kegg":
            return self.kegg_genes(entity)
        if kind == "hallmark":
            return self.hallmark_genes(entity)
        return set()

    def hallmark_genes(self, hallmark: str) -> Set[str]:
        with self._lock:
            if hallmark in self._hallmark_genes:
                return self._hallmark_genes[hallmark]
        anchors = HALLMARKS[hallmark]
        genes: Set[str] = set()
        for go_id in anchors.get("go", []):  # type: ignore[union-attr]
            genes |= self.go_genes(str(go_id))
        for pid in anchors.get("reactome", []):  # type: ignore[union-attr]
            genes |= self.members(str(pid), "reactome")
        with self._lock:
            self._hallmark_genes[hallmark] = genes
        return genes

    def hallmarks_of(self, symbol: str) -> List[str]:
        return [h for h in HALLMARKS if symbol in self.hallmark_genes(h)]

    # -- STRING --------------------------------------------------------------------------------
    def string_score(self, a: str, b: str) -> float:
        data = self.remote.get_json(f"{STRING}/network", ttl=90 * DAY, params={"identifiers": f"{a}\r{b}", "species": 9606, "caller_identity": "genomics"})
        best = 0.0
        for row in data or []:
            pair = {row.get("preferredName_A"), row.get("preferredName_B")}
            if pair == {a, b}:
                best = max(best, float(row.get("score") or 0.0))
        return best

    def string_partners(self, symbol: str, limit: int = 20) -> List[Dict[str, Any]]:
        data = self.remote.get_json(f"{STRING}/interaction_partners", ttl=90 * DAY,
                                    params={"identifiers": symbol, "species": 9606, "limit": limit, "caller_identity": "genomics"})
        rows = [{"partner": r.get("preferredName_B"), "score": float(r.get("score") or 0.0)} for r in data or []]
        return sorted(rows, key=lambda r: -r["score"])

    # -- aging databases ----------------------------------------------------------------------
    def genage(self) -> Dict[str, Dict[str, str]]:
        with self._lock:
            if self._genage is None:
                text = _zip_member(self.remote.get_bytes(GENAGE_URL, ttl=30 * DAY), ".csv")
                self._genage = {row["symbol"]: {"name": row.get("name", ""), "why": row.get("why", "")} for row in csv.DictReader(io.StringIO(text))}
            return self._genage

    def longevity_map(self) -> Dict[str, List[Dict[str, str]]]:
        with self._lock:
            if self._longevity_map is None:
                text = _zip_member(self.remote.get_bytes(LONGEVITYMAP_URL, ttl=30 * DAY), ".csv")
                out: Dict[str, List[Dict[str, str]]] = {}
                for row in csv.DictReader(io.StringIO(text)):
                    for gene in (row.get("Gene(s)") or "").split(","):
                        gene = gene.strip()
                        if gene:
                            out.setdefault(gene, []).append({"association": row.get("Association", ""), "population": row.get("Population", ""),
                                                             "variant": row.get("Variant(s)", ""), "pubmed": row.get("PubMed", "")})
                self._longevity_map = out
            return self._longevity_map

    def known_longevity_gene(self, symbol: str) -> Dict[str, Any]:
        """Is the gene already a longevity gene? GenAge entry and *significant* LongevityMap associations."""
        significant = [r for r in self.longevity_map().get(symbol, []) if r["association"].lower() == "significant"]
        genage = self.genage().get(symbol)
        return {"genage": genage is not None, "genage_why": (genage or {}).get("why", ""), "longevity_map_significant": len(significant),
                "known": genage is not None or bool(significant)}

    # -- variants ------------------------------------------------------------------------------
    def variant_consequences(self, variants: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        """{variant: {most_severe, genes: {symbol: {consequences, amino_acids, alphamissense}}}} from VEP."""
        variants = list(variants)
        coords = [(c.replace("chr", ""), p, r, a) for c, p, r, a in (split_variant(v) for v in variants)]
        results = self.variants.vep(coords, AlphaMissense=1, canonical=1)
        out: Dict[str, Dict[str, Any]] = {}
        for variant, item in zip(variants, results):
            genes: Dict[str, Dict[str, Any]] = {}
            for t in item.get("transcript_consequences") or []:
                symbol = t.get("gene_symbol")
                if not symbol:
                    continue
                g = genes.setdefault(symbol, {"consequences": set(), "amino_acids": None, "protein_position": None, "alphamissense": None})
                g["consequences"].update(t.get("consequence_terms") or [])
                if t.get("canonical") and t.get("amino_acids"):
                    g["amino_acids"], g["protein_position"] = t["amino_acids"], t.get("protein_start")
                if t.get("alphamissense") and (g["alphamissense"] is None or t.get("canonical")):
                    g["alphamissense"] = {"score": t["alphamissense"].get("am_pathogenicity"), "class": t["alphamissense"].get("am_class")}
            for g in genes.values():
                g["consequences"] = sorted(g["consequences"])
                g["coding"] = bool(set(g["consequences"]) & CODING_CONSEQUENCES)
            out[variant] = {"most_severe": item.get("most_severe_consequence"), "genes": genes,
                            "rsids": [c["id"] for c in item.get("colocated_variants") or [] if str(c.get("id", "")).startswith("rs")][:3]}
        return out

    def eqtls(self, variant: str) -> List[Dict[str, Any]]:
        """GTEx v8 significant single-tissue eQTLs of the variant (NES is the ALT allele's effect)."""
        from genomics.visualizer.gtex import GtexClient

        chrom, pos, ref, alt = split_variant(variant)
        return GtexClient(self.remote).significant(f"{chrom}_{pos}_{ref}_{alt}_b38")
