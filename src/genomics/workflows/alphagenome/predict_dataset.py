"""AlphaGenome predictions for every haplotype window of a canonical-layout dataset.

    python -m genomics.workflows.alphagenome.predict_dataset DATASET_DIR \
        --outputs RNA_SEQ,CAGE --ontology CL:1000458,UBERON:0002107 [--genes OCA2,HERC2] \
        [--samples-file ids.txt] [--haplotypes H1,H2,ref] [--overwrite]

Every AlphaGenome output can be requested (``--outputs all``): per-base tracks, 128 bp ChIP-seq
tracks, splice junctions and contact maps (see :mod:`genomics.workflows.alphagenome.outputs` for
how each is stored). Reads ``individuals/<sample>/windows/<gene>/<sample>.<H>.window.fixed.fa`` and
writes ``predictions_<H>/<output>.npz`` plus ``<output>_metadata.json`` (``{"metadata": [one record
per track], ...}``), the files the 1000 Genomes builder produces. The haplotype ``ref`` predicts each
window's reference sequence (``references/windows/<gene>/ref.window.fa`` ->
``references/windows/<gene>/predictions_ref/``, same files), the baseline the visualizer draws next
to individuals and observed data. Windows that already have every requested output are skipped,
so an interrupted run resumes where it stopped. The backend is the hosted API (``ALPHAGENOME_API_KEY``) or the self-hosted server named by
``ALPHAGENOME_ADDRESS`` (see :mod:`genomics.core.alphagenome_connection`).

``--api-version 2`` predicts with AlphaGenome 2 instead, which changes three things and nothing
else -- the same FASTAs, the same input lengths, the same 1 bp resolution, the same files on disk:

* **one call per condition.** v2 takes a single ``condition`` where v1 took a list of ontology
  terms, so three cell types cost three calls per window. Their answers are concatenated along
  the track axis, in the order ``--ontology`` lists them, into one ``<output>.npz``.
* **composite CURIEs.** A bare ``CL:`` term is not a v2 condition; ``CL:1000458`` is predicted as
  ``UBERON:0002097_CL:1000458``. Terms are expanded automatically when the expansion is unique,
  and an ambiguous term is an error rather than a guess (``--no-resolve-conditions`` disables it).
* **many more tracks.** One v2 RNA-seq condition answers with 12 tracks -- assay title x
  endedness x pipeline x strand -- of which only the observed ones correspond to what v1
  returned. ``--track-filter`` (default ``imputation_mode=observed`` on v2) keeps the comparable
  subset, and ``--track-order v1_compatible`` stores it in v1's strand-major order so that a
  fixed track index means the same channel in both arms.

On v2 the predictions land in ``predictions_<H>_v2`` by default, never overwriting a v1 arm's
``predictions_<H>``; ``--predictions-suffix`` chooses another name.

Progress is printed as ``@@progress <fraction> <message>`` lines for the visualizer's task runner.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from genomics.workflows.alphagenome.api import (
    API_VERSIONS,
    DEFAULT_API_VERSION,
    TRACK_ORDERS,
    TrackSelectionError,
    concat_track_axis,
    curie_of,
    describe_tracks,
    load_client_module,
    normalize_api_version,
    parse_track_filter,
    plan_calls,
    resolve_conditions,
    select_tracks,
)
from genomics.workflows.alphagenome.outputs import ALL_OUTPUTS, OUTPUT_SPECS, SUPPORTED_LENGTHS, normalize_outputs

REFERENCE = "ref"
#: Appended to ``predictions_<H>`` on v2 so a v2 run can never land on a v1 arm's predictions.
DEFAULT_V2_PREDICTIONS_SUFFIX = "_v2"
DETAIL_KEYS = ("biosample_name", "biosample_type", "biosample_life_stage", "gtex_tissue", "data_source", "endedness", "genetically_modified", "data_pipeline", "imputation_mode")


def emit_progress(fraction: float, message: str) -> None:
    print(f"@@progress {max(0.0, min(1.0, fraction)):.4f} {message}", flush=True)


def read_fasta(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return "".join(line.strip() for line in handle if not line.startswith(">")).upper()


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def metadata_records(track_data: Any) -> List[Dict[str, Any]]:
    metadata = getattr(track_data, "metadata", None)
    if metadata is None:
        return []
    try:
        records = metadata.to_dict(orient="records")
    except AttributeError:
        return []
    return [{str(k): _clean(v) for k, v in record.items()} for record in records]


def junction_arrays(junctions: Any) -> Dict[str, np.ndarray]:
    """``JunctionData`` as arrays: 0-based half-open window offsets, strands and (junctions, tracks) values."""
    raw = getattr(junctions, "junctions", None)  # numpy array of Interval objects
    items = [] if raw is None else list(raw)
    return {
        "starts": np.asarray([int(j.start) for j in items], dtype=np.int64),
        "ends": np.asarray([int(j.end) for j in items], dtype=np.int64),
        "strands": np.asarray([str(getattr(j, "strand", ".")) for j in items], dtype="<U1"),
        "values": np.asarray(junctions.values, dtype=np.float32).reshape(len(items), -1),
    }


class OutOfDiskSpace(RuntimeError):
    """The free space on the dataset's filesystem fell to the floor given by ``--min-free-gb``.

    Raised instead of writing, because a run is resumable: stopping early costs only the time
    already spent, while filling the partition damages whatever else lives on it.
    """


def free_gb(path: Path) -> float:
    import shutil

    return shutil.disk_usage(str(path)).free / 1024 ** 3


def write_atomic_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


class DatasetPredictor:
    def __init__(
        self,
        dataset_dir: Path,
        outputs: Sequence[str],
        ontology_terms: Optional[Sequence[str]],
        genes: Optional[Sequence[str]] = None,
        samples: Optional[Sequence[str]] = None,
        haplotypes: Sequence[str] = ("H1", "H2"),
        overwrite: bool = False,
        timeout: float = 600.0,
        max_attempts: int = 3,
        rate_limit_delay: float = 0.0,
        api_version: Any = DEFAULT_API_VERSION,
        track_filter: Optional[str] = None,
        track_order: str = "as_returned",
        predictions_suffix: Optional[str] = None,
        expect_tracks: int = 0,
        resolve_condition_curies: bool = True,
        allow_inplace: bool = False,
        min_free_gb: float = 0.0,
    ):
        self.min_free_gb = max(0.0, float(min_free_gb))
        self.api_version = normalize_api_version(api_version)
        self.track_filter = parse_track_filter(track_filter, self.api_version)
        if track_order not in TRACK_ORDERS:
            raise ValueError(f"Unknown track order {track_order!r}; choose among {', '.join(TRACK_ORDERS)}")
        self.track_order = track_order
        self.expect_tracks = max(0, int(expect_tracks))
        self.resolve_condition_curies = resolve_condition_curies and self.api_version == "2"
        if predictions_suffix is None:
            predictions_suffix = DEFAULT_V2_PREDICTIONS_SUFFIX if self.api_version == "2" else ""
        self.predictions_suffix = str(predictions_suffix)
        if self.api_version != "1" and not self.predictions_suffix and not allow_inplace:
            raise ValueError(
                f"an AlphaGenome v{self.api_version} run with an empty --predictions-suffix would "
                "write into predictions_<H>, where a v1 arm's predictions live; pass "
                "--allow-inplace to do that deliberately"
            )
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.meta_path = self.dataset_dir / "dataset_metadata.json"
        if not self.meta_path.exists():
            raise FileNotFoundError(f"dataset_metadata.json not found in {self.dataset_dir}")
        self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.outputs = normalize_outputs(outputs)
        if not self.outputs:
            raise ValueError(f"Choose outputs among {', '.join(ALL_OUTPUTS)} (or 'all')")
        self.ontology_terms = [t.strip() for t in (ontology_terms or []) if t.strip()] or None
        # Windows added after the dataset was built (e.g. by ``vcf-import --extend``) may be missing
        # from the metadata's gene list, so the window directories count too.
        windows_dir = self.dataset_dir / "references" / "windows"
        on_disk = sorted(p.name for p in windows_dir.iterdir() if p.is_dir()) if windows_dir.is_dir() else []
        listed = [str(g) for g in self.metadata.get("genes") or []]
        all_genes = listed + sorted(set(on_disk) - set(listed))
        self.genes = [g for g in (genes or all_genes) if g in all_genes]
        missing_genes = [g for g in (genes or []) if g not in all_genes]
        if missing_genes:
            raise ValueError(f"Unknown windows: {', '.join(missing_genes)}")
        all_samples = [str(s if not isinstance(s, dict) else s.get("sample_id")) for s in self.metadata.get("individuals") or []]
        self.samples = [s for s in (samples or all_samples) if s in set(all_samples)]
        self.haplotypes = [h for h in haplotypes if h in ("H1", "H2")]
        self.reference = any(str(h).lower() in (REFERENCE, "reference") for h in haplotypes)
        self.overwrite = overwrite
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.rate_limit_delay = rate_limit_delay
        self.details: Dict[str, Dict[str, Any]] = {}
        self.done_outputs: Dict[str, set] = {}
        self.reference_outputs: Dict[str, set] = {}
        # Filled by run(): the term -> condition expansion actually used, and the resulting
        # per-call tissue-selection kwargs.
        self.conditions: Dict[str, str] = {}
        self.calls: List[Any] = []
        self.track_summary: Optional[str] = None

    def _check_disk(self) -> None:
        if self.min_free_gb <= 0:
            return
        available = free_gb(self.dataset_dir)
        if available < self.min_free_gb:
            raise OutOfDiskSpace(
                f"only {available:.1f} GB free on {self.dataset_dir}'s filesystem, below the "
                f"{self.min_free_gb:.1f} GB floor; stopping before the partition fills. Re-run the "
                "same command to resume once there is room."
            )

    def _pred_dir(self, case: Path, hap: str) -> Path:
        """``predictions_<H>`` for v1, ``predictions_<H>_v2`` for a v2 run (see the module docstring)."""
        return case / f"predictions_{hap}{self.predictions_suffix}"

    def _pending(self, sample: Optional[str], gene: str, hap: str) -> Tuple[Optional[Path], List[str]]:
        if hap == REFERENCE:
            case = self.dataset_dir / "references" / "windows" / gene
            fasta = case / "ref.window.fa"
        else:
            case = self.dataset_dir / "individuals" / str(sample) / "windows" / gene
            fasta = case / f"{sample}.{hap}.window.fixed.fa"
        if not fasta.exists():
            return None, []
        pred_dir = self._pred_dir(case, hap)
        if self.overwrite:
            return fasta, list(self.outputs)
        return fasta, [o for o in self.outputs if not (pred_dir / f"{o.lower()}.npz").exists()]

    def _client(self):
        from genomics.core.alphagenome_connection import create_dna_client

        return create_dna_client(timeout=60.0, api_version=self.api_version)

    def _save(self, case: Path, hap: str, predictions: Sequence[Tuple[str, Any]], outputs: List[str], gene: str) -> List[str]:
        """Store one window's outputs, merging the per-condition answers of a v2 run.

        ``predictions`` pairs each call's label (the condition, or the ontology list on v1) with
        its ``Output``. Several answers are concatenated along the track axis before the filter
        and ordering are applied, so the file on disk has the same shape as a v1 one: ``values``
        is ``(positions, tracks)`` and ``metadata`` holds one record per stored track.
        """
        pred_dir = self._pred_dir(case, hap)
        pred_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for name in outputs:
            spec = OUTPUT_SPECS[name]
            datas: List[Tuple[str, Any]] = []
            for label, prediction in predictions:
                data = getattr(prediction, spec.attr, None)
                if data is None or getattr(data, "values", None) is None:
                    print(f"[WARN] AlphaGenome returned no {name} for {case.name}/{hap} ({label})", flush=True)
                    continue
                datas.append((label, data))
            if not datas:
                continue
            if spec.kind == "junctions":
                if len(datas) > 1:
                    raise TrackSelectionError(
                        f"{name} cannot be merged across {len(datas)} conditions: each call predicts "
                        "its own junction set. Run SPLICE_JUNCTIONS with one --ontology term at a time."
                    )
                arrays = junction_arrays(datas[0][1])
                records = metadata_records(datas[0][1])
                resolution = None
            else:
                pieces = [(data.values, metadata_records(data)) for _, data in datas]
                values, records = concat_track_axis(pieces, spec.kind)
                arrays = {"values": values}
                resolutions = {int(getattr(data, "resolution", None) or spec.resolution or 1) for _, data in datas}
                if len(resolutions) > 1:
                    raise TrackSelectionError(f"{name}: conditions answered at different resolutions {sorted(resolutions)}")
                resolution = resolutions.pop()
            source_records = records
            source_tracks = len(records)
            keep = select_tracks(records, self.track_filter, self.track_order)
            if keep != list(range(source_tracks)):
                arrays["values"] = np.take(arrays["values"], keep, axis=-1)
                records = [records[index] for index in keep]
            if self.expect_tracks and len(records) != self.expect_tracks:
                raise TrackSelectionError(
                    f"{name} in {case.name}/{hap} kept {len(records)} tracks of {source_tracks}, "
                    f"not the {self.expect_tracks} given to --expect-tracks:\n{describe_tracks(records)}"
                )
            if resolution is not None:
                arrays["resolution"] = np.asarray(resolution, dtype=np.int64)
            if not records:
                print(f"[WARN] {name} has no tracks for these tissues in {case.name}/{hap} (saved empty)", flush=True)
            if self.track_summary is None and records:
                # Described against the unsliced records, so the printed source index is the
                # column the track occupied in what the API returned.
                self.track_summary = describe_tracks(source_records, keep)
                print(f"[INFO] {name}: storing {len(records)} of {source_tracks} returned tracks\n{self.track_summary}", flush=True)
            npz_path = pred_dir / f"{spec.attr}.npz"
            tmp = pred_dir / f".{spec.attr}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, npz_path)
            write_atomic_json(pred_dir / f"{spec.attr}_metadata.json", {
                "metadata": records,
                "output_type": name,
                "kind": spec.kind,
                "resolution": resolution,
                "api_version": self.api_version,
                "conditions": [label for label, _ in datas],
                "track_filter": self.track_filter or None,
                "track_order": self.track_order,
                "source_track_count": source_tracks,
            })
            for record in records:
                curie = curie_of(record)
                if curie and curie not in self.details:
                    self.details[curie] = {k: record.get(k) for k in DETAIL_KEYS if k in record}
            (self.reference_outputs if hap == REFERENCE else self.done_outputs).setdefault(gene, set()).add(name)
            saved.append(spec.attr)
        return saved

    def _variant_record(self, metadata: Dict[str, Any], terms: Sequence[str]) -> None:
        """Provenance for a run that writes to a suffixed prediction directory.

        A v2 arm shares the dataset's FASTAs with the v1 arm but has its own API generation,
        conditions and tracks, so its provenance goes under ``prediction_variants[<suffix>]``
        rather than into the top-level keys, which stay the v1 arm's own record.
        """
        variants = dict(metadata.get("prediction_variants") or {})
        key = self.predictions_suffix.lstrip("_") or self.predictions_suffix
        entry = dict(variants.get(key) or {})
        entry["api_version"] = self.api_version
        entry["predictions_dir_suffix"] = self.predictions_suffix
        entry["ontology_terms"] = sorted(set(entry.get("ontology_terms") or []) | set(terms))
        if self.conditions:
            conditions = dict(entry.get("conditions") or {})
            conditions.update(self.conditions)
            entry["conditions"] = conditions
        entry["track_filter"] = self.track_filter or None
        entry["track_order"] = self.track_order
        outputs_by_gene = dict(entry.get("outputs_by_gene") or {})
        for gene, outputs in self.done_outputs.items():
            outputs_by_gene[gene] = sorted(set(outputs_by_gene.get(gene) or []) | set(outputs))
        entry["outputs_by_gene"] = outputs_by_gene
        if self.reference_outputs:
            reference = dict(entry.get("reference_outputs_by_gene") or {})
            for gene, outputs in self.reference_outputs.items():
                reference[gene] = sorted(set(reference.get(gene) or []) | set(outputs))
            entry["reference_outputs_by_gene"] = reference
        entry["alphagenome_outputs"] = sorted({o for outputs in outputs_by_gene.values() for o in outputs})
        details = dict(entry.get("ontology_details") or {})
        for curie, detail in self.details.items():
            details.setdefault(curie, detail)
        entry["ontology_details"] = details
        entry["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        variants[key] = entry
        metadata["prediction_variants"] = variants

    def update_metadata(self) -> None:
        if not self.done_outputs and not self.reference_outputs:
            return
        metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if self.predictions_suffix:
            self._variant_record(metadata, list(self.conditions.values() or self.ontology_terms or self.details.keys()))
            metadata["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            write_atomic_json(self.meta_path, metadata)
            return
        done = sorted({o for outputs in self.done_outputs.values() for o in outputs})
        if done:
            metadata["alphagenome_outputs"] = sorted(set(metadata.get("alphagenome_outputs") or []) | set(done))
        terms = list(self.ontology_terms or self.details.keys())
        metadata["ontologies"] = sorted(set(metadata.get("ontologies") or []) | set(terms))
        details = dict(metadata.get("ontology_details") or {})
        for curie, detail in self.details.items():
            details.setdefault(curie, detail)
        metadata["ontology_details"] = details
        catalog = metadata.get("window_catalog") or {}
        for gene in sorted(set(self.done_outputs) | set(self.reference_outputs)):
            window_path = self.dataset_dir / "references" / "windows" / gene / "window_metadata.json"
            entries = [catalog.setdefault(gene, {})]
            window_meta = None
            if window_path.exists():
                window_meta = json.loads(window_path.read_text(encoding="utf-8"))
                entries.append(window_meta)
            for entry in entries:
                if gene in self.done_outputs:
                    entry["outputs"] = sorted(set(entry.get("outputs") or []) | self.done_outputs[gene])
                if gene in self.reference_outputs:
                    entry["reference_outputs"] = sorted(set(entry.get("reference_outputs") or []) | self.reference_outputs[gene])
                entry["ontologies"] = sorted(set(entry.get("ontologies") or []) | set(terms))
            if window_meta is not None:
                write_atomic_json(window_path, window_meta)
        metadata["window_catalog"] = catalog
        metadata["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_atomic_json(self.meta_path, metadata)

    def _plan_calls(self, client: Any) -> List[Any]:
        """The per-window calls, with v2's bare CURIEs expanded to composite conditions."""
        terms = list(self.ontology_terms or [])
        if self.resolve_condition_curies and terms:
            self.conditions = resolve_conditions(client, terms)
            expanded = [self.conditions[t] for t in terms if t in self.conditions]
            for term, condition in self.conditions.items():
                if term != condition:
                    print(f"[INFO] condition {term} -> {condition}", flush=True)
            terms = expanded
        elif self.api_version == "2":
            self.conditions = {t: t for t in terms}
        return plan_calls(self.api_version, terms)

    def run(self) -> Dict[str, Any]:
        from genomics.workflows.dataset_builders.non_longevous.build_window_and_predict import (
            _is_fatal_rpc_error,
            predict_sequence_resilient,
        )

        dna_client = load_client_module(self.api_version)
        requested = {name: getattr(dna_client.OutputType, name) for name in self.outputs}
        todo = []
        skipped = 0
        if self.reference:
            for gene in self.genes:
                fasta, pending = self._pending(None, gene, REFERENCE)
                if fasta is None:
                    continue
                if pending:
                    todo.append(("reference", gene, REFERENCE, fasta, pending))
                else:
                    skipped += 1
        for sample in self.samples:
            for gene in self.genes:
                for hap in self.haplotypes:
                    fasta, pending = self._pending(sample, gene, hap)
                    if fasta is None:
                        continue
                    if pending:
                        todo.append((sample, gene, hap, fasta, pending))
                    else:
                        skipped += 1
        total = len(todo)
        if not total:
            print(f"[INFO] nothing to predict ({skipped} windows already have {', '.join(self.outputs)})", flush=True)
            emit_progress(1.0, f"nothing to predict, {skipped} already done")
            print(f"@@result {json.dumps({'predicted': 0, 'skipped': skipped, 'failed': 0})}", flush=True)
            return {"predicted": 0, "skipped": skipped, "failed": 0}
        self._check_disk()
        client_box = [self._client()]
        self.calls = self._plan_calls(client_box[0])
        print(f"[INFO] {total} haplotype windows to predict ({skipped} already have {', '.join(self.outputs)}); "
              f"AlphaGenome v{self.api_version}, {len(self.calls)} call(s) per window into "
              f"predictions_<H>{self.predictions_suffix}; "
              f"ontologies: {', '.join(self.ontology_terms) if self.ontology_terms else 'ALL'}", flush=True)
        if self.track_filter:
            print(f"[INFO] track filter: {', '.join(f'{k}={v}' for k, v in sorted(self.track_filter.items()))}"
                  f" · order: {self.track_order}", flush=True)
        emit_progress(0.0, f"{total} haplotype windows to predict, {skipped} already done")
        failures: List[str] = []
        consecutive = 0
        started = time.time()
        for index, (sample, gene, hap, fasta, pending) in enumerate(todo, start=1):
            sequence = read_fasta(fasta)
            if len(sequence) not in SUPPORTED_LENGTHS:
                failures.append(f"{sample}/{gene}/{hap}: length {len(sequence)} is not an AlphaGenome input length")
                print(f"[ERROR] {failures[-1]}", flush=True)
                continue
            try:
                predictions = []
                for call_index, call in enumerate(self.calls, start=1):
                    predictions.append((call.label, predict_sequence_resilient(
                        client_box, self._client, sequence, [requested[o] for o in pending],
                        timeout_s=self.timeout, max_attempts=self.max_attempts, selection=call.kwargs,
                    )))
                    if self.rate_limit_delay > 0 and call_index < len(self.calls):
                        time.sleep(self.rate_limit_delay)
                saved = self._save(fasta.parent, hap, predictions, pending, gene)
                consecutive = 0
                print(f"[INFO] {sample} {gene} {hap}: {', '.join(saved) or 'nothing saved'}", flush=True)
            except OutOfDiskSpace:
                self.update_metadata()
                raise
            except TrackSelectionError:
                # The filter or the expected track count does not match what the API returns:
                # systematic, so it would fail identically on every remaining window.
                self.update_metadata()
                raise
            except Exception as exc:
                if _is_fatal_rpc_error(exc):
                    self.update_metadata()
                    raise
                failures.append(f"{sample}/{gene}/{hap}: {type(exc).__name__}: {exc}")
                print(f"[ERROR] {failures[-1]}", flush=True)
                consecutive += 1
                if consecutive >= 5:
                    self.update_metadata()
                    raise RuntimeError(f"5 consecutive AlphaGenome failures; last: {exc}")
            elapsed = time.time() - started
            rate = elapsed / index
            eta = rate * (total - index)
            emit_progress(index / total, f"{sample} {gene} {hap} · {index}/{total} · {rate:.1f} s/window · ETA {eta / 60:.0f} min")
            if index % 25 == 0:
                self.update_metadata()
                self._check_disk()
            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
        self.update_metadata()
        result = {"predicted": total - len(failures), "skipped": skipped, "failed": len(failures)}
        print(f"@@result {json.dumps(result)}", flush=True)
        if failures and len(failures) == total:
            raise RuntimeError(f"Every prediction failed; first: {failures[0]}")
        return result


def _split(value: Optional[str]) -> List[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="genomics alphagenome predict-dataset", description="AlphaGenome predictions for every haplotype window of a canonical dataset")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--outputs", default="RNA_SEQ", help=f"Comma-separated outputs among {', '.join(ALL_OUTPUTS)}, or 'all' (default: RNA_SEQ)")
    parser.add_argument("--ontology", default="", help="Comma-separated ontology CURIEs (tissues/cell types), e.g. CL:1000458,UBERON:0002107")
    parser.add_argument("--all-tissues", action="store_true", help="Allow an empty --ontology (every tissue: very large outputs)")
    parser.add_argument("--genes", default="", help="Comma-separated windows (default: all)")
    parser.add_argument("--samples", default="", help="Comma-separated sample ids (default: all)")
    parser.add_argument("--samples-file", type=Path, default=None, help="File with one sample id per line")
    parser.add_argument("--haplotypes", default="H1,H2", help="H1, H2 and/or ref (the reference window of each gene); 'ref' alone predicts only the reference")
    parser.add_argument("--overwrite", action="store_true", help="Re-predict windows that already have the outputs")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-call deadline in seconds (default: 600)")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--rate-limit-delay", type=float, default=0.0, help="Seconds to wait after each call")
    parser.add_argument("--api-version", choices=API_VERSIONS, default=DEFAULT_API_VERSION,
                        help=f"AlphaGenome generation (default: {DEFAULT_API_VERSION}). v2 costs one call per --ontology term")
    parser.add_argument("--track-filter", default=None,
                        help="Keep only tracks matching comma-separated column=value pairs; 'observed' is shorthand for "
                             "imputation_mode=observed (the v2 default) and 'all' keeps every track")
    parser.add_argument("--track-order", choices=TRACK_ORDERS, default="as_returned",
                        help="Order of the stored tracks; 'v1_compatible' sorts by (strand, biosample curie), the order v1 used")
    parser.add_argument("--predictions-suffix", default=None,
                        help="Write to predictions_<H><SUFFIX> (default: '' on v1, '_v2' on v2, which keeps a v2 run off a v1 arm)")
    parser.add_argument("--expect-tracks", type=int, default=0,
                        help="Abort unless each output stores exactly this many tracks (0: no check)")
    parser.add_argument("--no-resolve-conditions", action="store_true",
                        help="Pass --ontology terms to v2 verbatim instead of expanding them to composite conditions")
    parser.add_argument("--min-free-gb", type=float, default=0.0,
                        help="Stop cleanly (the run resumes) when the dataset's filesystem has less free space than this")
    parser.add_argument("--allow-inplace", action="store_true",
                        help="Allow a v2 run with an empty --predictions-suffix to write into predictions_<H>")
    args = parser.parse_args(argv)
    terms = _split(args.ontology)
    if not terms and not args.all_tissues:
        parser.error("give --ontology CURIEs (or --all-tissues to predict every tissue)")
    samples = _split(args.samples)
    if args.samples_file:
        samples += [line.strip() for line in args.samples_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        DatasetPredictor(
            args.dataset_dir,
            _split(args.outputs),
            terms,
            genes=_split(args.genes) or None,
            samples=samples or None,
            haplotypes=_split(args.haplotypes) or ["H1", "H2"],
            overwrite=args.overwrite,
            timeout=args.timeout,
            max_attempts=args.max_attempts,
            rate_limit_delay=args.rate_limit_delay,
            api_version=args.api_version,
            track_filter=args.track_filter,
            track_order=args.track_order,
            predictions_suffix=args.predictions_suffix,
            expect_tracks=args.expect_tracks,
            resolve_condition_curies=not args.no_resolve_conditions,
            allow_inplace=args.allow_inplace,
            min_free_gb=args.min_free_gb,
        ).run()
    except (ValueError, FileNotFoundError, OutOfDiskSpace) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
