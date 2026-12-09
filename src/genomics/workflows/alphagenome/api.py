"""The two AlphaGenome API generations behind one interface.

AlphaGenome 1 (client ``0.7.x``) and AlphaGenome 2 (client ``2.x``) differ in three ways that
reach this repository:

``module``
    v1 lives in ``alphagenome.models.dna_client``; v2 in ``alphagenome.models.v2.dna_client``.
    Both expose ``create``, ``DnaClient`` and ``OutputType``, so once the right module is
    imported the call sites are identical.

``tissue selection``
    v1 takes ``ontology_terms=[curie, ...]`` and answers every requested tissue in **one** call.
    v2 takes ``condition=<curie>`` -- a single condition that carries at most one CURIE per
    ontology type -- so three cell types cost **three** calls. v2 also wants composite CURIEs
    (``UBERON:0002097_CL:1000458``), since the bare ``CL:`` terms v1 accepted are rejected with
    ``INVALID_ARGUMENT: Unsupported condition``. :func:`plan_calls` turns a list of terms into
    the per-call keyword arguments for either generation.

``track metadata``
    v1 names the tissue column ``ontology_curie``, v2 ``biosample_curie``, and v2 adds
    ``imputation_mode`` (``observed`` / ``imputed_supported`` / ``imputed_exploratory``) plus
    ``data_pipeline``. One v2 condition returns far more tracks than the v1 equivalent -- 12 for
    RNA-seq against v1's 2 per tissue -- because v2 spans assay title x endedness x pipeline as
    well as strand. :func:`select_tracks` is how a caller keeps only the comparable ones.

``default version``
    Callers that take no explicit version (the visualizer, the catalog, the live predictor...)
    use ``ALPHAGENOME_API_VERSION`` from the environment, else ``1``; an explicit argument such
    as ``--api-version`` always wins.

Importable without the ``alphagenome`` client: only :func:`load_client_module` imports it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

API_VERSIONS = ("1", "2")
DEFAULT_API_VERSION = "1"
#: Environment variable naming the generation used when a caller passes no version.
API_VERSION_ENV = "ALPHAGENOME_API_VERSION"

#: Candidate client modules per generation, most specific first. Both expose ``create``,
#: ``DnaClient`` and ``OutputType``. Client ``2.x`` moved the v1 API from
#: ``alphagenome.models.dna_client`` (still the only path in ``0.x``) down into
#: ``alphagenome.models.v1``, so trying both paths is what lets one installed client serve both
#: generations.
_CLIENT_MODULES = {
    "1": ("alphagenome.models.v1.dna_client", "alphagenome.models.dna_client"),
    "2": ("alphagenome.models.v2.dna_client",),
}

#: The track-metadata column naming the biosample, per generation. v2 renamed it, so code that
#: reads only ``ontology_curie`` silently gets ``None`` for every v2 track.
CURIE_COLUMNS = {"1": "ontology_curie", "2": "biosample_curie"}

#: Default track filter per generation. v1 returns only observed tracks for the requested
#: tissues, so it needs none; a v2 condition mixes observed and imputed tracks in one answer.
DEFAULT_TRACK_FILTERS = {"1": {}, "2": {"imputation_mode": "observed"}}

TRACK_ORDERS = ("as_returned", "v1_compatible")


class TrackSelectionError(ValueError):
    """A track filter or ordering that cannot be satisfied.

    Its own class because it is a configuration error, not a transient one: it will recur on
    every window, so a caller should abort the run rather than count it as a failed window.
    """


def normalize_api_version(value: Any) -> str:
    """``1``/``2``, also accepting ``v1``, ``v2``, ``1.0``, ``2.0.0`` and ``None`` (-> default).

    ``None`` or ``""`` means :func:`default_api_version`: ``ALPHAGENOME_API_VERSION`` if set,
    else ``1``.
    """
    if value is None or value == "":
        return default_api_version()
    text = str(value).strip().lower().lstrip("v")
    major = text.split(".", 1)[0]
    if major not in API_VERSIONS:
        raise ValueError(
            f"Unknown AlphaGenome API version {value!r}; choose among {', '.join(API_VERSIONS)}"
        )
    return major


def default_api_version() -> str:
    """``ALPHAGENOME_API_VERSION`` from the environment, normalized, else ``1``."""
    raw = os.environ.get(API_VERSION_ENV, "").strip()
    return normalize_api_version(raw) if raw else DEFAULT_API_VERSION


def load_client_module(api_version: Any = DEFAULT_API_VERSION) -> Any:
    """The ``dna_client`` module for ``api_version``.

    Raises ``ImportError`` naming the installed client version, because a generation is
    available only if the installed client ships it: ``alphagenome.models.v2`` does not exist in
    ``0.x`` at all.
    """
    version = normalize_api_version(api_version)
    candidates = _CLIENT_MODULES[version]
    for module_path in candidates:
        try:
            return __import__(module_path, fromlist=["dna_client"])
        except ImportError:
            continue
    installed = _installed_client_version()
    hint = f" (installed alphagenome client: {installed})" if installed else ""
    raise ImportError(
        f"none of {', '.join(candidates)} could be imported{hint}; AlphaGenome API v{version} "
        f"needs {'alphagenome>=2' if version == '2' else 'the alphagenome client'}"
    )


def _installed_client_version() -> Optional[str]:
    try:
        from importlib import metadata
    except ImportError:  # Python 3.7 and earlier
        return None
    try:
        return metadata.version("alphagenome")
    except Exception:  # noqa: BLE001 - absent or broken distribution metadata
        return None


def curie_of(record: Dict[str, Any]) -> Optional[str]:
    """The biosample CURIE of a track record, whichever generation wrote it."""
    for column in ("ontology_curie", "biosample_curie"):
        value = record.get(column)
        if value:
            return str(value)
    return None


# ---------------------------------------------------------------------------
# Call planning
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CallSpec:
    """One ``predict_sequence`` call: ``kwargs`` are the tissue-selection arguments."""

    label: str
    kwargs: Dict[str, Any] = field(default_factory=dict)


def plan_calls(api_version: Any, terms: Optional[Sequence[str]]) -> List[CallSpec]:
    """The calls one window needs: one for v1, one per condition for v2.

    An empty ``terms`` means every tissue, which both generations express by omitting the
    selection argument -- a single call either way.
    """
    version = normalize_api_version(api_version)
    cleaned = [str(t).strip() for t in (terms or []) if str(t).strip()]
    if version == "1":
        kwargs: Dict[str, Any] = {"ontology_terms": cleaned or None}
        return [CallSpec(",".join(cleaned) if cleaned else "all tissues", kwargs)]
    if not cleaned:
        return [CallSpec("all tissues", {"condition": None})]
    return [CallSpec(term, {"condition": term}) for term in cleaned]


def resolve_conditions(client: Any, terms: Sequence[str]) -> Dict[str, str]:
    """Map each v2 term to a supported condition, expanding bare CURIEs to composite ones.

    v2 conditions may combine ontology types (``UBERON:0002097_CL:1000458``), and the bare
    ``CL:`` terms that v1 accepted are not themselves conditions. A term already supported is
    returned unchanged; otherwise the unique condition ending in ``_<term>`` is used. An
    ambiguous term raises rather than picking one, because the choice changes which biosample is
    predicted and so belongs in the config.
    """
    table = client.supported_conditions()
    conditions = [str(c) for c in table["condition"]]
    exact = set(conditions)
    names = {
        str(row["condition"]): str(row.get("biosample_name", ""))
        for _, row in table.iterrows()
    }
    mapping: Dict[str, str] = {}
    for term in terms:
        term = str(term).strip()
        if not term:
            continue
        if term in exact:
            mapping[term] = term
            continue
        suffix = "_" + term
        candidates = sorted(c for c in conditions if c.endswith(suffix))
        if not candidates:
            raise ValueError(
                f"{term!r} is not a supported AlphaGenome v2 condition and no composite "
                f"condition ends in {suffix!r}"
            )
        if len(candidates) > 1:
            listed = ", ".join(f"{c} ({names.get(c, '?')})" for c in candidates)
            raise ValueError(
                f"{term!r} matches {len(candidates)} v2 conditions; name the one you want in "
                f"the config: {listed}"
            )
        mapping[term] = candidates[0]
    return mapping


# ---------------------------------------------------------------------------
# Track selection
# ---------------------------------------------------------------------------

def parse_track_filter(text: Optional[str], api_version: Any = DEFAULT_API_VERSION) -> Dict[str, str]:
    """Parse ``--track-filter`` into metadata equality constraints.

    ``""`` keeps the generation's default, ``all`` or ``none`` filters nothing, ``observed`` is
    shorthand for ``imputation_mode=observed``, and anything else is comma-separated
    ``column=value`` pairs (values may contain spaces: ``Assay title=total RNA-seq``).
    """
    raw = (text or "").strip()
    if not raw:
        return dict(DEFAULT_TRACK_FILTERS[normalize_api_version(api_version)])
    if raw.lower() in ("all", "none", "*"):
        return {}
    if raw.lower() == "observed":
        return {"imputation_mode": "observed"}
    filters: Dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise TrackSelectionError(
                f"track filter {part!r} is not column=value (or 'all'/'observed')"
            )
        column, _, value = part.partition("=")
        filters[column.strip()] = value.strip()
    return filters


def select_tracks(
    records: Sequence[Dict[str, Any]],
    filters: Optional[Dict[str, str]] = None,
    order: str = "as_returned",
) -> List[int]:
    """Indices of the tracks to keep, in the order they should be stored.

    Raises when a filter column is absent from the records -- a typo would otherwise drop every
    track -- and when the filter keeps none.
    """
    filters = filters or {}
    if filters and records:
        missing = sorted(k for k in filters if k not in records[0])
        if missing:
            raise TrackSelectionError(
                f"track filter column(s) {', '.join(missing)} absent from the track metadata; "
                f"available: {', '.join(sorted(records[0]))}"
            )
    kept = [
        index
        for index, record in enumerate(records)
        if all(str(record.get(column)) == value for column, value in filters.items())
    ]
    if filters and not kept:
        shown = ", ".join(f"{k}={v}" for k, v in sorted(filters.items()))
        raise TrackSelectionError(f"track filter ({shown}) kept none of the {len(records)} tracks")
    if order not in TRACK_ORDERS:
        raise TrackSelectionError(f"Unknown track order {order!r}; choose among {', '.join(TRACK_ORDERS)}")
    if order == "v1_compatible":
        # v1 stored its tracks strand-major, biosample-minor (all tissues on '+', then all on
        # '-'). Reproducing that order is what makes a fixed ``selected_track_index`` mean the
        # same channel in a v1 and a v2 arm of the same experiment.
        kept.sort(key=lambda i: (str(records[i].get("strand", ".")), curie_of(records[i]) or ""))
    return kept


def describe_tracks(records: Sequence[Dict[str, Any]], indices: Optional[Iterable[int]] = None) -> str:
    """One line per track: the columns that distinguish AlphaGenome's RNA-seq tracks."""
    chosen = list(range(len(records))) if indices is None else list(indices)
    lines = []
    for position, index in enumerate(chosen):
        record = records[index]
        parts = [f"[{position}] src#{index}", str(curie_of(record) or "?")]
        for column in ("biosample_name", "Assay title", "strand", "endedness", "data_pipeline", "imputation_mode"):
            if record.get(column) is not None:
                parts.append(f"{column}={record[column]}")
        lines.append(" ".join(parts))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Merging the answers of several calls
# ---------------------------------------------------------------------------

def concat_track_axis(
    pieces: Sequence[Tuple[Any, Sequence[Dict[str, Any]]]], kind: str
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Concatenate one output's per-call answers along the track axis (always the last one).

    ``pieces`` pairs each call's ``values`` array with its track records. Returns the merged
    ``(values, records)``. ``junctions`` cannot be concatenated -- each call predicts its own
    junction set, so the rows would not line up -- and raises for more than one call.
    """
    import numpy as np

    if not pieces:
        raise ValueError("no prediction data to merge")
    arrays = [np.asarray(values, dtype=np.float32) for values, _ in pieces]
    records: List[Dict[str, Any]] = []
    for _, piece_records in pieces:
        records.extend(dict(record) for record in piece_records)
    if len(arrays) == 1:
        return arrays[0], records
    if kind == "junctions":
        raise ValueError(
            "splice junctions cannot be merged across AlphaGenome v2 conditions: each call "
            "predicts its own junction set. Request one condition per run for SPLICE_JUNCTIONS."
        )
    shapes = {a.shape[:-1] for a in arrays}
    if len(shapes) > 1:
        raise ValueError(f"conditions answered with mismatched shapes: {sorted(shapes)}")
    return np.concatenate(arrays, axis=-1), records


# ---------------------------------------------------------------------------
# One prediction, whichever the generation
# ---------------------------------------------------------------------------

def metadata_of(track_metadata: Any) -> Any:
    """Track metadata of a ``client.observed_metadata()`` (v2) / ``output_metadata()`` (v1) call
    as one DataFrame with an ``output_type`` column, plus ``ontology_curie`` on v2 too.

    v2 names the biosample column ``biosample_curie``; copying it to ``ontology_curie`` lets
    readers written for v1 keep working on either answer.
    """
    table = track_metadata.concatenate()
    if "ontology_curie" not in table.columns and "biosample_curie" in table.columns:
        table = table.assign(ontology_curie=table["biosample_curie"])
    return table


def fetch_track_metadata(client: Any, dna_client: Any, api_version: Any = None) -> Any:
    """Every track the model knows, as :func:`metadata_of` returns it.

    v1 answers ``output_metadata``; v2 renamed it ``observed_metadata`` (the tracks seen in
    training; :meth:`supported_conditions` lists what can be predicted beyond those).
    """
    organism = dna_client.Organism.HOMO_SAPIENS
    if normalize_api_version(api_version) == "2":
        return metadata_of(client.observed_metadata(organism))
    return metadata_of(client.output_metadata(organism))


@dataclass
class MergedTrackData:
    """Several calls' answers for one output, concatenated along the track axis.

    Exposes the ``values`` / ``metadata`` / ``resolution`` attributes code written for one
    ``TrackData`` reads, so a merged v2 answer can stand in for a v1 one.
    """

    values: Any
    metadata: Any
    resolution: Optional[int] = None


class MergedOutput:
    """Stand-in for an ``Output`` holding merged answers, one attribute per output name."""

    def __init__(self, tracks: Dict[str, Any]):
        self._tracks = dict(tracks)

    def __getattr__(self, name: str) -> Any:
        tracks = self.__dict__.get("_tracks", {})
        if name in tracks:
            return tracks[name]
        return None


#: ``Output`` attributes per output kind: the splice junction answer cannot be merged.
JUNCTION_ATTRS = ("splice_junctions",)


def merge_outputs(outputs: Sequence[Any], attrs: Iterable[str]) -> Any:
    """One ``Output``-like object from several calls' ``Output`` objects (one per v2 condition).

    A single output is returned unchanged. For several, each attribute's ``values`` are
    concatenated along the last (track) axis and the metadata DataFrames stacked in the same
    order; junctions raise, as in :func:`concat_track_axis`.
    """
    outputs = list(outputs)
    if len(outputs) == 1:
        return outputs[0]
    import numpy as np
    import pandas as pd

    merged: Dict[str, Any] = {}
    for attr in attrs:
        datas = [getattr(o, attr, None) for o in outputs]
        datas = [d for d in datas if d is not None and getattr(d, "values", None) is not None]
        if not datas:
            continue
        if attr in JUNCTION_ATTRS and len(datas) > 1:
            raise ValueError(
                "splice junctions cannot be merged across AlphaGenome v2 conditions: each call "
                "predicts its own junction set. Request one condition at a time for SPLICE_JUNCTIONS."
            )
        arrays = [np.asarray(d.values) for d in datas]
        shapes = {a.shape[:-1] for a in arrays}
        if len(shapes) > 1:
            raise ValueError(f"{attr}: conditions answered with mismatched shapes: {sorted(shapes)}")
        resolutions = {getattr(d, "resolution", None) for d in datas}
        metas = [getattr(d, "metadata", None) for d in datas]
        metadata = pd.concat([m for m in metas if m is not None], ignore_index=True) if any(m is not None for m in metas) else None
        merged[attr] = MergedTrackData(
            values=np.concatenate(arrays, axis=-1),
            metadata=metadata,
            resolution=resolutions.pop() if len(resolutions) == 1 else None,
        )
    return MergedOutput(merged)


def predict_by_plan(
    predict: Any,
    api_version: Any,
    terms: Optional[Sequence[str]],
    attrs: Iterable[str],
    client: Any = None,
    resolve: bool = True,
) -> Any:
    """Run one prediction for ``terms`` on either generation and return one ``Output``-like answer.

    ``predict(**selection)`` makes a single call with the tissue-selection keyword arguments
    (``ontology_terms=[...]`` on v1, ``condition=...`` on v2). v1 needs one call; v2 one per
    condition, whose answers are merged with :func:`merge_outputs`. With ``client`` and
    ``resolve`` set, v2's bare CURIEs (``CL:1000458``) are first expanded to the composite
    condition (``UBERON:0002097_CL:1000458``) by :func:`resolve_conditions`.
    """
    version = normalize_api_version(api_version)
    terms = [str(t).strip() for t in (terms or []) if str(t).strip()]
    if version == "2" and terms and resolve and client is not None:
        mapping = resolve_conditions(client, terms)
        terms = [mapping[t] for t in terms]
    specs = plan_calls(version, terms)
    return merge_outputs([predict(**spec.kwargs) for spec in specs], list(attrs))
