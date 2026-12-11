"""Frozen, offline medication-name resolution (the frozen Drug Knowledge Base's lookup index).

The resolver is a lookup index beside the Drug Graph, not a graph projection.
Aliases are stored only as Resolver mapping rows, outside the formal graph.
Runtime resolution never calls an external service and
never performs approximate matching.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MEDICATION_RESOLVER_SCHEMA = "rxphys_medication_resolver_2.0"
MEDICATION_NORMALIZATION_POLICY = "nfkc_casefold_alnum_space_symbol_hash_1.0"
MEDICATION_LOOKUP_FALLBACK_POLICY = "dose_suffix_strip_1.0"

# Gold-blind lookup fallback.  Models frequently emit the medication together
# with a dose or rate ("Fentanyl: 25 mcg/hr", "Propofol 50 mcg/kg/min",
# "Insulin 4 units").  When the full normalized surface has no frozen mapping,
# trailing tokens that are purely numeric or a bare dose/rate unit are removed
# one at a time and the shortened surface is looked up again.  Only frozen
# mappings can be hit; nothing approximate or gold-dependent is consulted.
_DOSE_UNIT_TOKENS = frozenset(
    {
        "mg", "mcg", "ug", "µg", "g", "gm", "gram", "grams", "kg", "mgs",
        "ml", "mls", "l", "cc", "meq", "mmol", "mol", "ng",
        "unit", "units", "iu", "u", "million", "mu",
        "hr", "hrs", "h", "hour", "hours", "min", "mins", "minute", "minutes",
        "day", "days", "d", "dose", "doses",
        "percent", "pct",
        # bare route / administration-mode tokens that models append after a dose
        "iv", "ivp", "ivpb", "po", "im", "sc", "sq", "subq", "subcut", "pr", "sl",
        "push", "drip", "infusion", "gtt", "bolus", "prn",
    }
)
_NUMERIC_TOKEN = re.compile(r"^\d+(?:[.,]\d+)?$")
_NUMBER_WITH_UNIT_TOKEN = re.compile(r"^\d+(?:[.,]\d+)?[a-zµ]+$")
_DOSE_SEPARATOR = re.compile(r"[:(\[]")
UNRESOLVED_PREDICTION_PREFIX = "UNRESOLVED_PREDICTION"

ACCEPTED_RESOLUTION_STATUSES = frozenset(
    {
        "accepted_exact_surface",
        "accepted_normalized_surface",
        "accepted_rxnorm_exact",
        "accepted_rxnorm_synonym",
        "accepted_brand_to_ingredient",
        "accepted_manual_review",
    }
)
NONMATCHING_RESOLUTION_STATUSES = frozenset(
    {
        "ambiguous_multiple_concepts",
        "approximate_candidate_only",
        "unmapped",
        "non_medication",
        "resolver_error",
    }
)
ALL_RESOLUTION_STATUSES = ACCEPTED_RESOLUTION_STATUSES | NONMATCHING_RESOLUTION_STATUSES


@dataclass(frozen=True, slots=True)
class MedicationResolution:
    """One deterministic medication-surface resolution result."""

    status: str
    surface: str
    normalized_surface: str
    canonical_node_id: str | None
    evaluation_identity: str
    preferred_name: str | None
    evidence_ids: tuple[str, ...]
    alternatives: tuple[str, ...] = ()
    lookup_surface: str | None = None
    lookup_fallback: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status in ACCEPTED_RESOLUTION_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "surface": self.surface,
            "normalized_surface": self.normalized_surface,
            "canonical_node_id": self.canonical_node_id,
            "evaluation_identity": self.evaluation_identity,
            "preferred_name": self.preferred_name,
            "evidence_ids": list(self.evidence_ids),
            "alternatives": list(self.alternatives),
            "lookup_surface": self.lookup_surface,
            "lookup_fallback": self.lookup_fallback,
        }


@dataclass(frozen=True, slots=True)
class _FrozenMapping:
    surface: str
    normalized_surface: str
    status: str
    canonical_node_id: str | None
    evaluation_identity: str | None
    preferred_name: str | None
    evidence_ids: tuple[str, ...]
    alternatives: tuple[str, ...]


class FrozenMedicationResolver:
    """Resolve medication surfaces from one immutable local JSON artifact."""

    def __init__(
        self,
        *,
        path: Path,
        sha256: str,
        resolver_version: str,
        mappings: dict[str, _FrozenMapping],
    ) -> None:
        self.path = path
        self.sha256 = sha256
        self.schema_version = MEDICATION_RESOLVER_SCHEMA
        self.resolver_version = resolver_version
        self.normalization_policy = MEDICATION_NORMALIZATION_POLICY
        self.lookup_fallback_policy = MEDICATION_LOOKUP_FALLBACK_POLICY
        self._mappings = dict(mappings)

    def identity_surfaces(self) -> dict[str, str]:
        """Return one deterministic display surface per accepted evaluation identity.

        The shortest preferred name (ties broken casefold-lexicographically) is
        chosen so that vocabulary hints and baselines render the same text.
        """

        candidates: dict[str, set[str]] = {}
        for mapping in self._mappings.values():
            if mapping.status not in ACCEPTED_RESOLUTION_STATUSES:
                continue
            assert mapping.evaluation_identity is not None
            surface = mapping.preferred_name or mapping.surface
            candidates.setdefault(mapping.evaluation_identity, set()).add(surface)
        return {
            identity: sorted(surfaces, key=lambda value: (len(value), value.casefold()))[0]
            for identity, surfaces in sorted(candidates.items())
        }

    def resolve(
        self,
        medication_text: str,
        *,
        route: str | None = None,
        dose_form: str | None = None,
        strength: str | None = None,
    ) -> MedicationResolution:
        """Resolve without network access or approximate fallback.

        Context is recorded by callers but does not override a frozen mapping.
        Ambiguous route/form/strength cases must be decided during evidence
        review rather than guessed at evaluation time.
        """

        del route, dose_form, strength
        surface = _nonempty_surface(medication_text)
        normalized = normalize_medication_surface(surface)
        mapping = self._mappings.get(normalized)
        lookup_surface: str | None = None
        lookup_fallback: str | None = None
        if mapping is None:
            for candidate in dose_suffix_lookup_candidates(surface):
                mapping = self._mappings.get(candidate)
                if mapping is not None:
                    lookup_surface = candidate
                    lookup_fallback = MEDICATION_LOOKUP_FALLBACK_POLICY
                    break
        if mapping is None:
            return _unresolved_resolution(
                surface=surface,
                normalized_surface=normalized,
                status="unmapped",
            )

        if mapping.status not in ACCEPTED_RESOLUTION_STATUSES:
            return _unresolved_resolution(
                surface=surface,
                normalized_surface=normalized,
                status=mapping.status,
                canonical_node_id=mapping.canonical_node_id,
                preferred_name=mapping.preferred_name,
                evidence_ids=mapping.evidence_ids,
                alternatives=mapping.alternatives,
            )

        assert mapping.evaluation_identity is not None
        return MedicationResolution(
            status=mapping.status,
            surface=surface,
            normalized_surface=normalized,
            canonical_node_id=mapping.canonical_node_id,
            evaluation_identity=mapping.evaluation_identity,
            preferred_name=mapping.preferred_name,
            evidence_ids=mapping.evidence_ids,
            alternatives=mapping.alternatives,
            lookup_surface=lookup_surface,
            lookup_fallback=lookup_fallback,
        )


def identity_of(resolver: "FrozenMedicationResolver | None", medication: str) -> tuple[str, str]:
    """(evaluation identity, resolution status) of a medication name; unresolved names → ``UNRESOLVED:<normalised>``,
    ``NAME:<normalised>`` without a resolver."""
    if resolver is None:
        return "NAME:" + normalize_medication_surface(medication), "name_only"
    resolution = resolver.resolve(medication)
    if resolution.accepted:
        return resolution.evaluation_identity, resolution.status
    return "UNRESOLVED:" + resolution.normalized_surface, resolution.status


def load_frozen_medication_resolver(path: str | Path) -> FrozenMedicationResolver:
    resolver_path = Path(path).expanduser().resolve()
    try:
        raw = resolver_path.read_bytes()
        payload = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load frozen medication resolver: {resolver_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Frozen medication resolver must be a JSON object")
    if payload.get("schema_version") != MEDICATION_RESOLVER_SCHEMA:
        raise ValueError(
            "Unexpected medication resolver schema: "
            f"{payload.get('schema_version')!r}"
        )
    if payload.get("normalization_policy") != MEDICATION_NORMALIZATION_POLICY:
        raise ValueError(
            "Unexpected medication normalization policy: "
            f"{payload.get('normalization_policy')!r}"
        )
    resolver_version = payload.get("resolver_version")
    if not isinstance(resolver_version, str) or not resolver_version.strip():
        raise ValueError("Medication resolver requires a nonempty resolver_version")
    raw_mappings = payload.get("mappings")
    if not isinstance(raw_mappings, list):
        raise ValueError("Medication resolver mappings must be a list")

    mappings: dict[str, _FrozenMapping] = {}
    for index, value in enumerate(raw_mappings):
        mapping = _parse_mapping(value, index=index)
        if mapping.normalized_surface in mappings:
            raise ValueError(
                "Duplicate normalized medication resolver surface: "
                f"{mapping.normalized_surface!r}"
            )
        mappings[mapping.normalized_surface] = mapping

    return FrozenMedicationResolver(
        path=resolver_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        resolver_version=resolver_version,
        mappings=mappings,
    )


def normalize_medication_surface(value: str) -> str:
    """Apply the frozen NFKC/case/punctuation/whitespace policy.

    A schema-valid surface can contain only symbols.  Such a surface cannot be
    looked up by an alphanumeric key, so it receives a stable symbolic key
    instead of making canonicalization partial.
    """

    surface = _nonempty_surface(value)
    nfkc_casefolded = unicodedata.normalize("NFKC", surface).casefold()
    normalized = nfkc_casefolded
    normalized = "".join(character if character.isalnum() else " " for character in normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        digest = hashlib.sha256(
            nfkc_casefolded.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        return f"symbol_sha256:{digest}"
    return normalized


def dose_suffix_lookup_candidates(surface: str) -> tuple[str, ...]:
    """Deterministic shortened lookup keys for a surface carrying dose text.

    Two gold-blind reductions are applied, in order, and every distinct
    normalized key they yield is returned (longest first):

    1. the text before the first ``:``, ``(`` or ``[`` (``"Fentanyl: 25 mcg/hr"``
       -> ``"fentanyl"``);
    2. trailing tokens that are numbers, number+unit or bare dose/rate units
       are removed one at a time (``"propofol 50 mcg kg min"`` ->
       ``"propofol 50 mcg kg"`` -> ... -> ``"propofol"``).

    A candidate never removes the first token, so the drug name itself is
    preserved and a surface that is *only* dose text yields no candidates.
    """

    normalized = normalize_medication_surface(surface)
    candidates: list[str] = []

    def push(value: str) -> None:
        if value and value != normalized and value not in candidates:
            candidates.append(value)

    head = _DOSE_SEPARATOR.split(surface, maxsplit=1)[0].strip()
    if head and head != surface:
        head_key = normalize_medication_surface(head)
        if not _NUMERIC_TOKEN.match(head_key.split(" ")[0]):
            push(head_key)
            for key in _strip_trailing_dose_tokens(head_key):
                push(key)
    for key in _strip_trailing_dose_tokens(normalized):
        push(key)
    return tuple(candidates)


def _strip_trailing_dose_tokens(normalized: str) -> list[str]:
    if normalized.startswith("symbol_sha256:"):
        return []
    tokens = normalized.split(" ")
    output: list[str] = []
    if _NUMERIC_TOKEN.match(tokens[0]):
        return []
    while len(tokens) > 1:
        tail = tokens[-1]
        if (
            tail in _DOSE_UNIT_TOKENS
            or _NUMERIC_TOKEN.match(tail)
            or _NUMBER_WITH_UNIT_TOKEN.match(tail)
        ):
            tokens = tokens[:-1]
            output.append(" ".join(tokens))
            continue
        break
    return output


def unresolved_prediction_identity(normalized_surface: str) -> str:
    digest = hashlib.sha256(normalized_surface.encode("utf-8")).hexdigest()[:24]
    return f"{UNRESOLVED_PREDICTION_PREFIX}:{digest}"


def _parse_mapping(value: Any, *, index: int) -> _FrozenMapping:
    if not isinstance(value, dict):
        raise ValueError(f"Medication resolver mapping {index} must be an object")
    surface = _nonempty_surface(value.get("surface"))
    normalized = normalize_medication_surface(surface)
    declared_normalized = value.get("normalized_surface")
    if declared_normalized is not None and declared_normalized != normalized:
        raise ValueError(
            f"Medication resolver mapping {index} normalized_surface mismatch: "
            f"expected {normalized!r}, got {declared_normalized!r}"
        )
    status = value.get("status")
    if status not in ALL_RESOLUTION_STATUSES:
        raise ValueError(f"Medication resolver mapping {index} has invalid status {status!r}")

    canonical_node_id = _optional_nonempty_string(value.get("canonical_node_id"))
    evaluation_identity = _optional_nonempty_string(value.get("evaluation_identity"))
    preferred_name = _optional_nonempty_string(value.get("preferred_name"))
    evidence_ids = _string_tuple(value.get("evidence_ids", []), f"mapping {index} evidence_ids")
    alternatives = _string_tuple(value.get("alternatives", []), f"mapping {index} alternatives")
    if status in ACCEPTED_RESOLUTION_STATUSES and evaluation_identity is None:
        raise ValueError(
            f"Accepted medication resolver mapping {index} requires evaluation_identity"
        )
    if status in ACCEPTED_RESOLUTION_STATUSES and canonical_node_id is None:
        raise ValueError(
            f"Accepted medication resolver mapping {index} requires canonical_node_id"
        )

    return _FrozenMapping(
        surface=surface,
        normalized_surface=normalized,
        status=status,
        canonical_node_id=canonical_node_id,
        evaluation_identity=evaluation_identity,
        preferred_name=preferred_name,
        evidence_ids=tuple(sorted(set(evidence_ids))),
        alternatives=tuple(sorted(set(alternatives))),
    )


def _unresolved_resolution(
    *,
    surface: str,
    normalized_surface: str,
    status: str,
    canonical_node_id: str | None = None,
    preferred_name: str | None = None,
    evidence_ids: tuple[str, ...] = (),
    alternatives: tuple[str, ...] = (),
) -> MedicationResolution:
    return MedicationResolution(
        status=status,
        surface=surface,
        normalized_surface=normalized_surface,
        canonical_node_id=canonical_node_id,
        evaluation_identity=unresolved_prediction_identity(normalized_surface),
        preferred_name=preferred_name,
        evidence_ids=evidence_ids,
        alternatives=alternatives,
    )


def _nonempty_surface(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Medication surface must be a nonempty string")
    return value.strip()


def _optional_nonempty_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string or null")
    return value.strip()


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{field} must be a list of nonempty strings")
    return tuple(item.strip() for item in value)
