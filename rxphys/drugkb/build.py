"""Build the frozen Medication Resolver and evidence-reviewed Drug Graph.

The Resolver and graph are deliberately separate views.  The Resolver maps
free-text aliases and dataset medication concepts to one canonical Drug node
per ingredient/ingredient-set evaluation identity.  Salt, dose-form, product,
and brand concepts remain provenance instead of creating duplicate Drug
nodes.  The graph contains only Drug and Ingredient nodes; ATC/RxClass and
external-label metadata are node properties.  GPT-extracted relation
candidates never enter the formal graph unless a frozen review explicitly
accepts them.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Sequence, Any, Iterable

from rxphys.contract.resolver import (
    ACCEPTED_RESOLUTION_STATUSES,
    ALL_RESOLUTION_STATUSES,
    MEDICATION_NORMALIZATION_POLICY,
    MEDICATION_RESOLVER_SCHEMA,
    normalize_medication_surface,
)

from rxphys.io.artifacts import (
    artifact_name_metadata,
    file_sha256,
    iter_jsonl,
    semantic_sha256,
    write_json_atomic,
    write_jsonl_atomic,
)


from rxphys.paths import (
    DRUG_ALIAS_REVIEWS_PATH,
    DRUG_IDENTITY_REVIEWS_PATH,
    DRUG_KNOWLEDGE_BASE_DIR,
    DRUG_RELATION_REVIEWS_PATH,
    FROZEN_DRUG_SEED_INVENTORY_PATH,
    PROJECT_ROOT,
)
DEFAULT_SEED_INVENTORY = FROZEN_DRUG_SEED_INVENTORY_PATH
DEFAULT_IDENTITY_REVIEWS = DRUG_IDENTITY_REVIEWS_PATH
DEFAULT_ALIAS_REVIEW_PATHS = (
    DRUG_ALIAS_REVIEWS_PATH,
    DRUG_ALIAS_REVIEWS_PATH.with_name("drug_alias_reviews.rxnorm.jsonl"),
)
DEFAULT_ALIAS_REVIEWS = (
    DRUG_ALIAS_REVIEWS_PATH
)
DEFAULT_RELATION_REVIEWS = (
    DRUG_RELATION_REVIEWS_PATH
)
DEFAULT_OUTPUT_DIR = DRUG_KNOWLEDGE_BASE_DIR

SEED_INVENTORY_SCHEMA = "rxphys_drug_seed_inventory_1.0"
ALIAS_REVIEW_SCHEMA = "rxphys_drug_alias_review_1.0"
RELATION_DOCUMENT_SCHEMA = "rxphys_drug_relation_document_3.0"
RELATION_CANDIDATE_SCHEMA = "rxphys_drug_relation_candidate_3.0"
RELATION_REVIEW_SCHEMA = "rxphys_drug_relation_review_1.0"
RELATION_REVIEW_SET_SCHEMA = "rxphys_drug_relation_review_set_1.0"
DRUG_NODE_SCHEMA = "rxphys_drug_node_1.0"
DRUG_EDGE_SCHEMA = "rxphys_drug_edge_1.0"
DRUG_EVIDENCE_SCHEMA = "rxphys_drug_evidence_1.0"
DATASET_IDENTITY_SCHEMA = "rxphys_dataset_drug_identity_1.0"
RESOLUTION_CANDIDATE_SCHEMA = "rxphys_drug_resolution_candidate_1.0"
MANIFEST_SCHEMA = "rxphys_drug_knowledge_base_manifest_1.0"

DEFAULT_RESOLVER_VERSION = "drug_resolver_3.0.0"
DEFAULT_GRAPH_VERSION = "drug_graph_2.0.0"

NODE_TYPES = frozenset({"Drug", "Ingredient"})
EDGE_TYPES = frozenset(
    {"HAS_INGREDIENT", "INTERACTS_WITH", "THERAPEUTIC_ALTERNATIVE_TO"}
)
FORMAL_RELATION_TYPES = frozenset(
    {"INTERACTS_WITH", "THERAPEUTIC_ALTERNATIVE_TO"}
)
def _stable_id(prefix: str, value: Any, *, length: int = 24) -> str:
    return f"{prefix}:{semantic_sha256(value)[:length]}"


def _sorted_strings(value: Any, *, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{field} must be a list of nonempty strings")
    return sorted({item.strip() for item in value})


def _atc(value: Any, *, field: str) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    result = {
        level: _sorted_strings(value.get(level, []), field=f"{field}.{level}")
        for level in ("level1", "level2", "level3", "level4")
    }
    expected = {
        "level1": sorted({code[:1] for code in result["level4"]}),
        "level2": sorted({code[:3] for code in result["level4"]}),
        "level3": sorted({code[:4] for code in result["level4"]}),
        "level4": result["level4"],
    }
    if result != expected:
        raise ValueError(f"{field} has inconsistent ATC hierarchy")
    return result


def _empty_atc() -> dict[str, list[str]]:
    return {level: [] for level in ("level1", "level2", "level3", "level4")}


def _merge_atc(target: dict[str, set[str]], source: dict[str, list[str]]) -> None:
    for level in target:
        target[level].update(source[level])


def _finalize_atc(source: dict[str, set[str]]) -> dict[str, list[str]]:
    return {level: sorted(values) for level, values in source.items()}


def ingredient_node_id(rxcui: str) -> str:
    value = str(rxcui).strip()
    if not value:
        raise ValueError("Ingredient RXCUI must be nonempty")
    return f"INGREDIENT:{value}"


def ingredient_evaluation_identity(ingredient_rxcuis: Iterable[str]) -> str:
    values = sorted({str(value).strip() for value in ingredient_rxcuis if str(value).strip()})
    if not values:
        raise ValueError("Evaluation identity requires at least one ingredient")
    if len(values) == 1:
        return f"RXING:{values[0]}"
    return _stable_id("RXINGSET", values)


def local_evaluation_identity(surface: str) -> str:
    return _stable_id("LOCAL", normalize_medication_surface(surface))


def drug_node_id(evaluation_identity: str) -> str:
    """Return the canonical Drug ID for one pharmacologic identity.

    Dataset concepts, salt/form/product RxCUIs, and aliases are provenance for
    this identity.  They must not split one base ingredient (or one stable
    ingredient set) into multiple formal Drug nodes.
    """

    value = str(evaluation_identity).strip()
    if not value:
        raise ValueError("Canonical Drug ID requires an evaluation identity")
    return _stable_id("DRUG", {"evaluation_identity": value})


def canonical_drug_preferred_name(
    ingredient_rxcuis: Iterable[str], ingredient_names: dict[str, str]
) -> str:
    values = sorted(
        {str(value).strip() for value in ingredient_rxcuis if str(value).strip()}
    )
    if not values:
        raise ValueError("Canonical Drug preferred name requires an ingredient")
    missing = [value for value in values if value not in ingredient_names]
    if missing:
        raise ValueError(f"Missing ingredient name for accepted RXCUI {missing[0]}")
    return " / ".join(ingredient_names[value] for value in values)


def _edge_id(
    subject_id: str,
    predicate: str,
    object_id: str,
    context: dict[str, Any] | None = None,
) -> str:
    left, right = subject_id, object_id
    if predicate == "INTERACTS_WITH" and right < left:
        left, right = right, left
    return _stable_id(
        "EDGE",
        {
            "subject_id": left,
            "predicate": predicate,
            "object_id": right,
            "context": context or {},
        },
    )


def _evidence(
    *,
    evidence_type: str,
    provider: str,
    source_document_id: str,
    source_version: str,
    source_content: Any,
    extraction_method: str,
    review_status: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    body = {
        "evidence_type": evidence_type,
        "provider": provider,
        "source_document_id": source_document_id,
        "source_version": source_version,
        "source_content_sha256": semantic_sha256(source_content),
        "extraction_method": extraction_method,
        "review_status": review_status,
        "details": details,
    }
    return {
        "schema_version": DRUG_EVIDENCE_SCHEMA,
        "evidence_id": _stable_id("EVID", body),
        **body,
    }


def _load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


IDENTITY_REVIEW_SCHEMA = "rxphys_drug_identity_review_1.0"


def _load_identity_reviews(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Reviewed promotions of candidate-only dataset concepts to RxNorm identities.

    A row accepts one dataset concept's RxNorm ingredient mapping after a human
    checked the evidence.  The ingredient set must be drawn from the seed's
    ``candidate_ingredient_rxcuis`` so the promotion is auditable against the
    frozen RxNav snapshot; nothing is ever promoted automatically.
    """

    if path is None:
        return {}
    artifact = Path(path)
    if not artifact.is_file():
        return {}
    output: dict[str, dict[str, Any]] = {}
    for line_number, row in iter_jsonl(artifact):
        if row.get("schema_version") != IDENTITY_REVIEW_SCHEMA:
            raise ValueError(f"Unsupported identity review at line {line_number}")
        if row.get("decision") != "accepted":
            continue
        concept = row.get("dataset_concept_id")
        if not isinstance(concept, str) or not concept.strip():
            raise ValueError(f"Identity review {line_number} requires dataset_concept_id")
        ingredients = _sorted_strings(
            row.get("ingredient_rxcuis"),
            field=f"identity review {line_number} ingredient_rxcuis",
        )
        if not ingredients:
            raise ValueError(f"Identity review {line_number} requires ingredient_rxcuis")
        for field in ("reviewer_id", "reviewed_at_utc", "rationale"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Identity review {line_number} requires nonempty {field}")
        urls = _sorted_strings(
            row.get("source_urls", []), field=f"identity review {line_number} source_urls"
        )
        if not urls:
            raise ValueError(f"Identity review {line_number} requires source_urls")
        if concept in output:
            raise ValueError(f"Duplicate identity review for {concept}")
        output[concept] = {**row, "ingredient_rxcuis": ingredients, "source_urls": urls}
    return output


def _load_alias_reviews(path: str | Path | Sequence[str | Path] | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    if isinstance(path, (list, tuple)):
        output: list[dict[str, Any]] = []
        for item in path:
            output.extend(_load_alias_reviews(item))
        return output
    artifact = Path(path)
    if not artifact.is_file():
        return []
    output = []
    for line_number, row in iter_jsonl(artifact):
        if row.get("schema_version") != ALIAS_REVIEW_SCHEMA:
            raise ValueError(f"Unsupported alias review at line {line_number}")
        surface = row.get("surface")
        preferred_name = row.get("preferred_name")
        if not isinstance(surface, str) or not surface.strip():
            raise ValueError(f"Alias review {line_number} requires surface")
        if not isinstance(preferred_name, str) or not preferred_name.strip():
            raise ValueError(f"Alias review {line_number} requires preferred_name")
        ingredients = _sorted_strings(
            row.get("ingredient_rxcuis"),
            field=f"alias review {line_number} ingredient_rxcuis",
        )
        if not ingredients:
            raise ValueError(f"Alias review {line_number} requires ingredients")
        status = row.get("resolution_status")
        if status not in ACCEPTED_RESOLUTION_STATUSES:
            raise ValueError(f"Alias review {line_number} is not accepted")
        for field in ("reviewer_id", "reviewed_at_utc", "rationale"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(
                    f"Alias review {line_number} requires nonempty {field}"
                )
        output.append(
            {
                **row,
                "surface": surface.strip(),
                "preferred_name": preferred_name.strip(),
                "ingredient_rxcuis": ingredients,
                "rxnorm_concept_rxcuis": _sorted_strings(
                    row.get("rxnorm_concept_rxcuis", []),
                    field=f"alias review {line_number} rxnorm_concept_rxcuis",
                ),
                "source_urls": _sorted_strings(
                    row.get("source_urls", []),
                    field=f"alias review {line_number} source_urls",
                ),
            }
        )
    return sorted(output, key=lambda row: normalize_medication_surface(row["surface"]))


def _load_relation_documents(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    artifact = Path(path)
    if not artifact.is_file():
        return []
    rows = []
    for line_number, row in iter_jsonl(artifact):
        if row.get("schema_version") != RELATION_DOCUMENT_SCHEMA:
            raise ValueError(f"Unsupported relation document at line {line_number}")
        document_id = row.get("document_id")
        dataset_ids = _sorted_strings(
            row.get("subject_dataset_concept_ids", []),
            field=f"document {line_number} subject_dataset_concept_ids",
        )
        if not isinstance(document_id, str) or not document_id or not dataset_ids:
            raise ValueError(f"Relation document {line_number} is incomplete")
        target_identity = row.get("target_evaluation_identity")
        target_ingredients = _sorted_strings(
            row.get("target_ingredient_rxcuis", []),
            field=f"document {line_number} target_ingredient_rxcuis",
        )
        label_ingredients = _sorted_strings(
            row.get("label_ingredient_rxcuis", []),
            field=f"document {line_number} label_ingredient_rxcuis",
        )
        supporting_sources = row.get("supporting_source_documents")
        evidence_units = row.get("evidence_units")
        bundle = row.get("bundle")
        sections = row.get("sections")
        target_aliases = _sorted_strings(
            row.get("target_aliases", []),
            field=f"document {line_number} target_aliases",
        )
        surface_map = row.get("label_surface_ingredient_map")
        if (
            not isinstance(target_identity, str)
            or not target_identity
            or not target_ingredients
            or target_ingredients != label_ingredients
            or row.get("ingredient_match_type") != "exact_ingredient_set"
            or not target_aliases
            or not isinstance(surface_map, list)
            or not isinstance(supporting_sources, list)
            or not supporting_sources
            or not isinstance(evidence_units, list)
            or not evidence_units
            or not isinstance(bundle, dict)
            or bundle.get("scope") != "canonical_identity_relation_evidence"
            or not isinstance(sections, dict)
        ):
            raise ValueError(
                f"Relation document {line_number} has no exact target identity"
            )
        expected_content_hash = relation_document_content_sha256(row)
        if row.get("content_sha256") != expected_content_hash:
            raise ValueError(
                f"Relation document {line_number} content hash mismatch"
            )
        target_ingredient_set = set(target_ingredients)
        for mapping_index, mapping in enumerate(surface_map):
            if not isinstance(mapping, dict):
                raise ValueError(
                    f"Relation document {line_number} surface map "
                    f"{mapping_index} is invalid"
                )
            surface = mapping.get("surface")
            normalized_surface = mapping.get("normalized_surface")
            mapped_ingredients = _sorted_strings(
                mapping.get("ingredient_rxcuis", []),
                field=(
                    f"document {line_number} surface map {mapping_index} "
                    "ingredient_rxcuis"
                ),
            )
            if (
                not isinstance(surface, str)
                or not surface.strip()
                or not isinstance(normalized_surface, str)
                or not normalized_surface.strip()
                or not mapped_ingredients
                or not set(mapped_ingredients) <= target_ingredient_set
            ):
                raise ValueError(
                    f"Relation document {line_number} surface map "
                    f"{mapping_index} is not target-bound"
                )
        source_document_ids = {
            str(source.get("document_id"))
            for source in supporting_sources
            if isinstance(source, dict) and source.get("document_id")
        }
        if len(source_document_ids) != len(supporting_sources):
            raise ValueError(
                f"Relation document {line_number} has invalid source provenance"
            )
        evidence_unit_ids: list[str] = []
        for unit_index, unit in enumerate(evidence_units):
            if not isinstance(unit, dict):
                raise ValueError(
                    f"Relation document {line_number} evidence unit "
                    f"{unit_index} is invalid"
                )
            unit_id = unit.get("evidence_unit_id")
            section = unit.get("section")
            text = unit.get("text")
            unit_sources = unit.get("supporting_source_document_ids")
            if (
                not isinstance(unit_id, str)
                or not unit_id
                or unit_id in evidence_unit_ids
                or unit.get("target_evaluation_identity") != target_identity
                or not isinstance(section, str)
                or not isinstance(text, str)
                or not text
                or not isinstance(sections.get(section), list)
                or text not in sections[section]
                or not isinstance(unit_sources, list)
                or not unit_sources
                or not set(unit_sources) <= source_document_ids
            ):
                raise ValueError(
                    f"Relation document {line_number} evidence unit "
                    f"{unit_index} is not source-bound"
                )
            evidence_unit_ids.append(unit_id)
        if bundle.get("evidence_unit_ids") != evidence_unit_ids:
            raise ValueError(
                f"Relation document {line_number} bundle/unit index mismatch"
            )
        rows.append(
            {
                **row,
                "subject_dataset_concept_ids": dataset_ids,
                "target_aliases": target_aliases,
            }
        )
    return sorted(rows, key=lambda row: row["document_id"])


def relation_document_content_sha256(row: dict[str, Any]) -> str:
    """Hash the complete target-bound relation evidence payload.

    Metadata and supporting SPL provenance are part of the contract so a
    checkpoint cannot be reused after label identity, version collapse, or
    evidence deduplication changes.
    """

    return semantic_sha256(
        {key: value for key, value in row.items() if key != "content_sha256"}
    )


def _load_relation_candidates(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    artifact = Path(path)
    if not artifact.is_file():
        return []
    rows = []
    seen: set[str] = set()
    for line_number, row in iter_jsonl(artifact):
        if row.get("schema_version") != RELATION_CANDIDATE_SCHEMA:
            raise ValueError(f"Unsupported relation candidate at line {line_number}")
        claim_id = row.get("claim_id")
        predicate = row.get("predicate")
        if not isinstance(claim_id, str) or not claim_id or claim_id in seen:
            raise ValueError(f"Invalid or duplicate relation claim at line {line_number}")
        if predicate not in FORMAL_RELATION_TYPES:
            raise ValueError(f"Unsupported relation predicate at line {line_number}")
        if row.get("relation_assertion") not in {"present", "absent", "uncertain"}:
            raise ValueError(
                f"Unsupported relation assertion at line {line_number}"
            )
        if not isinstance(row.get("source_evidence_unit_id"), str) or not row[
            "source_evidence_unit_id"
        ]:
            raise ValueError(
                f"Relation candidate at line {line_number} has no evidence unit"
            )
        seen.add(claim_id)
        rows.append(row)
    return sorted(rows, key=lambda row: row["claim_id"])


def _load_relation_reviews(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    artifact = Path(path)
    if not artifact.is_file():
        return []
    payload = _load_json(artifact)
    if payload.get("schema_version") != RELATION_REVIEW_SET_SCHEMA:
        raise ValueError("Unsupported relation review-set schema")
    values = payload.get("reviews")
    if not isinstance(values, list):
        raise ValueError("Relation review set requires reviews")
    rows = []
    seen: set[str] = set()
    for index, row in enumerate(values):
        if not isinstance(row, dict) or row.get("schema_version") != RELATION_REVIEW_SCHEMA:
            raise ValueError(f"Unsupported relation review at index {index}")
        claim_id = row.get("claim_id")
        decision = row.get("decision")
        if not isinstance(claim_id, str) or not claim_id or claim_id in seen:
            raise ValueError(f"Invalid or duplicate relation review at index {index}")
        if decision not in {"accepted", "rejected", "abstain"}:
            raise ValueError(f"Invalid relation review decision at index {index}")
        for field in ("reviewer_id", "reviewed_at_utc", "rationale"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(
                    f"Relation review {index} requires nonempty {field}"
                )
        seen.add(claim_id)
        rows.append(row)
    return sorted(rows, key=lambda row: row["claim_id"])


def _add_mapping(
    mappings: dict[str, dict[str, Any]],
    *,
    surface: str,
    status: str,
    canonical_node_id: str,
    evaluation_identity: str,
    preferred_name: str,
    evidence_id: str,
) -> None:
    normalized = normalize_medication_surface(surface)
    proposed = {
        "surface": surface,
        "normalized_surface": normalized,
        "status": status,
        "canonical_node_id": canonical_node_id,
        "evaluation_identity": evaluation_identity,
        "preferred_name": preferred_name,
        "evidence_ids": [evidence_id],
        "alternatives": [],
    }
    previous = mappings.get(normalized)
    if previous is None:
        mappings[normalized] = proposed
        return
    if (
        previous.get("canonical_node_id") == canonical_node_id
        and previous.get("evaluation_identity") == evaluation_identity
    ):
        previous["evidence_ids"] = sorted(
            set(previous["evidence_ids"]) | {evidence_id}
        )
        return
    alternatives = sorted(
        {
            value
            for value in (
                previous.get("canonical_node_id"),
                canonical_node_id,
                *previous.get("alternatives", []),
            )
            if isinstance(value, str) and value
        }
    )
    mappings[normalized] = {
        "surface": min(str(previous["surface"]), surface),
        "normalized_surface": normalized,
        "status": "ambiguous_multiple_concepts",
        "canonical_node_id": None,
        "evaluation_identity": None,
        "preferred_name": None,
        "evidence_ids": sorted(set(previous["evidence_ids"]) | {evidence_id}),
        "alternatives": alternatives,
    }


def build_drug_knowledge_base(
    seed_inventory_path: str | Path,
    *,
    alias_reviews_path: str | Path | None = None,
    identity_reviews_path: str | Path | None = None,
    relation_documents_path: str | Path | None = None,
    relation_candidates_path: str | Path | None = None,
    relation_reviews_path: str | Path | None = None,
    resolver_version: str = DEFAULT_RESOLVER_VERSION,
    graph_version: str = DEFAULT_GRAPH_VERSION,
) -> dict[str, Any]:
    seed_path = Path(seed_inventory_path).expanduser().resolve()
    seed = _load_json(seed_path)
    if seed.get("schema_version") != SEED_INVENTORY_SCHEMA:
        raise ValueError(f"Expected {SEED_INVENTORY_SCHEMA}")
    drugs = seed.get("drugs")
    ingredients = seed.get("ingredients")
    if not isinstance(drugs, list) or not drugs:
        raise ValueError("Drug seed inventory has no drugs")
    if not isinstance(ingredients, list):
        raise ValueError("Drug seed inventory has no ingredient catalog")
    expected_seed_hash = seed.get("semantic_content_sha256")
    seed_content = {
        "construction_policy": seed.get("construction_policy"),
        "ingredients": ingredients,
        "drugs": drugs,
    }
    amended_ingredients = seed.get("amended_ingredients") or []
    if amended_ingredients:
        # Targeted snapshot amendments (rxphys.drugkb.amend) add ingredients the
        # original online run never fetched, with their own RxClass ATC rows.
        seed_content["amended_ingredients"] = amended_ingredients
    actual_seed_hash = semantic_sha256(seed_content)
    if expected_seed_hash != actual_seed_hash:
        raise ValueError("Drug seed inventory semantic hash mismatch")

    ingredient_names: dict[str, str] = {}
    for index, row in enumerate(ingredients):
        if not isinstance(row, dict):
            raise ValueError(f"Ingredient row {index} must be an object")
        rxcui = str(row.get("rxcui") or "").strip()
        name = str(row.get("preferred_name") or "").strip()
        if not rxcui or not name or rxcui in ingredient_names:
            raise ValueError(f"Invalid or duplicate ingredient row {index}")
        if name == rxcui or name.isdigit():
            raise ValueError(
                f"Ingredient row {index} names RXCUI {rxcui} by its number; build the "
                "knowledge base from the frozen snapshot seed "
                "(drug_knowledge_snapshots/<id>/source/drug_seed_inventory.json), not the "
                "raw data_process seed"
            )
        ingredient_names[rxcui] = name
    # Ingredients the exact-mapped seed already accepted for some dataset concept.
    # An identity review may point at one of these even when the frozen candidate
    # search for its own concept missed (e.g. "Morphine Infusion - Comfort Care"
    # whose RxNav candidates were antacids): the ingredient is still backed by
    # the frozen snapshot through the concept that accepted it.
    seed_accepted_ingredient_rxcuis = frozenset(ingredient_names)
    amended_atc: dict[str, dict[str, list[str]]] = {}
    for row in amended_ingredients:
        rxcui = str(row.get("rxcui") or "").strip()
        if rxcui not in ingredient_names:
            raise ValueError(f"amended ingredient {rxcui} missing from the seed ingredient catalog")
        amended_atc[rxcui] = _atc(row.get("atc", _empty_atc()), field=f"amended ingredient {rxcui}.atc")
    identity_reviews = _load_identity_reviews(identity_reviews_path)
    # Ingredients another accepted review took from *its own* frozen candidate
    # set are likewise snapshot-backed (e.g. bupivacaine accepted for
    # "Bupivacaine 0.1%" may then be reused by "Bupivacaine 0.1%|Hydromorphone").
    seed_drugs_by_concept = {
        str(row.get("dataset_concept_id")): row for row in seed.get("drugs", []) if isinstance(row, dict)
    }
    review_backed_ingredient_rxcuis: set[str] = set()
    for review in identity_reviews.values():
        seed_row = seed_drugs_by_concept.get(review["dataset_concept_id"]) or {}
        own_candidates = {
            str(v) for v in ((seed_row.get("rxnorm") or {}).get("candidate_ingredient_rxcuis") or [])
        }
        review_backed_ingredient_rxcuis.update(
            rxcui for rxcui in review["ingredient_rxcuis"] if rxcui in own_candidates
        )
    for review in identity_reviews.values():
        # Reviewed promotions may introduce ingredients the exact-mapped seed
        # never named; the reviewer supplies the RxNorm preferred name.
        names = review.get("ingredient_names") or {}
        if not isinstance(names, dict):
            raise ValueError(
                f"identity review {review['dataset_concept_id']} ingredient_names must be an object"
            )
        for rxcui in review["ingredient_rxcuis"]:
            if rxcui in ingredient_names:
                continue
            name = str(names.get(rxcui) or "").strip()
            if not name:
                raise ValueError(
                    f"identity review {review['dataset_concept_id']} must name RXCUI {rxcui} "
                    "in ingredient_names (not present in the seed ingredient list)"
                )
            ingredient_names[rxcui] = name

    nodes: dict[str, dict[str, Any]] = {}
    promoted_node_ids: set[str] = set()
    edges: dict[str, dict[str, Any]] = {}
    evidence: dict[str, dict[str, Any]] = {}
    mappings: dict[str, dict[str, Any]] = {}
    resolution_candidates: list[dict[str, Any]] = []
    dataset_identity_map: list[dict[str, Any]] = []
    dataset_to_drug: dict[str, str] = {}
    ingredient_atc: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {level: set() for level in ("level1", "level2", "level3", "level4")}
    )
    for rxcui, atc_rows in amended_atc.items():
        _merge_atc(ingredient_atc[rxcui], atc_rows)

    def add_node(row: dict[str, Any]) -> None:
        node_id = str(row["node_id"])
        previous = nodes.get(node_id)
        if previous is not None and previous != row:
            raise ValueError(f"Drug graph node collision: {node_id}")
        nodes[node_id] = row

    def add_or_merge_drug_node(row: dict[str, Any]) -> None:
        """Merge source concepts that resolve to one canonical Drug identity."""

        node_id = str(row["node_id"])
        previous = nodes.get(node_id)
        if previous is None:
            nodes[node_id] = row
            return
        invariant_fields = (
            "schema_version",
            "node_type",
            "preferred_name",
            "ingredient_node_ids",
            "evaluation_identity",
            "canonicalization_level",
        )
        for field in invariant_fields:
            if previous.get(field) != row.get(field):
                raise ValueError(
                    f"Canonical Drug merge conflict for {node_id}: {field}"
                )
        for field in (
            "aliases",
            "dataset_concept_ids",
            "rxnorm_concept_rxcuis",
            "source_rxnorm_term_types",
            "evidence_ids",
        ):
            previous[field] = sorted(
                set(previous.get(field, [])) | set(row.get(field, []))
            )
        previous["dataset_concept_id"] = (
            previous["dataset_concept_ids"][0]
            if len(previous["dataset_concept_ids"]) == 1
            else None
        )
        previous["observed_in_mimic"] = bool(
            previous.get("observed_in_mimic") or row.get("observed_in_mimic")
        )
        for field in ("atc", "candidate_atc"):
            previous[field] = {
                level: sorted(
                    set((previous.get(field) or {}).get(level, []))
                    | set((row.get(field) or {}).get(level, []))
                )
                for level in ("level1", "level2", "level3", "level4")
            }
        for field in ("document_ids", "set_ids"):
            previous["openfda"][field] = sorted(
                set(previous["openfda"].get(field, []))
                | set(row["openfda"].get(field, []))
            )
        previous["openfda"]["label_count"] = len(
            previous["openfda"]["document_ids"]
        )

    def add_edge(row: dict[str, Any]) -> None:
        edge_id = str(row["edge_id"])
        previous = edges.get(edge_id)
        if previous is None:
            edges[edge_id] = row
            return
        previous["evidence_ids"] = sorted(
            set(previous.get("evidence_ids", [])) | set(row.get("evidence_ids", []))
        )

    unknown_reviews = set(identity_reviews) - {
        str(row.get("dataset_concept_id") or "") for row in drugs if isinstance(row, dict)
    }
    if unknown_reviews:
        raise ValueError(f"Identity reviews name unknown dataset concepts: {sorted(unknown_reviews)[:5]}")
    for index, row in enumerate(drugs):
        if not isinstance(row, dict):
            raise ValueError(f"Drug row {index} must be an object")
        dataset_concept_id = str(row.get("dataset_concept_id") or "").strip()
        preferred_name = str(row.get("preferred_name") or "").strip()
        aliases = _sorted_strings(row.get("aliases"), field=f"drug {index} aliases")
        if not dataset_concept_id or not preferred_name or not aliases:
            raise ValueError(f"Drug row {index} is incomplete")
        if dataset_concept_id in dataset_to_drug:
            raise ValueError(f"Duplicate dataset concept: {dataset_concept_id}")
        rxnorm = row.get("rxnorm")
        if not isinstance(rxnorm, dict):
            raise ValueError(f"Drug {dataset_concept_id} has no RxNorm object")
        status = rxnorm.get("resolution_status")
        concept_rxcuis = _sorted_strings(
            rxnorm.get("concept_rxcuis", []),
            field=f"drug {dataset_concept_id} concept_rxcuis",
        )
        ingredient_rxcuis = _sorted_strings(
            rxnorm.get("ingredient_rxcuis", []),
            field=f"drug {dataset_concept_id} ingredient_rxcuis",
        )
        candidate_concepts = _sorted_strings(
            rxnorm.get("candidate_concept_rxcuis", []),
            field=f"drug {dataset_concept_id} candidate_concept_rxcuis",
        )
        candidate_ingredients = _sorted_strings(
            rxnorm.get("candidate_ingredient_rxcuis", []),
            field=f"drug {dataset_concept_id} candidate_ingredient_rxcuis",
        )
        concept_metadata = rxnorm.get("concepts", [])
        if not isinstance(concept_metadata, list) or any(
            not isinstance(concept, dict) for concept in concept_metadata
        ):
            raise ValueError(f"Drug {dataset_concept_id} RxNorm concepts are invalid")
        source_term_types = sorted(
            {
                str(concept.get("tty") or "").strip().upper()
                for concept in concept_metadata
                if str(concept.get("tty") or "").strip()
            }
        )
        accepted = status == "accepted_exact_or_normalized" and bool(ingredient_rxcuis)
        identity_review = identity_reviews.get(dataset_concept_id)
        promoted_by_review = False
        if not accepted and identity_review is not None:
            reviewed_ingredients = identity_review["ingredient_rxcuis"]
            allowed = (
                set(candidate_ingredients)
                | seed_accepted_ingredient_rxcuis
                | review_backed_ingredient_rxcuis
            )
            if any(rxcui not in allowed for rxcui in reviewed_ingredients):
                raise ValueError(
                    f"Identity review for {dataset_concept_id} accepts ingredients outside "
                    f"the frozen candidate set {candidate_ingredients}, the seed-accepted "
                    f"ingredient set and other reviews' candidate sets: {reviewed_ingredients}"
                )
            ingredient_rxcuis = reviewed_ingredients
            accepted = True
            promoted_by_review = True
        if accepted:
            evaluation_identity = ingredient_evaluation_identity(ingredient_rxcuis)
            resolution_status = (
                "accepted_manual_review" if promoted_by_review else "accepted_rxnorm_exact"
            )
            canonicalization_level = (
                "ingredient" if len(ingredient_rxcuis) == 1 else "ingredient_set"
            )
            canonical_preferred_name = canonical_drug_preferred_name(
                ingredient_rxcuis, ingredient_names
            )
        else:
            evaluation_identity = local_evaluation_identity(preferred_name)
            resolution_status = "accepted_normalized_surface"
            canonicalization_level = "local_dataset_concept"
            canonical_preferred_name = preferred_name
            ingredient_rxcuis = []
        node_id = drug_node_id(evaluation_identity)
        dataset_to_drug[dataset_concept_id] = node_id
        if promoted_by_review:
            promoted_node_ids.add(node_id)
        atc = _atc(row.get("atc", _empty_atc()), field=f"drug {dataset_concept_id}.atc")
        candidate_atc = _atc(
            row.get("candidate_atc", _empty_atc()),
            field=f"drug {dataset_concept_id}.candidate_atc",
        )
        if promoted_by_review:
            # The candidate ATC set was gathered from every candidate concept; it is
            # only trustworthy as the node's ATC when the review accepted the whole
            # candidate ingredient set.  Otherwise the ingredient node's own RxClass
            # ATC (merged below via ingredient_atc) remains the source of truth.
            if sorted(ingredient_rxcuis) == sorted(candidate_ingredients):
                atc = candidate_atc
            candidate_atc = _empty_atc()
        seed_evidence = _evidence(
            evidence_type=(
                "reviewed_dataset_identity" if promoted_by_review else "mimic_rxnorm_identity"
            ),
            provider=(
                "RxPhysEval blinded identity review over the frozen seed inventory"
                if promoted_by_review
                else "MIMIC-IV / RxNorm / RxClass frozen seed inventory"
            ),
            source_document_id=dataset_concept_id,
            source_version=SEED_INVENTORY_SCHEMA,
            source_content={"seed": row, "identity_review": identity_review}
            if promoted_by_review
            else row,
            extraction_method=(
                "reviewed_candidate_rxnorm_to_ingredient"
                if promoted_by_review
                else "exact_or_normalized_rxnorm_to_ingredient"
                if accepted
                else "stable_local_dataset_identity"
            ),
            review_status=(
                "reviewed_accepted" if promoted_by_review else "automatic_policy_accepted"
            ),
            details={
                "dataset_concept_id": dataset_concept_id,
                "candidate_rxnorm_not_used": not accepted,
                "promoted_by_identity_review": promoted_by_review,
                **(
                    {
                        "reviewer_id": identity_review["reviewer_id"],
                        "reviewed_at_utc": identity_review["reviewed_at_utc"],
                        "rationale": identity_review["rationale"],
                        "source_urls": identity_review["source_urls"],
                    }
                    if promoted_by_review
                    else {}
                ),
            },
        )
        evidence[seed_evidence["evidence_id"]] = seed_evidence
        ingredient_ids = [ingredient_node_id(value) for value in ingredient_rxcuis]
        canonical_aliases = sorted(set(aliases) | {canonical_preferred_name})
        add_or_merge_drug_node(
            {
                "schema_version": DRUG_NODE_SCHEMA,
                "node_id": node_id,
                "node_type": "Drug",
                "preferred_name": canonical_preferred_name,
                "aliases": canonical_aliases,
                "dataset_concept_id": dataset_concept_id,
                "dataset_concept_ids": [dataset_concept_id],
                "observed_in_mimic": bool(row.get("observed_in_mimic", True)),
                "rxnorm_concept_rxcuis": concept_rxcuis,
                "source_rxnorm_term_types": source_term_types,
                "ingredient_node_ids": ingredient_ids,
                "evaluation_identity": evaluation_identity,
                "canonicalization_level": canonicalization_level,
                "atc": atc,
                "candidate_atc": candidate_atc,
                "openfda": {
                    "document_ids": [],
                    "set_ids": [],
                    "label_count": 0,
                },
                "evidence_ids": [seed_evidence["evidence_id"]],
            }
        )
        for rxcui, ingredient_id in zip(ingredient_rxcuis, ingredient_ids):
            if rxcui not in ingredient_names:
                raise ValueError(f"Missing ingredient name for accepted RXCUI {rxcui}")
            _merge_atc(ingredient_atc[rxcui], atc)
            edge = {
                "schema_version": DRUG_EDGE_SCHEMA,
                "edge_id": _edge_id(node_id, "HAS_INGREDIENT", ingredient_id),
                "subject_id": node_id,
                "predicate": "HAS_INGREDIENT",
                "object_id": ingredient_id,
                "directionality": "directed",
                "context": {},
                "severity": None,
                "mechanism": None,
                "clinical_effect": None,
                "management": None,
                "evidence_ids": [seed_evidence["evidence_id"]],
                "review_status": "structured_explicit",
            }
            add_edge(edge)
        for alias in canonical_aliases:
            _add_mapping(
                mappings,
                surface=alias,
                status=resolution_status,
                canonical_node_id=node_id,
                evaluation_identity=evaluation_identity,
                preferred_name=canonical_preferred_name,
                evidence_id=seed_evidence["evidence_id"],
            )
        if not accepted:
            resolution_candidates.append(
                {
                    "schema_version": RESOLUTION_CANDIDATE_SCHEMA,
                    "candidate_id": _stable_id("RESOLUTION", dataset_concept_id),
                    "dataset_concept_id": dataset_concept_id,
                    "drug_node_id": node_id,
                    "surfaces": aliases,
                    "current_evaluation_identity": evaluation_identity,
                    "candidate_rxnorm_concept_rxcuis": candidate_concepts,
                    "candidate_ingredient_rxcuis": candidate_ingredients,
                    "candidate_atc": candidate_atc,
                    "accepted_for_rxnorm_identity": False,
                    "requires_blind_review": True,
                }
            )
        dataset_identity_map.append(
            {
                "schema_version": DATASET_IDENTITY_SCHEMA,
                "dataset_concept_id": dataset_concept_id,
                "drug_node_id": node_id,
                "evaluation_identity": evaluation_identity,
                "preferred_name": preferred_name,
                "canonical_preferred_name": canonical_preferred_name,
                "canonicalization_level": canonicalization_level,
                "rxnorm_concept_rxcuis": concept_rxcuis,
                "rxnorm_term_types": source_term_types,
                "ingredient_rxcuis": ingredient_rxcuis,
                "evidence_ids": [seed_evidence["evidence_id"]],
            }
        )

    # Reviewed promotions whose accepted ingredient set differs from the frozen
    # candidate set carry no ATC of their own; derive it from the RxClass ATC
    # already attached to those ingredients by exact-mapped concepts so that
    # ATC-level partial credit applies to them like any other identity.
    for node_id in sorted(promoted_node_ids):
        node = nodes[node_id]
        if any(node["atc"][level] for level in node["atc"]):
            continue
        derived: dict[str, set[str]] = {level: set() for level in _empty_atc()}
        for ingredient_id in node["ingredient_node_ids"]:
            rxcui = ingredient_id.split(":", 1)[-1]
            if rxcui in ingredient_atc:
                _merge_atc(derived, _finalize_atc(ingredient_atc[rxcui]))
        node["atc"] = _finalize_atc(derived)

    for rxcui, preferred_name in ingredient_names.items():
        node_id = ingredient_node_id(rxcui)
        if node_id not in {edge["object_id"] for edge in edges.values()}:
            continue
        linked_evidence = sorted(
            {
                evidence_id
                for edge in edges.values()
                if edge["predicate"] == "HAS_INGREDIENT" and edge["object_id"] == node_id
                for evidence_id in edge["evidence_ids"]
            }
        )
        add_node(
            {
                "schema_version": DRUG_NODE_SCHEMA,
                "node_id": node_id,
                "node_type": "Ingredient",
                "preferred_name": preferred_name,
                "aliases": [],
                "rxcui": rxcui,
                "atc": _finalize_atc(ingredient_atc[rxcui]),
                "openfda": {
                    "document_ids": [],
                    "set_ids": [],
                    "label_count": 0,
                },
                "evidence_ids": linked_evidence,
            }
        )

    alias_reviews = _load_alias_reviews(alias_reviews_path)
    for review in alias_reviews:
        identity = ingredient_evaluation_identity(review["ingredient_rxcuis"])
        node_id = drug_node_id(identity)
        canonicalization_level = (
            "ingredient"
            if len(review["ingredient_rxcuis"]) == 1
            else "ingredient_set"
        )
        canonical_preferred_name = " / ".join(
            ingredient_names.get(rxcui, review["preferred_name"])
            for rxcui in review["ingredient_rxcuis"]
        )
        review_evidence = _evidence(
            evidence_type="reviewed_drug_alias",
            provider="RxPhysEval blinded alias review",
            source_document_id=f"REVIEW:{review['reviewer_id']}",
            source_version=ALIAS_REVIEW_SCHEMA,
            source_content=review,
            extraction_method="structured_rxnorm_evidence_review",
            review_status="reviewed_accepted",
            details={
                "surface": review["surface"],
                "reviewed_at_utc": review["reviewed_at_utc"],
                "rationale": review["rationale"],
                "source_urls": review["source_urls"],
            },
        )
        evidence[review_evidence["evidence_id"]] = review_evidence
        ingredient_ids = [ingredient_node_id(value) for value in review["ingredient_rxcuis"]]
        add_or_merge_drug_node(
            {
                "schema_version": DRUG_NODE_SCHEMA,
                "node_id": node_id,
                "node_type": "Drug",
                "preferred_name": canonical_preferred_name,
                "aliases": sorted(
                    {review["surface"], review["preferred_name"], canonical_preferred_name}
                ),
                "dataset_concept_id": None,
                "dataset_concept_ids": [],
                "observed_in_mimic": False,
                "rxnorm_concept_rxcuis": review["rxnorm_concept_rxcuis"],
                "source_rxnorm_term_types": [],
                "ingredient_node_ids": ingredient_ids,
                "evaluation_identity": identity,
                "canonicalization_level": canonicalization_level,
                "atc": _empty_atc(),
                "candidate_atc": _empty_atc(),
                "openfda": {"document_ids": [], "set_ids": [], "label_count": 0},
                "evidence_ids": [review_evidence["evidence_id"]],
            }
        )
        for rxcui, ingredient_id in zip(review["ingredient_rxcuis"], ingredient_ids):
            if ingredient_id not in nodes:
                add_node(
                    {
                        "schema_version": DRUG_NODE_SCHEMA,
                        "node_id": ingredient_id,
                        "node_type": "Ingredient",
                        "preferred_name": ingredient_names.get(rxcui, review["preferred_name"]),
                        "aliases": [],
                        "rxcui": rxcui,
                        "atc": _empty_atc(),
                        "openfda": {"document_ids": [], "set_ids": [], "label_count": 0},
                        "evidence_ids": [review_evidence["evidence_id"]],
                    }
                )
            else:
                nodes[ingredient_id]["evidence_ids"] = sorted(
                    set(nodes[ingredient_id].get("evidence_ids", []))
                    | {review_evidence["evidence_id"]}
                )
            add_edge(
                {
                    "schema_version": DRUG_EDGE_SCHEMA,
                    "edge_id": _edge_id(node_id, "HAS_INGREDIENT", ingredient_id),
                    "subject_id": node_id,
                    "predicate": "HAS_INGREDIENT",
                    "object_id": ingredient_id,
                    "directionality": "directed",
                    "context": {},
                    "severity": None,
                    "mechanism": None,
                    "clinical_effect": None,
                    "management": None,
                    "evidence_ids": [review_evidence["evidence_id"]],
                    "review_status": "reviewed_accepted",
                }
            )
        _add_mapping(
            mappings,
            surface=review["surface"],
            status=review["resolution_status"],
            canonical_node_id=node_id,
            evaluation_identity=identity,
            preferred_name=canonical_preferred_name,
            evidence_id=review_evidence["evidence_id"],
        )

    relation_documents = _load_relation_documents(relation_documents_path)
    document_by_id = {row["document_id"]: row for row in relation_documents}
    for document in relation_documents:
        for dataset_id in document["subject_dataset_concept_ids"]:
            node_id = dataset_to_drug.get(dataset_id)
            if node_id is None:
                raise ValueError(f"Relation document references unknown drug {dataset_id}")
            node = nodes[node_id]
            external = node["openfda"]
            external["document_ids"].append(document["document_id"])
            set_id = document.get("set_id")
            if isinstance(set_id, str) and set_id:
                external["set_ids"].append(set_id)
    for node in nodes.values():
        openfda = node.get("openfda")
        if isinstance(openfda, dict):
            openfda["document_ids"] = sorted(set(openfda.get("document_ids", [])))
            openfda["set_ids"] = sorted(set(openfda.get("set_ids", [])))
            openfda["label_count"] = len(openfda["document_ids"])

    relation_candidates = _load_relation_candidates(relation_candidates_path)
    candidate_by_id = {row["claim_id"]: row for row in relation_candidates}
    relation_reviews = _load_relation_reviews(relation_reviews_path)
    for review in relation_reviews:
        candidate = candidate_by_id.get(review["claim_id"])
        if candidate is None:
            raise ValueError(f"Relation review has no candidate: {review['claim_id']}")
        if review["decision"] != "accepted":
            continue
        if candidate.get("candidate_status") != "ready_for_blinded_review":
            raise ValueError(
                "Accepted relation was not ready for blinded review: "
                f"{review['claim_id']}"
            )
        if candidate.get("relation_assertion") != "present":
            raise ValueError(
                "Accepted relation is not asserted present: "
                f"{review['claim_id']}"
            )
        if candidate.get("target_anchor_is_valid") is not True:
            raise ValueError(
                "Accepted relation has no verified target anchor: "
                f"{review['claim_id']}"
            )
        if candidate.get("evidence_is_verbatim") is not True:
            raise ValueError(
                f"Accepted relation has no verified verbatim evidence: {review['claim_id']}"
            )
        subject_id = candidate.get("subject_node_id")
        object_id = candidate.get("object_node_id")
        predicate = candidate.get("predicate")
        if subject_id not in nodes or object_id not in nodes:
            raise ValueError(f"Accepted relation has unknown endpoint: {review['claim_id']}")
        context = candidate.get("context") or {}
        if not isinstance(context, dict):
            raise ValueError(f"Relation context must be an object: {review['claim_id']}")
        if predicate == "THERAPEUTIC_ALTERNATIVE_TO" and not context.get("indication"):
            raise ValueError(
                "Therapeutic alternatives require an explicit indication: "
                f"{review['claim_id']}"
            )
        if predicate == "INTERACTS_WITH":
            left, right = subject_id, object_id
            if right < left:
                left, right = right, left
            subject_id, object_id = left, right
        document_id = candidate.get("source_document_id")
        source_document = document_by_id.get(document_id)
        if source_document is None:
            raise ValueError(f"Accepted relation has no source document: {review['claim_id']}")
        if (
            candidate.get("target_evaluation_identity")
            != source_document.get("target_evaluation_identity")
            or candidate.get("target_ingredient_rxcuis")
            != source_document.get("target_ingredient_rxcuis")
            or candidate.get("label_ingredient_rxcuis")
            != source_document.get("label_ingredient_rxcuis")
            or candidate.get("ingredient_match_type") != "exact_ingredient_set"
        ):
            raise ValueError(
                "Accepted relation target identity does not match evidence: "
                f"{review['claim_id']}"
            )
        if predicate == "INTERACTS_WITH":
            target_endpoints = {
                ingredient_node_id(value)
                for value in source_document["target_ingredient_rxcuis"]
            }
        else:
            target_endpoints = {
                drug_node_id(source_document["target_evaluation_identity"])
            }
        if not {subject_id, object_id} & target_endpoints:
            raise ValueError(
                "Accepted relation endpoints do not contain the target: "
                f"{review['claim_id']}"
            )
        section = candidate.get("section")
        evidence_unit_id = candidate.get("source_evidence_unit_id")
        evidence_units = {
            str(unit.get("evidence_unit_id")): unit
            for unit in source_document.get("evidence_units", [])
            if isinstance(unit, dict) and unit.get("evidence_unit_id")
        }
        evidence_unit = evidence_units.get(str(evidence_unit_id))
        evidence_text = candidate.get("evidence_text")
        if (
            evidence_unit is None
            or evidence_unit.get("section") != section
            or not isinstance(evidence_text, str)
            or not evidence_text
            or evidence_text not in str(evidence_unit.get("text") or "")
            or not set(candidate.get("supporting_source_document_ids") or [])
            <= set(evidence_unit.get("supporting_source_document_ids") or [])
        ):
            raise ValueError(
                "Accepted relation evidence is not bound to its cited evidence "
                f"unit: {review['claim_id']}"
            )
        relation_evidence = _evidence(
            evidence_type="reviewed_drug_relation",
            provider=str(source_document.get("provider") or "unknown"),
            source_document_id=str(document_id),
            source_version=str(source_document.get("source_version") or "unknown"),
            source_content={"candidate": candidate, "review": review},
            extraction_method=str(candidate.get("extraction_method") or "gpt_candidate"),
            review_status="reviewed_accepted",
            details={
                "claim_id": review["claim_id"],
                "reviewer_id": review["reviewer_id"],
                "reviewed_at_utc": review["reviewed_at_utc"],
                "rationale": review["rationale"],
                "evidence_text": candidate.get("evidence_text"),
                "section": candidate.get("section"),
                "source_evidence_unit_id": evidence_unit_id,
            },
        )
        evidence[relation_evidence["evidence_id"]] = relation_evidence
        add_edge(
            {
                "schema_version": DRUG_EDGE_SCHEMA,
                "edge_id": _edge_id(subject_id, predicate, object_id, context),
                "subject_id": subject_id,
                "predicate": predicate,
                "object_id": object_id,
                "directionality": (
                    "undirected"
                    if predicate == "INTERACTS_WITH"
                    else candidate.get("directionality") or "directed"
                ),
                "context": context,
                "severity": candidate.get("severity"),
                "mechanism": candidate.get("mechanism"),
                "clinical_effect": candidate.get("clinical_effect"),
                "management": candidate.get("management"),
                "evidence_ids": [relation_evidence["evidence_id"]],
                "review_status": "reviewed_accepted",
            }
        )

    resolver_policy = {
        "normalization_policy": MEDICATION_NORMALIZATION_POLICY,
        "evaluation_identity_level": "ingredient_or_ingredient_set_or_local_dataset_drug",
        "canonical_node_level": "canonical_drug_grouped_by_evaluation_identity",
        "rxnorm_tty_policy": {
            "IN": "ingredient_identity",
            "PIN": "base_ingredient_identity_with_source_form_preserved",
            "SCDF": "base_ingredient_identity_with_dose_form_preserved",
            "MIN": "ingredient_set_identity",
            "product_or_brand": "base_ingredient_or_ingredient_set_identity",
        },
        "approximate_policy": "candidate_only_never_accepted",
        "runtime_network_access": False,
        "surface_terms_are_graph_nodes": False,
    }
    mapping_rows = sorted(mappings.values(), key=lambda row: row["normalized_surface"])
    resolver = {
        "schema_version": MEDICATION_RESOLVER_SCHEMA,
        "resolver_version": resolver_version,
        "normalization_policy": MEDICATION_NORMALIZATION_POLICY,
        "identity_policy": resolver_policy,
        "mappings": mapping_rows,
    }
    resolver["semantic_content_sha256"] = semantic_sha256(
        {"identity_policy": resolver_policy, "mappings": mapping_rows}
    )
    result = {
        "resolver_version": resolver_version,
        "graph_version": graph_version,
        "source": {
            "path": seed_path.relative_to(PROJECT_ROOT).as_posix()
            if seed_path.is_relative_to(PROJECT_ROOT)
            else seed_path.name,
            "schema_version": SEED_INVENTORY_SCHEMA,
            "sha256": file_sha256(seed_path),
            "semantic_content_sha256": seed.get("semantic_content_sha256"),
        },
        "resolver": resolver,
        "nodes": sorted(nodes.values(), key=lambda row: row["node_id"]),
        "edges": sorted(edges.values(), key=lambda row: row["edge_id"]),
        "evidence": sorted(evidence.values(), key=lambda row: row["evidence_id"]),
        "resolution_candidates": sorted(
            resolution_candidates, key=lambda row: row["dataset_concept_id"]
        ),
        "relation_candidates": relation_candidates,
        "relation_reviews": relation_reviews,
        "dataset_identity_map": sorted(
            dataset_identity_map, key=lambda row: row["dataset_concept_id"]
        ),
        "alias_reviews": alias_reviews,
        "identity_reviews": sorted(identity_reviews.values(), key=lambda r: r["dataset_concept_id"]),
        "relation_documents": relation_documents,
    }
    validate_drug_knowledge_base(result)
    return result


def validate_drug_knowledge_base(result: dict[str, Any]) -> None:
    nodes = result["nodes"]
    edges = result["edges"]
    evidence = result["evidence"]
    node_by_id = {row["node_id"]: row for row in nodes}
    node_ids = set(node_by_id)
    evidence_ids = {row["evidence_id"] for row in evidence}
    if len(node_ids) != len(nodes):
        raise ValueError("Drug graph node IDs must be unique")
    edge_ids = {row["edge_id"] for row in edges}
    if len(edge_ids) != len(edges):
        raise ValueError("Drug graph edge IDs must be unique")
    drug_evaluation_identities: set[str] = set()
    for node in nodes:
        if node.get("schema_version") != DRUG_NODE_SCHEMA:
            raise ValueError("Unexpected drug node schema")
        if node.get("node_type") not in NODE_TYPES:
            raise ValueError(f"Forbidden drug graph node type: {node.get('node_type')}")
        if not set(node.get("evidence_ids", [])) <= evidence_ids:
            raise ValueError(f"Drug node has unknown evidence: {node['node_id']}")
        if "atc" not in node:
            raise ValueError(f"Drug node has no ATC property: {node['node_id']}")
        if node["node_type"] == "Drug":
            identity = node.get("evaluation_identity")
            if not isinstance(identity, str) or not identity:
                raise ValueError(f"Drug node has no evaluation identity: {node['node_id']}")
            if identity in drug_evaluation_identities:
                raise ValueError(f"Multiple Drug nodes share evaluation identity: {identity}")
            drug_evaluation_identities.add(identity)
            dataset_ids = node.get("dataset_concept_ids")
            if (
                not isinstance(dataset_ids, list)
                or any(not isinstance(value, str) or not value for value in dataset_ids)
                or dataset_ids != sorted(set(dataset_ids))
            ):
                raise ValueError(f"Drug node has invalid dataset concepts: {node['node_id']}")
            expected_singular = dataset_ids[0] if len(dataset_ids) == 1 else None
            if node.get("dataset_concept_id") != expected_singular:
                raise ValueError(f"Drug node has inconsistent dataset concept: {node['node_id']}")
            if node.get("canonicalization_level") not in {
                "ingredient",
                "ingredient_set",
                "local_dataset_concept",
            }:
                raise ValueError(f"Drug node has invalid canonicalization level: {node['node_id']}")
    for edge in edges:
        predicate = edge.get("predicate")
        if edge.get("schema_version") != DRUG_EDGE_SCHEMA or predicate not in EDGE_TYPES:
            raise ValueError(f"Forbidden drug graph edge predicate: {predicate}")
        if edge["subject_id"] not in node_ids or edge["object_id"] not in node_ids:
            raise ValueError(f"Drug edge has missing endpoint: {edge['edge_id']}")
        if not set(edge.get("evidence_ids", [])) <= evidence_ids:
            raise ValueError(f"Drug edge has unknown evidence: {edge['edge_id']}")
        subject = node_by_id[edge["subject_id"]]
        target = node_by_id[edge["object_id"]]
        if predicate == "HAS_INGREDIENT" and (
            subject["node_type"] != "Drug" or target["node_type"] != "Ingredient"
        ):
            raise ValueError("HAS_INGREDIENT must connect Drug to Ingredient")
        if predicate == "INTERACTS_WITH" and (
            subject["node_type"] != "Ingredient" or target["node_type"] != "Ingredient"
        ):
            raise ValueError("INTERACTS_WITH must connect Ingredient nodes")
        if predicate == "THERAPEUTIC_ALTERNATIVE_TO" and (
            subject["node_type"] != "Drug" or target["node_type"] != "Drug"
        ):
            raise ValueError("THERAPEUTIC_ALTERNATIVE_TO must connect Drug nodes")
        if predicate in FORMAL_RELATION_TYPES and edge.get("review_status") != "reviewed_accepted":
            raise ValueError("Unreviewed GPT candidate leaked into formal graph")
    resolver = result["resolver"]
    if resolver.get("schema_version") != MEDICATION_RESOLVER_SCHEMA:
        raise ValueError("Unexpected resolver schema")
    normalized = [row["normalized_surface"] for row in resolver["mappings"]]
    if normalized != sorted(normalized) or len(normalized) != len(set(normalized)):
        raise ValueError("Resolver mappings must be unique and sorted")
    for row in resolver["mappings"]:
        if row.get("status") not in ALL_RESOLUTION_STATUSES:
            raise ValueError(f"Unexpected resolver status: {row.get('status')}")
        if row.get("status") in ACCEPTED_RESOLUTION_STATUSES:
            if row.get("canonical_node_id") not in node_ids:
                raise ValueError("Resolver target is not a Drug node")
            target = node_by_id[row["canonical_node_id"]]
            if target["node_type"] != "Drug":
                raise ValueError("Resolver may target Drug nodes only")


def write_drug_knowledge_base(
    result: dict[str, Any],
    output_dir: str | Path,
    *,
    overwrite: bool,
) -> Path:
    output = Path(output_dir).expanduser().resolve()
    filenames = {
        "resolver": "medication_resolver.json",
        "nodes": "drug_nodes.jsonl",
        "edges": "drug_edges.jsonl",
        "evidence": "drug_evidence.jsonl",
        "resolution_candidates": "resolution_candidates.jsonl",
        "relation_candidates": "relation_candidates.jsonl",
        "relation_reviews": "relation_reviews.jsonl",
        "dataset_identity_map": "dataset_identity_map.jsonl",
        "manifest": "manifest.json",
    }
    existing = [output / value for value in filenames.values() if (output / value).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Drug knowledge base already exists: {existing[0]}")
    output.mkdir(parents=True, exist_ok=True)
    written: dict[str, tuple[Path, int | None]] = {}
    written["resolver"] = (write_json_atomic(output / filenames["resolver"], result["resolver"]), None)
    for key in (
        "nodes",
        "edges",
        "evidence",
        "resolution_candidates",
        "relation_candidates",
        "relation_reviews",
        "dataset_identity_map",
    ):
        path, count = write_jsonl_atomic(output / filenames[key], result[key])
        written[key] = (path, count)
    node_counts = Counter(row["node_type"] for row in result["nodes"])
    edge_counts = Counter(row["predicate"] for row in result["edges"])
    mapping_counts = Counter(row["status"] for row in result["resolver"]["mappings"])
    graph_hash = semantic_sha256(
        {"nodes": result["nodes"], "edges": result["edges"], "evidence": result["evidence"]}
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "resolver_schema_version": MEDICATION_RESOLVER_SCHEMA,
        "resolver_version": result["resolver_version"],
        "resolver_semantic_content_sha256": result["resolver"]["semantic_content_sha256"],
        "graph_node_schema": DRUG_NODE_SCHEMA,
        "graph_edge_schema": DRUG_EDGE_SCHEMA,
        "graph_version": result["graph_version"],
        "graph_semantic_content_sha256": graph_hash,
        "source": result["source"],
        "graph_contract": {
            "node_types": sorted(NODE_TYPES),
            "edge_types": sorted(EDGE_TYPES),
            "canonical_drug_identity": "one_node_per_evaluation_identity",
            "dataset_surface_storage": "resolver_and_dataset_identity_map",
            "atc_storage": "node_property",
            "surface_alias_storage": "resolver_mapping_not_graph_node",
            "gpt_candidates_require_review": True,
            "therapeutic_alternative_requires_indication": True,
            "runtime_network_access": False,
        },
        "counts": {
            "resolver_mappings": len(result["resolver"]["mappings"]),
            "resolver_status": dict(sorted(mapping_counts.items())),
            "nodes": len(result["nodes"]),
            "node_type": dict(sorted(node_counts.items())),
            "edges": len(result["edges"]),
            "edge_type": dict(sorted(edge_counts.items())),
            "evidence": len(result["evidence"]),
            "resolution_candidates": len(result["resolution_candidates"]),
            "relation_candidates": len(result["relation_candidates"]),
            "relation_reviews": len(result["relation_reviews"]),
            "identity_reviews_applied": len(result.get("identity_reviews", [])),
            "dataset_identity_mappings": len(result["dataset_identity_map"]),
            "relation_documents": len(result["relation_documents"]),
        },
        "artifacts": {
            key: artifact_name_metadata(path, records=records)
            for key, (path, records) in sorted(written.items())
        },
        "builder": {
            "module": "rxphys.drugkb.build",
            "source_sha256": file_sha256(Path(__file__)),
        },
        "research_only": True,
    }
    manifest["semantic_content_sha256"] = semantic_sha256(
        {
            "resolver": manifest["resolver_semantic_content_sha256"],
            "graph": graph_hash,
            "source": result["source"],
            "contract": manifest["graph_contract"],
        }
    )
    return write_json_atomic(output / filenames["manifest"], manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-inventory", type=Path, default=DEFAULT_SEED_INVENTORY)
    parser.add_argument(
        "--alias-reviews",
        type=Path,
        action="append",
        default=None,
        help="alias review JSONL (repeatable); default: configs/drugkb/drug_alias_reviews.jsonl plus configs/drugkb/drug_alias_reviews.rxnorm.jsonl when present",
    )
    parser.add_argument(
        "--identity-reviews",
        type=Path,
        default=DEFAULT_IDENTITY_REVIEWS,
        help="Reviewed promotions of candidate-only dataset concepts to RxNorm ingredients.",
    )
    parser.add_argument("--relation-documents", type=Path)
    parser.add_argument("--relation-candidates", type=Path)
    parser.add_argument("--relation-reviews", type=Path, default=DEFAULT_RELATION_REVIEWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--resolver-version", default=DEFAULT_RESOLVER_VERSION)
    parser.add_argument("--graph-version", default=DEFAULT_GRAPH_VERSION)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = build_drug_knowledge_base(
        args.seed_inventory,
        alias_reviews_path=args.alias_reviews or DEFAULT_ALIAS_REVIEW_PATHS,
        identity_reviews_path=args.identity_reviews,
        relation_documents_path=args.relation_documents,
        relation_candidates_path=args.relation_candidates,
        relation_reviews_path=args.relation_reviews,
        resolver_version=args.resolver_version,
        graph_version=args.graph_version,
    )
    manifest_path = write_drug_knowledge_base(
        result, args.output_dir, overwrite=args.overwrite
    )
    manifest = _load_json(manifest_path)
    print(
        json.dumps(
            {
                "manifest": manifest_path.as_posix(),
                "resolver_version": manifest["resolver_version"],
                "graph_version": manifest["graph_version"],
                "counts": manifest["counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
