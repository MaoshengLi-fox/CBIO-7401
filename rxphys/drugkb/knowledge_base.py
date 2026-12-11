"""Read-only offline interface for the frozen Drug Knowledge Base."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from rxphys.contract.resolver import (
    FrozenMedicationResolver,
    MedicationResolution,
    load_frozen_medication_resolver,
)

from rxphys.drugkb.build import (
    DRUG_EDGE_SCHEMA,
    DRUG_EVIDENCE_SCHEMA,
    DRUG_NODE_SCHEMA,
    MANIFEST_SCHEMA,
)
from rxphys.io.artifacts import artifact_name_metadata, iter_jsonl


class FrozenDrugKnowledgeBase:
    """One immutable resolver and drug-relation snapshot."""

    def __init__(
        self,
        *,
        root: Path,
        manifest: dict[str, Any],
        resolver: FrozenMedicationResolver,
        nodes: dict[str, dict[str, Any]],
        edges: dict[str, dict[str, Any]],
        evidence: dict[str, dict[str, Any]],
    ) -> None:
        self.root = root
        self.manifest = deepcopy(manifest)
        self.resolver = resolver
        self.resolver_version = resolver.resolver_version
        self.resolver_sha256 = resolver.sha256
        self.graph_version = str(manifest["graph_version"])
        self.graph_semantic_sha256 = str(
            manifest["graph_semantic_content_sha256"]
        )
        self._nodes = nodes
        self._edges = edges
        self._evidence = evidence
        self._outgoing: dict[str, list[str]] = {}
        self._incoming: dict[str, list[str]] = {}
        for edge_id, edge in edges.items():
            self._outgoing.setdefault(edge["subject_id"], []).append(edge_id)
            self._incoming.setdefault(edge["object_id"], []).append(edge_id)
        for index in (self._outgoing, self._incoming):
            for node_id in index:
                index[node_id].sort()

    def resolve(self, medication_text: str) -> MedicationResolution:
        """Resolve a free-text medication to a Drug node and evaluation ID."""

        return self.resolver.resolve(medication_text)

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        node = self._nodes.get(node_id)
        return None if node is None else deepcopy(node)

    def get_drug(self, drug_or_surface: str) -> dict[str, Any] | None:
        """Return a Drug node by ID or frozen medication surface."""

        if drug_or_surface in self._nodes:
            node_id = drug_or_surface
        else:
            resolution = self.resolve(drug_or_surface)
            if not resolution.accepted or resolution.canonical_node_id is None:
                return None
            node_id = resolution.canonical_node_id
        node = self._nodes.get(node_id)
        if node is None or node.get("node_type") != "Drug":
            return None
        return deepcopy(node)

    def ingredients(self, drug_or_surface: str) -> list[dict[str, Any]]:
        drug = self.get_drug(drug_or_surface)
        if drug is None:
            return []
        rows = []
        for edge_id in self._outgoing.get(drug["node_id"], []):
            edge = self._edges[edge_id]
            if edge["predicate"] == "HAS_INGREDIENT":
                rows.append(deepcopy(self._nodes[edge["object_id"]]))
        rows.sort(key=lambda row: row["node_id"])
        return rows

    def interactions(self, ingredient_or_drug: str) -> dict[str, Any]:
        """Return reviewed ingredient-level DDI edges for a drug or ingredient."""

        node_ids: set[str] = set()
        node = self._nodes.get(ingredient_or_drug)
        if node is not None and node.get("node_type") == "Ingredient":
            node_ids.add(ingredient_or_drug)
        else:
            node_ids.update(row["node_id"] for row in self.ingredients(ingredient_or_drug))
        return self._relation_view(node_ids, "INTERACTS_WITH")

    def therapeutic_alternatives(
        self,
        drug_or_surface: str,
        *,
        indication: str | None = None,
    ) -> dict[str, Any]:
        """Return reviewed, context-bearing therapeutic-alternative claims."""

        drug = self.get_drug(drug_or_surface)
        if drug is None:
            return self._response([], [])
        view = self._relation_view({drug["node_id"]}, "THERAPEUTIC_ALTERNATIVE_TO")
        if indication is None:
            return view
        expected = " ".join(indication.casefold().split())
        edges = [
            edge
            for edge in view["edges"]
            if " ".join(str((edge.get("context") or {}).get("indication") or "").casefold().split())
            == expected
        ]
        neighbor_ids = {
            edge["object_id"] if edge["subject_id"] == drug["node_id"] else edge["subject_id"]
            for edge in edges
        }
        return self._response(
            [deepcopy(self._nodes[node_id]) for node_id in sorted(neighbor_ids)],
            edges,
        )

    def relation_evidence(self, edge_id: str) -> dict[str, Any]:
        edge = self._edges.get(edge_id)
        if edge is None:
            raise KeyError(f"Unknown Drug Graph edge: {edge_id}")
        return {
            "graph_version": self.graph_version,
            "graph_semantic_sha256": self.graph_semantic_sha256,
            "edge": deepcopy(edge),
            "evidence": [
                deepcopy(self._evidence[evidence_id])
                for evidence_id in edge["evidence_ids"]
            ],
        }

    def nodes(self) -> list[dict[str, Any]]:
        """All formal graph nodes (deep copies), sorted by node_id."""

        return [deepcopy(self._nodes[node_id]) for node_id in sorted(self._nodes)]

    def evaluation_atc_properties(self) -> dict[str, dict[str, frozenset[str]]]:
        """Return ATC node properties keyed by JAB evaluation identity."""

        merged: dict[str, dict[str, set[str]]] = {}
        for node in self._nodes.values():
            if node.get("node_type") != "Drug":
                continue
            identity = node.get("evaluation_identity")
            if not isinstance(identity, str) or not identity:
                continue
            target = merged.setdefault(
                identity,
                {level: set() for level in ("level1", "level2", "level3", "level4")},
            )
            atc = node.get("atc") or {}
            for level in target:
                target[level].update(atc.get(level) or [])
        return {
            identity: {level: frozenset(values) for level, values in levels.items()}
            for identity, levels in sorted(merged.items())
        }

    def _relation_view(self, source_ids: set[str], predicate: str) -> dict[str, Any]:
        edge_ids = {
            edge_id
            for node_id in source_ids
            for edge_id in (
                self._outgoing.get(node_id, []) + self._incoming.get(node_id, [])
            )
            if self._edges[edge_id]["predicate"] == predicate
        }
        edges = [deepcopy(self._edges[edge_id]) for edge_id in sorted(edge_ids)]
        neighbor_ids = {
            edge["object_id"] if edge["subject_id"] in source_ids else edge["subject_id"]
            for edge in edges
        }
        return self._response(
            [deepcopy(self._nodes[node_id]) for node_id in sorted(neighbor_ids)],
            edges,
        )

    def _response(
        self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return {
            "graph_version": self.graph_version,
            "graph_semantic_sha256": self.graph_semantic_sha256,
            "nodes": nodes,
            "edges": edges,
        }


def _artifact_path(
    root: Path, manifest: dict[str, Any], key: str
) -> Path:
    metadata = (manifest.get("artifacts") or {}).get(key)
    if not isinstance(metadata, dict):
        raise ValueError(f"Drug Graph manifest has no {key} artifact")
    relative = metadata.get("path")
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Drug Graph artifact {key} has no path")
    path = (root / relative).resolve()
    if path.parent != root:
        raise ValueError(f"Drug Graph artifact escapes its root: {key}")
    actual = artifact_name_metadata(path)
    for field in ("bytes", "sha256"):
        if actual[field] != metadata.get(field):
            raise ValueError(f"Drug Graph artifact {key} {field} mismatch")
    return path


def _load_rows(
    path: Path,
    *,
    schema: str,
    id_field: str,
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_number, row in iter_jsonl(path):
        if row.get("schema_version") != schema:
            raise ValueError(f"Unexpected schema at {path}:{line_number}")
        identifier = row.get(id_field)
        if not isinstance(identifier, str) or not identifier or identifier in rows:
            raise ValueError(f"Invalid or duplicate row at {path}:{line_number}")
        rows[identifier] = row
    return rows


def load_frozen_drug_knowledge_base(path: str | Path) -> FrozenDrugKnowledgeBase:
    root = Path(path).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError("Unexpected Drug Knowledge Base manifest schema")
    resolver_path = _artifact_path(root, manifest, "resolver")
    node_path = _artifact_path(root, manifest, "nodes")
    edge_path = _artifact_path(root, manifest, "edges")
    evidence_path = _artifact_path(root, manifest, "evidence")
    resolver = load_frozen_medication_resolver(resolver_path)
    if resolver.resolver_version != manifest.get("resolver_version"):
        raise ValueError("Resolver version does not match Drug Graph manifest")
    return FrozenDrugKnowledgeBase(
        root=root,
        manifest=manifest,
        resolver=resolver,
        nodes=_load_rows(node_path, schema=DRUG_NODE_SCHEMA, id_field="node_id"),
        edges=_load_rows(edge_path, schema=DRUG_EDGE_SCHEMA, id_field="edge_id"),
        evidence=_load_rows(
            evidence_path, schema=DRUG_EVIDENCE_SCHEMA, id_field="evidence_id"
        ),
    )
