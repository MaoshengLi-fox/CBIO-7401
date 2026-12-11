"""Medication identity: frozen resolver first, library aliases, local identities.

The frozen MIMIC resolver is never modified. A per-library overlay resolver is
written next to the dataset so that generation/evaluation can resolve the
library's own surfaces (aliases and LOCAL identities) with the same code path.
"""

from collections import Counter
import hashlib
import json
import re
from pathlib import Path

from .util import file_sha256, slug

# Crystalloids, colloids, blood products, nutrition and carriers: not medications.
NON_MEDICATION = re.compile(
    r"^(?:ns|nss|0\.?9\s*%?\s*(?:ns|nacl|saline|sodium chloride)|1/2\s*ns|0\.45\s*%?\s*(?:ns|nacl)|d5|d10|d5w|d5\s*1/2\s*ns|d5\.45|d5ns|"
    r"lr|ringer|lactated ringer|plasmalyte|plasma-lyte|normosol|ivf|iv fluid|maintenance iv|miv|kvo|tko|"
    r"tpn|ppn|lipid|intralipid|propofol carrier|banana bag|multivitamin infusion|"
    r"bicarb|hco3|sodium bicarb.*(?:ivf|infus)|albumin|prbc|rbc|ffp|platelet|blood|plasma|cryo|"
    r"flush|carrier|water|sterile water|dextrose|glucose|nacl|elomel|volulyte|gelofusin|humanalbumin|"
    r"octaplas|erythrozyten|thrombozyten|fresubin|nutri|kabiven|structokabiven|aqua|spurenelemente|vitamine|"
    r"trinken|tee|kost|unknown|other|none)\b",
    re.I,
)


def surface_head(name):
    """Drug name without a trailing unit suffix like '(mcg/min)'."""
    head = re.sub(r"\s*\([^()]*\)\s*$", "", str(name or "")).strip()
    return head or str(name or "").strip()


class DrugIdentity:
    def __init__(self, resolver_path, library, aliases=None, *, rxphys):
        """``aliases``: the library's casefolded surface → frozen-resolver name table (see <library>/aliases.py)."""
        from rxphys.contract.resolver import load_frozen_medication_resolver, normalize_medication_surface
        self.normalize = normalize_medication_surface
        self.resolver = load_frozen_medication_resolver(resolver_path)
        self.resolver_path = Path(resolver_path)
        self.library = library
        self.aliases = dict(aliases or {})
        self.cache = {}
        self.audit = Counter()
        self.overlay = {}  # normalized surface -> mapping row for the overlay resolver
        self.surfaces = Counter()

    def resolve(self, raw_name):
        """Return (concept_id, preferred_name, status) or (None, None, status)."""
        name = str(raw_name or "").strip()
        if not name:
            return None, None, "empty"
        if name in self.cache:
            result = self.cache[name]
            self.surfaces[name] += 1
            return result
        head = surface_head(name)
        result = self._resolve(name, head)
        self.cache[name] = result
        self.surfaces[name] += 1
        self.audit[result[2]] += 1
        return result

    def _resolve(self, name, head):
        for surface in (name, head):
            hit = self.resolver.resolve(surface)
            if hit and hit.accepted:
                self._remember(name, hit.evaluation_identity, hit.canonical_node_id, hit.preferred_name, "frozen")
                return hit.evaluation_identity, hit.preferred_name or head, "frozen_resolver"
            if hit and hit.status == "non_medication":
                return None, None, "non_medication"
        alias = self.aliases.get(head.casefold()) or self.aliases.get(name.casefold())
        if alias:
            hit = self.resolver.resolve(alias)
            if hit and hit.accepted:
                self._remember(name, hit.evaluation_identity, hit.canonical_node_id, hit.preferred_name, "alias")
                return hit.evaluation_identity, hit.preferred_name or alias, "alias"
            # An alias that the frozen resolver does not accept falls through to a local identity.
        if NON_MEDICATION.search(head):
            return None, None, "non_medication"
        key = slug(head)
        identity = f"LOCAL:{self.library}:{key}"
        node = "DRUG:" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        preferred = head
        self._remember(name, identity, node, preferred, "local")
        return identity, preferred, "local_identity"

    def _remember(self, surface, identity, node, preferred, kind):
        for text in {surface, surface_head(surface), preferred or surface}:
            normalized = self.normalize(text)
            if self.resolver.resolve(text).accepted:
                continue  # already in the frozen resolver
            self.overlay.setdefault(normalized, {
                "surface": text, "normalized_surface": normalized, "status": "accepted_normalized_surface",
                "canonical_node_id": node, "evaluation_identity": identity, "preferred_name": preferred,
                "evidence_ids": [], "alternatives": [], "origin": kind})

    def write_library_kb(self, out_dir):
        """Copy the frozen knowledge base and bind it to the overlay resolver.

        Graph nodes/edges/evidence are byte-identical copies; only the resolver
        artifact (and the manifest fields that describe it) change. LOCAL
        identities carry no ATC properties, exactly like unresolved identities.
        """
        import shutil
        kb_root = self.resolver_path.parent
        manifest = json.loads((kb_root / "manifest.json").read_text(encoding="utf-8"))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        for key, meta in manifest["artifacts"].items():
            if key == "resolver":
                continue
            shutil.copyfile(kb_root / meta["path"], out_dir / meta["path"])
        overlay = self.write_overlay(out_dir / "medication_resolver.json")
        manifest["artifacts"]["resolver"] = dict(manifest["artifacts"]["resolver"], path="medication_resolver.json",
                                                 bytes=(out_dir / "medication_resolver.json").stat().st_size, sha256=overlay["sha256"])
        manifest["resolver_version"] = overlay["resolver_version"]
        manifest["counts"]["resolver_mappings"] = overlay["mappings"]
        manifest["library_overlay"] = {"library": self.library, "base_knowledge_base": str(kb_root),
                                       "base_resolver_sha256": self.resolver.sha256, "added_mappings": overlay["added_mappings"]}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return dict(overlay, knowledge_base=str(out_dir))

    def write_overlay(self, path):
        payload = json.loads(self.resolver_path.read_text())
        existing = {row["normalized_surface"] for row in payload["mappings"]}
        added = [dict(row) for key, row in sorted(self.overlay.items()) if key not in existing]
        for row in added:
            row.pop("origin", None)
        payload["mappings"] = payload["mappings"] + added
        payload["resolver_version"] = f"{payload['resolver_version']}+{self.library}_overlay_1.0"
        payload["library_overlay"] = {"library": self.library, "base_resolver_sha256": self.resolver.sha256,
                                      "added_mappings": len(added),
                                      "origins": dict(Counter(r["origin"] for r in self.overlay.values()))}
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1)
        Path(path).write_text(text + "\n", encoding="utf-8")
        return {"path": str(path), "sha256": file_sha256(path), "added_mappings": len(added),
                "mappings": len(payload["mappings"]), "resolver_version": payload["resolver_version"]}

    def mapping_audit(self):
        rows = []
        for name, result in sorted(self.cache.items()):
            rows.append({"surface": name, "rows": self.surfaces[name], "status": result[2],
                         "concept_id": result[0], "preferred_name": result[1]})
        return rows
