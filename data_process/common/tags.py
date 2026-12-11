"""Task-tag helpers (private layer): the drug classifier, binning, and the per-split tag summary.

Every origin carries the same tag set (``cut.compute_task_tags``) so that results can be stratified after the fact
along any condition; tags live in the private label record (``task_tags``) and are never model-visible.  Drug classes
come from ATC via the frozen Drug Knowledge Base, with the name fallback of ``rxphys.contract.drug_classes`` for LOCAL
identities the KB does not know.
"""

from collections import Counter

from rxphys.contract.drug_classes import classify

MAP_TARGET_THRESHOLD = 65.0
SUMMARY_AXES = ("origin_type", "activity_bin", "since_last_decision_bin", "running_bin", "running_group", "on_vasopressor",
                "stay_elapsed_bin", "ventilated", "map_stratum", "map_backcharted", "glucose_recency_bin", "next_decision_status",
                "next_decision_time_bin", "next_action_type", "next_drug_class", "future_decisions_bin", "stay_density_bin",
                "stay_length_bin", "hospital_unit_quality", "glucose_gold_available")


class DrugClassifier:
    """concept_id / display name → drug class (ATC via the KB, then names)."""

    def __init__(self, atc_by_identity=None):
        self.atc = atc_by_identity or {}

    def classify(self, concept_id, name=""):
        return classify(name, self.atc.get(concept_id))


def _bin(value, edges, labels):
    if value is None:
        return "UNKNOWN"
    for edge, label in zip(edges, labels):
        if value <= edge:
            return label
    return labels[-1]


def _single(values, mixed="mixed"):
    distinct = sorted(set(values))
    if not distinct:
        return "none"
    return distinct[0] if len(distinct) == 1 else mixed


def map_stratum(current_map):
    if current_map is None:
        return "missing"
    return "lt_65" if current_map < MAP_TARGET_THRESHOLD else "ge_65"


def tag_summary(rows):
    out = {axis: Counter() for axis in SUMMARY_AXES}
    for tags in rows:
        for axis in SUMMARY_AXES:
            out[axis][str(tags.get(axis))] += 1
    return {axis: dict(sorted(c.items())) for axis, c in out.items()}


__all__ = ["DrugClassifier", "MAP_TARGET_THRESHOLD", "SUMMARY_AXES", "map_stratum", "tag_summary"]
