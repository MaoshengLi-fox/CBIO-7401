"""T1: prediction contract, gold extraction, scoring rows, statistics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rxphys.tasks import scoring as S  # noqa: E402
from rxphys.tasks import t1 as T  # noqa: E402


def rec(bins=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1), none=0.3, exit_=0.1, cands=None, unlisted=None):
    cands = cands if cands is not None else [{"probability": 0.6, "members": [{"medication": "a", "identity": "X", "action": "up"}]}]
    unlisted = 1 - sum(c["probability"] for c in cands) if unlisted is None else unlisted
    return {"sample_id": "s1", "prediction_schema_version": T.T1_SCHEMA, "task": "T1", "model_id": "m",
            "prediction": {"timing": {"bins": list(bins), "none_within_6h": none, "icu_exit_first": exit_},
                           "decision": {"candidates": cands, "unlisted_probability": unlisted}}}


def label(status="DECISION", time_bin=1, members=(("X", "up", "vasopressor_inotrope"),), running=("vasopressor_inotrope",)):
    return {"sample_id": "s1", "task_tags": {"running_classes": list(running), "origin_type": "time"},
            "label": {"terminal": {"event_type": "NONE", "time_hours": None},
                      "next_decision": {"status": status, "time_bin": time_bin if status == "DECISION" else None,
                                        "members": [{"concept_id": c, "action": a, "drug_class": k} for c, a, k in members]
                                        if status == "DECISION" else []}}}


class ContractTest(unittest.TestCase):
    def test_valid_and_invalid(self):
        T.validate_t1_record(rec())
        for bad in (rec(none=0.5), rec(unlisted=0.9), rec(cands=[{"probability": 0.1, "members": []}]),
                    rec(cands=[{"probability": 0.2, "members": [{"medication": "a", "action": "adjust"}]}])):
            with self.assertRaises(T.T1ContractError):
                T.validate_t1_record(bad)

    def test_canonical_merges_duplicate_signatures(self):
        m = [{"medication": "a", "identity": "X", "action": "up"}]
        c = T.canonical(rec(cands=[{"probability": 0.3, "members": m}, {"probability": 0.2, "members": m}]), None)
        self.assertEqual(len(c["candidates"]), 1)
        self.assertAlmostEqual(c["candidates"][0][1], 0.5)
        self.assertAlmostEqual(c["timing"].sum(), 1.0)

    def test_gold_classes(self):
        self.assertEqual(T.gold_of(label())["class"], 1)
        self.assertEqual(T.gold_of(label(status="NONE_WITHIN_HORIZON"))["class"], T.CLASS_NONE)
        self.assertEqual(T.gold_of(label(status="ICU_EXIT_FIRST"))["class"], T.CLASS_EXIT)


class ScoreTest(unittest.TestCase):
    def test_rows_hit_and_clinical(self):
        g = {"s1": T.gold_of(label())}
        c = {"s1": T.canonical(rec(), None)}
        row = T.score_rows(g, c, c, lambda m: "vasopressor_inotrope")[0]
        self.assertAlmostEqual(row["timing_nll"], -np.log(0.1))
        self.assertAlmostEqual(row["timing_nll_smoothed"], row["timing_nll"])      # model == base
        self.assertEqual((row["r_at_1"], row["member_f1"]), (1, 1.0))
        self.assertIn("clin_vasopressor_wean_6h_p", row)                            # running → weaning read-out
        self.assertNotIn("clin_vasopressor_start_6h_p", row)

    def test_statistics(self):
        self.assertAlmostEqual(S.auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]), 1.0)
        self.assertAlmostEqual(S.auroc([0, 1], [0.5, 0.5]), 0.5)
        self.assertIsNone(S.auroc([1, 1], [0.1, 0.2]))
        self.assertAlmostEqual(S.auprc([1, 0], [0.9, 0.1]), 1.0)
        rows = [{"gold_class": 0, "cumulative": [0.9] * 6}, {"gold_class": T.CLASS_NONE, "cumulative": [0.1] * 6}]
        self.assertAlmostEqual(T.c_index(rows), 1.0)


if __name__ == "__main__":
    unittest.main()
