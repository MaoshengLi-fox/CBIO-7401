"""Dataset properties (paper §4): density, measurement before decisions, charting delay, interruptions."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_process.common.build_config import BuildConfig
from data_process.common.properties import aggregate, relevant_targets, stay_properties
from data_process.common.timeline import medication_event, physiology_event
from data_process.tests.test_common import med


def _stay(exit_minute=1200):
    return {"stay_key": "s", "patient_key": "p", "admission_key": "a", "hospital_key": "h", "exit_minute": exit_minute,
            "static_context": {}}


def _events():
    ev = [med("s", 100, "INFUSION_START"), med("s", 400, "TITRATE", rate=0.2), med("s", 900, "STOP")]
    ev.append(medication_event("s", {"type": "INTERRUPTION", "t": 600, "row_id": "i1", "duration": 20, "rate": 0.2},
                               concept_id="RX:7512", name="norepinephrine", drug_class="vasopressor_inotrope"))
    for t in range(0, 1200, 30):
        ev.append(physiology_event("s", t, "heart_rate", 80, row_id=f"h{t}"))
        # MAP charted 45 min late
        ev.append(physiology_event("s", t, "blood_pressure.mean", 70, source="invasive", available=t + 45, row_id=f"m{t}"))
    return ev


class PropertiesTests(unittest.TestCase):
    def setUp(self):
        self.config = BuildConfig.load(source="mimic", dataset_id="t7")

    def test_relevant_targets(self):
        self.assertIn("blood_pressure.mean", relevant_targets("vasopressor_inotrope"))
        self.assertEqual(relevant_targets("anticoagulant"), set())

    def test_stay_and_aggregate(self):
        p = stay_properties(_stay(), _events(), self.config)
        self.assertEqual(p["decisions"], 3)
        self.assertEqual(p["measurements"]["heart_rate"], 40)
        d2 = p["d2"]["vasopressor_inotrope"]
        self.assertEqual(d2["members"], 3)
        self.assertEqual(d2["measured_15"], 3)          # MAP every 30 min: 90, 390 and 900 fall within 15 min
        self.assertEqual(d2["charted_15"], 0)           # charted 45 min later
        self.assertEqual(d2["charted_60"], 1)           # only 840 (charted 885) for the decision at 900
        self.assertTrue(all(abs(x - 45) < 1e-9 for x in p["delays"]["blood_pressure.mean"]))
        self.assertEqual(p["d4_origins"]["blood_pressure.mean"]["not_charted"], p["d4_origins"]["blood_pressure.mean"]["origins"])
        self.assertEqual(len(p["d5_interruptions"]), 1)
        self.assertTrue(p["d5_interruptions"][0]["others_unchanged"])
        agg = aggregate([p, p])
        self.assertAlmostEqual(agg["d1_density"]["measurements_per_hour"]["heart_rate"], 2.0)
        self.assertEqual(agg["d2_measured_before_decision"]["all"]["charted_15"], 0.0)
        self.assertEqual(agg["d4_charting_delay"]["blood_pressure.mean"]["share_delayed"], 1.0)
        self.assertEqual(agg["d5_interruptions"]["interruptions"], 2)


if __name__ == "__main__":
    unittest.main()
