"""Cut: time / post-decision origins, measurement-time visibility, T1–T3 labels."""

import copy
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rxphys.contract.jab import PREDICTION_GRID_HOURS, decision_time_bin, validate_input_record, validate_label
from data_process.common.build_config import BuildConfig
from data_process.common.cut import MIN_LEAD_HOURS, _shift_out_of_window, build_samples, measurements, time_origins
from data_process.common.timeline import fluid_event, medication_event, physiology_event
from data_process.tests.test_common import med, phys


def _stay(exit_minute=3000):
    return {"stay_key": "s", "patient_key": "p", "admission_key": "a", "hospital_key": "h", "exit_minute": exit_minute,
            "static_context": {"age": 60, "gender": "F", "race": "UNKNOWN", "marital_status": "UNKNOWN",
                               "admission_type": "URGENT", "admission_location": "UNKNOWN", "icu_unit": "CWIN"}}


def _events():
    bolus = medication_event("s", {"type": "BOLUS", "t": 700, "row_id": "b1", "dose": {}, "amount": 2, "amount_unit": "mg", "route": "IV_push"},
                             concept_id="RX:9", name="midazolam", drug_class="sedation_analgesia")
    ev = [med("s", 100, "INFUSION_START"), med("s", 300, "TITRATE", rate=0.2), med("s", 600, "STOP"),
          med("s", 800, "INFUSION_START", "RX:1", "insulin", 4, cls="insulin"), bolus,
          fluid_event("s", 750, "crystalloid", "NaCl 0.9%", amount=500, unit="mL", row_id="f1")]
    for t in range(0, 3000, 30):
        ev.append(phys(t, 80 + (t % 90) / 10))
        ev.append(phys(t, 70, "blood_pressure.mean", "invasive"))
    return ev


class CutTests(unittest.TestCase):
    def setUp(self):
        self.config = BuildConfig.load(source="sicdb", dataset_id="t7", origins_time_per_stay=10, origins_decision_per_stay=5)

    def samples(self, events=None, stay=None, with_available=False):
        return list(build_samples(stay or _stay(), events or _events(), self.config, "t7", with_available=with_available))

    def test_contract_and_origin_mix(self):
        out = self.samples()
        types = [p["label"]["origin_type"] for _, p, _, _ in out]
        self.assertEqual(types.count("post_decision"), 4)              # the four decisions (start, titrate, stop, insulin start)
        self.assertGreaterEqual(types.count("time"), 8)
        for public, private, _, _ in out:
            validate_input_record(public)
            validate_label(private)
            self.assertEqual(public["input"]["prediction_knots_hours"], list(PREDICTION_GRID_HOURS))

    def test_post_decision_origin_labels(self):
        by_origin = {p["elapsed_hours"]: (pub, p) for pub, p, _, _ in self.samples() if p["label"]["origin_type"] == "post_decision"}
        public, private = by_origin[round(300 / 60, 4)]                 # right after the titration at 300
        last = public["input"]["last_decision"]
        self.assertEqual(last["minutes_before_origin"], 0.0)
        self.assertEqual(last["medication_administrations"][0]["action_type"], "rate_change")
        label = private["label"]
        nd = label["next_decision"]                                     # STOP at 600 = 300 min later → bin 4 (120, 240]? no: 300 → (240, 360]
        self.assertEqual((nd["status"], nd["time_bin"], nd["members"][0]["action"]), ("DECISION", 5, "stop"))
        self.assertEqual(nd, {**label["future_decisions"][0], "status": "DECISION", "time_bin": 5})
        # the bolus at 700 and the fluid at 750 are outside (300, 660] … the insulin start at 800 is too
        self.assertEqual(len(label["future_decisions"]), 1)
        # from the STOP at 600: insulin start at 800 (200 min, bin 4), bolus at 700 and fluid at 750 are co-interventions
        _, p600 = by_origin[round(600 / 60, 4)]
        self.assertEqual(p600["label"]["next_decision"]["time_bin"], 4)
        co = p600["label"]["future_co_interventions"]
        self.assertEqual((len(co["boluses"]), co["fluids"][0]["fluid_category"]), (1, "crystalloid"))
        tags = p600["task_tags"]
        self.assertEqual((tags["running_group"], tags["since_last_decision_bin"]), ("none", "le_10m"))

    def test_time_origins_do_not_depend_on_future_events(self):
        base = {p["sample_id"]: (pub, p) for pub, p, _, _ in self.samples() if p["label"]["origin_type"] == "time"}
        extra = _events() + [med("s", 2000, "INFUSION_START", "RX:2", "propofol", 20, cls="sedation_analgesia"),
                             phys(1990, 50, "blood_pressure.mean", "invasive")]
        again = {p["sample_id"]: (pub, p) for pub, p, _, _ in self.samples(extra) if p["label"]["origin_type"] == "time"}
        self.assertEqual(set(base), set(again))                         # same origins
        for sid, (pub, p) in base.items():
            if p["elapsed_hours"] * 60 < 1990:
                self.assertEqual(pub, again[sid][0])                    # identical input for every origin before the new events

    def test_origin_inside_open_window_moves_to_window_end(self):
        self.assertEqual(_shift_out_of_window(104.0, [100.0, 300.0], 10.0), 110.0)
        self.assertEqual(_shift_out_of_window(150.0, [100.0, 300.0], 10.0), 150.0)
        for t in time_origins(_stay(), [100.0, 300.0, 600.0, 800.0], self.config):
            self.assertFalse(any(s <= t < s + 10 for s in (100.0, 300.0, 600.0, 800.0)))

    def test_measured_vs_available_visibility(self):
        late = physiology_event("s", 1203, "blood_pressure.mean", 50, source="invasive", row_id="late", available=1245)
        stay = _stay()
        config = BuildConfig.load(source="sicdb", dataset_id="t7", origins_time_per_stay=0, origins_decision_per_stay=5)
        events = _events() + [med("s", 1205, "INFUSION_START", "RX:3", "phenylephrine", 1, cls="vasopressor_inotrope"), late]
        out = [x for x in build_samples(stay, events, config, "t7", with_available=True) if x[1]["elapsed_hours"] == round(1205 / 60, 4)]
        (public, private, _, available), = out
        cur = {r["target_id"]: r for r in public["input"]["current_physiology"]}
        cur_av = {r["target_id"]: r for r in available["input"]["current_physiology"]}
        self.assertEqual(cur["blood_pressure.mean"]["value"], 50)       # measured 2 min before the origin: visible
        self.assertEqual(cur_av["blood_pressure.mean"]["value"], 70)    # charted 40 min after: hidden in the charting-time variant
        self.assertTrue(private["task_tags"]["map_backcharted"])

    def test_event_coinciding_with_origin_gets_a_positive_lead(self):
        # MIMIC minutes carry seconds; an origin on the 0.1-min grid can coincide with a measurement up to float error
        origin = 100.3
        rows = measurements([phys(origin + 1e-12, 80), phys(160.3, 85)], origin, origin + 360)
        hr = rows[0]["observations"]
        self.assertEqual([o["lead_time_hours"] for o in hr], [MIN_LEAD_HOURS, 1.0])
        events = _events() + [med("s", 1500.3 + 1e-12, "INFUSION_START", "RX:4", "nicardipine", 2, cls="antihypertensive_vasodilator"),
                              phys(1500.3 + 1e-12, 99)]
        stay = _stay()
        config = BuildConfig.load(source="sicdb", dataset_id="t7", origins_time_per_stay=0, origins_decision_per_stay=0)
        from data_process.common import cut as cut_module
        orig = cut_module.time_origins
        cut_module.time_origins = lambda *a, **k: [1500.3]
        try:
            out = list(build_samples(stay, events, config, "t7"))
        finally:
            cut_module.time_origins = orig
        (_, private, _, _), = out
        validate_label(private)
        self.assertEqual(private["label"]["next_decision"]["time_hours"], MIN_LEAD_HOURS)

    def test_validator_rejects_inconsistent_next_decision(self):
        _, private, _, _ = next(x for x in self.samples() if x[1]["label"]["next_decision"]["status"] == "DECISION")
        bad = copy.deepcopy(private)
        bad["label"]["next_decision"]["time_bin"] = (bad["label"]["next_decision"]["time_bin"] + 1) % 6
        with self.assertRaises(ValueError):
            validate_label(bad)
        self.assertEqual(decision_time_bin(0.5), 0)
        self.assertEqual(decision_time_bin(360), 5)


if __name__ == "__main__":
    unittest.main()
