"""Shared builder modules: timeline state machine, dose standardisation, fluids, decisions, input rendering."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rxphys.contract.jab import validate_input_record, validate_label
from data_process.common.build_config import BuildConfig
from data_process.common.cut import build_samples, decisions
from data_process.common.dose import DoseBins, DoseStandardizer, parse_rate_unit
from data_process.common.fluids import FluidClassifier
from data_process.common.timeline import (DrugRecord, fluid_event, interval_events, lab_event, medication_event, physiology_event,
                                          snapshots_to_intervals, ventilation_event)


def rec(start, end, rate, row="r", **dose):
    d = {"rate_raw": rate, "rate_unit_raw": "mcg/kg/min", "rate_std": rate, "rate_std_unit": "mcg/kg/min", "dose_available": True, "nee": rate}
    d.update(dose)
    return DrugRecord(start=start, end=end, rate=rate, single_dose=False, row_id=f"{row}{start}", dose=d)


def kinds(events):
    return [(e["type"], round(e["t"], 3)) for e in events]


class TimelineTests(unittest.TestCase):
    def test_touching_intervals_titrate_and_stop(self):
        evs = list(interval_events([rec(0, 60, 0.1), rec(60, 120, 0.2), rec(120, 200, 0.2)]))
        self.assertEqual(kinds(evs), [("INFUSION_START", 0), ("TITRATE", 60), ("STOP", 200)])
        self.assertEqual(evs[1]["direction"], "UP")
        self.assertEqual(evs[1]["rate_prev"], 0.1)

    def test_short_gap_is_interruption_not_stop(self):
        evs = list(interval_events([rec(0, 60, 0.1), rec(90, 200, 0.1)]))
        self.assertEqual(kinds(evs), [("INFUSION_START", 0), ("INTERRUPTION", 60), ("STOP", 200)])
        self.assertEqual(evs[1]["duration"], 30)

    def test_short_gap_with_rate_change_adds_titration(self):
        evs = list(interval_events([rec(0, 60, 0.1), rec(90, 200, 0.05)]))
        self.assertEqual(kinds(evs), [("INFUSION_START", 0), ("INTERRUPTION", 60), ("TITRATE", 90), ("STOP", 200)])
        self.assertEqual(evs[2]["direction"], "DOWN")

    def test_long_gap_is_stop_and_new_episode(self):
        evs = list(interval_events([rec(0, 60, 0.1), rec(200, 300, 0.1)]))
        self.assertEqual(kinds(evs), [("INFUSION_START", 0), ("STOP", 60), ("INFUSION_START", 200), ("STOP", 300)])
        self.assertEqual(evs[2]["since_previous"], 140); self.assertIsNone(evs[0]["since_previous"])

    def test_boluses_do_not_touch_chain_and_zero_rates_ignored(self):
        bolus = DrugRecord(start=30, end=None, rate=None, single_dose=True, row_id="b", amount=2, amount_unit="mg", route="IV_push")
        evs = list(interval_events([rec(0, 60, 0.1), bolus, rec(60, 100, 0.0)]))
        self.assertEqual(kinds(evs), [("BOLUS", 30), ("INFUSION_START", 0), ("STOP", 60)])

    def test_short_infusion_collapses_to_bolus(self):
        evs = list(interval_events([rec(0, 15, 66.6)], short_infusion_minutes=30))
        self.assertEqual(kinds(evs), [("BOLUS", 0)]); self.assertEqual((evs[0]["route"], evs[0]["duration"]), ("IV_intermittent", 15))
        # a titrated or long chain is kept
        self.assertEqual(kinds(interval_events([rec(0, 15, 0.1), rec(15, 25, 0.2)], short_infusion_minutes=30)), [("INFUSION_START", 0), ("TITRATE", 15), ("STOP", 25)])
        self.assertEqual(kinds(interval_events([rec(0, 45, 0.1)], short_infusion_minutes=30)), [("INFUSION_START", 0), ("STOP", 45)])
        # negative start (running before ICU admission) is preserved
        self.assertEqual(kinds(interval_events([rec(-40, 60, 0.1)])), [("INFUSION_START", -40), ("STOP", 60)])

    def test_snapshots_to_intervals(self):
        snaps = [(0, 5, {}, "a"), (60, 5, {}, "b"), (120, 0, {}, "c"), (150, 8, {}, "d"), (400, 0, {}, "e")]
        ivs = snapshots_to_intervals(snaps, end_minute=1000)
        self.assertEqual([(i.start, i.end, i.rate) for i in ivs], [(0, 60, 5), (60, 120, 5), (150, 400, 8)])
        evs = list(interval_events(ivs, rel_tol=0.01))
        self.assertEqual(kinds(evs), [("INFUSION_START", 0), ("INTERRUPTION", 120), ("TITRATE", 150), ("STOP", 400)])
        last = snapshots_to_intervals([(0, 5, {}, "a")], end_minute=30)
        self.assertEqual((last[0].start, last[0].end), (0, 30))

    def test_medication_event_rendering(self):
        ev = list(interval_events([rec(0, 60, 0.1)]))[0]
        e = medication_event("s", ev, concept_id="RX:1", name="norepinephrine", drug_class="vasopressor_inotrope")
        self.assertEqual((e["kind"], e["event_type"], e["action_type"], e["item"]), ("medication", "INFUSION_START", "start", "norepinephrine: 0.1 mcg/kg/min"))
        self.assertTrue(e["dose_available"])
        with self.assertRaises(ValueError):
            physiology_event("s", 1, "blood_pressure.mean", 70, row_id="x")


class DoseTests(unittest.TestCase):
    def setUp(self):
        self.std = DoseStandardizer()

    def test_parse(self):
        u = parse_rate_unit("mg/hr")
        self.assertEqual((u.dimension, u.per_kg), ("mass", False))
        self.assertAlmostEqual(u.factor, 1000 / 60)
        self.assertEqual(parse_rate_unit("mcg/kg/min").per_kg, True)
        self.assertEqual(parse_rate_unit("units/hr").dimension, "unit")
        self.assertIsNone(parse_rate_unit("tablets"))

    def test_vasopressor_standardisation_and_nee(self):
        d = self.std.standardize(8, "mcg/min", drug_class="vasopressor_inotrope", weight_kg=80, drug_name="norepinephrine")
        self.assertTrue(d["dose_available"]); self.assertEqual(d["rate_std_unit"], "mcg/kg/min")
        self.assertAlmostEqual(d["rate_std"], 0.1); self.assertAlmostEqual(d["nee"], 0.1)
        d = self.std.standardize(0.1, "mcg/kg/min", drug_class="vasopressor_inotrope", drug_name="phenylephrine")
        self.assertAlmostEqual(d["nee"], 0.006)
        d = self.std.standardize(2.4, "units/hr", drug_class="vasopressor_inotrope", drug_name="vasopressin")
        self.assertEqual(d["rate_std_unit"], "units/min"); self.assertAlmostEqual(d["rate_std"], 0.04); self.assertAlmostEqual(d["nee"], 0.1)

    def test_failures_keep_raw(self):
        d = self.std.standardize(10, "ml/hr", drug_class="sedation_analgesia", weight_kg=70)
        self.assertFalse(d["dose_available"]); self.assertEqual(d["rate_raw"], 10); self.assertEqual(d["reason"], "volume_rate_without_concentration")
        d = self.std.standardize(50, "mcg/min", drug_class="sedation_analgesia")
        self.assertEqual(d["reason"], "weight_required")
        d = self.std.standardize(4, "units/hr", drug_class="insulin", drug_name="insulin")
        self.assertTrue(d["dose_available"]); self.assertEqual(d["rate_std_unit"], "units/h"); self.assertIsNone(d["nee"])

    def test_bins(self):
        cuts = DoseBins.compute([("RX:1", x / 100) for x in range(1, 101)], min_count=50)
        bins = DoseBins(cuts)
        self.assertEqual(len(cuts["RX:1"]), 4)
        self.assertEqual(bins.bin("RX:1", 0.01), 1); self.assertEqual(bins.bin("RX:1", 0.99), 5); self.assertIsNone(bins.bin("RX:2", 0.5))

    def test_fluids(self):
        f = FluidClassifier()
        self.assertEqual(f.classify("NaCl 0,9% Perfusor"), "carrier")
        self.assertEqual(f.classify("Lactated Ringers"), "crystalloid")
        self.assertEqual(f.classify("Albumin 5%"), "blood_product")
        self.assertIsNone(f.classify("Trinken"))


def med(stay, t, etype, concept="RX:7512", name="norepinephrine", rate=0.1, dose_available=True, cls="vasopressor_inotrope"):
    ev = {"type": etype, "t": t, "row_id": f"{concept}-{t}", "rate": rate, "rate_prev": None, "direction": "UP" if etype == "TITRATE" else None,
          "dose": {"rate_raw": rate, "rate_unit_raw": "mcg/kg/min", "rate_std": rate, "rate_std_unit": "mcg/kg/min",
                   "dose_available": dose_available, "nee": rate}, "route": "IV_continuous"}
    return medication_event(stay, ev, concept_id=concept, name=name, drug_class=cls)


def phys(t, value, target="heart_rate", source=None):
    return physiology_event("s", t, target, value, source=source, row_id=str(t))


class CutTests(unittest.TestCase):
    def setUp(self):
        self.config = BuildConfig.load(source="sicdb")
        self.stay = {"stay_key": "s", "patient_key": "p", "admission_key": "a", "hospital_key": "h", "exit_minute": 3000,
                     "static_context": {"age": 60, "gender": "F", "race": "UNKNOWN", "marital_status": "UNKNOWN",
                                        "admission_type": "URGENT", "admission_location": "UNKNOWN", "icu_unit": "CWIN"}}

    def test_decisions_are_regimen_differences(self):
        events = [med("s", 100, "INFUSION_START"),                                         # NE start 0.1
                  med("s", 105, "INFUSION_START", "RX:1", "insulin", 4, cls="insulin"),
                  med("s", 108, "TITRATE", "RX:1", "insulin", 6, cls="insulin"),          # same window: insulin start → 6
                  med("s", 109, "TITRATE", "RX:2", "propofol", 2, cls="sedation_analgesia"),  # not running before → a start
                  med("s", 300, "TITRATE", rate=0.2), med("s", 304, "TITRATE", rate=0.3),  # NE 0.1 → 0.3 in one decision
                  med("s", 500, "STOP"), med("s", 502, "INFUSION_START", rate=0.3),       # stop + start at the same rate → empty diff
                  med("s", 600, "STOP")]
        ds = decisions(events, self.config)
        self.assertEqual([(d["t_first"], d["cutoff"], len(d["rows"])) for d in ds], [(100, 109, 3), (300, 304, 1), (500, 502, 0), (600, 600, 1)])
        rows = {r["name"]: r for r in ds[0]["rows"]}
        self.assertEqual(rows["insulin"]["action_type"], "start"); self.assertEqual(rows["insulin"]["after"]["rate"], 6)
        self.assertEqual(rows["norepinephrine"]["t_last"], 100)
        ne = ds[1]["rows"][0]
        self.assertEqual((ne["action_type"], ne["before"]["rate"], ne["after"]["rate"], ne["direction"]), ("rate_change", 0.1, 0.3, "UP"))
        self.assertEqual(ds[3]["rows"][0]["action_type"], "stop")

    def test_rate_change_without_dose_is_a_decision_without_direction_evidence(self):
        events = [med("s", 100, "INFUSION_START", dose_available=False), med("s", 300, "TITRATE", rate=0.2, dose_available=False)]
        ds = decisions(events, self.config)
        self.assertEqual([len(d["rows"]) for d in ds], [1, 1])
        self.assertFalse(ds[1]["rows"][0]["dose_available"])

    def test_input_rendering(self):
        bolus = medication_event("s", {"type": "BOLUS", "t": 96, "row_id": "b1", "dose": {}, "amount": 2, "amount_unit": "mg", "route": "IV_push"},
                                 concept_id="RX:9", name="midazolam", drug_class="sedation_analgesia")
        events = [med("s", 100, "INFUSION_START"), bolus, med("s", 300, "TITRATE", rate=0.2), med("s", 600, "STOP"),
                  phys(90, 80), phys(90, 60, "blood_pressure.mean", "invasive"), phys(150, 85), phys(200, 70, "blood_pressure.mean", "noninvasive"),
                  phys(400, 130, "blood_glucose"), lab_event("s", 80, "lactate", 2.1, "mmol/L", row_id="l1"),
                  fluid_event("s", 95, "crystalloid", "NaCl 0.9%", rate=100, unit="ml/hr", row_id="f1"),
                  ventilation_event("s", 0, 2000, row_id="v1"),
                  {"kind": "interruption", "stay_key": "s", "t": 60, "available": 60, "concept_id": "RX:7512", "name": "norepinephrine",
                   "duration_minutes": 20, "rate": 0.1, "drug_class": "vasopressor_inotrope", "source_row_id": "i1"}]
        samples = {p["elapsed_hours"]: (pub, p) for pub, p, _, _ in build_samples(self.stay, events, self.config, "ds")
                   if p["label"]["origin_type"] == "post_decision"}
        public, private = samples[round(100 / 60, 4)]                     # right after the NE start
        validate_input_record(public)
        validate_label(private)
        inp = public["input"]
        row = inp["last_decision"]["medication_administrations"][0]
        self.assertEqual((row["action_type"], row["route"], row["dose_available"], row["rate_std_unit"]), ("start", "IV DRIP", True, "mcg/kg/min"))
        self.assertEqual((row["rate_before"], row["rate_after"], row["minutes_from_cutoff"]), (None, 0.1, 0.0))
        self.assertEqual(inp["active_medications"][0]["medication"], "norepinephrine")
        cur = {r["target_id"]: r for r in inp["current_physiology"]}
        self.assertEqual(len(cur), 8); self.assertEqual(cur["blood_pressure.mean"]["source"], "invasive"); self.assertIsNone(cur["blood_glucose"]["value"])
        collections = {k for e in inp["history_events"] for k in e if k not in ("hours_from_cutoff", "end_hours_from_cutoff")}
        self.assertEqual(collections, {"physiology_measurements", "laboratory_results", "fluid_administrations", "infusion_interruptions",
                                       "respiratory_support", "medication_administrations"})
        # the bolus 4 min before the origin is history context at its own time
        bolus_rows = [(e["hours_from_cutoff"], m["action_type"]) for e in inp["history_events"] for m in e.get("medication_administrations", [])
                      if m["action_type"] == "bolus"]
        self.assertEqual(bolus_rows, [(round(-4 / 60, 4), "bolus")])
        tags = private["task_tags"]
        self.assertEqual((tags["map_stratum"], tags["ventilated"], tags["glucose_gold_available"]), ("lt_65", True, True))
        nd = private["label"]["next_decision"]                             # the titration at 300 = 200 min later → (120, 240]
        self.assertEqual((nd["status"], nd["time_bin"], nd["members"][0]["action"]), ("DECISION", 4, "up"))

    def test_backcharted_map_tag(self):
        late = physiology_event("s", 95, "blood_pressure.mean", 55, source="invasive", row_id="late", available=120)  # charted 25 min later
        events = [med("s", 100, "INFUSION_START"), phys(30, 90, "blood_pressure.mean", "invasive"), late, phys(150, 85)]
        tags = next(p["task_tags"] for _, p, _, _ in build_samples(self.stay, events, self.config, "ds")
                    if p["label"]["origin_type"] == "post_decision")
        self.assertEqual((tags["map_stratum"], tags["map_backcharted"]), ("lt_65", True))


if __name__ == "__main__":
    unittest.main()
