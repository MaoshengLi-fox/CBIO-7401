"""Library adapters on tiny synthetic raw tables (no frozen resolver needed: a fake identity)."""

import csv
import gzip
import struct
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_process.common.build_config import BuildConfig
from data_process.common.cut import build_samples
from data_process.eicu.adapter import EicuTimelineAdapter
from data_process.mimic.adapter import MimicTimelineAdapter
from data_process.sicdb.adapter import SicdbTimelineAdapter
from rxphys.contract.jab import validate_input_record, validate_label

KNOWN = {"norepinephrine": ("RX:7512", "norepinephrine"), "noradrenalin": ("RX:7512", "norepinephrine"),
         "propofol": ("RX:8782", "propofol"), "propofol 2%": ("RX:8782", "propofol"), "insulin": ("RX:5856", "insulin"),
         "heparin": ("RX:5224", "heparin")}
FLUIDS = ("nacl", "sodium chloride", "lactated", "dextrose", "elomel", "ns ")


class FakeIdentity:
    def resolve(self, name):
        text = str(name or "").strip().casefold()
        head = text.split("(")[0].strip()
        for key, (concept, preferred) in KNOWN.items():
            if head.startswith(key):
                return concept, preferred, "frozen_resolver"
        if any(f in text for f in FLUIDS):
            return None, None, "non_medication"
        return f"LOCAL:test:{head.replace(' ', '_')}", head, "local_identity"


class FakeClassifier:
    def classify(self, concept_id, name=""):
        n = (name or "").casefold()
        if "norepinephrine" in n:
            return "vasopressor_inotrope"
        if "propofol" in n:
            return "sedation_analgesia"
        if "insulin" in n:
            return "insulin"
        if "heparin" in n:
            return "anticoagulant"
        return "other"


def write_csv(path, header, rows, gz=True):
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def run_adapter(adapter, max_stays=None):
    adapter.preflight()
    stays = {s["stay_key"]: s for s in adapter.iter_stays(max_stays)}
    if hasattr(adapter, "fill_icu_unit"):
        adapter.fill_icu_unit(stays)
    events = []
    for it in (adapter.iter_medication_events, adapter.iter_physiology, adapter.iter_context, adapter.iter_fluids, adapter.iter_ventilation):
        events += list(it(stays))
    adapter.annotate_stays(stays)
    return stays, events


def kinds(events, stay_key=None):
    return sorted((e["kind"], e.get("event_type", ""), round(e["t"], 1)) for e in events if stay_key is None or e["stay_key"] == stay_key)


class EicuTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        write_csv(root / "patient.csv.gz", ["patientunitstayid", "uniquepid", "patienthealthsystemstayid", "unitdischargeoffset", "age", "hospitalid",
                                            "gender", "ethnicity", "unitstaytype", "unitadmitsource", "unittype", "admissionweight", "admissionheight"],
                  [[1, "p1", 11, 3000, "65", 7, "Male", "Caucasian", "admit", "ED", "MICU", "80", "175"],
                   [2, "p2", 12, 3000, "70", 8, "Female", "Asian", "admit", "ED", "SICU", "", ""]])
        write_csv(root / "infusionDrug.csv.gz", ["patientunitstayid", "infusiondrugid", "infusionoffset", "drugname", "drugrate", "infusionrate", "drugamount", "volumeoffluid", "patientweight"],
                  [[1, 1, 100, "Norepinephrine (mcg/kg/min)", "0.1", "", "", "", "80"],
                   [1, 2, 160, "Norepinephrine (mcg/kg/min)", "0.2", "", "", "", "80"],
                   [1, 3, 220, "Norepinephrine (mcg/kg/min)", "0", "", "", "", "80"],
                   [1, 4, 250, "Norepinephrine (mcg/kg/min)", "0.2", "", "", "", "80"],
                   [1, 5, 600, "Norepinephrine (mcg/kg/min)", "0", "", "", "", "80"],
                   [1, 6, 120, "NaCl 0.9% (ml/hr)", "100", "", "", "", ""],
                   [2, 7, 100, "Propofol (ml/hr)", "10", "", "", "", ""],
                   [2, 8, 300, "Propofol (ml/hr)", "20", "", "", "", ""],
                   [2, 9, 800, "Propofol (ml/hr)", "0", "", "", "", ""]])
        write_csv(root / "nurseCharting.csv.gz", ["patientunitstayid", "nursingchartid", "nursingchartoffset", "nursingchartentryoffset",
                                                  "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue"],
                  [[1, 1, 90, 95, "Heart Rate", "Heart Rate", "88"], [1, 2, 90, 95, "Invasive BP", "Invasive BP Mean", "58"],
                   [1, 3, 150, 150, "Non-Invasive BP", "Non-Invasive BP Mean", "66"], [1, 4, 400, 400, "Temperature", "Temperature (F)", "98.6"],
                   [2, 5, 90, 90, "Heart Rate", "Heart Rate", "70"]])
        write_csv(root / "lab.csv.gz", ["patientunitstayid", "labid", "labresultoffset", "labresultrevisedoffset", "labname", "labresult", "labmeasurenamesystem"],
                  [[1, 1, 80, 90, "lactate", "2.4", "mmol/L"], [1, 2, 300, 310, "bedside glucose", "140", "mg/dL"], [1, 3, 300, 310, "ALT (SGPT)", "40", "Units/L"]])
        write_csv(root / "respiratoryCare.csv.gz", ["respcareid", "patientunitstayid", "ventstartoffset", "ventendoffset", "priorventstartoffset", "priorventendoffset"],
                  [[1, 1, 0, 500, 0, 0]])
        write_csv(root / "hospital.csv.gz", ["hospitalid", "numbedscategory", "teachingstatus", "region"], [[7, ">= 500", "t", "Midwest"], [8, "<100", "f", "West"]])
        self.config = BuildConfig.load(source="eicu")
        self.adapter = EicuTimelineAdapter(root, FakeIdentity(), self.config, classifier=FakeClassifier())

    def tearDown(self):
        self.tmp.cleanup()

    def test_timeline(self):
        stays, events = run_adapter(self.adapter)
        s1 = kinds(events, "eicu:1")
        med = [k for k in s1 if k[0] in ("medication", "interruption")]
        # 0.1 → 0.2 titration, zero snapshot at 220 resumed at 250 (30 min) = interruption, stop at 600
        self.assertEqual(med, [("interruption", "", 220.0), ("medication", "INFUSION_START", 100.0), ("medication", "STOP", 600.0), ("medication", "TITRATE", 160.0)])
        start = next(e for e in events if e["stay_key"] == "eicu:1" and e.get("event_type") == "INFUSION_START")
        self.assertTrue(start["dose_available"]); self.assertAlmostEqual(start["dose"]["nee"], 0.1); self.assertEqual(start["drug_class"], "vasopressor_inotrope")
        self.assertIn(("fluid", "", 120.0), s1)
        self.assertIn(("ventilation", "", 0.0), s1)
        phys = {(e["target"], e.get("source")) for e in events if e["kind"] == "physiology" and e["stay_key"] == "eicu:1"}
        self.assertEqual(phys, {("heart_rate", None), ("blood_pressure.mean", "invasive"), ("blood_pressure.mean", "noninvasive"), ("body_temperature", None), ("blood_glucose", None)})
        labs = [e["analyte"] for e in events if e["kind"] == "lab"]
        self.assertEqual(labs, ["lactate", "glucose"])
        # stay 2: ml/hr propofol = running evidence only, no titration despite 10 → 20
        s2 = [k for k in kinds(events, "eicu:2") if k[0] == "medication"]
        self.assertEqual(s2, [("medication", "INFUSION_START", 100.0), ("medication", "STOP", 800.0)])
        self.assertEqual(stays["eicu:1"]["site"]["unit_quality"], "high"); self.assertEqual(stays["eicu:2"]["site"]["unit_quality"], "low")
        self.assertEqual((stays["eicu:1"]["weight_kg"], stays["eicu:1"]["height_cm"]), (80.0, 175.0))

    def test_samples_validate(self):
        stays, events = run_adapter(self.adapter)
        for key, stay in stays.items():
            ev = [e for e in events if e["stay_key"] == key]
            for public, private, _, _ in build_samples(stay, ev, self.config, "ds", FakeClassifier()):
                validate_input_record(public)
                validate_label(private)


def hexblob(values):
    words = [struct.pack("<f", v) if v is not None else b"\x00\x00\x00\x00" for v in values]
    return "0x" + b"".join(words).hex()


class SicdbTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        origin = 3600
        write_csv(root / "cases.csv.gz", ["CaseID", "PatientID", "ICUOffset", "TimeOfStay", "AgeOnAdmission", "Sex", "AdmissionUrgency",
                                          "WeightOnAdmission", "HeightOnAdmission", "OffsetOfDeath", "DischargeState"],
                  [[1, 10, origin, origin + 3000 * 60, 62, 900, 901, 75, 172, "", 902]])
        write_csv(root / "d_references.csv.gz", ["ReferenceGlobalID", "ReferenceValue", "ReferenceName", "ReferenceDescription", "ReferenceUnit", "LOINC_code"],
                  [[900, "Male", "Sex", "", "", ""], [901, "Urgent", "AdmissionUrgency", "", "", ""], [902, "Alive", "DischargeState", "", "", ""],
                   [2000, "Noradrenalin", "Drug", "", "g", ""], [2001, "Propofol 2%", "Drug", "", "g", ""], [2080, "NaCl 0,9% Perfusor", "Fluid", "", "ml", ""],
                   [2081, "Trinken", "Fluid", "", "ml", ""],
                   [700, "HeartRateECG", "SignalFloat", "", "", ""], [701, "BloodPressureArterialMAP", "SignalFloat", "", "", ""], [711, "PEEP", "SignalFloat", "", "", ""],
                   [702, "BloodPressureArterialSystolic", "SignalFloat", "", "", ""], [703, "BloodPressureArterialDiastolic", "SignalFloat", "", "", ""],
                   [704, "SPO2", "SignalFloat", "", "", ""], [705, "RespRate", "SignalFloat", "", "", ""], [706, "Temperature", "SignalFloat", "", "", ""],
                   [656, "Glukose (BGA)", "Laboratory", "", "mg/dl", "2345-7"], [454, "Lactat (BG) (ZL)", "Laboratory", "", "mmol/l", "2524-7"],
                   [2193, "State_0", "DrugGivenState", "", "", ""], [3000, "INBD", "HospitalUnit", "", "", ""], [3001, "NORM", "HospitalUnit", "", "", ""]])
        s = lambda m: origin + m * 60
        write_csv(root / "medication.csv.gz", ["id", "CaseID", "PatientID", "DrugID", "Offset", "OffsetDrugEnd", "IsSingleDose", "Amount", "AmountPerMinute", "GivenState"],
                  [[1, 1, 10, 2000, s(100), s(160), 0, "", 0.0000075, 2193],      # 7.5 µg/min = 0.1 µg/kg/min at 75 kg
                   [2, 1, 10, 2000, s(160), s(220), 0, "", 0.000015, 2193],
                   [3, 1, 10, 2000, s(250), s(600), 0, "", 0.000015, 2193],      # 30-min gap = interruption
                   [4, 1, 10, 2001, s(300), s(300) + 60, 1, 0.05, "", 2193],      # bolus 50 mg
                   [5, 1, 10, 2080, s(120), s(1000), 0, "", 1.6667, 2193],       # carrier fluid 100 ml/h
                   [6, 1, 10, 2081, s(130), s(130) + 60, 1, 200, "", 2193]])     # drinking → excluded
        write_csv(root / "data_float_h.csv.gz", ["id", "CaseID", "DataID", "Offset", "Val", "cnt", "rawdata"],
                  [[1, 1, 700, origin + 3600, 80, 60, hexblob([80.0] * 60)], [2, 1, 701, origin + 3600, 60, 60, hexblob([58.0] * 60)],
                   [3, 1, 711, origin, 5, 60, hexblob([5.0] * 60)], [4, 1, 711, origin + 3600, 5, 60, hexblob([5.0] * 60)]])
        write_csv(root / "laboratory.csv.gz", ["id", "CaseID", "LaboratoryID", "Offset", "LaboratoryValue", "LaboratoryType"],
                  [[1, 1, 656, s(90), 150, 1], [2, 1, 454, s(90), 3.1, 1]])
        write_csv(root / "unitlog.csv.gz", ["id", "CaseID", "Offset", "HospitalUnit"], [[1, 1, origin, 3000], [2, 1, origin + 3000 * 60, 3001]])
        self.config = BuildConfig.load(source="sicdb")
        self.adapter = SicdbTimelineAdapter(root, FakeIdentity(), self.config, classifier=FakeClassifier())

    def tearDown(self):
        self.tmp.cleanup()

    def test_timeline(self):
        stays, events = run_adapter(self.adapter)
        self.assertEqual((stays["sicdb:1"]["weight_kg"], stays["sicdb:1"]["height_cm"]), (75, 172)); self.assertEqual(stays["sicdb:1"]["exit_type"], "ICU_TRANSFER")
        med = [k for k in kinds(events) if k[0] in ("medication", "interruption")]
        self.assertEqual(med, [("interruption", "", 220.0), ("medication", "BOLUS", 300.0), ("medication", "INFUSION_START", 100.0),
                               ("medication", "STOP", 600.0), ("medication", "TITRATE", 160.0)])
        start = next(e for e in events if e.get("event_type") == "INFUSION_START")
        self.assertTrue(start["dose_available"]); self.assertEqual(start["dose"]["rate_std_unit"], "mcg/kg/min"); self.assertAlmostEqual(start["dose"]["rate_std"], 0.1, places=3)
        fluids = [e for e in events if e["kind"] == "fluid"]
        self.assertEqual([(f["category"], f["name"]) for f in fluids], [("carrier", "NaCl 0,9% Perfusor")])
        self.assertEqual([e["target"] for e in events if e["kind"] == "physiology" and e.get("sparse")], ["blood_glucose"])
        self.assertEqual([e["analyte"] for e in events if e["kind"] == "lab"], ["glucose", "lactate"])
        vent = [e for e in events if e["kind"] == "ventilation"]
        self.assertEqual([(v["t"], v["end"]) for v in vent], [(0, 120)])
        bp = [e for e in events if e["kind"] == "physiology" and e["target"] == "blood_pressure.mean"]
        self.assertTrue(bp and all(e["source"] == "invasive" for e in bp))


class MimicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "icu").mkdir(); (root / "hosp").mkdir()
        write_csv(root / "icu/icustays.csv.gz", ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"],
                  [[1, 100, 1000, "MICU", "2150-01-01 00:00:00", "2150-01-03 02:00:00"]])
        write_csv(root / "hosp/patients.csv.gz", ["subject_id", "gender", "anchor_age"], [[1, "F", 64]])
        write_csv(root / "hosp/admissions.csv.gz", ["hadm_id", "admission_type", "admission_location", "race", "marital_status", "deathtime"],
                  [[100, "EW EMER.", "EMERGENCY ROOM", "WHITE", "MARRIED", ""]])
        write_csv(root / "icu/d_items.csv.gz", ["itemid", "label", "abbreviation", "linksto", "category", "unitname", "param_type"],
                  [[221906, "Norepinephrine", "NE", "inputevents", "Medications", "mcg/kg/min", "Solution"],
                   [222168, "Propofol", "Prop", "inputevents", "Medications", "mg/kg/hour", "Solution"],
                   [225158, "NaCl 0.9%", "NS", "inputevents", "Fluids/Intake", "mL", "Solution"],
                   [220045, "Heart Rate", "HR", "chartevents", "Routine Vital Signs", "bpm", "Numeric"]])
        ie_cols = ["subject_id", "hadm_id", "stay_id", "starttime", "endtime", "storetime", "itemid", "amount", "amountuom", "rate", "rateuom", "orderid", "linkorderid",
                   "ordercategoryname", "ordercategorydescription", "patientweight", "statusdescription"]
        write_csv(root / "icu/inputevents.csv.gz", ie_cols,
                  [[1, 100, 1000, "2150-01-01 01:40:00", "2150-01-01 02:40:00", "2150-01-01 01:41:00", 221906, 4.8, "mg", 0.1, "mcg/kg/min", 1, 1, "01-Drips", "Continuous Med", 80, "ChangeDose/Rate"],
                   [1, 100, 1000, "2150-01-01 02:40:00", "2150-01-01 03:40:00", "2150-01-01 02:41:00", 221906, 9.6, "mg", 0.2, "mcg/kg/min", 2, 1, "01-Drips", "Continuous Med", 80, "Stopped"],
                   [1, 100, 1000, "2150-01-01 05:00:00", "2150-01-01 06:00:00", "2150-01-01 05:01:00", 222168, 400, "mg", 50, "mg/hour", 3, 3, "01-Drips", "Continuous Med", 80, "FinishedRunning"],
                   [1, 100, 1000, "2150-01-01 05:00:00", "2150-01-01 05:01:00", "2150-01-01 05:01:00", 222168, 20, "mg", "", "", 4, 4, "05-Med Bolus", "Drug Push", 80, "FinishedRunning"],
                   [1, 100, 1000, "2150-01-01 02:00:00", "2150-01-01 03:00:00", "2150-01-01 02:01:00", 225158, 500, "mL", 500, "mL/hour", 5, 5, "02-Fluids (Crystalloids)", "Continuous IV", 80, "FinishedRunning"]])
        write_csv(root / "icu/chartevents.csv.gz", ["subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime", "itemid", "value", "valuenum", "valueuom"],
                  [[1, 100, 1000, 9, "2150-01-01 01:30:00", "2150-01-01 01:35:00", 220045, "90", 90, "bpm"],
                   [1, 100, 1000, 9, "2150-01-01 01:30:00", "2150-01-01 01:35:00", 220052, "58", 58, "mmHg"],
                   [1, 100, 1000, 9, "2150-01-01 02:30:00", "2150-01-01 02:35:00", 220181, "66", 66, "mmHg"],
                   [1, 100, 1000, 9, "2150-01-01 02:30:00", "2150-01-01 02:35:00", 223761, "98.6", 98.6, "°F"],
                   [1, 100, 1000, 9, "2150-01-01 03:00:00", "2150-01-01 03:05:00", 225664, "140", 140, "mg/dL"],
                   [1, 100, 1000, 9, "2150-01-01 03:00:00", "2150-01-01 03:05:00", 220739, "4", 4, ""],
                   [1, 100, 1000, 9, "2150-01-01 00:10:00", "2150-01-01 00:15:00", 226730, "168", 168, "cm"]])
        write_csv(root / "icu/procedureevents.csv.gz", ["subject_id", "hadm_id", "stay_id", "starttime", "endtime", "itemid", "orderid"],
                  [[1, 100, 1000, "2150-01-01 00:30:00", "2150-01-01 10:00:00", 225792, 77]])
        write_csv(root / "hosp/labevents.csv.gz", ["labevent_id", "subject_id", "hadm_id", "specimen_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom"],
                  [[1, 1, 100, 5, 50813, "2150-01-01 01:00:00", "2150-01-01 01:20:00", "2.2", 2.2, "mmol/L"],
                   [2, 1, 100, 5, 50861, "2150-01-01 01:00:00", "2150-01-01 01:20:00", "30", 30, "IU/L"]])
        write_csv(root / "hosp/d_labitems.csv.gz", ["itemid", "label", "fluid", "category"], [[50813, "Lactate", "Blood", "Blood Gas"]])
        self.config = BuildConfig.load(source="mimic", mimic_prefilter=False)
        self.adapter = MimicTimelineAdapter(root, FakeIdentity(), self.config, classifier=FakeClassifier())

    def tearDown(self):
        self.tmp.cleanup()

    def test_timeline(self):
        stays, events = run_adapter(self.adapter)
        stay = stays["mimic:1000"]
        self.assertEqual(stay["exit_minute"], 50 * 60); self.assertEqual(stay["static_context"]["icu_unit"], "MICU")
        med = [k for k in kinds(events) if k[0] in ("medication", "interruption")]
        self.assertEqual(med, [("medication", "BOLUS", 300.0), ("medication", "INFUSION_START", 100.0), ("medication", "INFUSION_START", 300.0),
                               ("medication", "STOP", 220.0), ("medication", "STOP", 360.0), ("medication", "TITRATE", 160.0)])
        ne = next(e for e in events if e.get("event_type") == "TITRATE")
        self.assertEqual((ne["direction"], ne["rate_prev"]), ("UP", 0.1)); self.assertTrue(ne["dose_available"])
        prop = next(e for e in events if e.get("event_type") == "INFUSION_START" and e["name"] == "propofol")
        self.assertEqual(prop["dose"]["rate_std_unit"], "mcg/kg/h"); self.assertAlmostEqual(prop["dose"]["rate_std"], 625.0)
        self.assertEqual([(f["category"], f["rate"]) for f in events if f["kind"] == "fluid"], [("crystalloid", 500.0)])
        phys = {(e["target"], e.get("source")) for e in events if e["kind"] == "physiology"}
        self.assertEqual(phys, {("heart_rate", None), ("blood_pressure.mean", "invasive"), ("blood_pressure.mean", "noninvasive"), ("body_temperature", None), ("blood_glucose", None)})
        temp = next(e for e in events if e.get("target") == "body_temperature")
        self.assertAlmostEqual(temp["value"], 37.0, places=1); self.assertEqual(temp["available"], 155.0)
        self.assertEqual([e["analyte"] for e in events if e["kind"] == "lab"], ["lactate"])
        self.assertEqual([(v["t"], v["end"], v["mode"]) for v in events if v["kind"] == "ventilation"], [(30.0, 600.0, "invasive")])

    def test_samples_validate(self):
        stays, events = run_adapter(self.adapter)
        stay = stays["mimic:1000"]
        samples = list(build_samples(stay, events, self.config, "ds", FakeClassifier()))
        self.assertTrue(samples)
        for public, private, _, _ in samples:
            validate_input_record(public)
            validate_label(private)
        sc = samples[0][0]["input"]["static_context"]
        self.assertEqual((sc["weight_kg"], sc["height_cm"]), (80.0, 168.0)); self.assertNotIn("site", sc)
        self.assertEqual(sum(p["label"]["origin_type"] == "post_decision" for _, p, _, _ in samples), 5)   # five decisions


if __name__ == "__main__":
    unittest.main()
