"""The laboratory panel (configs/lab_panel.json): one analyte vocabulary for three libraries."""

import json
import re

from .util import CONFIGS_DIR

LAB_PANEL_PATH = CONFIGS_DIR / "lab_panel.json"


class LabPanel:
    def __init__(self, path=LAB_PANEL_PATH):
        self.panel = json.loads(path.read_text(encoding="utf-8"))["panel"]
        self.by_mimic_itemid = {int(i): a for a, spec in self.panel.items() for i in spec.get("mimic_itemids", [])}
        self.by_eicu_name = {n.casefold(): a for a, spec in self.panel.items() for n in spec.get("eicu_labnames", [])}
        self.by_loinc = {c: a for a, spec in self.panel.items() for c in spec.get("loinc", [])}
        self.sicdb_regex = {a: re.compile(spec["sicdb_regex"], re.I) for a, spec in self.panel.items() if spec.get("sicdb_regex")}

    def unit(self, analyte):
        return self.panel[analyte]["unit"]

    def mimic(self, itemid):
        try:
            return self.by_mimic_itemid.get(int(itemid))
        except (TypeError, ValueError):
            return None

    def eicu(self, labname):
        return self.by_eicu_name.get(str(labname or "").strip().casefold())

    def sicdb(self, loinc_code, name):
        analyte = self.by_loinc.get(str(loinc_code or "").strip())
        if analyte:
            return analyte
        text = str(name or "").strip()
        for a, pattern in self.sicdb_regex.items():
            if pattern.search(text):
                return a
        return None


__all__ = ["LAB_PANEL_PATH", "LabPanel"]
