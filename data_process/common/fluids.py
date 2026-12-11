"""Fluid sub-categorisation for the history (configs/fluid_aliases.json).

Fluids are context, never anchors: crystalloids, colloids, blood products, nutrition
and drug carriers are the most direct evidence of the *indication* behind a
vasoactive infusion, which is why they enter the history.
"""

import json
import re

from .util import CONFIGS_DIR

FLUID_ALIASES_PATH = CONFIGS_DIR / "fluid_aliases.json"
ORDER = ("blood_product", "colloid", "nutrition", "electrolyte", "carrier", "crystalloid")   # first match wins


class FluidClassifier:
    def __init__(self, path=FLUID_ALIASES_PATH):
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.patterns = {cat: [re.compile(p, re.I) for p in payload["categories"].get(cat, [])] for cat in ORDER}
        self.excluded = [re.compile(p, re.I) for p in payload.get("excluded", [])]

    def classify(self, name):
        """→ category string, "other_fluid", or None (excluded / not a fluid)."""
        text = str(name or "")
        if not text.strip() or any(p.search(text) for p in self.excluded):
            return None
        for cat in ORDER:
            if any(p.search(text) for p in self.patterns[cat]):
                return cat
        return "other_fluid"


__all__ = ["FLUID_ALIASES_PATH", "FluidClassifier"]
