"""Dose handling: unit parsing, class-wise standardisation, norepinephrine equivalents, dose bins.

Design (``docs/DATA_PIPELINE.md``): raw value and unit are always kept; the
standardised rate is added when the unit can be converted to the class' standard
unit (``configs/dose_units.json``) — mass ↔ mass, unit ↔ unit, with a body weight
when the standard unit is per kg.  Failure never drops an event, it only sets
``dose_available = False``.  Dose bins are per-drug quantile cut points computed once
on the MIMIC training split and shared by every library.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
import json
import math
from pathlib import Path
import re

from .util import CONFIGS_DIR

DOSE_UNITS_PATH = CONFIGS_DIR / "dose_units.json"

_MASS = {"g": 1e6, "gm": 1e6, "gram": 1e6, "grams": 1e6, "mg": 1e3, "mcg": 1.0, "ug": 1.0, "µg": 1.0, "μg": 1.0, "ng": 1e-3,
         "microgram": 1.0, "micrograms": 1.0, "milligram": 1e3, "milligrams": 1e3, "nanogram": 1e-3, "nanograms": 1e-3}
_UNIT = {"unit": 1.0, "units": 1.0, "u": 1.0, "iu": 1.0, "ie": 1.0, "international units": 1.0}
_OTHER = {"meq": ("meq", 1.0), "mmol": ("mmol", 1.0), "ml": ("ml", 1.0), "mls": ("ml", 1.0), "cc": ("ml", 1.0), "l": ("ml", 1000.0)}
_TIME = {"min": 1.0, "minute": 1.0, "minutes": 1.0, "hr": 60.0, "h": 60.0, "hour": 60.0, "hours": 60.0, "day": 1440.0, "d": 1440.0}


class ParsedUnit:
    """A rate unit reduced to (dimension, per_kg, factor to base-per-minute)."""
    __slots__ = ("dimension", "per_kg", "factor", "text")

    def __init__(self, dimension, per_kg, factor, text):
        self.dimension, self.per_kg, self.factor, self.text = dimension, per_kg, factor, text

    def __repr__(self):
        return f"ParsedUnit({self.text!r}: {self.dimension}{'/kg' if self.per_kg else ''}/min x{self.factor:g})"


def parse_rate_unit(text):
    """'mcg/kg/min' → ParsedUnit(mass, per_kg, 1.0); 'mg/hr' → (mass, no kg, 1000/60); None if not a rate."""
    raw = str(text or "").strip().casefold().replace("µ", "u").replace("μ", "u")
    raw = re.sub(r"\s+", "", raw)
    m = re.fullmatch(r"([a-z]+)(/kg)?/([a-z]+)", raw)
    if not m:
        return None
    amount, kg, clock = m.groups()
    if clock not in _TIME:
        return None
    per_min = 1.0 / _TIME[clock]
    if amount in _MASS:
        return ParsedUnit("mass", bool(kg), _MASS[amount] * per_min, raw)
    if amount in _UNIT:
        return ParsedUnit("unit", bool(kg), _UNIT[amount] * per_min, raw)
    if amount in _OTHER:
        dim, factor = _OTHER[amount]
        return ParsedUnit(dim, bool(kg), factor * per_min, raw)
    return None


def _standard_spec(standard_unit):
    parsed = parse_rate_unit(standard_unit)
    if parsed is None:
        raise ValueError(f"invalid standard unit {standard_unit!r}")
    return parsed


class DoseStandardizer:
    def __init__(self, path=DOSE_UNITS_PATH):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.standard_units = payload["standard_units"]
        self.nee = {k: v for k, v in payload["norepinephrine_equivalent"].items() if not k.startswith("_")}
        self.quantiles = tuple(payload.get("dose_bin_quantiles", (0.2, 0.4, 0.6, 0.8)))

    def standard_unit(self, drug_class, dimension):
        table = self.standard_units.get(drug_class) or self.standard_units["other"]
        return table.get(dimension) or self.standard_units["other"].get(dimension)

    def standardize(self, rate_raw, unit_raw, *, drug_class, weight_kg=None, drug_name=""):
        """Return the dose dict stored on every medication event."""
        out = {"rate_raw": None if rate_raw is None else float(rate_raw), "rate_unit_raw": (unit_raw or "").strip() or None,
               "rate_std": None, "rate_std_unit": None, "dose_available": False, "nee": None, "reason": None}
        if rate_raw is None or not math.isfinite(float(rate_raw)) or float(rate_raw) < 0:
            out["reason"] = "no_rate"
            return out
        parsed = parse_rate_unit(unit_raw)
        if parsed is None:
            out["reason"] = "unparseable_unit"
            return out
        if parsed.dimension == "ml":
            out["reason"] = "volume_rate_without_concentration"
            return out
        std_text = self.standard_unit(drug_class or "other", parsed.dimension)
        if std_text is None:
            out["reason"] = "no_standard_unit_for_dimension"
            return out
        std = _standard_spec(std_text)
        value = float(rate_raw) * parsed.factor          # base units per minute (per kg if parsed.per_kg)
        if std.per_kg and not parsed.per_kg:
            if not weight_kg or weight_kg <= 0:
                out["reason"] = "weight_required"
                return out
            value = value / float(weight_kg)
        elif parsed.per_kg and not std.per_kg:
            if not weight_kg or weight_kg <= 0:
                out["reason"] = "weight_required"
                return out
            value = value * float(weight_kg)
        out["rate_std"], out["rate_std_unit"], out["dose_available"] = round(value / std.factor, 6), std_text, True
        out["nee"] = self.norepinephrine_equivalent(drug_name, out["rate_std"], std_text)
        return out

    def norepinephrine_equivalent(self, drug_name, rate_std, rate_std_unit):
        key = self._nee_key(drug_name)
        if key is None or rate_std is None:
            return None
        spec = self.nee[key]
        want, have = parse_rate_unit(spec["per"]), parse_rate_unit(rate_std_unit)
        if want is None or have is None or want.dimension != have.dimension or want.per_kg != have.per_kg:
            return None
        return round(rate_std * have.factor / want.factor * spec["coef"], 6)

    def _nee_key(self, drug_name):
        text = str(drug_name or "").casefold()
        for key in sorted(self.nee, key=len, reverse=True):
            if key in text and not (key == "epinephrine" and "norepinephrine" in text):
                return key
        return None


class DoseBins:
    """Per-drug quantile cut points (from the MIMIC train split), shared by every library."""

    def __init__(self, cuts=None):
        self.cuts = {k: list(map(float, v)) for k, v in (cuts or {}).items()}

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.is_file():
            return cls()
        payload = json.loads(p.read_text(encoding="utf-8"))
        return cls(payload.get("cuts", payload))

    def bin(self, drug_key, rate_std):
        cuts = self.cuts.get(str(drug_key))
        if not cuts or rate_std is None:
            return None
        return bisect.bisect_right(cuts, float(rate_std)) + 1   # 1..len(cuts)+1

    @staticmethod
    def compute(pairs, quantiles=(0.2, 0.4, 0.6, 0.8), min_count=50):
        """``pairs``: iterable of (drug_key, rate_std) → {drug_key: [cut, …]} for drugs with ≥ min_count values."""
        values = defaultdict(list)
        for key, rate in pairs:
            if rate is not None and math.isfinite(rate) and rate > 0:
                values[str(key)].append(float(rate))
        cuts = {}
        for key, xs in values.items():
            if len(xs) < min_count:
                continue
            xs.sort()
            qs = [xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))] for q in quantiles]
            if len(set(qs)) == len(qs):
                cuts[key] = [round(q, 6) for q in qs]
        return cuts

    def to_payload(self, **meta):
        return {"schema_version": "jab_v6_dose_bins_1.0", **meta, "cuts": dict(sorted(self.cuts.items()))}


__all__ = ["DOSE_UNITS_PATH", "DoseBins", "DoseStandardizer", "ParsedUnit", "parse_rate_unit"]
