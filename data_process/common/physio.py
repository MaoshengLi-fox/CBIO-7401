"""Physiology targets: catalog names, unit text and plausible bounds (``configs/physio_config.json``)."""

import json

from .contract import TARGET_UNITS
from .util import CONFIGS_DIR

PHYSIO_CONFIG = CONFIGS_DIR / "physio_config.json"

# target (| source) -> (catalog item name, unit text in item strings). Blood pressure keeps the
# arterial / noninvasive catalog names; ``catalog_key`` maps a physiology event to its entry.
CATALOG = {
    "heart_rate": ("Heart Rate", "bpm"),
    "blood_pressure.systolic|arterial": ("Arterial Blood Pressure systolic", "mmHg"),
    "blood_pressure.diastolic|arterial": ("Arterial Blood Pressure diastolic", "mmHg"),
    "blood_pressure.mean|arterial": ("Arterial Blood Pressure mean", "mmHg"),
    "blood_pressure.systolic|noninvasive": ("Non Invasive Blood Pressure systolic", "mmHg"),
    "blood_pressure.diastolic|noninvasive": ("Non Invasive Blood Pressure diastolic", "mmHg"),
    "blood_pressure.mean|noninvasive": ("Non Invasive Blood Pressure mean", "mmHg"),
    "oxygen_saturation": ("O2 saturation pulseoxymetry", "%"),
    "respiratory_rate": ("Respiratory Rate", "insp/min"),
    "body_temperature": ("Temperature Celsius", "°C"),
    "blood_glucose": ("Glucose (whole blood)", "mg/dL"),
}


def catalog_key(target, source=None):
    if target.startswith("blood_pressure."):
        return f"{target}|{'arterial' if source == 'invasive' else 'noninvasive'}"
    return target


def default_bounds(path=None):
    """Plausible [low, high] per target from the physiology config (all eight targets required)."""
    payload = json.loads((path or PHYSIO_CONFIG).read_text(encoding="utf-8"))
    bounds = {t: [float(b[0]), float(b[1])] for t, b in payload["bounds"].items() if t in TARGET_UNITS}
    missing = set(TARGET_UNITS) - set(bounds)
    if missing:
        raise ValueError(f"{PHYSIO_CONFIG.name} lacks bounds for {sorted(missing)}")
    return bounds


__all__ = ["CATALOG", "PHYSIO_CONFIG", "catalog_key", "default_bounds"]
