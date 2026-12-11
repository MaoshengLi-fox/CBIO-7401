"""The contract as the builders see it — one source: ``rxphys.contract.jab``.

Targets, units, knots, the history window, the medication vocabulary and the schema identifiers come from the contract;
the builders never redefine them.  Added here is builder-side vocabulary only: timeline event kinds, fluid categories,
the lab panel and the text constants of the model-visible rendering.
"""

from .util import rxphys_root

rxphys_root()

from rxphys.contract.jab import (  # noqa: E402
    BLOOD_PRESSURE_SOURCES, BLOOD_PRESSURE_TARGETS, CHANGE_EVENT_TYPES, CONTRACT_VERSION, DATASET_SCHEMA, DECISION_ACTIONS,
    DECISION_TIME_BINS_MINUTES, EVENT_SCOPE, EVENT_TYPE_TO_ACTION_TYPE, GLUCOSE, HISTORY_WINDOW_HOURS, HORIZON_HOURS, INPUT_SCHEMA,
    LABEL_MEMBER_ACTIONS, LABEL_SCHEMA, PREDICTION_GRID_HOURS, PROFILE, SPARSE_TARGETS, TAG_SCHEMA, TARGET_ORDER, TARGET_UNITS,
    decision_time_bin,
)
from rxphys.contract.drug_classes import DRUG_CLASSES  # noqa: E402

HORIZON_MINUTES = int(HORIZON_HOURS * 60)
HISTORY_MINUTES = int(HISTORY_WINDOW_HOURS * 60)
CURRENT_PHYSIOLOGY_MINUTES = HORIZON_MINUTES   # latest value within the last 6 h counts as "current"

# Timeline event kinds (``event["kind"]``).
KIND_PHYSIOLOGY = "physiology"
KIND_LAB = "lab"
KIND_MEDICATION = "medication"
KIND_INTERRUPTION = "interruption"
KIND_FLUID = "fluid"
KIND_VENTILATION = "ventilation"
EVENT_KINDS = (KIND_PHYSIOLOGY, KIND_LAB, KIND_MEDICATION, KIND_INTERRUPTION, KIND_FLUID, KIND_VENTILATION)

FLUID_CATEGORIES = ("crystalloid", "colloid", "blood_product", "nutrition", "carrier", "electrolyte", "other_fluid")
LAB_PANEL = ("lactate", "glucose", "potassium", "sodium", "chloride", "bicarbonate", "creatinine", "bun", "hemoglobin",
             "wbc", "platelets", "ph", "pco2", "po2")

# Model-visible rendering vocabulary.
INFUSION_ADMINISTRATION_TYPE = "IV Infusion"
INFUSION_ROUTE_TEXT = "IV DRIP"
MAINTENANCE_TYPE = "Standard Maintenance Medication"
BOLUS_TYPE = "Bolus Dose from IV Drip"
PHYSIOLOGY_CATEGORY = "Routine Vital Signs"
LAB_CATEGORY = "Laboratory"
FLUID_CATEGORY_TEXT = "Fluids"
INTERRUPTION_CATEGORY_TEXT = "Infusion Interruption"
VENTILATION_CATEGORY_TEXT = "Respiratory Support"

__all__ = [
    "BLOOD_PRESSURE_SOURCES", "BLOOD_PRESSURE_TARGETS", "BOLUS_TYPE", "CHANGE_EVENT_TYPES", "CONTRACT_VERSION", "CURRENT_PHYSIOLOGY_MINUTES",
    "DATASET_SCHEMA", "DECISION_ACTIONS", "DECISION_TIME_BINS_MINUTES", "DRUG_CLASSES", "EVENT_KINDS", "EVENT_SCOPE",
    "EVENT_TYPE_TO_ACTION_TYPE", "FLUID_CATEGORIES", "FLUID_CATEGORY_TEXT", "GLUCOSE", "HISTORY_MINUTES", "HORIZON_MINUTES",
    "INFUSION_ADMINISTRATION_TYPE", "INFUSION_ROUTE_TEXT", "INPUT_SCHEMA", "INTERRUPTION_CATEGORY_TEXT", "KIND_FLUID",
    "KIND_INTERRUPTION", "KIND_LAB", "KIND_MEDICATION", "KIND_PHYSIOLOGY", "KIND_VENTILATION", "LAB_CATEGORY", "LAB_PANEL",
    "LABEL_MEMBER_ACTIONS", "LABEL_SCHEMA", "MAINTENANCE_TYPE", "PHYSIOLOGY_CATEGORY", "PREDICTION_GRID_HOURS", "PROFILE",
    "SPARSE_TARGETS", "TAG_SCHEMA", "TARGET_ORDER", "TARGET_UNITS", "VENTILATION_CATEGORY_TEXT", "decision_time_bin",
]
