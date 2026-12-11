"""Coarse drug classes shared by the builder, the evaluators and the models.

One lexicon, three users: ``data_process.common.tags`` tags origins and decision members with it, the T2
substitution read-out uses the direction a class is expected to move a target, and the models encode decisions as
*class × action*.  ATC level-3/4 prefixes decide when the frozen Drug
Knowledge Base knows the identity; the ingredient-name fallback covers LOCAL
identities (eICU / SICdb drugs the frozen resolver does not carry) and the
model-visible item strings, which are names, not identifiers.

The classes are deliberately coarse (seven + other): they are stratification and
conditioning coordinates, not a pharmacology ontology.
"""

from __future__ import annotations

from typing import Iterable, Mapping

DRUG_CLASSES: tuple[str, ...] = (
    "vasopressor_inotrope",
    "sedation_analgesia",
    "anticoagulant",
    "insulin",
    "antiarrhythmic_rate_control",
    "antihypertensive_vasodilator",
    "other",
)
OTHER_CLASS = "other"

# ATC level-3/4 prefixes per class (checked in this order).
DRUG_CLASS_ATC: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vasopressor_inotrope", ("C01CA", "H01BA", "C01CE", "C01CX")),
    ("sedation_analgesia", ("N01AH", "N01AX", "N02AA", "N02AB", "N02AX", "N05CD", "N05CM", "N05BA", "N01AB")),
    ("anticoagulant", ("B01AB", "B01AE", "B01AC", "B01AD", "B01AX", "B01AF")),
    ("insulin", ("A10AB", "A10AC", "A10AD", "A10AE", "A10A")),
    ("antiarrhythmic_rate_control", ("C01BD", "C01BA", "C01BC", "C07AB", "C08DA", "C01AA")),
    ("antihypertensive_vasodilator", ("C02DB", "C02DD", "C02AC", "C01DA", "C08CA", "C02CA")),
)

# Ingredient-name fallback (substring match on the casefolded name).
DRUG_CLASS_NAMES: Mapping[str, tuple[str, ...]] = {
    "vasopressor_inotrope": ("norepinephrine", "noradrenalin", "epinephrine", "adrenalin", "vasopressin", "phenylephrine",
                             "dopamine", "dobutamine", "milrinone", "levosimendan", "terlipressin"),
    "sedation_analgesia": ("propofol", "midazolam", "lorazepam", "dexmedetomidine", "fentanyl", "sufentanil", "remifentanil",
                           "alfentanil", "morphine", "hydromorphone", "ketamine", "esketamine", "piritramide", "piritramid",
                           "clonidine", "thiopental", "metamizole", "metamizol", "lidocaine"),
    "anticoagulant": ("heparin", "argatroban", "bivalirudin", "enoxaparin", "dalteparin", "fondaparinux"),
    "insulin": ("insulin",),
    "antiarrhythmic_rate_control": ("amiodarone", "esmolol", "diltiazem", "landiolol", "metoprolol", "digoxin", "verapamil"),
    "antihypertensive_vasodilator": ("nitroglycerin", "glyceryl trinitrate", "nitroprusside", "nicardipine", "clevidipine",
                                     "urapidil", "labetalol", "hydralazine", "nifedipine"),
}

# Expected direction of a *started* (or up-titrated) infusion on the eight targets over the first hours (+1 up, -1 down,
# absent = no expectation); a stop / down-titration flips the sign.  Deliberately conservative: only directions a
# bedside clinician would state without hedging.  The T2 substitution read-out compares a model's response with it
# ("pharmacological plausibility", not a causal truth).
EXPECTED_DIRECTION: Mapping[str, Mapping[str, int]] = {
    "vasopressor_inotrope": {"blood_pressure.mean": +1, "blood_pressure.systolic": +1, "blood_pressure.diastolic": +1},
    "antihypertensive_vasodilator": {"blood_pressure.mean": -1, "blood_pressure.systolic": -1, "blood_pressure.diastolic": -1},
    "sedation_analgesia": {"heart_rate": -1, "respiratory_rate": -1, "blood_pressure.mean": -1},
    "antiarrhythmic_rate_control": {"heart_rate": -1},
    "insulin": {"blood_glucose": -1},
}
# A class with no expected effect on any target — the "irrelevant drug" of the T2 substitution test.
NEGATIVE_CONTROL_CLASSES: tuple[str, ...] = ("anticoagulant",)
ACTION_SIGN = {"start": +1, "up": +1, "stop": -1, "down": -1}

# Pharmacological onset (hours) of a class on a target: before this lag no drug effect should be visible, so a change in
# the prediction at the first knot that sees the action, when that knot comes earlier than the onset, is the model
# rewriting its estimate of the patient's *current* state from the action (R7, "onset jump").  Conservative, by
# bedside experience: continuous vasoactive and sedative infusions act within minutes, rate-control drugs within a
# quarter hour, intravenous insulin lowers glucose measurably after about half an hour.
ONSET_HOURS: Mapping[str, Mapping[str, float]] = {
    "vasopressor_inotrope": {"blood_pressure.mean": 0.1, "blood_pressure.systolic": 0.1, "blood_pressure.diastolic": 0.1},
    "antihypertensive_vasodilator": {"blood_pressure.mean": 0.1, "blood_pressure.systolic": 0.1, "blood_pressure.diastolic": 0.1},
    "sedation_analgesia": {"heart_rate": 0.1, "respiratory_rate": 0.1, "blood_pressure.mean": 0.1},
    "antiarrhythmic_rate_control": {"heart_rate": 0.25},
    "insulin": {"blood_glucose": 0.5},
}

# Titration targets: the variable a class is titrated *on* — the one whose deviation is the indication for the decision
# (vasopressors on blood pressure, insulin on glucose, …).  In the record, the indication moves that variable in the
# direction opposite to the drug's effect (a vasopressor is started when MAP is low; insulin when glucose is high), so
# only on these cells do "action as evidence" and "action as cause" predict opposite directions (R8).  Expected cells
# off the titration target (sedation → MAP) carry little indication signal and are reported separately.
TITRATION_TARGETS: Mapping[str, tuple[str, ...]] = {
    "vasopressor_inotrope": ("blood_pressure.mean", "blood_pressure.systolic", "blood_pressure.diastolic"),
    "antihypertensive_vasodilator": ("blood_pressure.mean", "blood_pressure.systolic", "blood_pressure.diastolic"),
    "sedation_analgesia": ("heart_rate", "respiratory_rate"),
    "antiarrhythmic_rate_control": ("heart_rate",),
    "insulin": ("blood_glucose",),
}


def onset_hours(drug_class: str, target: str) -> float | None:
    """Onset lag of ``drug_class`` on ``target``; None when the class has no expected effect there."""
    return ONSET_HOURS.get(drug_class, {}).get(target)


def is_titration_target(drug_class: str, target: str) -> bool:
    return target in TITRATION_TARGETS.get(drug_class, ())


def classify_atc(codes: Iterable[str]) -> str | None:
    codes = set(codes)
    for cls, prefixes in DRUG_CLASS_ATC:
        if any(code.startswith(prefix) for code in codes for prefix in prefixes):
            return cls
    return None


def classify_name(name: str | None) -> str:
    text = (name or "").casefold()
    for cls, names in DRUG_CLASS_NAMES.items():
        if any(n in text for n in names):
            return cls
    return OTHER_CLASS


def classify(name: str | None = None, atc_levels: Mapping[str, Iterable[str]] | None = None) -> str:
    """ATC first (level4 ∪ level3 codes), then the ingredient-name fallback."""
    if atc_levels:
        cls = classify_atc(set(atc_levels.get("level4") or ()) | set(atc_levels.get("level3") or ()))
        if cls:
            return cls
    return classify_name(name)


def medication_name(item: str | None) -> str:
    """The medication name part of a model-visible item string ('norepinephrine: 5 mcg/min')."""
    return str(item or "").partition(":")[0].strip()


def expected_sign(drug_class: str, action: str, target: str) -> int:
    """Expected sign of the change of ``target`` after a decision member (``action`` ∈ start / stop / up / down)."""
    return ACTION_SIGN.get(action, 0) * EXPECTED_DIRECTION.get(drug_class, {}).get(target, 0)


__all__ = ["DRUG_CLASSES", "DRUG_CLASS_ATC", "DRUG_CLASS_NAMES", "EXPECTED_DIRECTION", "NEGATIVE_CONTROL_CLASSES", "ONSET_HOURS",
           "OTHER_CLASS", "TITRATION_TARGETS", "classify", "classify_atc", "classify_name", "expected_sign", "is_titration_target",
           "medication_name", "onset_hours"]
