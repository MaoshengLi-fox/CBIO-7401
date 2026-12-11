"""SICdb drug-name aliases: German / brand spellings → names the frozen resolver accepts.

``aliases.json`` holds the rule-generated German→English candidates that were verified
one by one against the frozen resolver (2026-09-15); the manual table below takes
precedence.  Anything not covered falls through to a ``LOCAL:sicdb:<slug>`` identity.
"""

import json
from pathlib import Path

# Exact casefolded spellings only; the target must be accepted by the frozen resolver.
MANUAL_ALIASES = {
    "norepinephrin": "norepinephrine", "phenylephrin": "phenylephrine", "furosemid": "furosemide",
    "clonidin": "clonidine", "dobutamin": "dobutamine", "dexmedetomidin": "dexmedetomidine",
    "lidocain": "lidocaine", "lidocain 2%": "lidocaine", "amiodaron": "amiodarone",
    "hydrocortison": "hydrocortisone", "glyceroltrinitrat": "nitroglycerin", "epinephrin": "epinephrine",
    "natriumnitroprussid": "nitroprusside", "nifedipin": "nifedipine", "morphin": "morphine",
    "ropivacain": "ropivacaine", "ropivacain 0.2%": "ropivacaine", "thiamin": "thiamine",
    "tranexams": "tranexamic acid", "n-acetylcystein": "acetylcysteine", "phytmenadion": "phytonadione",
    "pantoprazol": "pantoprazole", "esomeprazol": "esomeprazole", "metoprolol": "metoprolol",
    "ketamin": "ketamine", "milrinon": "milrinone", "vasopressin": "vasopressin",
    "propofol 2%": "propofol", "propofol 1%": "propofol", "insulin": "insulin, regular, human",
    "heparin": "heparin", "argatroban": "argatroban", "labetalol": "labetalol", "esmolol": "esmolol",
    "midazolam": "midazolam", "fentanyl": "fentanyl", "adrenalin": "epinephrine", "noradrenalin": "norepinephrine",
    "calciumglukonat 10%": "calcium gluconate", "calciumgluconat": "calcium gluconate",
    "magnesiumsulfat": "magnesium sulfate", "kaliumchlorid": "potassium chloride",
    "natriumbikarbonat 8,4%": "sodium bicarbonate", "natriumbikarbonat 1,4%": "sodium bicarbonate",
}

ALIAS_FILE = Path(__file__).with_name("aliases.json")


def load_aliases():
    generated = json.loads(ALIAS_FILE.read_text(encoding="utf-8")) if ALIAS_FILE.is_file() else {}
    return {**generated, **MANUAL_ALIASES}
