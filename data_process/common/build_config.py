"""Build configuration for a library → dataset run.

Defaults live in ``data_process/configs/<library>.json`` (the design parameters of ``docs/TASK_DEFINITION.md``: decision
window, restart gap, origins, visibility, grids, bounds), so every parameter that shapes a frozen dataset is a readable,
diff-able file.  ``--config`` and CLI flags override on top.  Library-specific fields are namespaced (``eicu_…``,
``sicdb_…``, ``mimic_…``) and ignored by the other adapters.
"""

from dataclasses import asdict, dataclass, field, fields
import json
import re
from pathlib import Path

from .contract import EVENT_SCOPE, TARGET_UNITS
from .physio import default_bounds
from .util import CONFIGS_DIR, stable_fraction

LIBRARIES = ("eicu", "sicdb", "mimic")


def library_defaults(library):
    path = CONFIGS_DIR / f"{library}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@dataclass(frozen=True)
class BuildConfig:
    source: str = "eicu"
    dataset_id: str = "jab_eicu_v7"
    split_seed: str = "jab-v6-20260924"   # frozen: the train / validation / test split of every v7 dataset derives from it
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    event_scope: str = EVENT_SCOPE
    # ---- decision = regimen difference over a decision window ----
    decision_window_minutes: float = 10.0        # window opens at the first regimen change, fixed length, no chaining
    rate_relative_tolerance: float = 0.01        # rates within this relative tolerance are the same rate
    restart_gap_minutes: float = 60.0            # STOP after a gap > this; (gap_tolerance, gap] = INTERRUPTION (all libraries)
    interval_gap_tolerance_minutes: float = 1.0  # touching intervals
    short_infusion_minutes: float = 30.0         # START..STOP chain ≤ this with no titration → one BOLUS (IV_intermittent)
    pre_admission_history_minutes: float = 1440.0  # medication records starting up to this long before ICU admission stay on the timeline
    # ---- cohort ----
    min_icu_minutes: float = 360.0
    min_age: float = 18.0
    min_history_minutes: float = 60.0
    min_post_cutoff_minutes: float = 30.0
    # ---- history context ----
    include_fluids: bool = True
    include_ventilation: bool = True
    include_glucose: bool = True
    # ---- tags ----
    hospital_unit_quality_threshold: float = 0.5  # eICU: share of dose-available infusion rows per hospital
    dose_bins_path: str = ""                      # data/jab_mimic_v7/dose_bins_v7.json (the MIMIC train split defines the bins)
    # ---- origins ----
    origins_time_per_stay: int = 10               # uniform-in-time origins per stay (every split)
    origins_decision_per_stay: int = 5            # post-decision origins per stay (decision cutoffs, sampled without replacement)
    origin_seed: str = "jab-v7-origins-20260930"
    visibility: str = "measured"                  # history filter: measured = measurement time; available = charting / entry time
    write_available_variant: bool = True          # also write input.available_time.jsonl for the val / test splits
    # ---- library specific ----
    eicu_snapshot_hold_minutes: float = 60.0      # zero-order hold after the last positive pump snapshot
    sicdb_physiology_grid_minutes: int = 60       # one real minute value per grid step in the history (MIMIC charting density)
    sicdb_gold_grid_minutes: int = 15             # finer gold grid so short boundaries still receive observations
    sicdb_physiology_snap_minutes: int = 5
    sicdb_verify_source_checksums: bool = False
    mimic_prefilter: bool = True                  # zcat|awk slices of the big MIMIC tables into work_root
    mimic_tolerate_truncated: bool = False        # dev only: accept a truncated inputevents.csv.gz (lock records scan_complete=false)
    # Plausible [low, high] per target; defaults from configs/physio_config.json, then
    # ``physiology_bounds_overrides`` from configs/<library>.json (e.g. SICdb temperature 32 °C).
    physiology_bounds: dict = field(default_factory=default_bounds)
    physiology_bounds_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source not in LIBRARIES:
            raise ValueError(f"source must be one of {LIBRARIES}")
        if self.visibility not in ("measured", "available"):
            raise ValueError("visibility must be measured or available")
        if self.origins_time_per_stay < 0 or self.origins_decision_per_stay < 0:
            raise ValueError("origins per stay cannot be negative")
        if self.event_scope != EVENT_SCOPE:
            raise ValueError(f"event_scope must be {EVENT_SCOPE!r}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", self.dataset_id):
            raise ValueError("dataset_id must be a safe opaque identifier")
        if not 0 < self.train_fraction < 1 or self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("Split fractions must leave a positive test fraction")
        if self.decision_window_minutes <= 0:
            raise ValueError("decision_window_minutes must be positive")
        if not 0 <= self.rate_relative_tolerance < 1:
            raise ValueError("rate_relative_tolerance must be in [0,1)")
        if self.restart_gap_minutes <= self.interval_gap_tolerance_minutes:
            raise ValueError("restart_gap_minutes must exceed interval_gap_tolerance_minutes")
        if not 0 <= self.hospital_unit_quality_threshold <= 1:
            raise ValueError("hospital_unit_quality_threshold must be in [0,1]")
        if self.sicdb_physiology_grid_minutes % self.sicdb_gold_grid_minutes:
            raise ValueError("sicdb_physiology_grid_minutes must be a multiple of sicdb_gold_grid_minutes")
        bounds = dict(default_bounds())
        bounds.update(self.physiology_bounds)
        for target, bound in self.physiology_bounds_overrides.items():
            if len(bound) != 2 or target not in TARGET_UNITS:
                raise ValueError(f"invalid physiology bound override for {target!r}")
            bounds[target] = [float(bound[0]), float(bound[1])]
        if set(bounds) != set(TARGET_UNITS):
            raise ValueError("physiology_bounds must specify exactly the eight targets")
        object.__setattr__(self, "physiology_bounds", bounds)

    def to_dict(self):
        return asdict(self)

    @property
    def visible_key(self):
        """Timeline field the history filter compares with the origin."""
        return "t" if self.visibility == "measured" else "available"

    @classmethod
    def load(cls, path=None, **overrides):
        """configs/<source>.json → --config file → explicit overrides (None ignored)."""
        file_payload = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        source = overrides.get("source") or file_payload.get("source") or "eicu"
        payload = dict(library_defaults(source))
        payload.update(file_payload)
        payload.update({k: v for k, v in overrides.items() if v is not None})
        payload.setdefault("source", source)
        return cls(**payload)

    @classmethod
    def from_manifest(cls, config):
        """The configuration recorded in a dataset manifest; keys this builder no longer has are ignored."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in config.items() if k in known})

    def split(self, patient_key):
        n = stable_fraction(self.split_seed, patient_key)
        if n < self.train_fraction:
            return "train"
        return "val" if n < self.train_fraction + self.validation_fraction else "test"


__all__ = ["BuildConfig", "LIBRARIES", "library_defaults"]
