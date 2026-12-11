"""MIMIC-IV 3.1 raw tables → unified stay timelines (``icu/inputevents`` based)."""

from .adapter import MimicTimelineAdapter

LIBRARY = "mimic"
Adapter = MimicTimelineAdapter


def load_aliases():
    """MIMIC drug labels are the frozen resolver's own surfaces (no alias table)."""
    return {}


__all__ = ["Adapter", "LIBRARY", "MimicTimelineAdapter", "load_aliases"]
