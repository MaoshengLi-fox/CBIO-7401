"""eICU-CRD 2.0 → unified stay timelines."""

from .adapter import EicuTimelineAdapter

LIBRARY = "eicu"
Adapter = EicuTimelineAdapter


def load_aliases():
    """eICU drug names are English; the frozen resolver covers them (no alias table)."""
    return {}


__all__ = ["Adapter", "EicuTimelineAdapter", "LIBRARY", "load_aliases"]
