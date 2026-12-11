"""SICdb 1.0.8 → unified stay timelines."""

from .adapter import SicdbTimelineAdapter
from .aliases import load_aliases

LIBRARY = "sicdb"
Adapter = SicdbTimelineAdapter
__all__ = ["Adapter", "LIBRARY", "SicdbTimelineAdapter", "load_aliases"]
