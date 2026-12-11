"""python -m data_process <command> … (also reachable as ``rxphys data …``)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_process.cli import main  # noqa: E402

raise SystemExit(main())
