"""Synchronized GPU inference latency benchmark CLI (B=1 streaming vs. batched throughput)."""

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rwttr.runner import main


if __name__ == "__main__":
    if "-h" not in sys.argv and "--help" not in sys.argv and "--benchmark-latency" not in sys.argv:
        sys.argv.append("--benchmark-latency")
    main()
