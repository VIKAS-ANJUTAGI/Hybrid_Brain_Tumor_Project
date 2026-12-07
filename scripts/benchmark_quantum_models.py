"""Run the matched-workload, exact-simulator Qiskit inference benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.quantum.research_metrics import save_benchmark


if __name__ == "__main__":
    print(save_benchmark())
