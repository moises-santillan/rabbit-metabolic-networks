"""Make the Code folder importable and create the output folders."""
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config as C  # noqa: E402

C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
