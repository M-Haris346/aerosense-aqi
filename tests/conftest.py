import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # modules use paths relative to the project root
os.environ.setdefault("AEROSENSE_BACKEND", "sklearn")
os.environ.setdefault("MPLBACKEND", "Agg")
