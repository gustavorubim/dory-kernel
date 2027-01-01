"""Pinned local study paths. Share only the verified study tools and original assets."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / "agentic"
sys.path.insert(0,str(AGENT))
from lab import LAB, BUILD, ROOT, RUNS, digest, remaining, preflight

NIGHT = LAB / "overnight"
NIGHT.mkdir(parents=True,exist_ok=True)
