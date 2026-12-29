# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Writes windows/bench/golden/ with tools/reference.py, unchanged. The Mac's file is not in git, and another CPU
rounds the last bits differently, so its checksum cannot match here.

  uv run windows/tools/golden.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "tools"))
import reference

(HERE / "bench").mkdir(exist_ok=True)
real, reference.ROOT = reference.ROOT, HERE      # only changes where golden() reads the prompts and writes
prompts = HERE / "bench/prompts.json"
prompts.write_bytes((real / "bench/prompts.json").read_bytes())
try:
    reference.golden()
finally:
    prompts.unlink()
