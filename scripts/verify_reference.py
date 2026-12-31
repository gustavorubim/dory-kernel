# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Regenerate v1 reference logits in isolation and compare with a tracked digest."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("mac", "windows"))
    args = parser.parse_args()
    platform = ROOT if args.platform == "mac" else ROOT / "windows"
    expected = (platform / "bench/golden/logits.sha256").read_text().split()[0]
    sys.path.insert(0, str(ROOT / "tools"))
    import reference

    actual = generate_digest(reference)
    if actual != expected:
        sys.exit(f"Reference mismatch for {args.platform}. Expected {expected}, got {actual}.")
    print(f"{args.platform} reference matches {expected}")


def generate_digest(reference):
    # reference resolves MODEL and CFG when imported. Only redirect the prompts
    # and output root, as in windows/tools/golden.py, keeping the originals intact.
    with tempfile.TemporaryDirectory() as tmp:
        bench = Path(tmp) / "bench"
        bench.mkdir()
        shutil.copyfile(ROOT / "bench/prompts.json", bench / "prompts.json")
        original = reference.ROOT
        try:
            reference.ROOT = Path(tmp)
            reference.golden()
        finally:
            reference.ROOT = original
        with (bench / "golden/logits.f32").open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
