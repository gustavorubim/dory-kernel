"""Validate deployed model and restore the frozen development inputs on new checkouts."""
from pathlib import Path

from recover import HERE, sha
from test_formats import check_model

DATA = HERE / "fixtures/development.json"
EXPECTED = "3b0e6d736e31802f757fe4180a274f4e52524210e9716332c34741fd90aff450"


def fixture(dest: Path):
    data = DATA.read_bytes()
    if sha(data) != EXPECTED:
        raise ValueError("Development data changed since D000")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as out:
            out.write(data)
    if dest.read_bytes() != data:
        raise ValueError(f"Different development data at {dest}. Preserved the existing file.")


def qualify(root, model):
    check_model(model)
    # The shared A/D-series tools expect this ignored, pre-existing path.
    fixture(root / "build/fresh.json")


if __name__ == "__main__":
    from evaluate import ROOT, MODEL
    qualify(ROOT, MODEL)
    print("Verified the D000 development data and deployed model")
