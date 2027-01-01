"""Regenerate just the Windows preview from the committed judge ledger."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "docs"))
from plot_hill_climbs import git, parse, render


def preview(ref):
    snapshot = git("rev-parse", "--verify", ref+"^{commit}")
    data = git("show", snapshot+":windows/experiments/ledger.jsonl")
    base, attempts, final, revisions = parse(data)
    text = render("RTX 4070 / CUDA", snapshot, base, attempts, final, revisions)
    ET.fromstring(text)
    (HERE/"hill-climb-windows.svg").write_text(text, encoding="utf-8")
    print(snapshot, len(attempts), sum(x["verdict"]=="merge" for x in attempts))
    print(final["id"],final["score"],final["metrics"])
    print({k:final["metrics"][k]/v for k,v in base["metrics"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default="HEAD")
    preview(p.parse_args().ref)
