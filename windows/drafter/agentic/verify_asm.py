"""Identify the D029 study control even after later assembly promotions."""
import json
import sys
from lab import ROOT, digest

ASM = ROOT / "windows/asm/derived"
sys.path.insert(0, str(ASM))
from recover import check, sections, sha
from test_formats import check_model

REVISION = "8d0bd6794d89ee62d82b9cf0ca916b4b5f4365c1"
FATBIN = "4c09bc61878d4f40ef24cc78887ce693766b9d5debc484987b3b639469d17351"
SEVEN = "e52f2ad260de0cdae0a2a26d57bf4d5aa15209c4eed95949cd1cf866c881c834"


def verify():
    check_model(ROOT / "models/Dory2.0-4B-NVFP4")
    records = (ASM / "experiments/ledger.jsonl").read_text(encoding="utf-8").splitlines()
    row, = (r for r in map(json.loads, records)
            if r["id"] == "D029" and r["verdict"] == "merge" and r["revision"] == REVISION)
    folder = ASM / "build/accepted/D029"
    identity = json.loads((folder / "identity.json").read_text())
    exe = folder / "build/dory.exe"
    build = identity["build"]
    check(identity["revision"] == row["revision"] and all(
        build[k] == row["build"][k] for k in ("text", "cubin", "assembly")), "Wrong D029 export")
    check(digest(exe) == build["exe"], "D029 executable changed since export")
    parts = sections(exe)
    check(sha(parts[".text"]) == build["text"] and sha(parts[".nv_fatb"]) == FATBIN,
          "D029 host or embedded GPU program changed")
    check(digest(folder / "src/guesser.bin") == identity["weights"] == SEVEN, "Expected seven_all")
    return exe


if __name__ == "__main__":
    verify()
