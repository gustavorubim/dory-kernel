"""Launch the exported engine only with qualified weights. Pass the 055 JSON stream through."""
import argparse
import json
from pathlib import Path
import subprocess

from evaluate import BUILD, MODEL, SEVEN, check, digest, records, sections, sha
from test_formats import check_model


def accepted():
    r = next(row for row in reversed(records()) if row["verdict"] == "merge")
    folder = BUILD / "accepted" / r["id"]
    identity = json.loads((folder / "identity.json").read_text())
    exe = folder / "build/dory.exe"
    build = identity["build"]
    check(identity["revision"] == r["revision"] and all(
        build[k] == r["build"][k] for k in ("text", "cubin", "assembly")), "Wrong accepted version")
    check(digest(exe) == build["exe"] and sha(sections(exe)[".text"]) == build["text"],
          "Executable changed after export")
    check(digest(folder / "src/guesser.bin") == SEVEN, "Expected seven_all")
    return exe


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--loops", type=int, default=2, choices=(2,))
    parser.add_argument("--ctx", type=int, default=4096, choices=(4096,))
    parser.add_argument("--chat", choices=("0", "1"), default="0")
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    check_model(model)
    exe = accepted()
    return subprocess.call([exe, "--model", model, "--loops", "2", "--ctx", "4096", "--chat", args.chat])


if __name__ == "__main__":
    raise SystemExit(main())
