"""Provide a directly runnable local copy of the latest accepted assembly engine."""
import json
import shutil
from evaluate import BUILD, HERE, MODEL, SEVEN, build_info, check, digest, git, records
from test_formats import check_model

record = next(r for r in reversed(records()) if r["verdict"] in ("merge", "baseline"))
check(not git(HERE, "diff", "--name-only", record["revision"], "HEAD", "--", "src", "build.cmd"),
      "Current assembly source is not the accepted revision")
check(not git(HERE, "status", "--porcelain", "--", "src", "build.cmd"), "Uncommitted inputs")
check_model(MODEL)
meta = build_info(HERE, True)
for k in ("text", "cubin", "assembly"):
    check(meta[k] == record["build"][k], "Accepted build mismatch: "+k)
root = BUILD / "accepted" / record["id"]
exe, weights = root / "build/dory.exe", root / "src/guesser.bin"
exe.parent.mkdir(parents=True, exist_ok=True)
weights.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(BUILD / "dory.exe", exe)
local_seven = HERE.parents[1] / "src/guesser.bin"
check(digest(local_seven) == SEVEN, "Expected deployed seven_all next to this checkout")
shutil.copyfile(local_seven, weights)
check(digest(exe) == meta["exe"] and digest(weights) == SEVEN, "Export failed")
(root / "identity.json").write_text(json.dumps(dict(revision=record["revision"], build=meta,
                                                    weights=SEVEN), indent=2))
print(exe)
