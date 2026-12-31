"""Provide a directly runnable local copy of the latest accepted assembly engine."""
import json
import shutil
import subprocess
from evaluate import BUILD, HERE, MODEL, REV, SEVEN, build_info, check, digest, git, records
from test_formats import check_model


def host_build():
    """Keep the CUDA bootstrap and x64 host at 055 as the regular Windows engine advances."""
    names = ("dory.cpp", "kernels.cu", "json.h", "shared.h")
    files = {name: subprocess.check_output(
        ["git", "show", f"{REV}:windows/src/{name}"], cwd=HERE) for name in names}
    local = HERE.parents[1] / "src"
    if all((local / name).read_bytes().replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n")
           for name, data in files.items()):
        return HERE

    # build.cmd expects src and asm/derived below the same Windows directory.
    # Stage only in ignored build storage, without switching the user's branch.
    win = BUILD / "host-055"
    src = win / "src"
    src.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (src / name).write_bytes(data)
    folder = win / "asm/derived"
    shutil.copytree(HERE / "src/gpu", folder / "src/gpu", dirs_exist_ok=True)
    for name in ("build.cmd", "recover.py"):
        shutil.copyfile(HERE / name, folder / name)
    return folder


record = next(r for r in reversed(records()) if r["verdict"] in ("merge", "baseline"))
check(not git(HERE, "diff", "--name-only", record["revision"], "HEAD", "--", "src", "build.cmd"),
      "Current assembly source is not the accepted revision")
check(not git(HERE, "status", "--porcelain", "--", "src", "build.cmd"), "Uncommitted inputs")
check_model(MODEL)
folder = host_build()
meta = build_info(folder, True)
for k in ("text", "cubin", "assembly"):
    check(meta[k] == record["build"][k], "Accepted build mismatch: "+k)
root = BUILD / "accepted" / record["id"]
exe, weights = root / "build/dory.exe", root / "src/guesser.bin"
exe.parent.mkdir(parents=True, exist_ok=True)
weights.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(folder / "build/dory.exe", exe)
# D029 was accepted with seven_all. The regular engine may have a newer drafter by now.
weights.write_bytes(subprocess.check_output(["git", "show", f"{REV}:windows/src/guesser.bin"], cwd=HERE))
check(digest(exe) == meta["exe"] and digest(weights) == SEVEN, "Export failed")
(root / "identity.json").write_text(json.dumps(dict(revision=record["revision"], build=meta,
                                                    weights=SEVEN), indent=2))
print(exe)
