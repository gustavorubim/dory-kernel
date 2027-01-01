"""Single-run original drafter checks against the same frozen greedy transcript."""
import json
from lab import HERE, digest
from stage import path, WEIGHTS
from trial import D4
from validation import check, stats_one


def deployed(engine, native):
    tasks, reference = check("confirm-greedy")
    assert reference["single"] and len(tasks) == 40
    name = "confirm-" + native
    _, cfg = check(name, tasks)
    assert cfg["source"] == "confirm-greedy" and cfg["warm"] and not cfg["single"]
    _, _, result = stats_one(name, tasks)
    assert result["engine"] == engine and result["weights"] == native
    identities = {}
    for key in (native,"R","D4"):
        exe = path(engine,key)
        net = exe.parents[1] / "src/guesser.bin"
        meta = json.loads((exe.parents[1] / "identity.json").read_text())
        assert meta["engine"] == engine and meta["weights"] == key
        assert digest(exe) == meta["exe"]
        assert digest(net) == meta["net"] == (D4 if key == "D4" else WEIGHTS[key][1])
        identities[key] = meta
    assert len({v["exe"] for v in identities.values()}) == 1
    return dict(original=native, single_run=result, identities=identities)


if __name__ == "__main__":
    results = {e:deployed(e,k) for e,k in [("cuda","M"),("asm","S")]}
    for engine,res in results.items():
        r=res["single_run"]
        print(engine,res["original"],r["tokens"],round(r["decode_tps"],2),round(r["seconds"],2))
    (HERE / "pairs/originals.json").write_text(json.dumps(results,indent=2)+"\n")
