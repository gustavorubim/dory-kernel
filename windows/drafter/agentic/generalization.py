"""Post-freeze checks on both forms of the reserved ordinary prompts."""
import json
from lab import HERE
from stats import bootstrap
from validation import stats_one, check


def evaluate(kind):
    name = f"ordinary-{kind}"
    base, x, a = stats_one(name+"-R")
    trial, y, b = stats_one(name+"-D4",base)
    for weights, tasks, result in (("R",base,a),("D4",trial,b)):
        _, cfg = check(name+"-"+weights)
        assert cfg["engine"] == "cuda" and cfg["weights"] == weights and cfg["warm"]
        assert cfg["kind"] == kind and cfg["split"] == "confirm" and cfg["count"] == 48
        assert cfg["limit"] == 160 and not cfg["single"] and not cfg["source"]
        assert len(tasks) == 48 and all(len(t["requests"]) == 1 for t in tasks)
        result["hit_limit"] = sum(not t["requests"][0]["ended"] for t in tasks)
        del result["clipped"]  # Multi-turn clipping is not defined on a single question.
    return dict(reference=a, d4=b, paired_decode=bootstrap(x[:,2],y[:,2]),
                paired_service=bootstrap(x[:,3],y[:,3]))


if __name__ == "__main__":
    rows = {kind:evaluate(kind) for kind in ("general","direct")}
    for kind,row in rows.items():
        print(kind,row["reference"]["tokens"],row["reference"]["hit_limit"],
              [round(row[k]["decode_tps"],2) for k in ("reference","d4")],row["paired_decode"])
    (HERE / "ordinary-confirm.json").write_text(json.dumps(rows, indent=2)+"\n")
