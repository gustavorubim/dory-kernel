"""Identify the first missed guess using only the recorded development passes.

A counterfactual is evaluated at the original pass start only. It cannot
estimate time or future pass locations after a different choice.
"""
import collections
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "misses.json"


def audit_request(r, vocab):
    from play import verify_passes
    verify_passes(r["out"], r["passes"])
    seq = r["prompt"] + r["out"]
    history = collections.defaultdict(list)
    cursor = 0
    for p in r["passes"]:
        # At a pass start, positions [0,at) are known. Each value in the
        # table points to an earlier continuation that starts before at.
        at = len(r["prompt"]) + p["pass"]
        while cursor < at:
            for n in (2,3):
                if cursor >= n:
                    history[tuple(seq[cursor-n:cursor])].append(cursor)
            cursor += 1
        matches = [history.get(tuple(seq[at-n:at]), ()) for n in (3,2) if at >= n]
        index = next((m[-1] for m in matches if m), None)
        latest = seq[index] if index is not None else None
        pick = p["pick"]
        neural = p["neural"]
        if p["source"] == 2:
            assert index is not None and index + len(pick) <= at
            assert pick == seq[index:index+len(pick)]
        if p["source"] == 1:
            assert pick[0] == neural
        target = seq[at]
        if neural < 0:
            assert not pick
            yield "no_room", p
        elif p["accepted"]:
            assert pick[0] == target
            yield ("accepted_copy" if p["source"] == 2 else "accepted_neural"), p
        elif target == neural:
            yield "skipped_neural", p
        elif target == latest:
            yield "skipped_copy", p
        elif any(seq[i] == target for group in matches for i in group):
            yield "another_match", p
        elif target in vocab:
            yield "neither_known", p
        else:
            yield "neither_unlisted", p


def audit(name, control):
    from validation import stats_one
    from stage import path
    assert name in ("dev-R","dev-D4","dev-D5","general-R","general-D4","direct-R","direct-D4")
    tasks, _, meta = stats_one(name, control)
    assert meta["engine"] == "trace"
    vocab_file = path("trace",meta["weights"]).parents[1] / "src/guesser.bin"
    size = int(np.fromfile(vocab_file, "<i4", 2)[1])
    vocab = set(np.fromfile(vocab_file, "<i4", size, offset=664).tolist())
    assert len(vocab) == size
    reasons, passes = collections.Counter(), collections.Counter()
    for t in tasks:
        for r in t["requests"]:
            for reason, p in audit_request(r, vocab):
                reasons[reason] += 1
                passes["total"] += 1
                passes["emitted"] += p["delivered"]
                passes["accepted"] += p["accepted"]
                passes["correct_first"] += int(p["accepted"] > 0)
                passes["full_seven"] += int(p["accepted"] == 7)
                passes["no_proposal"] += int(not p["pick"])
                passes["neural_ready"] += int(p["neural"] >= 0)
                passes["copy_chosen"] += int(p["source"] == 2)
    assert passes["emitted"] == meta["decode"]
    assert passes["total"] == sum(reasons.values()) == meta["passes"]
    assert passes["correct_first"] == reasons["accepted_copy"]+reasons["accepted_neural"]
    return dict(tasks=len(tasks), vocab=size, counts=dict(passes), first=dict(reasons),
                eligible_misses=passes["neural_ready"]-passes["correct_first"])


def collect():
    from validation import stats_one
    data = {}
    for split in ("dev","general","direct"):
        base, _, _ = stats_one(split+"-R")
        for weights in (["R","D4","D5"] if split=="dev" else ["R","D4"]):
            name = split+"-"+weights
            data[name] = audit(name,base)
            print(name,data[name]["eligible_misses"],data[name]["first"])
    OUT.write_text(json.dumps(data,indent=2)+"\n")


def chart(data):
    import matplotlib.pyplot as plt
    ink, dim, teal, blue = "#14293d","#4e6172","#097769","#386598"
    plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":dim,"xtick.color":dim,
        "ytick.color":dim,"axes.edgecolor":"#dce4eb","axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.axisbelow":True})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.5,4.95),dpi=115,gridspec_kw={"width_ratios":[1,1.2]})
    fig.subplots_adjust(left=.075,right=.965,top=.712,bottom=.252,wspace=.65)
    fig.text(.033,.893,"Dory V2   /   How D4 changed acceptance",size=17,weight="bold")
    fig.text(.034,.808,"40 development tasks    •    Same 32,950 decoded tokens    •    D5 repeated training with a different seed",color=dim,size=10.5)
    ax.set_title("Guesses accepted per pass",loc="left",pad=14,size=11,weight="bold")
    arms = ("R","D4","D5")
    counts = [data["dev-"+k]["counts"] for k in arms]
    vals = [c["accepted"]/c["total"] for c in counts]
    bars = ax.bar(arms,vals,width=.55,color=[blue,teal,teal])
    ax.bar_label(bars,fmt="%.2f",padding=4,weight="bold")
    ax.set_ylim(0,max(vals)*1.21)
    ax.grid(axis="y",color="#e4eaf0")
    d = data["dev-D4"]
    bx.set_title(f'D4 first misses   /   {d["eligible_misses"]:,} passes',loc="left",pad=14,size=11,weight="bold")
    rows = [("neither_known","Known word"),("neither_unlisted","Outside shortlist"),
            ("skipped_neural","Network was right"),("skipped_copy","Copy was right"),("another_match","Other match")]
    vals = [d["first"][k] for k,_ in rows]
    ys = list(reversed(range(len(rows))))
    bx.barh(ys,vals,height=.58,color=[blue,blue,teal,teal,teal])
    bx.set_yticks(ys,[label for _,label in rows])
    bx.set_xlim(0,max(vals)*1.21)
    bx.grid(axis="x",color="#e4eaf0")
    for y, v in zip(ys,vals):
        bx.text(v+38,y,f"{v:,}",weight="bold",va="center")
    for a in ax,bx:
        a.tick_params(length=0,pad=7)
    fig.text(.033,.104,"Blue miss bars cover cases where the network and every matching two- or three-token copy missed.",size=9.4,color=dim)
    fig.text(.033,.049,"Green bars count alternatives at the observed pass start. A different choice could change the next pass.",size=9.4,color=dim)
    fig.savefig(HERE / "misses.png")


if __name__ == "__main__":
    if "--collect" in sys.argv:
        collect()
    else:
        chart(json.loads(OUT.read_text()))
