"""Render saved aggregate results. --refresh reads only the in-progress calibration logs."""
import argparse
import json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from lab import HERE, RUNS, ARENA

INK, DIM, GRID = "#14293d", "#4e6172", "#dce4eb"
colors = ["#0b7969", "#2967bd", "#b54c22", "#724b9e", "#277d94", "#a5255d", "#80612d"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": DIM, "xtick.color": DIM,
                     "ytick.color": DIM, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.axisbelow": True})


def read(p):
    return json.loads(p.read_text())


def development(log):
    for line in log.read_text().splitlines():
        if not line.endswith("}"):
            continue
        x = json.loads(line)
        if x.get("what") == "step":
            yield [x["step"], round(float(np.mean([t["most"] for t in x["tests"]])), 5)]


def refresh(names):
    dest = HERE / "learning.json"
    curves = read(dest) if dest.exists() else {}
    initial = next(json.loads(line) for line in (ARENA / "runs/again2.jsonl").read_text().splitlines()
                   if json.loads(line).get("what") == "held")
    start = round(float(np.mean([t["most"] for t in initial["tests"]])), 5)
    for name in names:
        curves[name] = [[0, start], *development(RUNS / f"{name}.jsonl")]
    dest.write_text(json.dumps(curves, indent=1) + "\n")


def frame(title, tagline, notes):
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.65), dpi=115)
    fig.subplots_adjust(left=.066, right=.971, top=.702, bottom=.212, wspace=.245)
    fig.text(.035, .897, title, size=17, weight="bold")
    fig.text(.036, .823, tagline, color=DIM, size=10.5)
    fig.text(.036, .048, notes, size=9, color=DIM)
    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.tick_params(length=0, pad=6)
    return fig, axes


def training():
    results = read(HERE / "ordinary.json")
    curves = read(HERE / "learning.json")
    fig, (a, b) = frame("Dory V2   /   Drafter training",
        "Ordinary text   •   458 development windows   •   Seven proposals, two layers, width 512",
        "Left uses the fixed 055 timing model. Right tracks teacher-forced accuracy during training. Neither is a live throughput measurement.")
    names = ["more_text", "again", "again2"] + [n for n in results if n in curves]
    v = [results[n]["estimated_tps"] for n in names]
    a.set_title("Estimated decode tokens per second", loc="left", size=11, weight="bold", pad=14)
    a.plot(names, v, lw=2.5, marker="o", markersize=7, color=colors[1])
    a.set_xlim(-.36, len(v)-.64)
    a.set_ylim(min(v)-1.7, max(v)+1.9)
    for i, val in enumerate(v):
        a.annotate(f"{val:.2f}", xy=(i, val), xytext=(0, 11), textcoords="offset points",
                   ha="center", weight="bold", color=colors[1])
    if len(v) > 5:
        a.tick_params(axis="x", rotation=25, labelsize=8)
    b.set_title("Teacher-forced tokens per pass", loc="left", size=11, weight="bold", pad=14)
    for (i, (key, points)) in enumerate(curves.items()):
        x, y = np.array(points).T
        if not i:
            b.axhline(y[0], color=DIM, linestyle=(0, (2, 3)), lw=1.1)
        b.plot(x, y, lw=2.1, marker="o", ms=3.6, color=colors[i % len(colors)], label=key)
    b.set_xlim(-150, 10100)
    b.set_xlabel("Optimizer steps", labelpad=7)
    b.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    b.margins(y=.24)
    b.legend(loc="lower right", frameon=False, ncol=2, fontsize=9)
    fig.savefig(HERE / "training.png")
    plt.close(fig)


def acceptance():
    recorded = read(HERE / "measurements.json")
    paths = [(tag[4:], row) for tag, row in recorded.items()
             if tag.startswith("dev-") and "groups" in row and row["tasks"] == 40 and row["engine"] == "trace"]
    if not paths:
        return
    fig, (a,b) = frame("Dory V2   /   Agent tasks",
        f'40 development tasks   •   {paths[0][1]["requests"]} requests   •   {paths[0][1]["decoded"]:,} decoded tokens   •   Direct pass counts',
        "R is the frozen again2 drafter. Passes are grouped by the first proposed position. Two replies reached the 448-token cap.")
    a.set_title("Passes accepting at least k guesses", loc="left", size=11, weight="bold", pad=14)
    b.set_title("Emitted tokens per pass", loc="left", size=11, weight="bold", pad=14)
    metrics = ["all","thinking","call","answer","initial"]
    labels = ["Overall","Reasoning","Tools","Answers","Opening"]
    xs = np.arange(len(metrics))
    width = .78/len(paths)
    for i, (key,r) in enumerate(paths):
        c = colors[i % len(colors)]
        stats = r["groups"]
        y = 100*np.asarray(stats["all"]["accepted_ge"])
        a.plot(np.arange(1,8), y, color=c, marker="o", ms=5,lw=2,label=key)
        scores = [stats[k]["tpp"] for k in metrics]
        bars = b.bar(xs+(i-(len(paths)-1)/2)*width, scores, width=width*.92, color=c, label=key)
        if len(paths) < 3:
            b.bar_label(bars, fmt="%.2f", padding=4, color=c, fontsize=9, weight="bold")
        if len(paths) == 1:
            for x,v in enumerate(y):
                a.annotate(f"{v:.1f}%", xy=(x+1,v),xytext=(10 if x in (1,2) else 0,11), textcoords="offset points",
                           ha="center",color=c,weight="bold",fontsize=9)
    b.set_ylim(0,max(3.2,max(d["groups"][k]["tpp"] for _,d in paths for k in metrics)*1.24))
    b.set_xticks(xs, labels, fontsize=9)
    a.set_xticks(np.arange(1,8))
    a.set_xlim(.58,7.42)
    a.set_xlabel("Consecutive accepted guesses", labelpad=7)
    a.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    a.set_ylim(0,max(75,max(d["groups"]["all"]["accepted_ge"][0] for _,d in paths)*115))
    a.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    if len(paths)>1:
        b.legend(loc="upper center",ncol=min(len(paths),5),frameon=False,fontsize=9)
    fig.savefig(HERE / "acceptance.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", nargs="*")
    args = p.parse_args()
    if args.refresh:
        refresh(args.refresh)
    training()
    if (HERE / "measurements.json").exists():
        acceptance()
