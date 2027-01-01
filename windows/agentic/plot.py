"""plot.py TRACE OUT.png : writing speed, and where the time of the same requests goes, for every timed engine. For a phone."""
import json, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fetch
INK, SOFT = "#191919", "#666666"; COLOR = {"llama.cpp": ("#9aa7b4", "#c9d1d9"), "llama.cpp+cache": ("#9aa7b4", "#c9d1d9"), "C": ("#257de0", "#a9cdf4"), "A": ("#f47230", "#f9bf9f")}
NAME = {"llama.cpp": "llama.cpp, reads all again", "llama.cpp+cache": "llama.cpp, normal mode", "C++ main": "C++ on main (061)", "C++ 063": "C++ 063, not merged", "Assembly D029": "Assembly D029", "Assembly new": "Assembly, new branch"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 14, "text.color": INK, "xtick.color": SOFT, "ytick.color": INK})
d = json.loads((fetch.root() / f"build/agentic/{sys.argv[1]}-times.json").read_text()); rows = [(k, d[k]) for k in NAME if k in d]; n = rows[0][1]["requests"]
f, (a, b) = plt.subplots(2, 1, figsize=(9, 10.5), gridspec_kw=dict(hspace=.34)); color = lambda k: COLOR.get(k) or COLOR[k[0]]
for i, (k, r) in enumerate(rows):
    a.barh(i, r["writing"], color=color(k)[0], height=.62); a.text(r["writing"] + 3, i, f"{r['writing']:.0f}", va="center")
    read = r["first_word"] * n; b.barh(i, read, color=color(k)[1], height=.62); b.barh(i, r["seconds"] - read, left=read, color=color(k)[0], height=.62, edgecolor="white", linewidth=1.5)
    b.text(r["seconds"] + 3, i, f"{r['seconds']:.0f} s", va="center"); b.text(read / 2, i, f"{read:.0f}", va="center", ha="center", fontsize=12) if read > 8 else None
for x, t, m in ((a, "Writing, tokens per second (longer is better)", max(r["writing"] for _, r in rows)), (b, f"Seconds for the same {n} requests (shorter is better)", max(r["seconds"] for _, r in rows))):
    x.set_yticks(range(len(rows)), [NAME[k] for k, _ in rows]); x.invert_yaxis(); x.set_xlim(0, m * 1.12); x.set_xticks([]); x.tick_params(length=0); [s.set_visible(False) for s in x.spines.values()]
    x.set_title(t, loc="left", fontsize=15.5, fontweight="bold", x=-.5)
f.text(.03, .955, "Agentic tasks with tool calls", fontsize=21, fontweight="bold")
f.text(.03, .928, "BFCL multi-turn tasks, one request at a time, on one RTX 4070.", color=SOFT, fontsize=13)
f.text(.03, .022, "In the lower part, pale is reading the prompt and dark is writing the reply.\nWithout remembering, an engine reads the whole conversation again for every tool call.", color=SOFT, fontsize=12)
f.subplots_adjust(left=.35, right=.97, top=.865, bottom=.09); f.savefig(sys.argv[2], dpi=110)
