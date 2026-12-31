"""Render the separate assembly history. All rates are medians of fresh processes."""
import html
from climb import history
from baseline import NOTES
from lab import judge

data = history()
j = judge()
anchor = data[0]["external"]
ref = j.score(anchor["reference"], j.baseline())
start = anchor["score"]
best = start
W, H = 960, 364
high = max(ref, start, *(r["duel"]["score"] for r in data[1:] if "duel" in r)) * 1.07
def y(v):
    return round(310-275*v/high, 1)


def e(s):
    return html.escape(str(s))


svg, rows = [], []
for label, v in [("055", ref), ("A000", start), ("0", 0)]:
    level = y(v)
    svg.append(f'<line x1="88" x2="916" y1="{level}" y2="{level}" stroke="#a6b7b6" stroke-dasharray="4 5"/>'
               f'<text x="5" y="{level+4}">{label} {v:.2f}</text>')
last = None
for i, r in enumerate(data):
    s = r.get("duel", r.get("external"))
    label = r["id"] + ("." + str(r["attempt"]) if r.get("attempt", 1)>1 else "")
    title = e(r.get("idea", "Handwritten MASM and PTX baseline"))
    passed = r["verdict"] in ("baseline", "merge")
    status = e(r["verdict"])
    slug = r.get("name", "A000")
    if s:
        m, score = s["candidate"], s["score"]
        x = 104 + 798*i/max(8, len(data)-1)
        if passed:
            if last:
                svg.append(f'<path d="M{last[0]},{last[1]} H{x} V{y(score)}" fill="none" stroke="#086c5d" stroke-width="3"/>')
            best, last = score, (x, y(score))
        color = "#086c5d" if passed else "#b9502f"
        svg.append(f'<circle cx="{x}" cy="{y(score)}" r="6" fill="{color}"><title>{label} · {title} · {score:.4f}</title></circle>'
                   f'<text x="{x}" y="334" text-anchor="middle">{label}</text>')
        pair = "—" if i == 0 else f'{s["median"]:.3f}× · {s["wins"]}/5'
        vals = f'<td>{m["decode"]:.2f}</td><td>{m["prefill"]:.1f}</td><td>{m["memory"]:.3f}</td><td>{score:.4f}</td><td>{score/start:.2f}×</td><td>{score/ref:.1%}</td><td>{pair}</td>'
    else:
        vals = '<td colspan="7">'+e(r["reason"])+'</td>'
    rows.append(f'<tr><td><a href="{slug}.md">{label}</a></td><td>{title}</td>{vals}<td class="{"keep" if passed else "drop"}">{status}</td></tr>')

page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Windows assembly climb</title>
<style>
body{{background:#f6f7f3;color:#1a322e;font:16px/1.45 system-ui;margin:3% auto;width:94%;max-width:1190px}}
h1{{letter-spacing:-.04em;font-size:2.1em;margin:.2em 0}} b,.keep,a{{color:#086c5d}}.drop{{color:#b9502f}}
section{{background:white;border:1px solid #dde2dd;padding:1.25em;border-radius:10px;margin:1.5em 0;overflow:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:.7em;border-bottom:1px solid #e4ebe7;white-space:nowrap}}
td:nth-child(2),th:nth-child(2){{text-align:left;white-space:normal;min-width:12em}}
svg{{width:100%;min-width:640px}}text{{font:12px system-ui;fill:#415b56}}small{{color:#415b56}}
</style>
<small>DORY · WINDOWS · RTX 4070 · K=2</small><h1>Assembly performance</h1>
<p>Best score <b>{best:.4f}</b> · <b>{best/start:.2f}×</b> the first assembly build · <b>{best/ref:.1%}</b> of the frozen Windows 055 score</p>
<section><b>Weighted score</b> · Green marks the accepted path. Orange marks rejected measurements.
<svg viewBox="0 0 {W} {H}" role="img" aria-label="Weighted scores by experiment">{''.join(svg)}</svg>
<small>Each point uses the corrected llama.cpp reference. Paired results compare the candidate with its freshly rebuilt assembly predecessor. The frozen reference lines use the A000 benchmark.</small></section>
<section><table><thead><tr><th>Run</th><th>Change</th><th>Decode</th><th>Prefill</th><th>GB</th><th>Score</th><th>vs A000</th><th>vs 055</th><th>Pair · wins</th><th>Decision</th></tr></thead><tbody>{''.join(reversed(rows))}</tbody></table>
<small>Tokens per second and GB, medians of five. Each run links to the prediction and result. <a href="ledger.jsonl">Raw pairs and checks</a></small></section></html>"""
(NOTES / "chart.html").write_text(page, encoding="utf-8")
