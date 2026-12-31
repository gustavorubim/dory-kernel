"""Render the separate assembly history. All rates are medians of fresh processes."""
import html
import json
from evaluate import NOTES, records, judge

def e(s):
    return html.escape(str(s))


data = records()
j = judge()
anchor = data[0]["duel"]
ref = j.score(anchor["reference"], j.baseline())
best = ref
W, H = max(960, 162 + 56 * (len(data)-1)), 364
review_rows = []
for path in sorted(NOTES.glob("review-D[0-9][0-9][0-9].json"), reverse=True):
    report = json.loads(path.read_text())
    result = report["comparison"]
    base, trial = result["reference"], result["candidate"]
    review_rows.append(
        f'<tr><td><a href="{e(path.name)}">{e(report["through"])}</a></td>'
        f'<td>{e(report["accepted"])}</td><td>{base["decode"]:.2f} → {trial["decode"]:.2f}</td>'
        f'<td>{base["prefill"]:.1f} → {trial["prefill"]:.1f}</td>'
        f'<td>{base["memory"]:.3f} → {trial["memory"]:.3f}</td>'
        f'<td>{result["score"]:.4f}</td><td><b>{result["median"]-1:+.2%}</b></td>'
        f'<td>{result["wins"]}/5</td></tr>')
direct = ""
if review_rows:
    direct = ('<section><b>Direct comparisons with 055</b>'
              '<p>Each row compares the frozen control and the accepted build in the same session. '
              'Rates are tokens per second. The score change is the median of five paired ratios.</p>'
              '<table><thead><tr><th>Review</th><th>Build</th><th>Decode</th><th>Prefill</th>'
              '<th>GB</th><th>Score</th><th>Change</th><th>Wins</th></tr></thead>'
              '<tbody>' + ''.join(review_rows) + '</tbody></table></section>')
values = [ref] + [r["duel"]["score"] for r in data if "duel" in r]
high, low = max(values)*1.02, min(values)*.98
def y(v):
    return round(310-275*(v-low)/(high-low), 1)


svg, rows = [], []
for label, v in [("055", ref), ("", high), ("", low)]:
    level = y(v)
    svg.append(f'<line x1="88" x2="{W-44}" y1="{level}" y2="{level}" stroke="#a6b7b6" stroke-dasharray="4 5"/>'
               f'<text x="5" y="{level+4}">{label} {v:.2f}</text>')
last = None
for i, r in enumerate(data):
    s = r.get("duel")
    label = r["id"] + ("." + str(r["attempt"]) if r.get("attempt", 1)>1 else "")
    title = e(r.get("idea", "Reassembled 055"))
    passed = r["verdict"] in ("baseline", "merge")
    status = e(r["verdict"])
    slug = r.get("name", "D000")
    if s:
        m, score = s["candidate"], s["score"]
        x = 104 + (W-162)*i/max(8, len(data)-1)
        if passed:
            if last:
                svg.append(f'<path d="M{last[0]},{last[1]} H{x} V{y(score)}" fill="none" stroke="#086c5d" stroke-width="3"/>')
            best, last = (score if i else ref), (x, y(score))
        color = "#086c5d" if passed else "#b9502f"
        svg.append(f'<circle cx="{x}" cy="{y(score)}" r="6" fill="{color}"><title>{label} · {title} · {score:.4f}</title></circle>'
                   f'<text x="{x}" y="334" text-anchor="middle">{label}</text>')
        pair = f'{s["median"]:.4f}× · {s["wins"]}/5'
        if "confirmation" in r:
            mirror = r["confirmation"]
            pair += f'<br>{mirror["median"]:.4f}× · {mirror["wins"]}/5'
        if r.get("reason") == "simplification":
            status = "simplification"
        vals = f'<td>{m["decode"]:.2f}</td><td>{m["prefill"]:.1f}</td><td>{m["memory"]:.3f}</td><td>{score:.4f}</td><td>{score/ref-1:+.2%}</td><td>{pair}</td>'
    else:
        vals = '<td colspan="6">'+e(r.get("error", r.get("reason", "invalid")))+'</td>'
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
svg{{width:100%;min-width:{W}px}}text{{font:12px system-ui;fill:#415b56}}small{{color:#415b56}}
</style>
<small>DORY · WINDOWS · RTX 4070 · K=2</small><h1>Assembly from Windows 055</h1>
{direct}
<p>Original 055 score <b>{ref:.4f}</b> · Last accepted trial score <b>{best:.4f}</b> · Raw scores vary across sessions.</p>
<section><b>Weighted score</b> · Green marks the accepted path. Orange marks rejected measurements.
<svg viewBox="0 0 {W} {H}" role="img" aria-label="Weighted scores by experiment">{''.join(svg)}</svg>
<small>Each point uses the corrected llama.cpp reference. Paired results compare the candidate with its freshly rebuilt assembly predecessor. The 055 line uses the frozen control measured at D000. The score axis is zoomed. Only the paired comparison decides.</small></section>
<section><table><thead><tr><th>Run</th><th>Change</th><th>Decode</th><th>Prefill</th><th>GB</th><th>Score</th><th>vs 055</th><th>Pair · wins</th><th>Decision</th></tr></thead><tbody>{''.join(reversed(rows))}</tbody></table>
<small>Tokens per second and GB, medians of five. Each run links to the prediction and result. <a href="ledger.jsonl">Raw pairs and checks</a></small></section></html>"""
(NOTES / "chart.html").write_text(page, encoding="utf-8")
