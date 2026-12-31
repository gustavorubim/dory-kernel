"""Publish a standalone snapshot from a commit containing the D-series records.

Run python docs/snapshot_assembly.py REVISION from a documentation checkout.
Reads Git objects only. Never builds an engine or writes to a research checkout.
"""
import argparse
from pathlib import Path
import math
import html
from datetime import datetime
import json
import re
import subprocess
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('revision')
parser.add_argument('--out', type=Path, default=ROOT / 'docs/figures')
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
REF = subprocess.check_output(['git','rev-parse','--verify',args.revision+'^{commit}'],cwd=ROOT,text=True).strip()


def read(name):
    path = 'windows/asm/derived/experiments/' + name
    return subprocess.check_output(['git','show',f'{REF}:{path}'],cwd=ROOT).decode()


rows = [json.loads(line) for line in read('ledger.jsonl').splitlines()]
if rows[0]['id'] != 'D000':
    raise ValueError('Expected the assembly series derived from CUDA #055')
accepted = [r for r in rows if r['verdict'] == 'merge']
last = accepted[-1]
duel = last['duel']
metrics = duel['candidate']
through = rows[-1]['id']
day = datetime.fromisoformat(rows[-1]['end']).date()
sources = subprocess.check_output(['git', 'show', f'{REF}:windows/experiments/ledger.jsonl'], cwd=ROOT).decode()
baseline = [r for r in map(json.loads, sources.splitlines()) if r['kind'] == 'baseline'][-1]['metrics']

# Keep the direct comparisons and the attempt table in a self-contained copy.
page = read('chart.html')
if page.count('<td class="keep">') != len(accepted)+1 or through not in page:
    raise ValueError('Refresh the assembly chart before exporting')
page = page.replace('Windows assembly climb','Dory 2.0 · Windows Inference · Assembly from CUDA #055')
page = page.replace('Assembly from Windows 055</h1>',f'Windows Inference · Assembly from CUDA #055</h1>\n'
                    f'<p>{day} · Through {through} · Snapshot <code>{REF[:12]}</code></p>\n'
                    '<p>This series edits GPU PTX extracted from CUDA #055. The C++ host and seven_all weights stay fixed.</p>')
page = page.replace('Each run links to the prediction and result. <a href="ledger.jsonl">Raw pairs and checks</a>',
                    'See <code>windows/asm/derived/experiments/</code> in the repository for the notes and raw pairs.')
page = re.sub(r'<a href="(?:review-D\d+\.json|D[\w-]+\.md)">([^<]+)</a>',r'\1',page)
if 'href=' in page or '<script' in page:
    raise ValueError('Review external references before publishing')
(OUT / 'hill-climb-assembly.html').write_text(page, encoding='utf8')

# Zoom the score axis to make the small changes after D000 visible.
scores = [r['duel']['score'] for r in rows if 'duel' in r]
low, high = math.floor(min(scores)*10)-1, math.ceil(max(scores)*10)
teal, ink, muted = '#087f8c', '#182a40', '#53677c'
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 575" role="img" aria-labelledby="title desc">',
       '<title id="title">Dory 2.0 · Windows assembly from CUDA #055</title>',
       f'<desc id="desc">Composite score by attempt through {through}. Steps follow accepted builds. Crosses show rejected trials.</desc>',
       '<rect width="1280" height="575" fill="#f2f6fb"/>',
       '<rect x="32" y="147" width="1216" height="382" rx="14" fill="white"/>',
       '<g font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">']


def text(x, y, msg, size=16, color=muted, weight=500, align='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
               f'text-anchor="{align}">{html.escape(msg)}</text>')


def level(value):
    return round(455 - 249*(value*10-low)/(high-low), 2)


text(40, 52, 'Windows Assembly · RTX 4070 · PTX from CUDA #055', 30, ink, 750)
text(40, 85, f'{day}   ·   {len(rows)-1} attempts   ·   {len(accepted)} accepted   ·   through {through}', 18)
text(40, 122, f'Accepted build {last["id"]}   ·   {metrics["decode"]:.2f} tok/s decode   ·   '
     f'{metrics["prefill"]:,.2f} tok/s prefill   ·   {metrics["memory"]:.2f} GB measured', 19, ink, 600)
text(1236, 55, f'{metrics["decode"]/baseline["decode"]:.2f}×', 36, teal, 750, 'end')
text(1236, 85, 'llama.cpp decode rate', 17, muted, 500, 'end')
text(58, 181, 'Composite score vs llama.cpp', 21, ink, 700)
text(1208, 181, '●  Accepted path      ×  Rejected attempt', 17, muted, 500, 'end')
for tick in range(low, high+1):
    y = level(tick/10)
    svg.append(f'<path d="M116 {y}H1208" stroke="#dfe6ed"/>')
    text(105, y+5, f'{tick/10:.1f}×', 15, muted, 500, 'end')
path, marks = '', []
for i, row in enumerate(rows):
    x = round(116 + i*1092/(len(rows)-1), 2)
    if i % 5 == 0:
        text(x, 481, str(i), 15, muted, 500, 'middle')
    if 'duel' not in row:
        continue
    score = row['duel']['score']
    y = level(score)
    marks.append(f'<g><title>{row["id"]} · {html.escape(row["idea"])} · {score:.4f}×</title>')
    if row['verdict'] in ('baseline','merge'):
        path += f'H{x}V{y}' if path else f'M{x} {y}'
        marks.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{teal}" stroke="white" stroke-width="1.5"/>')
    else:
        marks.append(f'<path d="M{x-5} {y-5}l10 10m0 -10l-10 10" stroke="#75879b" stroke-width="2.6"/>')
    marks.append('</g>')
svg.append(f'<path d="{path}H1208" fill="none" stroke="{teal}" stroke-width="3"/>')
svg.extend(marks)
text(662, 511, 'Attempt in ledger order · 0 is the reassembled CUDA #055 build (D000)', 16, muted, 500, 'middle')
text(40, 558, 'The score axis is zoomed. Rates vary across sessions. Paired comparisons with the previous build decide acceptance.', 16)
svg.append('</g></svg>')
(OUT / 'hill-climb-assembly.svg').write_text('\n'.join(svg)+'\n', encoding='utf8')
