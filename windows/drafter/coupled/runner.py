"""One queue, one GPU. Run from the repo root with runner.py controls or runner.py run N."""
import datetime as dt
import html
import json
import os
import statistics
import sys
from train import CONTROL, HERE, RUNS, P, train
from score import C, PROFILE, evaluate

VERSION = PROFILE['version']
LEDGER = HERE / 'ledger.jsonl'
BASELINE = HERE / (VERSION + '-controls.json')


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def history():
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding='utf-8').splitlines()]


def current(rows):
    best = [r for r in rows if r['verdict'] == 'merge']
    return (best[-1]['name'], best[-1]['config']) if best else ('deployed', CONTROL)


def snapshot():
    rows = history()
    name, config = current(rows)
    valid = [r['name'] for r in rows if r['verdict'] in ('merge', 'reject')]
    assert len(set(valid)) == len(valid)
    save(HERE / 'status.json', dict(version=VERSION, completed=len(valid), decisions=valid,
                                   trainer=name, config=config))
    table = []
    for row in rows:
        gain = row['gain'] * 100
        color = '#10735f' if row['verdict'] == 'merge' else '#7a8294'
        x = min(95, 38 * abs(gain))
        bar = (f'<svg width="196" height="20"><path stroke="#888" d="M98 0v20"/>'
               f'<rect fill="{color}" x="{98 if gain > 0 else 98-x}" y="4" width="{x}" height="12"/></svg>')
        cells = [html.escape(row['name']), html.escape(row['against']), bar, f'{gain:+.3f}%',
                 f"{row['bar']*100:.2f}%", str(row['tries']), f"{row['tps']:.2f}",
                 f"{row['delta_mb']:+.2f}", row['verdict']]
        table.append('<tr>'+''.join('<td>'+s+'</td>' for s in cells)+'</tr>')
    (HERE / 'climb.html').write_text(f"""<!doctype html><meta charset="utf-8">
<title>Windows drafter · seven proposals</title>
<style>body{{font:16px system-ui;margin:3rem auto;max-width:1100px;color:#203045;padding:0 1rem}}
td,th{{padding:.5rem;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid #ddd}}
td:first-child,th:first-child{{text-align:left}}table{{border-collapse:collapse}}p{{line-height:1.5}}</style>
<h1>Windows drafter · seven proposals</h1>
<p>{len(valid)} decisions · trainer leader <b>{html.escape(name)}</b> · {VERSION}</p>
<p>Each row compares a candidate with its control at the same seeds. Bars show paired score
change, clipped at ±2.5%. Green indicates trainer promotion. Speeds are estimates on the
selection split. Engine deployment requires a separate official verdict.</p>
<table><tr><th>Candidate</th><th>Control</th><th>Paired gain</th><th>Δ score</th>
<th>Needed</th><th>Seeds</th><th>tok/s</th><th>Δ MB</th><th>Trainer</th></tr>
{''.join(table)}</table>""", encoding='utf-8')


def result(name, config, seed):
    run = f'{name}_{seed}'
    p = train(run, config, seed, frozen=name == 'deployed' and seed == 1)
    res, texts = evaluate(p, config)
    steps = [r for r in P.lines(run) if r['what'] == 'step']
    res.update(run=run, seconds=P.lines(run)[-1]['seconds'], steps=steps[-1]['step'] if steps else 0)
    return res, texts


def controls():
    if BASELINE.exists():
        return json.loads(BASELINE.read_text())
    data = [result('deployed', CONTROL, s)[0] for s in [1, 2, 3]]
    scores = [r['score'] for r in data]
    baseline = dict(version=VERSION, config=CONTROL, seeds=data,
                    noise=statistics.stdev(scores)/statistics.mean(scores))
    save(BASELINE, baseline)
    snapshot()
    print(json.dumps(baseline, indent=2), flush=True)
    return baseline


def run(limit):
    noise = controls()['noise']
    queue = json.loads((HERE / 'queue.json').read_text(encoding='utf-8'))
    for e in queue:
        rows = history()
        if e['name'] in {r['name'] for r in rows}:
            continue
        if limit <= 0:
            break
        assert e['expect'] and e['source'] and e['why']
        base, config = current(rows)
        change = e['change']
        assert sum(len(v) if k == 'options' else 1 for k, v in change.items()) == 1
        trial = C.with_change(config, change)
        assert trial != config
        old, a = result(base, config, 1)
        new, b = result(e['name'], trial, 1)
        texts = C.luck(a, b)
        def bar(n):
            return max(.005, 1.65 * (texts**2 + 2 * noise**2 / n)**.5)
        pairs = [dict(control=old, candidate=new, gain=new['score']/old['score']-1)]
        if .3*bar(1) < pairs[0]['gain'] < 1.5*bar(1):
            print(e['name'], 'close call, repeating both sides with seed 2', flush=True)
            other = result(base, config, 2)[0]
            repeated = result(e['name'], trial, 2)[0]
            pairs.append(dict(control=other, candidate=repeated, gain=repeated['score']/other['score']-1))
        gain = statistics.mean(p['gain'] for p in pairs)
        threshold = bar(len(pairs))
        verdict = 'merge' if gain >= threshold else 'reject'
        row = dict(**e, against=base, config=trial, version=VERSION,
                   when=dt.datetime.now().astimezone().isoformat(timespec='seconds'),
                   tries=len(pairs), pairs=pairs, text_noise=texts, seed_noise=noise,
                   control_tps=statistics.mean(p['control']['estimated_tps'] for p in pairs),
                   tps=statistics.mean(p['candidate']['estimated_tps'] for p in pairs),
                   delta_mb=new['delta_mb']-old['delta_mb'], gain=gain, bar=threshold, verdict=verdict)
        with LEDGER.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        snapshot()
        print(f"{len(rows)+1:02d} {e['name']} vs {base} {gain:+.3%} needs {threshold:.3%} "
              f"{row['control_tps']:.2f} -> {row['tps']:.2f} estimated tok/s "
              f"{len(pairs)} seed(s) {verdict}", flush=True)
        limit -= 1


if __name__ == '__main__':
    if sys.argv[1] == 'controls':
        controls()
    elif sys.argv[1] == 'status':
        snapshot()
    elif sys.argv[1] == 'run':
        run(int(sys.argv[2]))
