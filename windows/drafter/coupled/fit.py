"""Measure per-stage service time against the accepted engine, with a separate live-policy check."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
label = sys.argv[1]
work = HERE.parents[2] / 'build/trainer-v2' / label


def rows(mode):
    a = np.load(work / (mode + '.npy'))
    return a[16:][a[16:, 4] == 0]  # omit both warmups, terminal writes, and startup

def med(x, by):
    return np.array([np.median(x[by == k]) for k in range(8)])

def load(mode):
    return json.loads((work / (mode + '.json')).read_text())

a = rows('forced')
pos, width, replay, right, last = a[:, :5].T.astype(int)
width -= 1
verify = med(a[:, 7][replay == 0], width[replay == 0])
for _ in range(5):
    extra = med(a[:, 7] - verify[width], replay)
    extra -= extra[0]
    verify = med(a[:, 7] - extra[replay], width)
draft = np.median(a[:, 5])
extend = np.median(a[:, 6])
select = med(a[:, 8], right)
live = rows('live')
w, r, k = live[:, 1:4].T.astype(int)
pred = draft + extend * (live[:, 6] > 0) + verify[w - 1] + extra[r] + select[k]
actual = live[:, 5:].sum(1)
stats = dict(version='windows-seven-v2-' + label, engine_source=sys.argv[2],
             weights_sha256=hashlib.sha256((work / 'timed/windows/src/guesser.bin').read_bytes()).hexdigest(),
             training_prompts=96, tokens_per_prompt=160, context_check=[3968,128],
             clean=load('clean'), instrumented=load('live'), forced=load('forced'),
             verify_ms=verify.tolist(), replay_ms=extra.tolist(), select_ms=select.tolist(),
             draft3_ms=draft, extend4_ms=extend, forced_counts=np.bincount(width).tolist(),
             replay_counts=np.bincount(replay).tolist(), live_counts=np.bincount(w)[1:].tolist(),
             live_extended=float(np.mean(live[:, 6] > 0)), live_words_per_pass=float(np.mean(1+k)),
             live_predicted_ms=float(pred.mean()), live_observed_ms=float(actual.mean()),
             live_predicted_tps=float(1000*(1+k).sum()/pred.sum()),
             live_timing_bias=float(pred.sum()/actual.sum()-1),
             live_median_abs_error_ms=float(np.median(abs(pred-actual))))
assert np.all(np.isfinite(pred)) and abs(stats['live_timing_bias']) < .05
print(json.dumps(stats, indent=2))
with (HERE / (label + '.json')).open('x') as out:
    json.dump(stats, out, indent=2)
    out.write('\n')
