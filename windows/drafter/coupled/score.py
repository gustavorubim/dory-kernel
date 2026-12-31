"""Evaluate seven guesses on the selection split with the Windows 037 controller.
No reported texts or engine benchmark prompts are inputs. Times in milliseconds.
"""
import json
import sys
import numpy as np
from train import HERE, CONTROL, RUNS
import climb as C

PRICE = np.array([.09, .15, .21, 1.29, 1.38, 1.41, 1.47], np.float32)
BASE_MB = 2867.83488
WORDS = 18072
ACTIVE = HERE / 'active.json'
PROFILE = json.loads((HERE / json.loads(ACTIVE.read_text())['profile']).read_text())


def calibrate(prefix, method='deployed'):
    """Export.py's 12 conditional confidence bins, rounded to the engine's float32."""
    o = np.fromfile(prefix.with_suffix('.odds'), '<f4').reshape(-1, 3)
    edges, chances = [], []
    for w in range(7):
        s, y = o[o[:, 0] == w, 1:].T
        e = np.quantile(s, np.linspace(0, 1, 13)[1:-1])
        bins = np.searchsorted(e, s, side='right')
        n = np.bincount(bins, minlength=12)
        ok = np.bincount(bins, y, minlength=12)
        c = (ok + 1) / (n + 3)
        if method == 'isotonic':
            # Weighted pool-adjacent-violators with the same pseudo-counts.
            groups = []
            for i, (a, b) in enumerate(zip(ok + 1, n + 3)):
                groups.append((i, a, b))
                while len(groups) > 1:
                    j, x, z = groups[-2]
                    _, u, v = groups[-1]
                    if x * v <= u * z:
                        break
                    groups[-2:] = [(j, x + u, z + v)]
            for j, x, z in groups:
                c[j:] = x / z
        else:
            assert method == 'deployed'
            c = np.maximum.accumulate(c)
        edges.append(e)
        chances.append(c)
    return np.asarray(edges, '<f4'), np.asarray(chances, '<f4')


def copy_rows(head, spans):
    """Last 3-gram or 2-gram with at least one known continuation, within each text."""
    lengths = np.zeros(len(head), int)
    discount = np.zeros(len(head), 'f')
    agrees = np.zeros(len(head), bool)
    reach = np.zeros(len(head), int)
    for a, b in spans:
        raw = [int(head[a, 2])] + head[a:b, 3].tolist()
        assert np.array_equal(raw[:-1], head[a:b, 2])
        recent = {}
        for i in range(a, b):
            end = i - a + 2
            three = tuple(raw[end-3:end]) if end >= 3 else ()
            two = tuple(raw[end-2:end])
            match = three if three in recent else two
            if match in recent:
                j = recent[match]
                size = min(7, end-j)
                lengths[i] = size
                discount[i] = .4 if len(match) == 3 else .65
                agrees[i] = raw[j] == head[i, 4]
                k = 0
                while k < size and end+k < len(raw) and raw[j+k] == raw[end+k]:
                    k += 1
                reach[i] = k
            if three:
                recent[three] = end
            recent[two] = end
    return lengths, discount, agrees, reach


def choose(chance, copies):
    lengths, discount, agrees, copy_reach = copies
    mass = chance.cumprod(1)
    extend = mass[:, 2] >= np.float32(.55)
    utility = mass.cumsum(1) - PRICE
    utility[~extend, 3:] = -np.inf
    width = np.argmax(np.c_[np.zeros(len(utility), 'f'), utility], axis=1)
    best = np.maximum(0, utility.max(1))
    p = np.full_like(chance, .85)
    p[:, 0] = 1 - discount * np.where(agrees, 1 - chance[:, 0], np.float32(1))
    copy_value = p.cumprod(1).cumsum(1) - PRICE
    copy_value[np.arange(7) >= lengths[:, None]] = -np.inf
    take = copy_value.max(1) > best
    width[take] = copy_value.argmax(1)[take] + 1
    return width, extend, take


def simulate(prefix, config, profile=PROFILE, reporting=False):
    suffix = '.report' if reporting else '.policy'
    d = np.fromfile(prefix.with_suffix(suffix), '<f4').reshape(-1, 12)
    head, g = d[:, :5].view('<i4'), d[:, 5:]
    assert np.isfinite(g).all() and (abs(g) <= 1).all()
    starts = np.flatnonzero(head[:, 0])
    assert len(starts) == (456 if reporting else 458)
    spans = list(zip(starts, np.r_[starts[1:], len(head)]))
    edges, values = calibrate(prefix, config.get('calibration', 'deployed'))
    probs = np.empty_like(g)
    for w in range(7):
        probs[:, w] = values[w, np.searchsorted(edges[w], abs(g[:, w]), side='right')]
    copies = copy_rows(head, spans)
    width, extend, take = choose(probs, copies)
    reach = np.cumprod(g > 0, axis=1).sum(1)
    if not reporting:
        teacher = np.fromfile(prefix.with_suffix('.odds.all'), '<f4').reshape(-1, 9)
        assert np.array_equal(reach, np.cumprod(teacher[:, 2:] > 0, axis=1).sum(1))
    accepted = np.minimum(width, np.where(take, copies[3], reach))
    charge = (profile['draft3_ms'] + extend * profile['extend4_ms']
              + np.asarray(profile['verify_ms'])[width]
              + np.asarray(profile['select_ms'])[accepted])
    rows = []
    for a, b in spans:
        # As in climb.py, omit incomplete trailing starts and average within each kind.
        i = a + np.flatnonzero(head[a:b, 1])[0]
        first = i
        replay = count = extension = copied = long = 0
        ms = 0.
        while i < b - 7:
            ms += charge[i] + profile['replay_ms'][replay]
            replay = accepted[i]
            extension += int(extend[i])
            copied += int(take[i])
            long += int(width[i] >= 4)
            i += 1 + replay
            count += 1
        rows.append((head[a, 0], i-first, ms, count, extension, copied, long))
    return np.asarray(rows, float)


def evaluate(prefix, config, profile=PROFILE, reporting=False):
    memory, _, cost = C.size(config, WORDS)
    delta = (memory - C.size(CONTROL, WORDS)[0]) / 1e6
    assert delta == 0, 'measure a new draft cost before testing a different shape'
    rows = simulate(prefix, config, profile, reporting)
    tps = 1000 * C.mean(rows)
    score = tps * profile['verify_ms'][0] / 1000 * (BASE_MB / (BASE_MB + delta)) ** .5
    result = dict(score=score, estimated_tps=tps, delta_mb=delta,
                  words=C.mean(rows, 1, 3), extended=C.mean(rows, 4, 3),
                  copied=C.mean(rows, 5, 3), wide=C.mean(rows, 6, 3),
                  kinds_tps=[1000 * C.mean(rows[rows[:, 0] == k]) for k in [1, 2, 3]])
    if not reporting:
        result['legacy_score'], result['legacy_words'] = C.score(
            prefix.with_suffix('.odds.all'), 7, memory, cost)
    return result, rows


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(name, json.dumps(evaluate(RUNS / name, CONTROL)[0], indent=2))
