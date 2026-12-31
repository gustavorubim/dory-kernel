"""Re-price saved runs when the engine changes. Never rewrite a past decision."""
import hashlib
import json
import statistics as st
import sys
from runner import HERE, history, save, snapshot
from score import ACTIVE, CONTROL, RUNS, evaluate


def refresh(label):
    profile = json.loads((HERE / (label + '.json')).read_text())
    version = profile['version']
    assert version.endswith('-' + label)
    assert profile['weights_sha256'] == hashlib.sha256(
        (HERE.parents[1] / 'src/guesser.bin').read_bytes()).hexdigest()
    out = HERE / (version + '-comparisons.json')
    assert not out.exists()
    configs = {'deployed': CONTROL}
    cache = {}

    def score(name, seed):
        run = f'{name}_{seed}'
        if run not in cache:
            cache[run] = dict(run=run, **evaluate(RUNS / run, configs[name], profile)[0])
        return cache[run]

    data = [score('deployed', s) for s in (1, 2, 3)]
    scores = [r['score'] for r in data]
    baseline = dict(version=version, config=CONTROL, seeds=data, noise=st.stdev(scores)/st.mean(scores))
    effects = []
    for row in history():
        configs[row['name']] = row['config']
        pairs = [(score(row['against'], s), score(row['name'], s)) for s in range(1, row['tries']+1)]
        effects.append(dict(name=row['name'], against=row['against'], original_version=row['version'],
                            original_gain=row['gain'], original_verdict=row['verdict'],
                            gain=st.mean(b['score']/a['score']-1 for a, b in pairs),
                            control_tps=st.mean(a['estimated_tps'] for a, b in pairs),
                            tps=st.mean(b['estimated_tps'] for a, b in pairs)))
    save(HERE / (version + '-controls.json'), baseline)
    save(out, dict(version=version, comparisons=effects))
    save(ACTIVE, dict(profile=label + '.json'))
    print(version, 'control', data[0]['estimated_tps'], 'noise', baseline['noise'])
    for e in effects:
        print(e['name'], f"{e['original_gain']:+.3%} -> {e['gain']:+.3%}")


if __name__ == '__main__':
    refresh(sys.argv[1])
