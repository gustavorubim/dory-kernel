"""Build and run one seven-proposal trainer at a time, locally from the repo root."""
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / 'windows/bench')]
import pipeline as P
import run as judge

OLD = ROOT / 'build/train/arena'
P.A = ROOT / 'build/trainer-v2/arena'
RUNS = P.A / 'runs'
CONTROL = dict(sets="old,big0,big1,real0,real1", ahead=7, init="all512",
               options=dict(layers=2, steps=4000, rate=.0005, every=500))
END = dt.datetime(2026, 12, 31, 14, tzinfo=dt.timezone.utc)


def train(name, config, seed, frozen=False, report=False):
    """Always keep the original widening, training schedule and test assignments."""
    assert config['sets'].split(',')[:3] == ['old', 'big0', 'big1']
    assert set(config['sets'].split(',')[3:]) <= {'real0', 'real1'}
    for sub in ['src', 'bin', 'runs']:
        (P.A / sub).mkdir(parents=True, exist_ok=True)
    src, dst = HERE.parent / 'src/train.cu', P.A / 'src/train.cu'
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copyfile(src, dst)
    prefix = RUNS / name
    options = dict(config['options'], seed=seed, policy=1)
    start = 'seven_all' if frozen else 'seven_all_start'
    if frozen:
        options['steps'] = 0
    if report:
        options['report'] = 1
        start = None
    options['from'] = (OLD / 'runs' / start if start else RUNS / name.removesuffix('_report')).as_posix()
    entry = dict(config, name=name, init=(OLD / config['init']).as_posix(), options=options)
    meta = prefix.with_suffix('.config.json')
    if meta.exists():
        assert json.loads(meta.read_text()) == entry
        assert prefix.with_suffix('.done').exists(), f'Interrupted run at {prefix}'
        return prefix
    # Observed about 0.13 s/step. Allow extra time for checkpoint evaluation
    # and reserve ten minutes for the frozen comparison and official holdout.
    reserve = 120 if frozen else 600 + options['steps'] * .15
    if (END - dt.datetime.now(dt.timezone.utc)).total_seconds() < reserve:
        raise SystemExit('Reserved time for final checks.')
    P.build([entry])
    judge.preflight()
    judge.cool_down()
    print('start', name, dt.datetime.now().isoformat(), flush=True)
    meta.write_text(json.dumps(entry, indent=2))
    with prefix.with_suffix('.log').open('x') as log:
        subprocess.run(P.command(entry), stdout=log, stderr=subprocess.STDOUT, check=True)
    assert P.lines(name)[-1]['what'] == 'held'
    assert prefix.with_suffix('.policy').stat().st_size > 0
    prefix.with_suffix('.done').touch()
    print('completed', name, dt.datetime.now().isoformat(), flush=True)
    return prefix


if __name__ == '__main__':
    for s in map(int, sys.argv[1:]):
        p = train(f'deployed_{s}', CONTROL, s, frozen=s == 1)
        if s == 1:
            for ext in ['.net', '.odds', '.odds.all']:
                print(ext, 'identical', p.with_suffix(ext).read_bytes() ==
                      (OLD / 'runs' / ('seven_all' + ext)).read_bytes(), flush=True)
