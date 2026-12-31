"""CPU checks for the live-policy simulator. The control files come from train.py 1."""
from pathlib import Path
import subprocess
import numpy as np
from score import calibrate, choose, copy_rows, simulate, evaluate, CONTROL, RUNS, HERE, PROFILE


def check():
    prefix = RUNS / 'deployed_1'
    # This climb compares with seven_all, the engine's drafter until 059.
    file = subprocess.check_output(['git', 'show', '1022f21:windows/src/guesser.bin'], cwd=HERE)
    header = np.frombuffer(file, '<i4', 5)
    deployed = np.frombuffer(file, '<f4', 7 * 23, 20)
    assert header.tolist() == [512, 18072, 2048, 2, 0]
    edges, values = calibrate(prefix)
    assert np.array_equal(deployed, np.r_[edges.ravel(), values.ravel()])
    # Include overlapping matches and both lengths, including a 3-gram whose
    # continuation is older than that of the last matching 2-gram.
    rng = np.random.default_rng(54)
    stream = rng.integers(0, 5, 512).tolist()
    head = np.array([[1, 1, a, b, 2] for a, b in zip(stream, stream[1:])])
    spans = [(0, len(head))]
    copies = copy_rows(head, spans)
    probs = rng.uniform(0, 1, (len(head), 7)).astype('f')
    probs[:20] = 1
    probs[20:40] = 0
    width, extend, take = choose(probs, copies)
    for i, p in enumerate(probs):
        text = stream[:i+2]
        extended = p[0]*p[1]*p[2] >= np.float32(.55)
        assert extend[i] == extended
        options = [(p[:7 if extended else 3], False)]
        found = False
        for length in (3, 2):
            for at in range(len(text)-1, length-1, -1):
                if text[-length:] != text[at-length:at]:
                    continue
                copied = text[at:at+7]
                wrong = (.4 if length == 3 else .65) * (1-float(p[0]) if copied[0] == 2 else 1)
                options.append(([1-wrong] + [.85]*(len(copied)-1), True))
                right = 0
                for x, y in zip(copied, stream[i+2:]):
                    if x != y:
                        break
                    right += 1
                assert right == copies[3][i]
                found = True
                break
            if found:
                break
        best, proposals, copied = 0, 0, False
        for sequence, source in options:
            mass, value = 1., 0.
            for k, (chance, price) in enumerate(zip(sequence, [.09,.15,.21,1.29,1.38,1.41,1.47])):
                mass *= float(chance)
                value += mass
                if value-price > best:
                    best, proposals, copied = value-price, k+1, source
        assert proposals == width[i] and copied == take[i]
    base, rows = evaluate(prefix, CONTROL)
    assert np.array_equal(np.bincount(rows[:, 0].astype(int)), [0, 114, 124, 220])
    no_extension = simulate(prefix, CONTROL, dict(PROFILE, extend4_ms=0.))
    assert np.allclose(rows[:, 2]-no_extension[:, 2], PROFILE['extend4_ms'] * rows[:, 4])
    assert np.all(rows[:, 1] >= rows[:, 3])
    print('Passed calibration, 511 scalar policy comparisons, prefix equality and extension accounting.')
    print(base)


if __name__ == '__main__':
    check()
