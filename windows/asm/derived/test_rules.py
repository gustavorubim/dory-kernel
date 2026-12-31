"""Decision boundaries only, no GPU and no real records."""
from unittest.mock import patch
from types import SimpleNamespace
import evaluate as e


def score(x, y):
    return x/y


j = SimpleNamespace(score=score, CFG={"merge": {"min_wins": 4, "simplify_ratio": .995},
                                   "gates": {"max_regression": .1}})


def test(primary, wins, expected, second=None, lines=1, worst=1):
    r = dict(noise=.00275, floor=.01, net_lines=lines,
             duel=dict(median=primary, wins=wins, components={"decode": worst}))
    dummy = dict(a=second, b=[1]*5, components={"decode": 1})
    with patch.object(e, "paired", return_value=dummy) as pair:
        result = e.decide(j, r, "best", "trial")
    assert result == expected, result
    if second is not None:
        pair.assert_called_once_with(j, "trial", "best")
    else:
        pair.assert_not_called()


if __name__ == "__main__":
    test(1.01, 4, ("merge", "speed"))
    test(1.03, 3, ("reject", "insufficient evidence"))
    test(1.006, 4, ("merge", "confirmed speed"), [1.005]*4+[.998])
    test(1.006, 5, ("reject", "insufficient evidence"), [1.001]*5)
    test(1.006, 4, ("reject", "insufficient evidence"), [1.01]*3+[.998]*2)
    test(1.002, 5, ("reject", "insufficient evidence"))
    test(1.02, 5, ("reject", "component regression"), worst=.899)
    test(.995, 1, ("merge", "simplification"), lines=-1)
    print("PASS | 8 decision boundary cases")
