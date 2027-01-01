"""CPU checks for task separation, token masking, pass accounting and attention indexing."""
import json
import numpy as np
from lab import HERE
from play import verify_passes
from scenarios import World, chat, audit, ordinary, parse
from shard import base_targets, phases


def test_attention():
    # Forward P[t,h,s-base] and backward dK/dV must name exactly the same pairs.
    for lengths in [[(512, False), (511, False), (1024, True), (1, False)],
                    [(510, True), (620, True), (918, True)]]:
        first = []
        for length, turn in lengths:
            start = len(first)
            first.extend([~start if turn else start] * length)
        first = np.asarray(first)
        assert len(first) == 2048
        bank = np.full((2048, 512), -1, dtype=int)
        for t, start in enumerate(first):
            base = max(~start, t - 507) if start < 0 else start
            bank[t, :t-base+1] = np.arange(base, t+1)
        for s, start in enumerate(first):
            stop = next((t for t in range(s, len(first)) if first[t] != start), len(first))
            ts = np.arange(s, min(stop, s+508) if start < 0 else stop)
            bases = np.maximum(~start, ts-507) if start < 0 else start
            assert (bank[ts, s - bases] == s).all()
            bank[ts, s - bases] = -1
        assert (bank == -1).all()
    print("full and sliding attention pairs agree")


def test_passes():
    x = [{"pass": 1, "replay": 0, "source": 1, "pick": [7, 8, 12]},
         {"pass": 4, "replay": 2, "source": 2, "pick": [11, 69]}]
    verify_passes([5, 7, 8, 9, 11], x)
    assert [(p["accepted"], p["delivered"]) for p in x] == [(2, 3), (1, 1)]
    verify_passes([11], [])
    verify_passes([1, 2], [{"pass": 1, "replay": 0, "source": 0, "pick": []}])
    assert list(phases([44, 13, 14, 50, 15, 11])) == ["thinking", "thinking", "call", "call", "call", "stop"]
    print("accepted prefixes, rejected suffixes, replay and stop verified")


def test_tools():
    words = chat.Words()
    questions = []
    for split in ("dev", "confirm"):
        q = [tuple(ordinary(words, split, i)) for i in range(48)]
        questions.extend(q)
        assert all(ordinary(words, split, i, True)[-2:] == [12,13] for i in range(48))
    assert len(set(questions)) == 96
    lengths = []
    for i in range(120):
        w = World("train", i)
        messages = [dict(role="user", content=w.questions[0])]
        prompt = words.ids(chat.render(messages, w.tools))
        assert prompt[-2] == 12
        lengths.append(len(prompt))
        simple = f"<tool_call>\n<function={w.lookup}>\n<parameter={w.label_key}>\n{w.labels[0]}\n</parameter>\n</function>\n</tool_call>"
        lookup = parse(simple)
        assert len(lookup) == 1 and lookup[0]["arguments"] == {w.label_key: w.labels[0]}
        found = json.loads(w.call(lookup[0]))["matches"]
        pick = {e["status"]: e[w.id_key] for e in found}
        first = dict(name=w.action, arguments={w.id_key: pick[w.chosen]})
        answer = json.loads(w.call(first))
        if w.retry:
            assert "error" in answer
            answer = json.loads(w.call(dict(name=w.action, arguments={w.id_key: pick["alternate"]})))
        assert answer["ok"] and w.summary()["primary_ok"]
        assert "error" in json.loads(w.call({"name": "bad", "arguments": {}}))
    print(f"120 in-memory scenarios and tools checked, initial prompts {min(lengths)} to {max(lengths)} tokens")
    print("old proposal positions", base_targets())


if __name__ == "__main__":
    audit()
    test_attention()
    test_passes()
    test_tools()
