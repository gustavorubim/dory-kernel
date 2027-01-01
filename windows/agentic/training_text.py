"""training_text.py TRACE : how much of the drafter's training text is agentic, and which words of the recorded replies are not in its list."""
import collections, json, sys
import numpy as np
import chat, fetch
B = fetch.root() / "build"; words = chat.Words(); THINK_END, CALL, RESULT = 13, 14, 16; START = 10
SETS = [B / f"batch4/{k}.tokens" for k in ("old", "big0", "big1")] + [B / f"real/real{i}.tokens" for i in range(6)]      # what again2 learned from
size = np.fromfile(B / "train/all512.init", "<i4", 1)[0]; listed = np.zeros(131072, bool); listed[np.fromfile(B / "train/all512.init", "<i4", 2 + size)[2:]] = True
missing = lambda x: f"{100 * (~listed[np.asarray(x)]).mean():.2f}% not in the drafter's list"

def texts(path):
    a = np.fromfile(path, "<i4"); at = 0
    while at + 2 < len(a) and at + 2 + a[at] <= len(a): yield a[at + 2:at + 2 + a[at]], int(a[at + 1]); at += 2 + a[at]

n = collections.Counter(); prompts, lengths, answers = [], [], []
for path in SETS:
    for t, p in texts(path):
        s = words.text(t[:p].tolist()); n["texts"] += 1; prompts.append(p); lengths.append(len(t)); answers.append(t[p:])
        n["with tools described"] += "<tools>" in s or "# Tools" in s; n["with a system message"] += "<|im_start|>system" in s
        n["with more than one question"] += int((t[:p] == START).sum() > 2); n["with a tool call or result"] += bool(np.isin(t, [CALL, RESULT]).any())
print(", ".join(f"{v} {k}" for k, v in n.items())); a = np.concatenate(answers)
print(f"prompt {np.mean(prompts):.0f} tokens on average, longest text {max(lengths)} | {len(a)} words in answers, {missing(a)}")
print(f"exam, questions of real people: {missing(np.concatenate([t[p:] for t, p in texts(B / 'real/exam.tokens')]))}")
print(f"list of {size} words, <tool_call> is {'' if listed[CALL] else 'not '}in it")
kinds = collections.defaultdict(list)
for t in json.loads((B / f"agentic/{sys.argv[1]}.json").read_text())["tasks"]:
    for s in t["steps"]:
        kind = "thinking"
        for x in s["out"]:
            kinds[kind].append(x); kind = {THINK_END: "answer", CALL: "tool call"}.get(x, kind)
for k, v in kinds.items(): print(f"  {k:10} {len(v):6} words, {missing(v)}")
print(f"  all        {sum(map(len, kinds.values())):6} words, {missing(np.concatenate(list(kinds.values())))}")
