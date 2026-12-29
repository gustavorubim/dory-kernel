"""Builds guesses.bin: which token usually follows the last two (or one), learned from the model's own answers.

    python3 src/make_guesses.py ANSWERS.json     # a list of [prompt ids, answer ids]

The answers are the first 320 to 400 tokens this engine writes for each line of guess_prompts.txt, asked as a chat.
None of those prompts is in the benchmark.

Each entry is 64 bits: two tokens of context and the next token, 17 bits each. NONE stands for "no such token".
An entry whose guess is NONE tells the engine not to guess, although the shorter context would have.
The engine checks every guess, so this file affects speed but never the answer.
"""
import collections
import json
import pathlib
import sys

NONE = (1 << 17) - 1
SURE = 0.4      # least share of the time a guess must be right
SEEN = 2        # least number of times the context must occur

after = collections.defaultdict(collections.Counter)
for prompt, answer in json.load(open(sys.argv[1])):
    text = prompt[-2:] + answer
    for i in range(2, len(text)):
        after[NONE, text[i - 1]][text[i]] += 1
        after[text[i - 2], text[i - 1]][text[i]] += 1

best = {}
for context, words in after.items():
    word, n = words.most_common(1)[0]
    total = sum(words.values())
    if total >= SEEN:
        best[context] = word if n / (total + 1) >= SURE else NONE
short = lambda c: best.get((NONE, c[1]), NONE)
# Keep an entry only if it changes what the shorter context alone would say.
entries = sorted(a << 34 | b << 17 | w for (a, b), w in best.items() if (w != NONE if a == NONE else w != short((a, b))))
out = pathlib.Path(__file__).with_name("guesses.bin")
out.write_bytes(b"".join(e.to_bytes(8, "little") for e in entries))
print(f"{len(entries)} entries, {out.stat().st_size / 1e3:.0f} kB")
