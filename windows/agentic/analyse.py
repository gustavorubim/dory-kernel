"""analyse.py TRACE : where the time goes, from the recorded times of every word. Words that one pass confirms arrive together."""
import collections, json, sys
import fetch
THINK, CALL = 13, 14        # the tokens </think> and <tool_call>
d = json.loads((fetch.root() / f"build/agentic/{sys.argv[1]}.json").read_text())["tasks"]; kinds, sizes, lengths = (collections.defaultdict(lambda: [0, 0, 0.]) for _ in range(3))
read = write = prompt = again = exact = later = 0; reply = []
for t in d:
    before = None
    for s in t["steps"]:
        p, out, at = s["prompt"], s["out"], s["at"]; read += at[0]; write += at[-1] - at[0]; prompt += len(p); reply.append(len(out))
        if before:
            c = next((i for i, (x, y) in enumerate(zip(before, p)) if x != y), min(len(before), len(p))); again += c; later += 1; exact += c == len(before)
        before = p + out; kind, i = "thinking", 1
        if THINK not in out: kind = "thinking"
        while i < len(out):
            j = i + 1
            while j < len(out) and at[j] - at[j - 1] < .002: j += 1
            if THINK in out[:i]: kind = "tool call" if CALL in out[:i] else "answer"
            for where, key in ((kinds, kind), (lengths, (len(p) + i) // 1000)):
                k = where[key]; k[0] += j - i; k[1] += 1; k[2] += at[j - 1] - at[i - 1]
            i = j
n = len(reply); print(f"{len(d)} tasks: {sum(all(t['good']) for t in d)} fully right, {sum(sum(t['good']) for t in d)} of {sum(len(t['good']) for t in d)} questions right")
print(f"{n} requests: prompt {prompt / n:.0f} tokens, reply {sum(reply) / n:.0f} on average | reading {read:.0f} s ({read / (read + write):.0%}), writing {write:.0f} s")
print(f"{again / prompt:.1%} of all prompt tokens were already read for the request before | {exact} of {later} requests only add to it")
print(f"reading {prompt / read:.0f} tok/s, writing {(sum(reply) - n) / write:.1f} tok/s")
for title, where in (("kind of text", kinds), ("thousand tokens of context", lengths)):
    for k, (w, passes, s) in sorted(where.items(), key=lambda x: str(x[0])): print(f"  {title} {k!s:10} {w:6} words  {w / s:6.1f} tok/s  {w / passes:5.3f} words per pass  {1000 * s / passes:6.3f} ms per pass")
