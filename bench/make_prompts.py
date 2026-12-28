# /// script
# requires-python = ">=3.11"
# dependencies = ["tokenizers<1"]
# ///
"""Creates bench/prompts.json. Run once, by the owner, before M0. Changing it afterwards invalidates the ledger."""
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
tok = Tokenizer.from_file(str(ROOT / "models/Dory2.0-4B-NVFP4/tokenizer.json"))
ids = lambda s: tok.encode(s, add_special_tokens=False).ids
text = lambda p: (ROOT / p).read_text()
chat = lambda s: ids(f"<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n")


def long_chat(question, path, total=1024):
    head, tail = ids(f"<|im_start|>user\n{question}\n\n"), ids("<|im_end|>\n<|im_start|>assistant\n<think>\n")
    return head + ids(text(path))[:total - len(head) - len(tail)] + tail


BUG = '''def merge(a, b):
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    return out
'''
sets = {
    "warmup": chat("Say hello."),
    "speed": [
        dict(name="chat", ids=chat("Why does bread go stale faster in the fridge than on the counter?")),
        dict(name="code", ids=chat(f"This merge function loses elements. Fix it and return the whole function.\n\n{BUG}")),
        dict(name="math", ids=chat("How many positive integers below 1000 are divisible by 6 or 15, but not by both?")),
        dict(name="long", ids=long_chat("Summarise the key design choices in this document.", "docs/MODEL.md")),
    ],
    "holdout": [
        dict(name="chat", ids=chat("Plan a rainy Saturday in Lisbon for two people who dislike museums.")),
        dict(name="code", ids=chat("Write a C function that reverses the words in a string in place, without allocating.")),
        dict(name="math", ids=chat("A fair die is rolled until the total is at least 10. What is the expected number of rolls?")),
        dict(name="long", ids=long_chat("Which three of these ideas would you try first, and why?", "docs/IDEAS.md")),
    ],
    "quality": [dict(name=p, ids=ids(text(p))[:512]) for p in ("SPEC.md", "AGENTS.md", "docs/MODEL.md", "bench/run.py")],
}
(ROOT / "bench/prompts.json").write_text(json.dumps(sets) + "\n")
for k, v in sets.items():
    print(k, len(v) if k == "warmup" else {p["name"]: len(p["ids"]) for p in v})
for s in ("speed", "holdout"):
    print(repr(tok.decode(sets[s][1]["ids"], skip_special_tokens=False)[:160]))
