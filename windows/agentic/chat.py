"""Turns a conversation with tools into the model's tokens, as its chat_template.jinja does. check.py compares the two."""
import ast, json, re
import fetch
MODEL = fetch.root() / "models/Dory2.0-4B-NVFP4"
RULES = ast.literal_eval(re.search(r"\{\{- ('\\n\\nIf you choose to call.*?</IMPORTANT>') \}\}", (MODEL / "chat_template.jinja").read_text(encoding="utf-8"), re.S).group(1))
START, END = "<|im_start|>", "<|im_end|>\n"
js = lambda x: json.dumps(x, ensure_ascii=False)
show = lambda v: js(v) if isinstance(v, (dict, list, tuple)) else str(v)
rest = lambda d, known: "".join(f"\n<{k}>{show(v)}</{k}>" for k, v in d.items() if k not in known)

def head(tools):
    s = START + "system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
    for t in tools:
        t = t["function"]; p = t["parameters"]
        s += f"\n<function>\n<name>{t['name']}</name>\n<description>{t['description'].strip()}</description>\n<parameters>"
        for n, f in p["properties"].items():
            s += f"\n<parameter>\n<name>{n}</name>"
            if "type" in f: s += f"\n<type>{f['type']}</type>"
            if "description" in f: s += f"\n<description>{f['description'].strip()}</description>"
            if "enum" in f: s += f"\n<enum>{js(f['enum'])}</enum>"
            s += rest(f, ("name", "type", "description", "enum")) + "\n</parameter>"
        s += rest(p, ("type", "properties", "required"))
        if "required" in p: s += f"\n<required>{js(p['required'])}</required>"
        s += "\n</parameters>" + rest(t, ("type", "name", "description", "parameters")) + "\n</function>"
    return s + "\n</tools>" + RULES + END

def render(messages, tools):
    last = max(i for i, m in enumerate(messages) if m["role"] == "user"); s = head(tools)
    for i, m in enumerate(messages):
        if m["role"] == "user": s += START + "user\n" + m["content"] + END
        elif m["role"] == "tool":
            if messages[i - 1]["role"] != "tool": s += START + "user\n"
            s += "<tool_response>\n" + m["content"] + "\n</tool_response>\n"
            if i + 1 == len(messages) or messages[i + 1]["role"] != "tool": s += END
        else:       # only the thoughts since the latest question stay in the context
            c = f"<think>\n{m['reasoning_content']}</think>{m['content']}" if m["reasoning_content"].strip() else f"<think></think>{m['content']}"
            if i < last: c = "<think></think>" + c.split("</think>")[-1]
            s += START + "assistant\n" + c.strip()
            if m.get("tool_calls"):
                s += "\n"
                for t in m["tool_calls"]:
                    s += f"<tool_call>\n<function={t['function']['name']}>\n"
                    s += "".join(f"<parameter={k}>\n{show(v)}\n</parameter>\n" for k, v in t["function"]["arguments"].items())
                    s += "</function>\n</tool_call>\n"
            s += END
    return s + START + "assistant\n<think>\n"

class Words:
    def __init__(self):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    def ids(self, s): return self.t.encode(s, add_special_tokens=False).ids
    def text(self, ids): return self.t.decode(ids, skip_special_tokens=False)
