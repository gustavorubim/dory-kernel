"""check.py TRACE : compares chat.py's text with llama.cpp's, which reads the model's own template, for every state of the recorded conversations."""
import json, sys, urllib.request
import chat, fetch, replay, tools
d = json.loads((fetch.root() / f"build/agentic/{sys.argv[1]}.json").read_text())["tasks"]; all_ = {t["id"]: t for t in tools.tasks()}; l = replay.Llama(False); right = wrong = 0
try:
    for t in d:
        described, m = tools.descriptions(all_[t["id"]]), t["messages"]
        for n in range(1, len(m) + 1):
            if n < len(m) and m[n]["role"] != "assistant": continue      # only where the model has to reply
            if m[n - 1]["role"] == "assistant": continue
            send = [dict(x, tool_calls=[dict(type="function", id=str(i), function=dict(name=c["function"]["name"], arguments=json.dumps(c["function"]["arguments"]))) for i, c in enumerate(x["tool_calls"])]) if x.get("tool_calls")
                    else {k: v for k, v in x.items() if k != "tool_calls"} for x in m[:n]]
            q = urllib.request.Request(l.e.url + "/apply-template", json.dumps(dict(messages=send, tools=described, chat_template_kwargs=dict(truncate_history_thinking=True))).encode(), {"Content-Type": "application/json"})
            a, b = json.load(urllib.request.urlopen(q))["prompt"], chat.render(m[:n], described)
            if a == b: right += 1; continue
            wrong += 1; i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            if wrong < 4: print(t["id"], n, "differs at", i, "\n  llama.cpp", repr(a[i - 60:i + 80]), "\n  chat.py  ", repr(b[i - 60:i + 80]))
finally: l.close()
print(f"{right} of {right + wrong} prompts are the same")
