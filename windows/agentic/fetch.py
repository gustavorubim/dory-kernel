"""fetch.py : gets the multi-turn tasks and the simulated tools of the Berkeley Function Calling Leaderboard (Apache 2.0),
at a fixed commit, into build/agentic/bfcl. https://github.com/ShishirPatil/gorilla"""
import pathlib, urllib.request, hashlib, json, concurrent.futures as cf
COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BASE = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}/"
B = "berkeley-function-call-leaderboard/bfcl_eval/"
APIS = ["gorilla_file_system", "math_api", "message_api", "posting_api", "ticket_api", "trading_bot", "travel_booking", "vehicle_control"]
FILES = ["LICENSE", B + "data/BFCL_v4_multi_turn_base.json", B + "data/possible_answer/BFCL_v4_multi_turn_base.json",
         B + "eval_checker/multi_turn_eval/multi_turn_checker.py", B + "eval_checker/multi_turn_eval/multi_turn_utils.py",
         B + "eval_checker/multi_turn_eval/func_source_code/long_context.py"]
FILES += [B + f"data/multi_turn_func_doc/{a}.json" for a in APIS] + [B + f"eval_checker/multi_turn_eval/func_source_code/{a}.py" for a in APIS]

def root():     # the main checkout, also from a worktree
    p = pathlib.Path(__file__).resolve()
    return next(q for q in p.parents if (q / "models").exists())
def name(f): return f.replace(B + "data/possible_answer/", "answers_").split("/")[-1]
if __name__ == "__main__":
    out = root() / "build/agentic/bfcl"; out.mkdir(parents=True, exist_ok=True)
    def get(f):
        b = urllib.request.urlopen(urllib.request.Request(BASE + f, headers={"User-Agent": "python"}), timeout=60).read()
        (out / name(f)).write_bytes(b); return name(f), len(b), hashlib.sha256(b).hexdigest()
    with cf.ThreadPoolExecutor(8) as x: got = list(x.map(get, FILES))
    (out / "files.json").write_text(json.dumps({n: h for n, _, h in got}, indent=1))
    print(len(got), "files,", sum(s for _, s, _ in got), "bytes")
