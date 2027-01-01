"""The simulated tools of BFCL's multi-turn tasks, and its check of the results. Their classes come from Berkeley's repository
(see fetch.py); this file calls them without `eval`: only tools from the task's list, and only with plain values."""
import ast, copy, importlib.util, json, re, sys, types
import fetch
DIR = fetch.root() / "build/agentic/bfcl"
FILE = dict(GorillaFileSystem="gorilla_file_system", MathAPI="math_api", MessageAPI="message_api", TwitterAPI="posting_api",
            TicketAPI="ticket_api", TradingBot="trading_bot", TravelAPI="travel_booking", VehicleControlAPI="vehicle_control")
TYPES = dict(dict="object", float="number", tuple="array", any="string")      # as BFCL translates them for chat models
PACK = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"

def module(name):
    full = f"{PACK}.{name}"
    if full not in sys.modules:
        for i in range(1, PACK.count(".") + 2): sys.modules.setdefault(".".join(PACK.split(".")[:i]), types.ModuleType("package"))
        spec = importlib.util.spec_from_file_location(full, DIR / f"{name}.py"); m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m; spec.loader.exec_module(m)
    return sys.modules[full]
def tasks():
    read = lambda f: [json.loads(l) for l in (DIR / f).read_text(encoding="utf-8").splitlines() if l]
    answers = {a["id"]: a["ground_truth"] for a in read("answers_BFCL_v4_multi_turn_base.json")}
    return [dict(t, answers=answers[t["id"]]) for t in read("BFCL_v4_multi_turn_base.json")]
def clean(x):
    if isinstance(x, list): return [clean(v) for v in x]
    if not isinstance(x, dict): return x
    return {k: TYPES.get(v, v) if k == "type" and isinstance(v, str) else clean(v) for k, v in x.items()}
def descriptions(task):
    """The task's tools for the chat template. The form of each tool's result is left out, to fit into the context."""
    out = []
    for c in task["involved_classes"]:
        for l in (DIR / f"{FILE[c]}.json").read_text(encoding="utf-8").splitlines():
            d = json.loads(l); d.pop("response", None)
            if d["name"] not in task.get("excluded_function", []): out.append(dict(type="function", function=clean(d)))
    return out

class World:
    """One copy of the simulated tools, with the task's starting state."""
    def __init__(self, task):
        module("long_context"); self.all = {}
        for c in task["involved_classes"]:
            self.all[c] = getattr(module(FILE[c]), c)()
            if c != "MathAPI": self.all[c]._load_scenario(copy.deepcopy(task["initial_config"].get(c, {})), long_context=False)
        self.find = {n: getattr(o, n) for o in self.all.values() for n in dir(o) if not n.startswith("_") and callable(getattr(o, n))}
    def call(self, name, args=(), kw={}):
        try:
            if name not in self.find: raise Exception(f"there is no function {name}")
            r = self.find[name](*args, **kw)
            if isinstance(r, str): return r
            if isinstance(r, dict):
                try: return json.dumps(r)
                except TypeError: return str(r)
            return str(r)
        except Exception as e: return f"Error during execution: {e}"
    def line(self, text):
        """A call written as Python, as in BFCL's answers. Read, not evaluated."""
        c = ast.parse(text.strip(), mode="eval").body; v = ast.literal_eval
        return self.call(c.func.id, [v(a) for a in c.args], {k.arg: v(k.value) for k in c.keywords})
    def same(self, other):
        return all(getattr(self.all[c], k) == v for c, o in other.all.items() for k, v in vars(o).items() if not k.startswith("_"))

def contains(all, some):
    left = list(all)
    for s in some:
        if s not in left: return False
        left.remove(s)
    return True

CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
def parse(text, described):
    """The tool calls in a reply, in the format of the model's chat template."""
    kinds = {d["function"]["name"]: d["function"]["parameters"].get("properties", {}) for d in described}; calls = []
    for name, body in CALL.findall(text):
        args = {}
        for k, v in PARAM.findall(body):
            if kinds.get(name.strip(), {}).get(k, {}).get("type", "string") != "string":
                for read in (json.loads, ast.literal_eval):
                    try: v = read(v); break
                    except (ValueError, SyntaxError): pass
            args[k] = v
        calls.append(dict(name=name.strip(), arguments=args))
    return calls
