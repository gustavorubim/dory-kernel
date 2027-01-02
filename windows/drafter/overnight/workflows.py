"""Deterministic multi-argument simulations. Calls are inert local dictionary operations."""
import argparse
from collections import Counter
import json
import random
import shutil
from common import HERE, LAB, remaining, digest
import play
from play import DATA, run, load
from scenarios import chat

# Domain, entity field, selector, units. The tools and schemas are disjoint by split.
DOMAINS = {
    "train": """fabric roll color yards
cafe blend roast bags
freight route depot crates
sketch canvas style layers
ceramic mold pattern pieces
terrace planter exposure liters
wire spool grade meters
repair order stage parts
magazine issue section pages
rental kiosk category lockers
raffle booth series tickets
venue stage zone seats
lantern rack shape bulbs
toy kit edition blocks
packing pallet shape boxes
recipe batch ingredient portions
workshop station shift projects
lighting scene fixture watts
sports squad position jerseys
textile bundle weave threads
stationery design finish sheets
binder folder subject cards
orchestra session section players
carpet sample texture squares""",
    "dev": """render job variant frames
index shard tier records
transcript segment channel lines
fixture circuit panel lamps
quiz topic level points
freightcar carriage class bunks
bench trial target cycles
habitat pen sector birds
catalog package version entries
labeller unit format tags""",
}


def catalog(split):
    return [row.split() for row in DOMAINS[split].splitlines()]


def tool(name, doc, fields):
    params = dict(type="object", required=list(fields), properties=fields)
    return dict(type="function",function=dict(name=name,description=doc,parameters=params))


def field(text,kind="string",**attributes):
    return dict(type=kind,description=text,**attributes)


class Workflow:
    def __init__(self, split, index):
        assert split in DOMAINS
        rng = random.Random(f"workflow-v2/{split}/{index}")
        dev = split=="dev"
        families = catalog(split)
        row, d = divmod(index,len(families))
        self.family,self.key,self.attr,self.unit = families[d]
        self.id = f"{split}-multi-{self.family}-{row:04d}"
        self.mode = (row+d)%4
        self.codes = [f"{self.family[:2].upper()}{row+10}-{n}" for n in rng.sample(range(100,9999),2)]
        self.options = rng.sample(["mint","chalk","amber","slate","indigo","silver","oak","jade"],2)
        amount = rng.sample(range(15,89),4)
        self.counts = {k:dict(zip(self.options,amount[2*i:2*i+2])) for i,k in enumerate(self.codes)}
        self.versions = {k:rng.randrange(1,50) for k in self.codes}
        self.amount = "difference" if dev else "delta"
        self.version = "expected_revision" if dev else "version"
        self.get = ("read_" if dev else "inspect_")+self.family
        self.all = ("summarize_" if dev else "list_")+self.family
        self.put = ("adjust_" if dev else "change_")+self.family
        self.errors = 0
        self.changes = []
        self.lookups = []
        ids = {self.key:field("Exact identifier for the "+self.key)}
        both = {**ids,self.attr:field("Named subdivision",enum=self.options)}
        self.tools = [
            tool(self.all, f"Return all {self.unit} by {self.attr} with current revision for a {self.key}.", ids),
            tool(self.get, f"Read a single count of {self.unit} with its revision.", both),
            tool(self.put, f"Add a signed change to the count of {self.unit}, only at the current revision.",
                 {**both,self.amount:field("Signed adjustment","integer"),
                  self.version:field("Current revision before this change","integer")})]
        rng.shuffle(self.tools)
        a,b = self.codes
        lo,hi = self.options
        delta = rng.randint(2,9)
        self.target = (a,lo) if self.mode!=2 else (b,hi)
        train = [
            [f"Get the {self.unit} for {a} with {self.attr} {lo}. I need its count and version.",
             f"Add {delta} there and give the new count."],
            [f"Compare {lo} and {hi} for {self.key} {a}. Which has more {self.unit}, and by how many?",
             f"Can you also list the figures for {b}?"],
            [f"Read {hi} for {b} and {lo} for {a}. Show their total in {self.unit}.",
             f"Subtract {delta} from the {hi} count on {b}. Report the before and after."],
            [f"Use the tools to add {delta} {self.unit} to {lo} in {a}. Look up the current revision first.",
             f"Please check the full breakdown for that same {self.key} now. Use a compact table."]]
        development = [
            [f"For {self.key} {a}, tell me how many {self.unit} fall under {lo} and which revision you read.",
             f"Increase that figure by {delta}. What value did the operation return?"],
            [f"I need the difference between the two {self.attr} counts in {a}, including the larger name.",
             f"Show both categories for {b} as a separate row."],
            [f"How many {self.unit} are there across the {hi} part of {b} and the {lo} part of {a} together?",
             f"Remove {delta} {self.unit} from the first of those. Include the original value."],
            [f"Raise {a}'s {lo} count by {delta} using its current revision from the tools.",
             f"Read it back with all {self.attr} values included."]]
        self.questions = (development if dev else train)[self.mode]
        self.pretty = rng.choice([None,None,2])

    def call(self,call):
        name,kw = call["name"],call["arguments"]
        k = kw.get(self.key)
        x = kw.get(self.attr)
        if k not in self.counts:
            data = {"error":"Use a known identifier from this request."}
        elif name == self.all and set(kw)=={self.key}:
            self.lookups.append(k)
            data = {self.key:k, self.unit:self.counts[k], self.version:self.versions[k]}
        elif name==self.get and x in self.options and set(kw)=={self.key,self.attr}:
            self.lookups.append(k)
            data = {self.key:k, self.attr:x, self.unit:self.counts[k][x], self.version:self.versions[k]}
        elif name==self.put and x in self.options and set(kw)=={self.key,self.attr,self.version,self.amount}:
            try:
                rev,delta = int(kw[self.version]),int(kw[self.amount])
            except (TypeError,ValueError):
                rev,delta = -1,0
            if rev!=self.versions[k] or not 0<abs(delta)<=12:
                data = {"error":"Check revision and signed change.",self.version:self.versions[k]}
            else:
                self.counts[k][x] += delta
                self.versions[k] += 1
                self.changes.append([k,x,delta])
                data = {"saved":True,self.key:k,self.attr:x,self.unit:self.counts[k][x],self.version:self.versions[k]}
        else:
            data = {"error":"Check the operation and fields in the schema."}
        self.errors += int("error" in data)
        return json.dumps(data,indent=self.pretty)

    def summary(self):
        ok = bool(self.lookups) if self.mode==1 else any((k,x)==self.target for k,x,_ in self.changes)
        return dict(primary_ok=ok,mode=self.mode,changes=self.changes,reads=self.lookups,
                    counts=self.counts,revisions=self.versions,errors=self.errors)


def test():
    names,ids,questions = set(),set(),set()
    for split, n in (("train",384),("dev",40)):
        now = set()
        for i in range(n):
            a,b = Workflow(split,i),Workflow(split,i)
            assert a.__dict__ == b.__dict__
            assert a.id not in ids and tuple(a.questions) not in questions
            ids.add(a.id)
            questions.add(tuple(a.questions))
            now.update(t["function"]["name"] for t in a.tools)
            k,x = a.target
            args = {a.key:k,a.attr:x}
            old = json.loads(a.call(dict(name=a.get,arguments=args)))
            req = dict(name=a.put,arguments={**args,a.amount:"2",a.version:str(old[a.version])})
            assert json.loads(a.call(req))[a.unit] == old[a.unit]+2
            assert "error" in json.loads(a.call(req))
            assert "error" in json.loads(a.call(dict(name="other",arguments={})))
            assert len(a.changes)==1 and a.errors==2
        assert len(now)==3*len(catalog(split)) and not names & now
        names.update(now)
    print(len(ids),"tasks and",len(names),"unique tool schemas passed",flush=True)


def batch(tag):
    if tag=="dev":
        return "multi-R","dev",0,40
    i=int(tag)
    assert 0<=i<6
    return f"varied{i}","train",i*64,64


def collect(tag):
    name,split,start,count = batch(tag)
    if remaining() < 5600 or shutil.disk_usage(LAB).free<34*2**30:
        raise RuntimeError("Reserve time and space for integration")
    # Use the same renderer, capture path, turn cap and exact stop logic as D4.
    old = play.World
    try:
        play.World = Workflow
        run(name,"trace","R",split,"agent",start,count,capture=split=="train",limit=448,warm=split=="dev")
    finally:
        play.World = old


def inspect(tag):
    name,split,start,count = batch(tag)
    file = DATA/(name+".jsonl")
    meta = json.loads((DATA/(name+".summary.json")).read_text())
    assert digest(file)==meta["hash"] and meta["tasks"]==count
    tasks=list(load(name))
    assert len(tasks)==count
    by=Counter()
    for i,t in enumerate(tasks,start):
        world=Workflow(split,i)
        assert t["id"]==world.id and t["queries"]==world.questions
        for r in t["requests"]:
            assert [world.call(c) for c in r["calls"]] == r["results"]
            assert len(r["prompt"])+len(r["out"])<=4096
            if r["ended"] and len(r["out"])>=9:
                by["eligible"] += len(r["out"])-1
            by["calls"]+=len(r["calls"])
        assert world.summary()==t["state"]
        by["families_"+world.family]+=1
    return dict(tasks=count,requests=meta["requests"],clipped=meta["clipped"],hash=meta["hash"],
                eligible=by["eligible"],calls=by["calls"],families=sum(k.startswith("families_") for k in by))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["test","collect","inspect"])
    parser.add_argument("tags",nargs="*")
    args=parser.parse_args()
    test()
    if args.command!="test":
        for tag in args.tags:
            if args.command=="collect":
                collect(tag)
            print(tag,inspect(tag),flush=True)
