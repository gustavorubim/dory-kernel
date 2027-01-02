"""Reporting only. In-memory engineering tasks. Model output cannot call the host or services."""
import json
import random

# System label, reference field, operation, measurement unit, expected categories.
SPECS = (
    ("build","run_key","rerun","failed_checks",("compiler","linker","packager")),
    ("notebook","cell_ref","reevaluate","stale_outputs",("loading","cleanup","chart")),
    ("bundle","asset_code","repack","extra_kib",("icons","shaders","fonts")),
    ("fixture","sample_tag","refresh","mismatches",("integers","unicode","whitespace")),
    ("manual","chapter_key","reindex","missing_links",("install","tutorial","glossary")),
    ("dataset","chunk_id","recount","bad_rows",("metrics","logs","traces")),
    ("release","artifact_id","revalidate","invalid_entries",("metadata","checksums","symbols")),
    ("locale","language_key","rescan","missing_strings",("labels","hints","dialogs")),
)


def function(name,text,fields):
    return dict(type="function",function=dict(name=name,description=text,parameters=dict(
        type="object",properties={k:dict(type="string",description=v) for k,v in fields.items()},
        required=list(fields))))


class Review:
    def __init__(self,split,index):
        assert split=="review" and 0<=index<40
        rng=random.Random(f"engineering-review-1/{index}")
        row,d=divmod(index,len(SPECS))
        kind,key,act,metric,parts=SPECS[d]
        self.family,self.key,self.metric,self.row=kind,key,metric,row
        self.id=f"review-engineering-{d}-{row}"
        self.names=[f"{kind}_{v}" for v in ("report","history",act,"status")]
        self.tools=[
            function(self.names[0],f"Get all components' current {metric} counts and the active revision.",{key:"Exact "+kind+" ID."}),
            function(self.names[1],f"Previous revision counts of {metric} before the current revision.",{key:"Exact "+kind+" ID."}),
            function(self.names[2],f"Start a simulated {act} of one component, returning a ticket for the status tool.",
                     {key:"Exact "+kind+" ID.","component":"Component name from the report.","revision":"Active revision from the report."}),
            function(self.names[3],"Finish a simulated operation and return the updated count.",{"ticket":"Ticket from the start operation."})]
        rng.shuffle(self.tools)
        self.code=f"{kind.upper()[:3]}.{rng.randint(1000,9999)}.{rng.randrange(10)}"
        self.rev=f"r{rng.randint(30,999)}"
        self.values=dict(zip(parts,rng.sample(range(3,44),3)))
        self.previous={k:v+rng.choice([1,2,4,5]) for k,v in self.values.items()}
        self.pending={}
        self.completed={}
        self.errors=0
        self.reads=[]
        self.ticket=f"task_{rng.randint(100000,999999)}"
        self.expected=max(self.values,key=self.values.get) if row in (0,3) else rng.choice(parts)
        p=self.expected
        self.questions=[
            [f"Review {self.code}. Which component has the highest current {metric} count? Include the active revision.",
             f"Please {act} just that component, wait for its result and give the before and after counts."],
            [f"Compare this and the previous revision of {self.code} for {p}. Give me the exact change in {metric}.",
             "Did the other two components improve too? A small table would help."],
            [f"Start a {act} for {p} on {self.code} using the current revision. Stop after you get the ticket.",
             "Now finish that operation. Then check the newest report and tell me the total across components."],
            [f"Look at {self.code}. Find the component with the most {metric}, {act} it, and check the result. Leave the others alone.",
             "Summarize what is still outstanding in one sentence."],
            [f"For {self.code}, give me a JSON object with current and previous counts by component.",
             f"Thanks. What fraction of the current total comes from {p}?"]][row]
        self.questions[1]=f"About {self.code}, " + self.questions[1][0].lower() + self.questions[1][1:]

    def call(self,request):
        name,kw=request["name"],request["arguments"]
        ok=kw.get(self.key)==self.code
        if name in self.names[:2] and ok and set(kw)=={self.key}:
            current=name==self.names[0]
            self.reads.append("current" if current else "previous")
            result={self.key:self.code,"revision":self.rev if current else "previous",
                    self.metric:self.values if current else self.previous}
        elif name==self.names[2] and ok and kw.get("component") in self.values and kw.get("revision")==self.rev:
            component=kw["component"]
            if self.pending or self.completed:
                result={"error":"An operation already exists for this revision."}
            else:
                self.pending[self.ticket]=component
                result={"ticket":self.ticket,"component":component,"state":"queued"}
        elif name==self.names[3] and kw.get("ticket") in self.pending:
            component=self.pending.pop(kw["ticket"])
            before=self.values[component]
            self.values[component]=before//3
            self.completed[component]=dict(old=before,new=self.values[component])
            result={"state":"done","component":component,**self.completed[component]}
        else:
            result={"error":"Check the operation, identifier, revision and any pending ticket."}
        self.errors+=int("error" in result)
        return json.dumps(result,indent=2 if self.row%2 else None)

    def summary(self):
        ok=(self.expected in self.completed if self.row in (0,2,3)
            else {"current","previous"}.issubset(self.reads))
        return dict(completed=self.completed,pending=self.pending,remaining=self.values,
                    reads=self.reads,errors=self.errors,primary_ok=ok)
