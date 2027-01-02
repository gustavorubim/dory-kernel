"""Re-render every simulated request and recompute local tool state from output IDs."""
from functools import lru_cache
import json
from common import HERE
from play import interact, compare_task
from scenarios import chat, STOP, World
from validation import check
from workflows import Workflow


@lru_cache(maxsize=1)
def tokenizer():
    return chat.Words()


class Replies:
    """Read recorded tokens only. No recorded prompt or tool metadata enters the renderer."""
    def __init__(self, requests):
        self.requests=iter(requests)

    def ask(self, prompt, n):
        req=next(self.requests)
        assert prompt==req["prompt"] and n==req["n"] and len(prompt)+n<=4096
        out=req["out"]
        assert 0<len(out)<=n and all(0<=i<131072 and i not in STOP for i in out[:-1])
        ended=out[-1] in STOP
        assert ended==req["ended"] and (ended or len(out)==n)
        return dict(out=out,ended=ended)


def verify(rows, world, split, start=0):
    total=0
    for i,task in enumerate(rows, start):
        source=Replies(task["requests"])
        replay=interact(world(split,i),source,tokenizer(),448)
        assert next(source.requests,None) is None
        assert replay["queries"]==task["queries"] and replay["family"]==task["family"]
        compare_task(task,replay)
        for a,b in zip(task["requests"],replay["requests"],strict=True):
            assert (a["turn"],a["step"])==(b["turn"],b["step"])
            total+=len(b["calls"])
    return total


def development(arms):
    summary={}
    for group,world in (("dev",World),("multi",Workflow)):
        baseline,_=check(group+"-R")
        assert len(baseline)==40
        for arm in arms:
            label=group+"-"+arm
            rows,cfg=check(label,baseline)
            assert cfg["weights"]==arm
            summary[label]=dict(tasks=len(rows),requests=sum(len(t["requests"]) for t in rows),
                                calls=verify(rows,world,"dev"),different=0)
            print(label,summary[label],flush=True)
    with (HERE/"development-replay.json").open("x") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    from panels import ARMS
    development(ARMS)
