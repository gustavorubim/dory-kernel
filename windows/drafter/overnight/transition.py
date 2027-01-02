"""Locate the change among historical builds. No source kernels or tuning decisions change."""
import json
from common import HERE, digest
from score_check import BASE, read, AT
from stage import path


def compare():
    report={}
    for mode in ("single","spec"):
        trace={k:read(BASE/f"{k}-{mode}.dat") for k in ("C055","C060","C061","C064","D029")}
        assert all(len(rows)==160 for rows in trace.values())
        group=report[mode]={}
        for k,rows in trace.items():
            top=rows[AT]
            group[k]=dict(exe=digest(path("trace",k)),token=int(top["id"]),
                          next_in_list=int(top["other"]),gap=float(top["score"]-top["second"]),
                          same_as_055=rows["hidden"].tobytes()==trace["C055"]["hidden"].tobytes(),
                          same_as_061=rows["hidden"].tobytes()==trace["C061"]["hidden"].tobytes())
            print(mode,k,group[k]["token"],group[k]["same_as_055"],group[k]["same_as_061"])
    with (HERE/"transition.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    compare()
