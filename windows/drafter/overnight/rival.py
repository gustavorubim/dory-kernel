"""Additional first-guess gradient on a close miss. Keep the deployment unchanged."""
import argparse
import json
import math
import re
import numpy as np
from common import HERE, RUNS
from lab import trainer
from blend import mixed, fit
from stage import replace

BUILDER = "first-rival"
GAIN = 0.15


def penalty(logits, wanted, first=True, weight=1.):
    grad = np.zeros_like(logits, dtype=np.float64)
    best = int(np.argmax(logits))
    if not first or weight == 0 or wanted < 0 or best == wanted:
        return 0., grad
    mass = math.exp(float(logits[wanted] - logits[best]))
    grad[best] = weight*GAIN*mass
    grad[wanted] = -grad[best]
    return weight*GAIN*(1.-mass), grad


def check_gradient():
    x = np.array([2.,2.4,1.,-1.])
    h = 1.e-5
    for wanted in range(len(x)):
        val,g = penalty(x,wanted,weight=.63)
        assert 0 <= val <= GAIN*.63 and abs(g.sum()) < 1.e-12
        num = []
        for step in np.eye(len(x))*h:
            p,m = (penalty(x+d,wanted,weight=.63)[0] for d in (step,-step))
            num.append((p-m)/(2*h))
        np.testing.assert_allclose(g, num, atol=1.e-10, rtol=1.e-7)
    for args in ((1,True,1.),(0,False,1.),(0,True,0.),(-1,True,1.)):
        value, grad = penalty(x,*args)
        assert value == 0 and np.all(grad==0)
    assert penalty(np.array([1.,1.]),1)[0] == 0
    assert penalty(x,0)[1][1] > penalty(x,3)[1][1] > 0
    print("Gradient and masks passed", flush=True)


def modify(src):
    src = mixed(src)
    src = replace(src, "__global__ void judge(", """__device__ unsigned long long rivalCounts[5];
__global__ void judge(""")
    src = replace(src, "float tv, bool hard) {", "float tv, bool hard, bool firstChoice) {")
    src = replace(src, "learn ? tv : 0, sharp == 0);", "learn ? tv : 0, sharp == 0, learn && i == 0);")
    anchor = "    if (how == 0) mix = tv = 0;"
    src = replace(src, anchor, """    // The scalar penalty and its derivative use the same greedy rival.
    const bool wrongFirst = firstChoice && how > 0 && best != w;
    const float gap = wrongFirst ? fmaxf(top - x[w], 0.f) : 0.f;
    const float extra = wrongFirst ? 0.15f * expf(-gap) : 0.f;
    if (firstChoice && how > 0 && threadIdx.x == 0) {
        const int bin = !wrongFirst ? 0 : gap < 0.5f ? 1 : gap < 1.f ? 2 : gap < 2.f ? 3 : 4;
        atomicAdd(&rivalCounts[bin], 1ULL);
    }
""" + anchor)
    anchor = "        const float q = expf(x[i] - top) / sum, away = tv > 0 ? tv * q * (side(i, q) - balance) : 0;"
    src = replace(src, anchor, anchor + """
        const float delta = extra * (float(i == best) - float(i == w));""")
    src = replace(src, " + away));", " + away + delta));")
    anchor = "    for (int i = threadIdx.x; i < cols; i += 256) {\n        const float q = expf(x[i] - top) / sum, away"
    src = replace(src, anchor, """    if (threadIdx.x == 0 && wrongFirst)
        loss[blockIdx.x] += how * (0.15f - extra);
""" + anchor)
    anchor = "    save();  // Always export the final step"
    return replace(src, anchor, r'''    unsigned long long gaps[5];
    check(cudaMemcpyFromSymbol(gaps, rivalCounts, sizeof(gaps)));
    printf("rival gaps %llu %llu %llu %llu %llu\n", gaps[0], gaps[1], gaps[2], gaps[3], gaps[4]);
''' + anchor)


def gaps(name):
    src = (RUNS/(name+".log")).read_text()
    lines = re.findall(r"^rival gaps ([0-9 ]+)$",src,re.M)
    assert len(lines) == 1
    counts = list(map(int,lines[0].split()))
    eligible = int(re.search(r"agent positions \d+ / (\d+)", src)[1])
    assert len(counts)==5 and sum(counts) == eligible
    assert min(counts) > 0
    return dict(zip(["correct","below_0.5","0.5_to_1","1_to_2","at_least_2"],counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["test","build","smoke","fit","audit"])
    a = parser.parse_args()
    check_gradient()
    if a.action == "build":
        trainer(BUILDER, modify)
    if a.action in ("smoke","fit"):
        fit("G",4,a.action=="smoke",builder=BUILDER)
    if a.action in ("smoke","fit","audit"):
        name = "testG4" if a.action == "smoke" else "G4"
        counts = gaps(name)
        print(counts, flush=True)
        if name.startswith("test"):
            a,b = [(RUNS/f"test{k}4.log").read_text().splitlines() for k in ("F","G")]
            assert a[:3] == b[:3]
        else:
            with (HERE/f"gaps-{name}.json").open("x") as f:
                json.dump(counts,f,indent=2)
                f.write("\n")
