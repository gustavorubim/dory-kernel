import sys, subprocess, pathlib
A='        typename F::Raw raw[STEPS][2];\n'
B='    float4 acc = {};\n    for (int n = from; n < to; n++) {\n'
def edits(level,ahead):
    fetch='''    // Asks for the memory lines of piece n. Each lane names another 32 bytes, so all requests are for whole lines.
    auto fetch = [&](int n) {
        const int r0 = lo + n / across * 16 + i, left = n %% across * COLS;
        UNROLL for (int h = 0; h < int(sizeof(typename F::Raw)) / 4; h++) {
            const int r = r0 + (h & 1) * 8;
            if (r < hi) asm volatile("prefetch.global.%s [%%0];" :: "l"((const char *)op.w + (size_t(r) * (op.cols / 16) + left / 16) * sizeof(typename F::Raw) + (h / 2 * 4 + j) * 32));
        }
    };
'''%level
    if ahead==0: return [A+"=>        fetch(n);\n"+A, B+"=>"+fetch+B]
    return [B+"=>"+fetch+"    UNROLL for (int k = 0; k < %d; k++) if (from + k < to) fetch(from + k);\n"%ahead+B+"        if (n + %d < to) fetch(n + %d);\n"%(ahead,ahead)]
jobs=[]
for name,l,a in [x.split(":") for x in sys.argv[2:]]: jobs.append(subprocess.Popen([sys.executable,"variant.py",sys.argv[1],name,*edits(l,int(a))]))
sys.exit(max(j.wait() for j in jobs))
