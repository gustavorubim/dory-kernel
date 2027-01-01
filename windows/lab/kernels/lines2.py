import sys
p=sys.argv[1]+"/kernels.cu"; level=sys.argv[2]; s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
if level!="L1": sub('FN void prefetch(const void *at) { asm volatile("prefetch.global.L1 [%0];" :: "l"(at)); }\n','FN void prefetch(const void *at) { asm volatile("prefetch.global.L1 [%0];" :: "l"(at)); }\nFN void prefetch2(const void *at) { asm volatile("prefetch.global.L2 [%0];" :: "l"(at)); }\n')
sub('''            if (idle) continue;
            uint4 q[BATCH];
''','''            if (idle) continue;
            // By row, this step reads only 32 or 64 bytes of each row. Memory is faster if it can send 128 in a row.
            enum { LINE = 128 / F::BYTES };
            if (lines && b % LINE == 0) UNROLL for (int l = b ? 1 : 0; l < 2; l++) {
                const char *line = (const char *)op.w + (size_t(row) * wide + first + b + l * LINE) * F::BYTES + j * 32;
                if (b + l * LINE < wide / cuts) { PRE(line); PRE(line + 8 * wide * F::BYTES); }
            }
            uint4 q[BATCH];
'''.replace("PRE","prefetch" if level=="L1" else "prefetch2"))
sub("    for (int from = all * blockIdx.x / gridDim.x, cuts = 1; from < end;","    const bool lines = !F::TURNED && (op.rows > WIDTH || parts == 1);        // else most of them are in the L2 cache by now\n    for (int from = all * blockIdx.x / gridDim.x, cuts = 1; from < end;")
sub('''struct Nvfp4Tile {
    enum { TURNED = 0 };''','''struct Nvfp4Tile {
    enum { TURNED = 0, BYTES = 8 };     // BYTES is a tile's share of a row''')
sub('''struct Mxfp8Tile {
    enum { TURNED = 0 };''','''struct Mxfp8Tile {
    enum { TURNED = 0, BYTES = 16 };''')
s=s.replace("    enum { TURNED = 1 };\n","    enum { TURNED = 1, BYTES = 1 };\n")
open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
