"""overlap.py SRC AWAY WHAT HOW : while a warp computes, the data for AWAY steps later is on its way. WHAT: letters w (weights) s (scales) x (inputs). HOW: L1 or ld"""
import sys
p,away,what,how=sys.argv[1]+"/kernels.cu",sys.argv[2],sys.argv[3],sys.argv[4]; s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub('FN void prefetch(const void *at) { asm volatile("prefetch.global.L1 [%0];" :: "l"(at)); }\n','FN void prefetch(const void *at) { asm volatile("prefetch.global.L1 [%0];" :: "l"(at)); }\n'+
 ('FN void fetch(const void *at) { prefetch(at); }\n' if how=="L1" else 'FN void fetch(const void *at) { unsigned q; asm volatile("ld.global.u8 %0, [%1];" : "=r"(q) : "l"(at)); }\n'))
W,S=("w" in what),("s" in what)
sub('''struct Nvfp4Tile {
    enum { TURNED = 0 };
''','''struct Nvfp4Tile {
    enum { TURNED = 0 };
    FN static void ahead(const Op &op, int strip, int b) { ahead_rows(op, strip, b, 8, 1); }
''')
sub('''struct Mxfp8Tile {
    enum { TURNED = 0 };
''','''struct Mxfp8Tile {
    enum { TURNED = 0 };
    FN static void ahead(const Op &op, int strip, int b) { ahead_rows(op, strip, b, 16, 2); }
''')
sub('''struct Nvfp4Turned : Nvfp4Tile {
    enum { TURNED = 1 };
''','''struct Nvfp4Turned : Nvfp4Tile {
    enum { TURNED = 1 };
    FN static void ahead(const Op &op, int strip, int b) { ahead_columns(op, strip, b, 1, 1); }
''')
sub('''struct Mxfp8Turned : Mxfp8Tile {
    enum { TURNED = 1 };
''','''struct Mxfp8Turned : Mxfp8Tile {
    enum { TURNED = 1 };
    FN static void ahead(const Op &op, int strip, int b) { ahead_columns(op, strip, b, 2, 2); }
''')
sub('''struct Nvfp4Tile {
''','''// Asks for the weights and scales of the four tiles from b on, so that they are here when their turn comes.
// By row: a tile has `bytes` bytes of a row, and `share` tiles have the same scale. By column: a weight pair has `bytes`.
FN void ahead_rows(const Op &op, int strip, int b, int bytes, int share) {
    const int wide = op.cols / 16, i = lane() % 16, k = lane() / 16;
    if (WW && b * bytes % 128 == 0) UNROLL for (int l = 0; l < 2; l++) fetch((const char *)op.w + size_t(strip * 16 + i) * wide * bytes + b * bytes + (k * 2 + l) * 32);
    if (SS && b / share % 32 == 0 && k == 0) fetch((const char *)op.s + (strip * 16 + i) * (wide / share) + b / share);
}
FN void ahead_columns(const Op &op, int strip, int b, int bytes, int share) {
    const int c = lane() / 2 * 4 + lane() % 2;
    if (WW) UNROLL for (int l = 0; l < 2; l++) fetch((const char *)op.w + (size_t(b * 16 + c + l * 2) * (WIDTH / 2) + strip * 8) * bytes);
    if (SS && lane() < 4 / share) fetch((const uint16_t *)op.s + (b / share + lane()) * (WIDTH / 2) + strip * 8);
}
struct Nvfp4Tile {
'''.replace('WW',str(int(W))).replace('SS',str(int(S))))
sub('''            if (idle) continue;
            uint4 q[BATCH];
''','''            if (idle) continue;
            if (b + AWAY * BATCH < wide / cuts) {
                const int next = first + b + AWAY * BATCH, sector = threadIdx.x % (GROUPS * BATCH * 16);
                F::ahead(op, n % strips, next);
                INPUTS
            }
            uint4 q[BATCH];
'''.replace("AWAY",away).replace("INPUTS","fetch((const char *)&x[half_index(op, group + sector / (BATCH * 16), next + sector / 16 % BATCH)] + sector % 16 * 32);" if "x" in what else ""))
open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
