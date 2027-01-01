import pathlib,sys
p=pathlib.Path(sys.argv[1]); s=p.read_bytes().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
sub('''// Each reads N weights at a time. Small floats become a 32-bit float by moving their bits into place: up until the sign is
// in the top bit, and down again until the size is where it belongs, which fills the gap with copies of the sign. That gives
// the right value times a power of two, even for zero and the smallest numbers, because the GPU handles 32-bit floats below
// 2^-126 at full speed. PRE keeps the sums clear of that range, and POST puts the size right at the end.

FN float place(uint32_t bits) { return __uint_as_float(bits); }
''','''// Each reads N weights at a time. Small floats become 16-bit floats, two at a time: weights j and j + 2 for j % 4 < 2. The
// GPU has an instruction for FP8, and NVFP4's bits are moved into place, which gives the right value times a power of two,
// even for zero and the smallest numbers. PRE and POST put the size right without rounding.

FN float place(uint32_t bits) { return __uint_as_float(bits); }
FN float2 widen(uint32_t v) { return __half22float2(*(const __half2 *)&v); }
FN float one_of(uint32_t two, bool second) { return second ? widen(two).y : widen(two).x; }
FN uint32_t times(uint32_t a, uint32_t b) {
    const __half2 v = __hmul2(*(const __half2 *)&a, *(const __half2 *)&b);
    return *(const uint32_t *)&v;
}
// Bytes j and j + 2 as FP8 numbers.
FN uint32_t two_fp8(uint32_t bytes, int j) {
    uint32_t v;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v) : "h"(uint16_t(__byte_perm(bytes, 0, j ? 0x4431 : 0x4420))));
    return v;
}
''')
sub('''FN float2 widen(uint32_t v) { return __half22float2(*(const __half2 *)&v); }
FN uint32_t times(uint32_t a, uint32_t b) {
    const __half2 v = __hmul2(*(const __half2 *)&a, *(const __half2 *)&b);
    return *(const uint32_t *)&v;
}

// Splits''','''
// Splits''')
sub('''PRE = 0x1p100f, POST = 0x1p26f;''','''PRE = 0x1p-12f, POST = 0x1p26f;''')
sub('''    FN float weight(int j) const { return place(int((j < 8 ? bits.x : bits.y) << (7 - j % 8) * 4) >> 6 & 0x81c00000); }
''','''    FN uint32_t two(int j) const {
        const uint32_t q = j < 8 ? bits.x : bits.y, bytes = j % 2 ? q >> 3 & 0x0e0e0e0e | q & 0x80808080 : q << 1 & 0x0e0e0e0e | q << 4 & 0x80808080;
        return __byte_perm(bytes, 0, j % 8 < 4 ? 0x1404 : 0x3424);
    }
    FN float weight(int j) const { return one_of(two(j & ~2), j & 2); }
    FN float scaled(int j, uint32_t s) const { return one_of(times(two(j & ~2), two_fp8(s, j % 2)), j & 2); }
''')
sub('''PRE = 0x1p100f, POST = 0x1p20f;''','''PRE = 0x1p-20f, POST = 0x1p20f;''')
sub('''    FN float weight(int j) const { return place(int((j < 4 ? bits.x : bits.y) << (3 - j % 4) * 8) >> 4 & 0x87f00000); }
''','''    FN float weight(int j) const { return one_of(two_fp8(j < 4 ? bits.x : bits.y, j % 2), j & 2); }
    FN float scaled(int j, uint32_t s) const { return weight(j) * size(s >> j % 4 * 8 & 255); }
''')
sub('''                    const float exact = piece[a].weight(m) * F::size((m < 4 ? s[a].x : s[a].y) >> m % 4 * 8 & 255) * F::PRE;
''','''                    const float exact = piece[a].scaled(m, m < 4 ? s[a].x : s[a].y) * F::PRE;
''')
sub('''// How a lane loads its 2 x 4 weights of a 16 x 16 tile, and unpacks them into 16-bit floats, again by moving their bits.
''','''// How a lane loads its 2 x 4 weights of a 16 x 16 tile, and unpacks them into 16-bit floats, again by moving their bits:
// two() takes a pair that starts 16 bits apart.
''')
sub('''    FN static uint32_t two(uint32_t b) { return (b & 7) << 9 | (b & 8) << 12 | (b & 0x70) << 21 | (b & 0x80) << 24; }
''','''    FN static uint32_t two(uint32_t b) { return b << 9 & 0x0e000e00 | b << 12 & 0x80008000; }
    FN static uint32_t apart(uint32_t b) { return two(b & 15 | b << 12); }
''')
sub('''        return {u.x >> j * 8, v.x >> j * 8, u.y >> j * 8, v.y >> j * 8};
    }
    FN static uint4 unpack(uint4 q) { return {two(q.x), two(q.y), two(q.z), two(q.w)}; }
''','''        return {u.x >> j * 8, v.x >> j * 8, u.y >> j * 8, v.y >> j * 8};
    }
    FN static uint4 unpack(uint4 q) { return {apart(q.x), apart(q.y), apart(q.z), apart(q.w)}; }
''')
sub('''    FN static uint32_t two(uint32_t b) { return (b & 0x7f) << 7 | (b & 0x80) << 8 | (b & 0x7f00) << 15 | (b & 0x8000) << 16; }
''','''    FN static uint32_t two(uint32_t b) { return b << 7 & 0x3f803f80 | b << 8 & 0x80008000; }
    FN static uint32_t apart(uint32_t b) { return two(__byte_perm(b, 0, 0x4140)); }
''')
sub('''        return {q[0], v[0], q[4], v[4]};
    }
    FN static uint4 unpack(uint4 q) { return {two(q.x), two(q.y), two(q.z), two(q.w)}; }
''','''        return {q[0], v[0], q[4], v[4]};
    }
    FN static uint4 unpack(uint4 q) { return {apart(q.x), apart(q.y), apart(q.z), apart(q.w)}; }
''')
sub('''    FN static uint4 unpack(uint4 q) { return {two((q.x & 15) | q.y << 4), two(q.x >> 4 | (q.y & 240)), two((q.z & 15) | q.w << 4), two(q.z >> 4 | (q.w & 240))}; }
''','''    FN static uint4 unpack(uint4 q) { const uint32_t a = q.x | q.y << 16, b = q.z | q.w << 16; return {two(a), two(a >> 4), two(b), two(b >> 4)}; }
''')
sub('''    FN static uint4 unpack(uint4 q) { return {two((q.x & 255) | q.y << 8), two(q.x >> 8 | (q.y & 0xff00)), two((q.z & 255) | q.w << 8), two(q.z >> 8 | (q.w & 0xff00))}; }
''','''    FN static uint4 unpack(uint4 q) { const uint32_t a = q.x | q.y << 16, b = q.z | q.w << 16; return {two(a), two(a >> 8), two(b), two(b >> 8)}; }
''')
sub('''    enum { EACH = WIDTH / THREADS };
    float mul[EACH], add[EACH]''','''    enum { EACH = WIDTH / THREADS };
    if (blockIdx.x >= tokens) return;       // most cores have nothing to do in a short pass
    float mul[EACH], add[EACH]''')
p.write_bytes((s.replace("\n","\r\n") if crlf else s).encode())
