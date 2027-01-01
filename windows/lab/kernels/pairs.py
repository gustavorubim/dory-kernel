import pathlib,sys
p=pathlib.Path(__file__).parent/sys.argv[1]/"windows/src/kernels.cu"; s=p.read_bytes().decode().replace("\r\n","\n")
def sub(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
sub('''// Each reads N weights at a time. Small floats become a 32-bit float by moving their bits into place: up until the sign is
// in the top bit, and down again until the size is where it belongs, which fills the gap with copies of the sign. That gives
// the right value times a power of two, even for zero and the smallest numbers, because the GPU handles 32-bit floats below
// 2^-126 at full speed. PRE keeps the sums clear of that range, and POST puts the size right at the end.

FN float place(uint32_t bits) { return __uint_as_float(bits); }
''','''// Each reads N weights at a time. Small floats become 16-bit floats, two at a time, by moving their bits into place. That
// gives the right value times a power of two, even for zero and the smallest numbers. The GPU has an instruction for FP8.
// Scales go straight to 32 bits, and may be below 2^-126. PRE keeps the sums clear of that range, and POST puts the size
// right at the end.

FN float place(uint32_t bits) { return __uint_as_float(bits); }
FN float2 widen(uint32_t v) { return __half22float2(*(const __half2 *)&v); }
FN uint32_t times(uint32_t a, uint32_t b) {
    const __half2 v = __hmul2(*(const __half2 *)&a, *(const __half2 *)&b);
    return *(const uint32_t *)&v;
}
FN uint32_t from_fp8(uint16_t two) {
    uint32_t v;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v) : "h"(two));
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
sub('''    static constexpr float PRE = 0x1p100f, POST = 0x1p26f;
    uint2 bits;''','''    static constexpr float PRE = 0x1p-12f, SIZE = 0x1p120f, POST = 0x1p26f;
    uint2 bits;''')
sub('''scale(size(((const uint8_t *)s)[i])) {}
    FN static float size(uint32_t b) { return place(b << 20) * 0x1p120f; }
    FN float weight(int j) const { return place(int((j < 8 ? bits.x : bits.y) << (7 - j % 8) * 4) >> 6 & 0x81c00000); }
''','''scale(place(((const uint8_t *)s)[i] << 20)) {}
    // Weights j and j + 2, for j % 4 < 2.
    FN uint32_t two(int j) const {
        const uint32_t q = j < 8 ? bits.x : bits.y, bytes = j % 2 ? q >> 3 & 0x0e0e0e0e | q & 0x80808080 : q << 1 & 0x0e0e0e0e | q << 4 & 0x80808080;
        return __byte_perm(bytes, 0, j % 8 < 4 ? 0x1404 : 0x3424);
    }
    FN float4 four(int j) const { const float2 a = widen(two(j)), b = widen(two(j + 1)); return {a.x, b.x, a.y, b.y}; }
    // The same, each times its own scale.
    FN float4 four(int j, uint32_t s) const {
        const float2 a = widen(times(two(j), from_fp8(__byte_perm(s, 0, 0x4420)))), b = widen(times(two(j + 1), from_fp8(__byte_perm(s, 0, 0x4431))));
        return {a.x, b.x, a.y, b.y};
    }
''')
sub('''    static constexpr float PRE = 0x1p100f, POST = 0x1p20f;''','''    static constexpr float PRE = 0x1p-20f, SIZE = 1, POST = 0x1p20f;''')
sub('''    FN static float size(uint32_t b) { return place(b << 23); }
    FN float weight(int j) const { return place(int((j < 4 ? bits.x : bits.y) << (3 - j % 4) * 8) >> 4 & 0x87f00000); }
''','''    FN static float size(uint32_t b) { return place(b << 23); }
    FN float4 four(int j) const {
        const uint32_t q = j < 4 ? bits.x : bits.y;
        const float2 a = widen(from_fp8(q)), b = widen(from_fp8(q >> 16));
        return {a.x, a.y, b.x, b.y};
    }
    FN float4 four(int j, uint32_t s) const {
        const float4 w = four(j);
        return {w.x * size(s & 255), w.y * size(s >> 8 & 255), w.z * size(s >> 16 & 255), w.w * size(s >> 24)};
    }
''')
sub('''    static constexpr float PRE = 1, POST = 1;''','''    static constexpr float PRE = 1, SIZE = 1, POST = 1;''')
sub('''    FN float weight(int j) const { return place((&bits.x)[j / 2] << (1 - j % 2) * 16 & 0xffff0000); }
''','''    FN float4 four(int j) const {
        const uint32_t a = (&bits.x)[j / 2], b = (&bits.x)[j / 2 + 1];
        return {place(a << 16), place(a & 0xffff0000), place(b << 16), place(b & 0xffff0000)};
    }
''')
sub('''        const float pre = read < reads ? F::PRE : 0;''','''        const float pre = read < reads ? F::PRE * F::SIZE : 0;''')
sub('''                UNROLL for (int j = 0; j < STEP; j++) {
                    const float exact = piece[r].weight(g + j) * scale;
''','''                UNROLL for (int j = 0; j < STEP; j++) {
                    const float4 w = piece[r].four(g + j / 4 * 4);
                    const float exact = (&w.x)[j % 4] * scale;
''')
sub('''                    const float exact = piece[a].weight(m) * F::size((m < 4 ? s[a].x : s[a].y) >> m % 4 * 8 & 255) * F::PRE;
''','''                    const float4 w = piece[a].four(m / 4 * 4, m < 4 ? s[a].x : s[a].y);
                    const float exact = (&w.x)[m % 4] * F::PRE;
''')
# reading a prompt
sub('''// How a lane loads its 2 x 4 weights of a 16 x 16 tile, and unpacks them into 16-bit floats, again by moving their bits.
''','''// How a lane loads its 2 x 4 weights of a 16 x 16 tile, and unpacks them into 16-bit floats, again by moving their bits:
// two() takes two weights that start 16 bits apart.
''')
sub('''    FN static uint32_t two(uint32_t b) { return (b & 7) << 9 | (b & 8) << 12 | (b & 0x70) << 21 | (b & 0x80) << 24; }
''','''    FN static uint32_t two(uint32_t b) { return b << 9 & 0x0e000e00 | b << 12 & 0x80008000; }
''')
sub('''        return {u.x >> j * 8, v.x >> j * 8, u.y >> j * 8, v.y >> j * 8};
    }
    FN static uint4 unpack(uint4 q) { return {two(q.x), two(q.y), two(q.z), two(q.w)}; }
''','''        return {u.x >> j * 8, v.x >> j * 8, u.y >> j * 8, v.y >> j * 8};
    }
    FN static uint32_t apart(uint32_t b) { return two(b & 15 | b << 12); }
    FN static uint4 unpack(uint4 q) { return {apart(q.x), apart(q.y), apart(q.z), apart(q.w)}; }
''')
sub('''    FN static uint32_t two(uint32_t b) { return (b & 0x7f) << 7 | (b & 0x80) << 8 | (b & 0x7f00) << 15 | (b & 0x8000) << 16; }
''','''    FN static uint32_t two(uint32_t b) { return b << 7 & 0x3f803f80 | b << 8 & 0x80008000; }
''')
sub('''        return {q[0], v[0], q[4], v[4]};
    }
    FN static uint4 unpack(uint4 q) { return {two(q.x), two(q.y), two(q.z), two(q.w)}; }
''','''        return {q[0], v[0], q[4], v[4]};
    }
    FN static uint32_t apart(uint32_t b) { return two(__byte_perm(b, 0, 0x4140)); }
    FN static uint4 unpack(uint4 q) { return {apart(q.x), apart(q.y), apart(q.z), apart(q.w)}; }
''')
sub('''    FN static uint4 unpack(uint4 q) { return {two((q.x & 15) | q.y << 4), two(q.x >> 4 | (q.y & 240)), two((q.z & 15) | q.w << 4), two(q.z >> 4 | (q.w & 240))}; }
''','''    FN static uint4 unpack(uint4 q) { const uint32_t a = q.x | q.y << 16, b = q.z | q.w << 16; return {two(a), two(a >> 4), two(b), two(b >> 4)}; }
''')
sub('''    FN static uint4 unpack(uint4 q) { return {two((q.x & 255) | q.y << 8), two(q.x >> 8 | (q.y & 0xff00)), two((q.z & 255) | q.w << 8), two(q.z >> 8 | (q.w & 0xff00))}; }
''','''    FN static uint4 unpack(uint4 q) { const uint32_t a = q.x | q.y << 16, b = q.z | q.w << 16; return {two(a), two(a >> 8), two(b), two(b >> 8)}; }
''')
if len(sys.argv)>2:
    sub('''    enum { EACH = WIDTH / THREADS };
    float mul[EACH], add[EACH]''','''    enum { EACH = WIDTH / THREADS };
    if (blockIdx.x >= tokens) return;
    float mul[EACH], add[EACH]''')
p.write_bytes(s.encode())
