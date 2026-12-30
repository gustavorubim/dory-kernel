"""make_deep.py SRC DST [LAYERS] [THOUGHTS] : the engine with a drafter of several layers, and if the file says so, weights of its own for each guess"""
import pathlib,sys,shutil
def sub(s,a,b,n=1):
    assert s.count(a)==n,(s.count(a),a[:110]); return s.replace(a,b)
src,dst=sys.argv[1:3]; L=sys.argv[3] if len(sys.argv)>3 else "2"; TH=sys.argv[4] if len(sys.argv)>4 else "2048"
shutil.rmtree(dst,ignore_errors=True); shutil.copytree(src+'/windows',dst+'/windows',ignore=shutil.ignore_patterns('build','experiments','bench'))
p=pathlib.Path(dst+'/windows/src/shared.h'); s=p.read_text(encoding='utf-8')
s=sub(s,'    HEADS = 8,           // it has an attention layer with so many heads\n','    DEEP = %s,            // it has so many layers\n    HEADS = 8,           // each with an attention of so many heads\n'%L)
s=sub(s,'    THOUGHTS = 2048,     // and the size of its hidden layer\n','    THOUGHTS = %s,     // and the size of its hidden layers\n'%TH)
s=sub(s,'//   a = V h + E[last word]     b = a + O attention(Q norm(a))     z = b + D relu(C norm(b))^2     odds = softmax(U norm(z))\n',
'''//   a = V h + E[last word]     b = a + O attention(Q norm(a))     z = b + D relu(C norm(b))^2     odds = softmax(U norm(z))
// With more layers, the next one starts from z instead of a.
''')
s=sub(s,'// The attention looks at notes on earlier words: K norm(a) and X norm(a) of the time when each was the last word.\n','// The attention looks at notes on earlier words: K norm(a) and X norm(a) of the time when each was the last word. Every\n// layer has its own K and X, but they all read the same a, so that a prompt\'s notes can be made at once.\n')
s=sub(s,'struct Guesser {\n','struct Thinker { Bytes8 Q, O, C, D; };      // a layer, for one of the guesses\nstruct Notes { Bytes8 K, X; float *keys, *values; };     // [position % NOTES][RANK]\nstruct Guesser {\n')
s=sub(s,'    Bytes8 V, E, U, A, C, D, Q, K, X, O;\n','    Bytes8 V, E, U, A[GUESSES];     // A[i] leads from guess i to the next one\n    Thinker layer[GUESSES][DEEP];   // may be the same for all guesses\n    Notes notes[DEEP];\n')
s=sub(s,'    float *keys, *values;   // [position % NOTES][RANK]: the notes\n    float *q','    float *q')
p.write_text(s,encoding='utf-8')
p=pathlib.Path(dst+'/windows/src/dory.cpp'); s=p.read_text(encoding='utf-8')
s=sub(s,'        int head[3];\n','        int head[5];        // width, words, hidden layer, layers, and whether each guess has weights of its own\n')
s=sub(s,'if (head[0] != RANK || head[2] != THOUGHTS) fail','if (head[0] != RANK || head[2] != THOUGHTS || head[3] != DEEP) fail')
a=s.index('        guesser.A = matrix(RANK, RANK);'); b=s.index('        fclose(f);\n        guesser.hidden')
s=s[:a]+'''        const int kinds = head[4] ? int(GUESSES) : 1;
        for (int i = 0; i + 1 < GUESSES; i++) guesser.A[i] = i < kinds ? matrix(RANK, RANK) : guesser.A[0];
        for (int i = 0; i < GUESSES; i++)
            for (int l = 0; l < DEEP; l++) {
                Thinker &t = guesser.layer[i][l];
                if (i >= kinds) { t = guesser.layer[0][l]; continue; }
                t.Q = matrix(RANK, RANK); t.O = matrix(RANK, RANK);
                t.C = matrix(THOUGHTS, RANK); t.D = matrix(THOUGHTS, RANK);     // D by column
            }
        for (Notes &m : guesser.notes) {
            m.K = matrix(RANK, RANK); m.X = matrix(RANK, RANK);
            m.keys = gpu.floats(NOTES * RANK); m.values = gpu.floats(NOTES * RANK);
        }
'''+s[b:]
s=sub(s,'guesser.early = gpu.floats(CHUNK * RANK); guesser.keys = gpu.floats(NOTES * RANK); guesser.values = gpu.floats(NOTES * RANK);','guesser.early = gpu.floats(CHUNK * RANK);')
s=sub(s,'for (int i = 2; i <= 6 * GUESSES; i++) guess(i);','for (int i = 2; i <= (5 * DEEP + 1) * GUESSES; i++) guess(i);')
p.write_text(s,encoding='utf-8')
p=pathlib.Path(dst+'/windows/src/kernels.cu'); s=p.read_text(encoding='utf-8')
rows=(int(TH)//32+63)//64*64
s=sub(s,'enum { MOST_ROWS = 64 };         // most rows of C for a core, so there must be at least THOUGHTS / 64 = 32 cores','enum { MOST_ROWS = THOUGHTS / 32 };      // most rows of C for a core, so there must be at least 32 cores')
s=sub(s,'''// The question to the notes, and with the first guess also the note on the last word itself.
template <int NT> FN void ask(const Guesser &g, int which, const Pass &p, int tokens, float *shared) {''','''// What a layer starts from: a + E[last word], or what the layer before made of it.
template <int MOST> FN void enter(const Guesser &g, int which, int l, int tokens, float *b) {
    if (l == 0) return begin<MOST>(g, which, tokens, b);
    UNROLL for (int t = 0; t < MOST; t++) b[t] = threadIdx.x < RANK && t < tokens ? g.z[t * RANK + threadIdx.x] : 0;
}

// The question to the notes, and with the first guess also the notes on the last word itself.
template <int NT> FN void ask(const Guesser &g, int which, int l, const Pass &p, int tokens, float *shared) {''')
a=s.index('template <int NT> FN void ask('); b=s.index('// Each core looks through a part of the notes for one head.'); m=s[a:b]
m=sub(m,'begin<MOST>(g, which, tokens, b);','enter<MOST>(g, which, l, tokens, b);'); m=sub(m,'multiply_rows<MOST>(g.Q,','multiply_rows<MOST>(g.layer[which][l].Q,')
m=sub(m,'    if (which == 0) {\n','    if (which == 0 && l == 0) UNROLL for (int k = 0; k < DEEP; k++) {\n        const Notes &m = g.notes[k];\n')
m=m.replace('(g.K,','(m.K,').replace('(g.X,','(m.X,').replace('g.keys[','m.keys[').replace('g.values[','m.values['); s=s[:a]+m+s[b:]
s=sub(s,'template <int NT> FN void look_back(const Guesser &g, const Pass &p,','template <int NT> FN void look_back(const Guesser &g, const Notes &m, const Pass &p,')
s=sub(s,'k[a][j] = g.keys[at]; v[a][j] = g.values[at];','k[a][j] = m.keys[at]; v[a][j] = m.values[at];')
s=sub(s,'template <int NT> FN void recall(const Guesser &g, int tokens,','template <int NT> FN void recall(const Guesser &g, const Bytes8 &O, int tokens,')
s=sub(s,'multiply_rows<MOST>(g.O,','multiply_rows<MOST>(O,')
a=s.index('        for (int r = warp(); r < RANK; r += warps()) {\n            const float k = sum_lanes(times_bytes(((const uint4 *)(g.K.q')
b=s.index('        __syncthreads();',a)
s=s[:a]+'''        UNROLL for (int l = 0; l < DEEP; l++) {
            const Notes &m = g.notes[l];
            for (int r = warp(); r < RANK; r += warps()) {
                const float k = sum_lanes(times_bytes(((const uint4 *)(m.K.q + r * RANK))[lane()], x)), v = sum_lanes(times_bytes(((const uint4 *)(m.X.q + r * RANK))[lane()], x));
                if (lane() == 0) { m.keys[at + r] = k * m.K.row[r]; m.values[at + r] = v * m.X.row[r]; }
            }
        }
'''+s[b:]
a=s.index('template <int NT> FN void think('); b=s.index('// Adds up the parts of z.'); m=s[a:b]
m=sub(m,'think(const Guesser &g, int which, int tokens,','think(const Guesser &g, int which, int l, int tokens,')
m=sub(m,'    begin<MOST>(g, which, tokens, b);\n','    const Thinker &y = g.layer[which][l];\n    enter<MOST>(g, which, l, tokens, b);\n')
m=m.replace('g.C.','y.C.').replace('g.D.','y.D.'); s=s[:a]+m+s[b:]
s=s.replace('g.A.q','g.A[which].q').replace('g.A.row','g.A[which].row')
a=s.index('// A guess: ask, look_back and recall'); b=s.index('// ---------- running a list of operations')
s=s[:a]+'''// In each layer, ask, look_back and recall are the attention, and think and conclude the hidden layer. Then choose finds the word.
template <int NT> FN void guess(const Guesser &g, int step, const Pass &p, int tokens, float *shared) {
    if (step == 0) return read_mind<NT>(g, tokens, shared);
    enum { EACH = 5 * DEEP + 1 };
    const int which = (step - 1) / EACH, at = (step - 1) % EACH, l = at / 5;
    if (at == EACH - 1) return choose<NT>(g, which, tokens, shared);
    switch (at % 5) {
    case 0: return ask<NT>(g, which, l, p, tokens, shared);
    case 1: return look_back<NT>(g, g.notes[l], p, tokens, shared);
    case 2: return recall<NT>(g, g.layer[which][l].O, tokens, shared);
    case 3: return think<NT>(g, which, l, tokens, shared);
    default: conclude(g, tokens);
    }
}

'''+s[b:]
p.write_text(s,encoding='utf-8')
p=pathlib.Path(dst+'/windows/src/kernels.cu'); t=p.read_text(encoding='utf-8'); print('left over:',[x for x in ('g.K','g.X','g.Q','g.O.','g.keys','g.values','g.C','g.D') if x in t])
