import sys
p=sys.argv[1]+"/kernels.cu"; s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub('''FN void show(const Op &op, const Pass &p, float *shared) {
    enum { MOST = 6, GROUPS = WIDTH / 512 };
''','''// MOST is how many a core takes.
template <int MOST> FN void show(const Op &op, const Pass &p, float *shared) {
    enum { GROUPS = WIDTH / 512 };
''')
sub('''if (p.notes) show(op, p, shared); break;''','''if (p.notes) {
            if (p.notes <= gridDim.x) show<1>(op, p, shared);
            else if (p.notes <= 3 * gridDim.x) show<3>(op, p, shared);
            else show<6>(op, p, shared);
        } break;''')
open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
