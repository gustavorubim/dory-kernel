import sys
p=sys.argv[1]+"/kernels.cu"; s=open(p,"rb").read().decode(); crlf="\r\n" in s; s=s.replace("\r\n","\n")
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
sub('''first = warp() % cuts * (wide / cuts);
''','''first = warp() % cuts * (wide / cuts) + blockIdx.x * (wide / BATCH) / gridDim.x * BATCH;
''')
sub('''            Halves h[BATCH][GROUPS];
''','''            Halves h[BATCH][GROUPS];
            const int at = first + b < wide ? first + b : first + b - wide;
''')
sub("q[k] = F::load(op, row, first + b + k, j);","q[k] = F::load(op, row, at + k, j);"); sub("s[k] = F::scales(op, row, first + b + k);","s[k] = F::scales(op, row, at + k);"); sub("half_index(op, group + g, first + b + k)","half_index(op, group + g, at + k)")
sub("c < cuts && !first; c++","c < cuts && warp() % cuts == 0; c++"); sub("idle || first)","idle || warp() % cuts)")
open(p,"wb").write((s.replace("\n","\r\n") if crlf else s).encode())
