from pathlib import Path
import sys,os,subprocess,shutil,json,re,time
import numpy as np
root=Path.cwd()
sys.path.insert(0,str(root/"windows/bench"))
import run
def build(tree):
    r=subprocess.run(['cmd','/c',str(tree/'windows/build.cmd')],cwd=tree,capture_output=True,text=True)
    if r.returncode: print(r.stdout[-800:],r.stderr[-400:],flush=True);return False
    s=subprocess.check_output([r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\cuobjdump.exe','-res-usage',str(tree/'windows/build/dory.exe')],text=True)
    print(tree.name,re.findall(r'runILi8ELb(\d).*?\n\s+REG:(\d+) STACK:(\d+)',s),flush=True)
    return True

def train_set(n=96):
    data=np.fromfile(root/'build/real/real1.tokens','<i4')
    items=[]
    i=0
    while i+2<len(data):
        length,start=map(int,data[i:i+2])
        if 8<=start<=length-32:items.append(data[i+2:i+2+start].tolist())
        i+=length+2
    rng=np.random.default_rng(123)
    chosen=[]
    for indices in np.array_split(np.arange(len(items)),6):
        chosen.extend([items[j] for j in rng.choice(indices,n//6,replace=False)])
    rng.shuffle(chosen)
    return chosen

work=root/'build'/'trainer-v2'/sys.argv[1]
work.mkdir(exist_ok=False,parents=True)
def prepare():
    dest=work/'timed'
    src=dest/'windows/src';src.mkdir(parents=True)
    shutil.copyfile(root/'windows/build.cmd',dest/'windows/build.cmd')
    for name in ['shared.h','json.h','dory.cpp','kernels.cu','guesser.bin']:shutil.copyfile(root/'windows/src'/name,src/name)
    p=src/'dory.cpp'
    s=p.read_text()
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    replace('    void draft(','''    bool force_width = getenv("MEASURE_WIDTH") != nullptr;
    unsigned rng = 991711u;
    double extension = 0;
    void draft(''')
    replace('            draft(text, right,','''            const auto t0 = std::chrono::steady_clock::now();
            const int old = replay;
            extension = 0;
            draft(text, right,''')
    replace('            const int T = int(ids.size());','''            const auto t1 = std::chrono::steady_clock::now();
            const int T = int(ids.size());''')
    replace('            pass(p, true);','''            pass(p, true);
            const auto t2 = std::chrono::steady_clock::now();''')
    replace('            replay = right;','''            replay = right;
            const auto t3 = std::chrono::steady_clock::now();
            auto ms = [](auto dt){return std::chrono::duration<double,std::milli>(dt).count();};
            fprintf(stderr,"COST %d %d %d %d %d %.7f %.7f %.7f %.7f\\n",p.pos, T, old, right, int(n==0), ms(t1-t0)-extension,extension,ms(t2-t1),ms(t3-t2));''')
    replace('if (g == 2 && room > 3 && sure[0] * sure[1] * sure[2] >= 0.55f) {','''if (g == 2 && (force_width || (room > 3 && sure[0] * sure[1] * sure[2] >= 0.55f))) {
                const auto start = std::chrono::steady_clock::now();''')
    replace('                count = GUESSES;','''                extension = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                count = GUESSES;''')
    replace('        ids.insert(ids.end(), pick.begin(), pick.end());','''        if (force_width) {
            rng = 1664525u*rng+1013904223u;
            int need = std::min(room, int(rng >> 29));
            for(int j=0;j<need;j++) ids.push_back(j<int(pick.size())?pick[j]:words[j]);
        } else ids.insert(ids.end(), pick.begin(), pick.end());''')
    p.write_text(s)
    return dest
timed=prepare()
assert build(root) and build(timed)
items=train_set(96)
ref=[]
import threading
def memwatch(e,stop,samples):
    while not stop.is_set():
        pid=e.p.pid
        samples.append([run.gpu_bytes(pid,k)/1e6 for k in ('Dedicated','Shared')]+[run.host_bytes(pid)/1e6,run.gpu('memory.free')[0]])
        stop.wait(.25)
for mode in ('clean','forced','live'):
    run.preflight();run.cool_down()
    if mode=='forced':os.environ['MEASURE_WIDTH']='1'
    else:os.environ.pop('MEASURE_WIDTH',None)
    print('starting',mode,flush=True)
    e=run.Engine(str(root if mode=='clean' else timed))
    try:
        e.generate(run.prompts()['warmup'],8); run.trim(e.p.pid);e.generate(run.prompts()['warmup'],8)
        elapsed=read=0
        for i,prompt in enumerate(items):
            tok,t0,t=e.generate(prompt,160)
            assert len(tok)==160
            if mode=='clean':ref.append(tok)
            else:assert tok==ref[i],(i,mode)
            elapsed+=t[-1]-t[0];read+=t[0]-t0
            if (i+1)%32==0:print(mode,i+1,'of',len(items),flush=True)
        print(mode,'decode',len(items)*159/elapsed,'prefill',sum(map(len,items))/read,flush=True)
        results=dict(decode=len(items)*159/elapsed,prefill=sum(map(len,items))/read)
        if mode=='clean':
            context=[];samples=[];stop=threading.Event()
            thread=threading.Thread(target=memwatch,args=(e,stop,samples))
            thread.start()
            try:
                for i in range(3):
                    seq=sum(items[i:],[])[:3968]
                    assert len(seq)==3968
                    tok,t0,t=e.generate(seq,128)
                    assert len(tok)==128
                    context.append([127/(t[-1]-t[0]),3968/(t[0]-t0)])
                    print('full context',i,round(127/(t[-1]-t[0]),2),round(3968/(t[0]-t0),2),flush=True)
                time.sleep(.6)
            finally:stop.set();thread.join()
            results.update(full_context=context,peak_dedicated_mb=max(v[0] for v in samples),peak_shared_mb=max(v[1] for v in samples),peak_host_mb=max(v[2] for v in samples),min_free_mib=min(v[3] for v in samples),samples=len(samples))
            print(results,flush=True)
        (work/(mode+'.json')).write_text(json.dumps(results))
    finally:
        e.close()
        if mode!='clean':
            raw=np.array([list(map(float,l.split()[1:])) for l in Path(e.log.name).read_text().splitlines() if l.startswith("COST ")])
            np.save(work/(mode+'.npy'),raw)
            print('passes',raw.shape,flush=True)
            print('widths',[int(sum(raw[:,1]==i)) for i in range(1,9)],flush=True)
