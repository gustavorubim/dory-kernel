import re
p=open('pipeline.py',encoding='utf-8').read()
def sub(s,a,b,n=1): assert s.count(a)==n,(s.count(a),a); return s.replace(a,b)
p=sub(p,'want={(e.get("dim",512),e.get("ahead",3),e.get("ffx",4)) for e in entries}','want={(e.get("dim",512),e.get("ahead",3),e.get("ffx",4),e.get("kvh",8)) for e in entries}')
p=sub(p,'for d,a,f in sorted(want):','for d,a,f,k in sorted(want):')
p=sub(p,'exe=A/f"bin/train_{d}_{a}_{f}.exe"','exe=A/f"bin/train_{d}_{a}_{f}_{k}.exe"')
p=sub(p,'folder=A/f"bin/{d}_{a}_{f}"','folder=A/f"bin/{d}_{a}_{f}_{k}"')
p=sub(p,'-DFFX={f} ','-DFFX={f} -DKVH={k} ')
p=sub(p,'-o ..\\\\train_{d}_{a}_{f}.exe','-o ..\\\\train_{d}_{a}_{f}_{k}.exe')
p=sub(p,"""exe=A/f"bin/train_{e.get('dim',512)}_{e.get('ahead',3)}_{e.get('ffx',4)}.exe\"""","""exe=A/f"bin/train_{e.get('dim',512)}_{e.get('ahead',3)}_{e.get('ffx',4)}_{e.get('kvh',8)}.exe\"""")
open('pipeline.py','w',encoding='utf-8').write(p)
c=open('climb.py',encoding='utf-8').read()
c=sub(c,'each=L*(2*ff*d+2*d*d+(4*d*d if among else 0)); notes=L*2*d*508*4;',
 'each=L*(2*ff*d+2*d*d+(4*d*d if among else 0)); note=d*c.get("kvh",8)//8; r=o.get("latent",0); shared=r and o.get("shared",0)\n'
 '    # With a latent only r numbers of a word are kept (once if the layers share them): the engine turns the question into the latent\'s space instead.\n'
 '    if r: each+=2*L*note*r\n'
 '    notes=(1 if shared else L)*r*508*4 if r else L*2*note*508*4;')
c=sub(c,'+L*2*d*d+notes','+((1 if shared else L)*r*d if r else L*2*note*d)+notes')
open('climb.py','w',encoding='utf-8').write(c)
