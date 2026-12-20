"""Run from punct_v1. Inputs are the existing frozen predictions only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
sys.path.insert(0,'code/eval/punct')
import analyze
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=Path('results/v5_01')
v9=Path('results/v9_single_01')
assert read(v9/'verified.json')['best']==500

keys=['base','c8','v9']
data=[];meta=[];hashes={}
for g in 'ABCD':
    path=Path('data/v5_01')/(g+'.json')
    rows=read(path)
    ids=[x['id'] for x in rows]
    assert len(set(ids))==200
    group=[]
    for name in keys:
        f=old/name/(g+'.json') if name!='v9' else v9/f'devBest_{g}.json'
        hashes[str(f)]=sha(f)
        pred=read(f)
        if name=='v9':pred=pred['original']['pred']
        tab=analyze.keyed(pred,ids)
        ev=[analyze.item(x,tab[x['id']]) for x in rows]
        if name!='v9':
            orig=read(old/name/(g+'_summary.json'))
            assert orig['test_sha']==sha(path)
            measured=analyze.combine(ev)
            assert all(measured[k]==orig[k] for k in ['断句F1','完全一致F1','accepted','unchanged'])
        group.append([e['metric']['break']+e['metric']['exact']+e['metric']['class']+[int(e['unchanged']),int(e['accepted']),1] for e in ev])
    data.append(np.array(group))
    meta.extend([(g,x['source'],len(x['raw']),x['id']) for x in rows])
data=np.concatenate(data,axis=1)
assert len({r[3] for r in meta})==800
def metrics(z):
    t,h,r,e,a,b,c,d,k,u,v,n=np.moveaxis(z,-1,0)
    return np.stack([200*t/(h+r),200*e/(a+b),200*c/(d+k),(h+r-2*t)/n,100*u/n,100*v/n,h-t,r-t,u,v,n],axis=-1)
books={}
for g,b,_,_ in meta:
    if b in books: continue
    mask=np.array([x[1]==b for x in meta])
    books[b]=dict(panel=g,counts=data[:,mask].sum(1).tolist(),chars=sum(x[2] for x in meta if x[1]==b))
print(json.dumps(dict(books=books,sha256=hashes),ensure_ascii=False))
