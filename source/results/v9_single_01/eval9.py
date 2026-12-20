import sys
sys.path.insert(0,'code/v8_10k_01')
from core8 import *
sys.path.append('results/v8_decode_01')
import tune
import numpy as np
D=Path(__file__).resolve().parent
O=ROOT/'outputs/tagger/v9_single_01'
v=read(D/'verified.json')
assert v['split']==sha(D/'split.json')
_,_,labels,info=corpus()
assert labels==tune.labels
enc=v6.Encoder()
va=list(lines(D/'dev.jsonl'))
assert sha(D/'dev.jsonl')==read(D/'split.json')['sha']['dev.jsonl']
net,_=create('V8-A',2026,labels,info)
net.eval()
@torch.inference_mode()
def forward(rows):
    items={}
    order=sorted([{k:x[k] for k in ('raw','ids','ix','id')} for x in rows],key=lambda x:-len(x['ids']))
    for j in range(0,len(order),4):
        batch=order[j:j+4]
        z=net(batch).float().cpu().numpy()
        start=0
        for x in batch:
            end=start+len(x['ix']);items[x['id']]=z[start:end];start=end
        assert start==len(z)
    return np.concatenate([items[x['id']] for x in rows]).astype(float)
def data(raw):
    p=tune.soft(raw)
    b=p[:,tune.yes].sum(1)
    return raw,p,b,b,None
def decode(rows,z):
    best=z.argmax(1).tolist()
    ans=[];off=0
    for row in rows:
        end=off+len(row['raw'])+1
        raw=prediction(row,[labels[i] for i in best[off:end]])
        if raw['issue']:
            vals=z[off:end];ix=np.argsort(-vals,axis=1,kind='stable')
            pred=constrained(row,labels,np.take_along_axis(vals,ix,axis=1).tolist(),ix.tolist(),raw,width=8)
        else:pred=dict(raw,fallback=False)
        ans.append(pred);off=end
    assert off==len(z)
    return ans
def counts(rows,preds):
    a=[]
    for x,y in zip(rows,preds,strict=True):
        assert x['id']==y['id']
        r,b=v6.score.split(x['ref']);h,d=v6.score.split(y['prediction'])
        assert r==h==x['raw']
        z=[]
        for typ in ['break','exact']:
            g=[v6.score.reduce(typ,t) for t in b];p=[v6.score.reduce(typ,t) for t in d]
            z+=[sum(bool(i) and i==j for i,j in zip(g,p)),sum(map(bool,p)),sum(map(bool,g))]
        a.append(z+[int(not y['issue']),int(z[0]==z[1]==z[2]),1])
    return a
def roll(c):
    t,h,r,e,j,k,ok,full,n=map(int,np.sum(c,axis=0))
    return dict(br=200*t/(h+r),exact=200*e/(j+k),err=(h+r-2*t)/n,fp=h-t,fn=r-t,ok=ok,full=full,n=n)
models={'V8':OUT/'V8-A/seed_2026/step_625','V9':O/'step_625'}
if v['best']!=625:models['devBest']=O/f"step_{v['best']}"
params={}
for key,folder in models.items():
    restore(net,folder)
    z=data(forward(va))
    vals=[]
    for t in [None]+[i/40 for i in range(12,29)]:
        y=decode(va,tune.adjust(z,t,0,0))
        if key!='V8' and t is None:assert y==read(D/('dev_'+folder.name[5:]+'.json'))['beam']
        vals.append(dict(t=t,**roll(counts(va,y))))
    best=max(vals[1:],key=lambda a:(a['br'],a['exact'],-abs(a['t']-.5)))
    params[key]=dict(path=folder.name,t=best['t'],validation=vals)
    log('DEV',key,vals[0],best)
write(D/'params.json',params)
old=ROOT/'results/v8_test_01'
spec=read(old/'frozen.json')
for key,folder in models.items():
    restore(net,folder)
    for g in 'ABCD':
        f=ROOT/'data/v5_01'/(g+'.json')
        assert sha(f)==spec['tests'][g]
        rows=read(f)
        for x in rows:x['ids'],x['ix']=enc.encode(x['raw'])
        z=data(forward(rows))
        out={}
        for name,t in [('original',None),('sum50',.5),('tuned',params[key]['t'])]:
            y=decode(rows,tune.adjust(z,t,0,0))
            if key=='V8':
                gold=read(ROOT/'results/v8_decode_01/pred'/f'V8-A_2026_{g}.json')
                if name!='tuned':assert [x['prediction'] for x in y]==gold['answers'][name]
            c=counts(rows,y)
            out[name]=dict(pred=y,counts=c,metrics=roll(c))
        write(D/f'{key}_{g}.json',out)
        log(key,g,out['original']['metrics'])
log('COMPLETE')