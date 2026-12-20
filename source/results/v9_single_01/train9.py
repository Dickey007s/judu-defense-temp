"""Controlled V9 data replacement. Identical seed, schedule and first epoch to V8-A."""
import sys
sys.path.insert(0,'code/v8_10k_01')
from core8 import *
D=Path(__file__).resolve().parent
O=ROOT/'outputs/tagger/v9_single_01'
O.mkdir(exist_ok=True)
meta=read(D/'split.json')
for name,h in meta['sha'].items():need(sha(D/name)==h,name)
base,_,labels,info=corpus()
tr,va=[list(lines(D/(n+'.jsonl'))) for n in ['train','dev']]
assert len(tr)==10000 and len(va)==240 and len(set(r['id'] for r in tr)&set(r['id'] for r in base))==9000
assert T['steps_per_epoch']==625 and T['micro_batch']==4
assert info['genre_weights']['地志与技术']==info['genre_weights']['法律与司法']==2
sig=dict(arm='V9-A',seed=2026,split=sha(D/'split.json'),recipe=sha(HERE/'core8.py'),script=sha(D/'train9.py'),protocol='primary step625 vs V8-A seed2026 step625; original and aggregate .5; secondary dev-best original break F1 then exact; threshold .30:.025:.70 dev-only')
if (D/'protocol.json').exists():assert read(D/'protocol.json')==sig
else:write(D/'protocol.json',sig)
net,opt=create('V8-A',2026,labels,info)
params={n:p for n,p in net.named_parameters() if p.requires_grad}
order=batches(tr,2026,0)
start=0;curve=[]
resume=O/'resume.pt'
if resume.exists():
    state=torch.load(resume,map_location='cpu',weights_only=True)
    assert state['sig']==sig
    with torch.no_grad():
        for n,p in params.items():p.copy_(state['params'][n])
    opt.load_state_dict(state['opt'])
    torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['gpu'])
    start=state['step'];curve=state['curve']
log('START',start)
now=time.monotonic()
for step in range(start+1,626):
    rec=update(net,opt,order[step-1],step,4,check_grads=(step==1))
    with (D/'loss.jsonl').open('a') as f:print(json.dumps(dict(rec,step=step,time=stamp())),file=f)
    if step in [1,5] or step%25==0:log(step,round(rec['loss'],5),round(time.monotonic()-now,1),'s')
    if step%125:continue
    met,preds=evaluate(net,va,labels,4)
    m=met['beam']
    curve.append(dict(step=step,br=m['断句F1'],exact=m['完全一致F1'],strict=m['accepted'],loss=met['main_loss']))
    folder=O/f'step_{step}'
    if not folder.exists():snapshot(net,folder,dict(sig,step=step),labels)
    write(D/f'dev_{step}.json',preds);write(D/'curve.json',curve)
    log('DEV',curve[-1])
    torch.save(dict(sig=sig,params={n:p.detach().cpu() for n,p in params.items()},step=step,curve=curve,opt=opt.state_dict(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),O/'resume.tmp')
    (O/'resume.tmp').replace(resume)
best=max(curve,key=lambda x:(x['br'],x['exact'],-x['step']))['step']
for k in sorted({best,625}):
    restore(net,O/f'step_{k}')
    _,check=evaluate(net,va,labels,4)
    need(check==read(D/f'dev_{k}.json'),'reload')
write(D/'verified.json',dict(sig,best=best,finished=stamp()))
log('COMPLETE',best)