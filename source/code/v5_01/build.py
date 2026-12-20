"""Freeze four test panels first. Independent of any prediction files."""
from pool import *
from itertools import zip_longest
import random
from tokenizers import Tokenizer
OUT=D/'v5_01'
seed=20261214
rng=random.Random(seed)
class Guard:
    def __init__(self):
        self.runs=set()
        self.index=defaultdict(list)
        self.size=[]
        self.rejected=Counter()
    def accept(self,x):
        t=norm(x['raw'])
        r={t[i:i+16] for i in range(len(t)-15)}
        if self.runs.intersection(r):
            self.rejected['run16']+=1
            return False
        grams={t[i:i+4] for i in range(len(t)-3)}
        overlap=Counter(j for a in grams for j in self.index.get(a,()))
        if any(n*100>=45*min(len(grams),self.size[j]) for j,n in overlap.items()):
            self.rejected['coverage']+=1
            return False
        self.runs.update(r)
        for g in grams:self.index[g].append(len(self.size))
        self.size.append(len(grams))
        return True
def write(name,rows):
    with (OUT/name).open('x',encoding='utf8') as f:
        for row in rows: print(json.dumps(row,ensure_ascii=False),file=f)
def build():
    assert not OUT.exists()
    p=get()
    g=Guard()
    for b,rows in p.items():
        rng.shuffle(rows)
        for x in rows:x['id']='v5-'+sha(b+':'+str(x['origin'])+':'+str(x['offset']))[:18]
    hold=set()
    def panel(spec,by_chapter=False):
        out=[]
        for b,n in spec.items():
            rows=[x for x in p[b] if 75<=x['n']<=200]
            if by_chapter:
                order=list(dict.fromkeys(x['origin'] for x in rows))
                rng.shuffle(order)
                rows.sort(key=lambda x:order.index(x['origin']))
            chosen=[]
            for x in rows:
                if g.accept(x):
                    chosen.append(x)
                    if by_chapter:hold.add(x['origin'])
                    if len(chosen)==n:break
            if len(chosen)!=n:raise ValueError((b,len(chosen),n))
            out.extend(chosen)
        return out
    evals={
      'A':panel(dict.fromkeys('汉书 春秋左传 礼记 資治通鑑 夢溪筆談'.split(),40),True),
      'B':panel({'论语':40,'孟子':60,'尚书':50,'顏氏家訓':50}),
      'C':panel(dict.fromkeys('北齐书 陈书 周书 梁书 南齐书'.split(),40)),
      'D':panel(dict.fromkeys('賢愚經 雜阿含經 長阿含經 農政全書 齊民要術 傷寒論 折獄龜鑑 大唐西域記 島夷誌略 嶺表錄異'.split(),20))}
    val=panel({'宋书':80,'春秋公羊传':80})
    books='汉书 春秋左传 礼记 資治通鑑 夢溪筆談 呂氏春秋 貞觀政要 容齋隨筆'.split()
    # Balance the two arms by book; never resample a record.
    chosen=defaultdict(list)
    for b in books[1:]+books[:1]:
        for x in p[b]:
            if x['origin'] not in hold and g.accept(x):
                chosen[b].append(x)
                if sum(len(a)//2 for a in chosen.values())==4000:break
        print(b,len(chosen[b]),flush=True)
    left=[]; right=[]
    for rows in chosen.values():
        rows.sort(key=lambda x:x['n'])
        for i in range(0,len(rows)-1,2):
            u,v=rows[i:i+2]
            if rng.random()<.5:u,v=v,u
            left.append(u);right.append(v)
    assert len(left)==4000,len(left)
    rng.shuffle(left)
    train=left+right
    rng.shuffle(train)
    assert not ({x['origin'] for x in train}&hold)
    trainbooks={x['source'] for x in train}
    assert not trainbooks.intersection(x['source'] for r in [val,*list(evals.values())[1:]] for x in r)
    assert all(len(a)==200 for a in evals.values())
    allrows=train+val+sum(evals.values(),[])
    assert len(allrows)==len({x['id'] for x in allrows})==len({norm(x['raw']) for x in allrows})==8960
    tok=Tokenizer.from_file('../models/Qwen3.5-9B/tokenizer.json')
    def bound(x):
        return 128+sum(len(tok.encode(t,add_special_tokens=False).ids) for t in [messages(x['raw'])[0]['content'],x['ref']])
    biggest=max(map(bound,allrows))
    assert biggest<=2048
    OUT.mkdir()
    info=dict(seed=seed,gujilab=SHA,max_tokens_bound=biggest,rejected=g.rejected,held_origins=sorted(hold),splits={})
    for name,rows in dict(b4=left,c8=train,val=val,**evals).items():
        info['splits'][name]=dict(n=len(rows),books=Counter(x['source'] for x in rows),chars=sum(x['n'] for x in rows))
        if name in evals:save(OUT/(name+'.json'),rows)
        else:
            write(name+'.jsonl',({'messages':messages(x['raw'],x['ref'])} for x in rows))
            write(name+'.meta.jsonl',({**{k:v for k,v in x.items() if k not in ['raw','ref']},'raw_sha':sha(x['raw']),'ref_sha':sha(x['ref'])} for x in rows))
    info['files']={f.name:digest(f) for f in sorted(OUT.iterdir())}
    save(OUT/'summary.json',info)
    print(json.dumps(info['splits'],ensure_ascii=False),flush=True)
    print('V5_FROZEN',digest(OUT/'summary.json'))
if __name__=='__main__':build()

