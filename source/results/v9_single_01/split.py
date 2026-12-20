from pathlib import Path
import sys,json,random,collections
sys.path[:0]=['code/v5_01','code/v6_qwen_tag_01']
import pool as p,dataset as q
D=Path(__file__).resolve().parent
P=p.read(D/'pool.json')
tr=list(p.lines(Path('data/v8_10k_01/train.jsonl')))
labels=p.read(Path('data/v8_10k_01/labels.json'))
dev='隋书 魏书 春秋穀梁传 史通 東京夢華錄 元史 明史 入蜀記 起世經 難經 氾勝之書 諸羅縣志'.split()
quota={'佛典':{'六度集經':80,'出曜經':75,'四分律':65,'十誦律':40,'大樓炭經':40},
'农技':{'四時纂要':176,'天工開物':24},'医药':{'金匱要略':50,'本草綱目':50,'鍼灸甲乙經':40,'神農本草經':10},
'地志':{'吳郡志':50,'太平寰宇記':20,'淡水廳志':45,'重修鳳山縣志':45,'華陽國志':20,'重修臺灣縣志':20},
'法律':{'唐律疏議':33,'大明律':19,'洗冤集錄':18},'其他':{'山海經':40,'洛陽伽藍記':40}}
new=[]
for k,books in quota.items():
    for b,n in books.items():
        assert len(P[b])>=n
        for r in P[b][:n]:
            r.update(domain=k,genre='法律与司法' if k=='法律' else '地志与技术',stage='v9')
            new.append(r)
va=[r for b in dev for r in P[b][:20]]
assert len(va)==240 and len(new)==1000
enc=q.Encoder()
for x in new+va:
    x['ids'],x['ix']=enc.encode(x['raw'])
    x['y']=[labels.index(t) for t in q.split(x['ref'])[1]]
    assert q.restore(x['raw'],[labels[i] for i in x['y']])==x['ref']
random.Random(2026).shuffle(new)
N=lambda z:sum(len(r['raw']) for r in z)
orig=N(tr)
freq=collections.Counter(t for r in tr for t in set(r['y']))
removed=[]
for i,x in enumerate(sorted(new,key=lambda r:-len(r['raw']))):
    b=['北史','晋书','汉书','南史'][i%4]
    candidates=(j for j,r in enumerate(tr) if r['source']==b and all(freq[t]>1 for t in set(r['y'])))
    j=min(candidates,key=lambda j:abs(len(tr[j]['raw'])-len(x['raw'])))
    freq.subtract(set(tr[j]['y']))
    removed.append(tr[j]['id'])
    tr[j]=x
assert len(set(r['id'] for r in tr+va))==10240
assert set(range(89))=={v for r in tr for v in r['y']}
tests=sum([p.read(Path('data/v5_01')/(g+'.json')) for g in 'ABCD'],[])
def books(rows):return {p.norm(r['source']) for r in rows}
assert not books(va)&books(tr+tests) and not books(new)&books(tests)
assert not {p.norm(x['raw']) for x in tr+va}&{p.norm(x['raw']) for x in tests}
for name,z in [('train',tr),('dev',va)]:
    with (D/(name+'.jsonl')).open('w') as f:
        for x in z: print(json.dumps(x,ensure_ascii=False),file=f)
meta=dict(dev=dev,quota=quota,original_chars=orig,chars=N(tr),newchars=N(new),devchars=N(va),seed=2026,steps=625,arm='V8-A',sha={n:q.sha(D/n) for n in ['train.jsonl','dev.jsonl','sources.jsonl','split.py','prepare9.py']})
print(meta)
(D/'split.json').write_text(json.dumps(dict(meta,removed=removed),ensure_ascii=False,indent=1))