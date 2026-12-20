from pathlib import Path
import sys,random,re,json,collections,hashlib
sys.path[:0]=['code/v5_01','code/v6_qwen_tag_01']
import pool as p,dataset as q
from build import Guard
D=Path(__file__).resolve().parent
base=list(p.lines(Path('data/v8_10k_01/train.jsonl')))
labels=p.read(Path('data/v8_10k_01/labels.json'))
test=sum([p.read(Path('data/v5_01')/(g+'.json')) for g in 'ABCD'],[])
val=list(p.lines(Path('data/v6_qwen_tag_01/val.jsonl')))
ban={p.norm(r['source']) for r in test+val}
old={p.norm(r['source']) for r in base}
guard=Guard()
for r in test+val+base:assert guard.accept(r)
pools=collections.defaultdict(list)
def add(b,o,url,t):
    if b in ('農桑輯要','農書') and len(t)<60:return
    t=''.join(t.split()).translate(p.NORM).translate(str.maketrans('‘’︰﹕﹐﹑﹔','“”：：，、；'))
    if re.search('维基|維基|公有領域|編輯|版權|校注|頁碼|校記|原缺|原作|底本|參見|維基文庫',t):return
    start=0
    for m in re.finditer(r'[。！？][”》）]*',t):
        end=m.end()
        if end-start<75:continue
        ref=t[start:end]
        if ref.count('“')>ref.count('”') and len(ref)<200:continue
        off,start=start,end
        raw=ref.translate(p.DELETE)
        if not p.valid(raw,ref) or len(raw)>200 or len(set(raw))<.29*len(raw):continue
        if not set(q.split(ref)[1])<=set(labels):continue
        pools[b].append(dict(source=b,raw=raw,ref=ref,origin=o,offset=off,url=url,id=p.sha(raw)))
for b,o,u,t in p.lines(D/'sources.jsonl'):
    if p.norm(b) not in ban:add(b,o,u,t)
for ch in p.lines(Path('data/gujilab-1979f15-corpus.jsonl')):
    if ch['source'] in ('史记','三国志','隋书','魏书','春秋穀梁传','后汉书','孝经','中庸','大学'):
        if len(pools[ch['source']])<500:
            add(ch['source'],ch['id'],'gujilab-1979f15',ch['content'])
for b in pools:
    random.Random(20261221).shuffle(pools[b])
    a=[]
    for x in pools[b]:
        if guard.accept(x):a.append(x)
        if len(a)>=320:break
    pools[b]=a
print({b:len(x) for b,x in pools.items()},flush=True)
(D/'pool.json').write_text(json.dumps(pools,ensure_ascii=False))