"""V6-B: encode unpunctuated text twice. Build labels only from c8."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,random
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code/eval/punct'))
import task,analyze,score
TAG='v6_qwen_tag_01'
BASE=ROOT.parent/'models/Qwen3.5-9B'
SRC=ROOT/'data/v5_01'
DATA=ROOT/'data'/TAG
RES=ROOT/'results'/TAG
OUT=ROOT/'outputs/tagger'/TAG
MANIFEST='0a6bf4af0e0b86f880768d5bd8e98cf39af82373b2ba2d8d92943a9d7bdebeec'
TOKENIZER='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
P='为下文逐字标点。原文：\n'
S='\n逐字标注：\n'
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):
    with p.open(encoding='utf8') as f:
        for line in f:yield json.loads(line)
def verify():
    need(sha(SRC/'summary.json')==MANIFEST and sha(BASE/'tokenizer.json')==TOKENIZER,'manifest/tokenizer drift')
    for k,v in read(SRC/'summary.json')['files'].items():need(sha(SRC/k)==v,k)
def split(s):
    raw=[];y=['']
    for c in s:
        if c in task.MARKS:y[-1]+=c
        else:raw.append(c);y.append('')
    return ''.join(raw),y
def restore(raw,strings):
    need(len(strings)==len(raw)+1,'gap count')
    return strings[0]+''.join(c+k for c,k in zip(raw,strings[1:],strict=True))
class Encoder:
    def __init__(self):
        self.t=Tokenizer.from_file(str(BASE/'tokenizer.json'))
        self.cache={}
        self.p=self.enc(P);self.s=self.enc(S)
    def enc(self,x):return self.t.encode(x,add_special_tokens=False).ids
    def encode(self,raw):
        ids=self.p+self.enc(raw)+self.s
        ix=[len(ids)-1]
        for c in raw:
            if c not in self.cache:
                code=self.enc(c)
                need(code and self.t.decode(code,skip_special_tokens=False)==c,'character encoding')
                self.cache[c]=code
            ids.extend(self.cache[c])
            ix.append(len(ids)-1)
        need(len(ids)<=1024 and len(ix)==len(raw)+1 and all(i<j for i,j in zip(ix,ix[1:])),'input alignment')
        return ids,ix
def rows(name):
    for a,b in zip(lines(SRC/(name+'.jsonl')),lines(SRC/(name+'.meta.jsonl')),strict=True):
        ref=a['messages'][1]['content']
        raw,y=split(ref)
        need(task.messages(raw,ref)==a['messages'] and not task.validate(raw,ref) and restore(raw,y)==ref,b['id'])
        for s,k in [(raw,'raw_sha'),(ref,'ref_sha')]:
            need(hashlib.sha256(s.encode()).hexdigest()==b[k],k)
        yield dict(raw=raw,ref=ref,id=b['id'],source=b['source'])
def build():
    verify()
    tr=list(rows('c8')); va=list(rows('val'))
    counts=Counter(c for x in tr for c in split(x['ref'])[1])
    vocab=sorted(counts)
    need(len(vocab)==89 and vocab[0]=='' and sum(counts.values())==768738,'labels')
    need(len(tr)==8000 and len(va)==160 and len(set(x['id'] for x in tr+va))==8160,'sizes')
    enc=Encoder()
    lab={s:i for i,s in enumerate(vocab)}
    for name,arr in [('train',tr),('val',va)]:
        missing=0
        for x in arr:
            x['ids'],x['ix']=enc.encode(x['raw'])
            x['y']=[lab.get(z,-100) for z in split(x['ref'])[1]]
            missing+=x['y'].count(-100)
            need(len(x['ix'])==len(x['y']),'alignment')
        print('PREP',name,len(arr),'max',max(len(x['ids']) for x in arr),'unseen',missing)
        need(missing==(0 if name=='train' else 1),'unexpected OOV')
    # Include long, prefix, nested punctuation and split tokens in the smoke run.
    smoke={}
    for key in [lambda x:len(x['ids']),lambda x:x['y'][0]!=0,lambda x:max(len(vocab[i]) for i in x['y']),lambda x:max(j-i for i,j in zip(x['ix'],x['ix'][1:]))]:
        for x in sorted(tr,key=key,reverse=True)[:4]:smoke[x['id']]=x
    for x in random.Random(42).sample(tr,100):
        if len(smoke)==64:break
        smoke[x['id']]=x
    DATA.mkdir()
    for a,b in [('train',tr),('val',va)]:
        with (DATA/(a+'.jsonl')).open('x',encoding='utf8') as f:
            for x in b:print(json.dumps(x,ensure_ascii=False,separators=(',',':')),file=f)
    save(DATA/'labels.json',vocab)
    save(DATA/'freeze.json',dict(prefix=P,separator=S,tokenizer=TOKENIZER,manifest=MANIFEST,smoke=list(smoke),files={p.name:sha(p) for p in DATA.iterdir() if p.is_file()},counts=counts))
    print('FROZEN',sha(DATA/'freeze.json'))
def load():
    verify()
    meta=read(DATA/'freeze.json')
    need(meta['prefix']==P and meta['separator']==S and meta['tokenizer']==TOKENIZER,'config')
    for k,v in meta['files'].items():need(sha(DATA/k)==v,k)
    return list(lines(DATA/'train.jsonl')),list(lines(DATA/'val.jsonl')),read(DATA/'labels.json')
if __name__=='__main__':build()
