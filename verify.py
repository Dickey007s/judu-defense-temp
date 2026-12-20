"""Recompute slide data from 24 saved book-level counts. Python 3 standard library."""
import csv, json, hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
D = ROOT/'evidence'
def load(name):
    return json.loads((D/name).read_text(encoding='utf-8'))

def metrics(a):
    t,h,r,e,i,j,c,l,p,u,v,n = a
    return [200*t/(h+r),200*e/(i+j),200*c/(l+p),(h+r-2*t)/n,100*u/n,100*v/n,h-t,r-t,u,v,n]

def combine(rows):
    return [[sum(col) for col in zip(*[b['counts'][k] for b in rows])] for k in range(3)]

def table(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)

data = load('book_counts.json')
books = data['books']
assert data['order']==['base','c8','v9']
assert len(books)==24 and sum(b['chars'] for b in books.values())==82829
with (D/'metrics.csv').open(encoding='utf-8-sig') as f:
    header,*reference = csv.reader(f)
panels = {'All':'完整集','A':'同书留卷','B':'常见异书','C':'冷门史传','D':'专门文体'}
groups=[['组别','范围','书数','字数','模型',*header[1:]]]
bybook=[['组别','书名','段数','字数','基模断句F1','LoRA断句F1','V9断句F1','V9相比基模百分点','V9相比LoRA百分点']]
for key,label in panels.items():
    rows=[v for v in books.values() if key=='All' or v['panel']==key]
    vals=[metrics(a) for a in combine(rows)]
    for ref,stats in zip(reference,vals):
        if key=='All': assert all(abs(float(x)-y)<1e-6 for x,y in zip(ref[1:],stats))
        assert stats[-1]==(800 if key=='All' else 200)
        groups.append([key,label,len(rows),sum(b['chars'] for b in rows),ref[0],*[round(y,6) for y in stats]])
    print(label,[[round(s[0],3),round(s[1],3),s[6]+s[7],s[8],s[9]] for s in vals])
for b,v in books.items():
    a,l,o=[metrics(x)[0] for x in v['counts']]
    bybook.append([v['panel'],b,v['counts'][0][-1],v['chars'],*[round(x,6) for x in (a,l,o,o-a,o-l)]])
table('panels.csv',groups)
table('books.csv',bybook)
curve=load('curve.json')
assert max(curve,key=lambda c:(c['br'],c['exact'],-c['step']))['step']==load('verified.json')['best']==500
table('curve.csv',[['步数','断句F1(%)','标点串F1(%)','严格通过段数','验证损失']]+[[x['step'],round(x['br']*100,4),round(x['exact']*100,4),x['strict'],x['loss']] for x in curve])
source = ROOT/'source'
for key,name in [('script','results/v9_single_01/train9.py'),('recipe','code/v8_10k_01/core8.py'),('split','results/v9_single_01/split.json')]:
    assert hashlib.sha256((source/name).read_bytes()).hexdigest()==load('verified.json')[key]
assert (ROOT/'demo/task.py').read_bytes()==(source/'code/eval/punct/task.py').read_bytes()
assert json.loads((source/'outputs/tagger/v9_single_01/step_500/run.json').read_text(encoding='utf-8'))['step']==500
assert json.loads((ROOT/'demo/index.html').read_text(encoding='utf8').split('const cases=')[1].split(', $=')[0])==json.loads((ROOT/'demo/examples.json').read_text(encoding='utf8'))
print('OK')