"""Run at punct_v1 root to check V9-A input coverage and whole-passage metrics."""
import json,hashlib
from pathlib import Path
from collections import Counter
D=Path("results/v9_single_01")
def rows(name):
    return [json.loads(s) for s in (D/name).read_text().splitlines()]
def read(path):
    return json.loads(Path(path).read_text())
tr=rows("train.jsonl")
va=rows("dev.jsonl")
loss=rows("loss.jsonl")
for path in ("train.jsonl","dev.jsonl"):
    assert hashlib.sha256((D/path).read_bytes()).hexdigest()==read(D/"split.json")["sha"][path]
books=lambda x:set(r["source"] for r in x)
summary=dict(train_books=len(books(tr)),train_rows=len(tr),train_chars=sum(len(x['raw']) for x in tr),dev_books=len(books(va)),dev_rows=len(va),dev_chars=sum(len(x['raw']) for x in va),peak_GiB=max(x['peak_GiB'] for x in loss),steps=len(loss),new_domains=Counter(x["domain"] for x in tr if "domain" in x))
total=Counter()
issues=[]
for g in "ABCD":
    test=read("data/v5_01/"+g+".json")
    pred=read(D/("devBest_"+g+".json"))["original"]
    assert not books(test)&books(va)
    assert not {x["raw"] for x in tr+va}&{x["raw"] for x in test}
    summary[g+"_train_overlap_books"]=sorted(books(tr)&books(test))
    for x,y,c in zip(test,pred["pred"],pred["counts"],strict=True):
        assert x["id"]==y["id"]
        total.update(n=1,strict=int(not y["issue"]),same_breaks=int(c[0]==c[1]==c[2]),same_all=int(x["ref"]==y["prediction"]))
        if y["issue"]:issues.append([x["source"],x["id"],y["issue"]])
summary.update(total,issues=issues)
print(json.dumps(summary,ensure_ascii=False,indent=2))