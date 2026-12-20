"""Paired, book-clustered analysis. Keep predictions, fail closed on missing samples."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median

import score
from task import validate

ARMS = ["base","fewshot","small","v2","v3"]
BANDS = ["all","history","traditional","short","long"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def keyed(rows, ids):
    table={x["id"]:x for x in rows}
    if len(table)!=len(ids) or len(table)!=len(rows) or set(table)!=set(ids):
        raise ValueError("missing, repeated or unexpected ids")
    return table


def item(case, pred):
    ref=case["ref"]
    hyp=pred["prediction"]
    ok=pred["finish"]=="stop"
    raw=case["raw"]
    rc,rl=score.split(ref)
    if not raw or rc!=raw:
        raise ValueError(case["id"])
    metric=score.evaluate(ref,hyp if ok else "")
    hc,hl=score.split(hyp if ok else "")
    mapped,_=score.align(rc,hc,hl)
    interior=[0]*3
    for a,b in zip(rl[:-1],mapped[:-1]):
        x,y=bool(score.reduce("break",a)),bool(score.reduce("break",b))
        interior[0]+=x and y
        interior[1]+=y
        interior[2]+=x
    return dict(metric=metric,interior=interior,unchanged=ok and hc==rc,
                accepted=not validate(raw,hyp,pred["finish"]),failed=not ok,
                f1=score.f1(*metric["break"]))


def combine(rows):
    total={}
    for x in rows:
        total=score.add(total,x["metric"])
    inner=[sum(x["interior"][i] for x in rows) for i in range(3)]
    return dict(score.summary(total),n=len(rows),hits=total["break"],
                interior_f1=score.f1(*inner),
                **{k:sum(x[k] for x in rows) for k in ("accepted","unchanged","failed")})


def compare(a,b,subset,bybook):
    delta=100*(a["断句F1"]-b["断句F1"])
    def diff(sample):
        scores=[score.f1(*(sum(row[j][i] for row in sample) for i in range(3))) for j in (0,1)]
        return 100*(scores[0]-scores[1])
    rng=random.Random(42)
    boot=sorted(diff(rng.choices(bybook,k=len(bybook))) for _ in range(2000))
    return dict(delta_pp=delta,interval=[boot[49],boot[1949]],books=len(bybook),
                wins=sum(v>1e-9 for v in subset),ties=sum(abs(v)<=1e-9 for v in subset),
                losses=sum(v< -1e-9 for v in subset))


def checked_trials(trials, batch):
    rows=[x for x in trials if x["batch"]==batch]
    target=1 if batch==1 else 24
    if len(rows)!=3 or any(x["n"]!=target or x["failed"] for x in rows):
        raise ValueError(f"incomplete or failed benchmark: batch {batch}")
    return rows


def analyze(data,folder):
    test=data/"v3/frozen.json"
    sha=hashlib.sha256(test.read_bytes()).hexdigest()
    rows=read(test)
    if len(rows)!=120 or len({x["id"] for x in rows})!=len(rows):
        raise ValueError("invalid test coverage")
    if sha!=read(data/"v3/summary.json")["files"]["frozen.json"]:
        raise ValueError("test changed after freeze")
    books=sorted({x["source"] for x in rows})
    groups={band:[x for x in rows if band=="all" or x["band"]==band or (
        band=="traditional" and x["band"] in ("short","long"))] for band in BANDS}
    groups.update({book:[x for x in rows if x["source"]==book] for book in books})
    metrics,summary,outputs={},{},{}
    configs=[]
    for arm in ARMS:
        run=folder/("base" if arm=="fewshot" else arm)
        cfg=read(run/"config.json")
        if cfg["test_sha"]!=sha or cfg["arm"]!=run.name:
            raise ValueError(f"wrong data/model: {arm}")
        configs.append(tuple(cfg[k] for k in ("engine","temperature","enable_thinking","eager","prefix_caching")))
        if configs[0]!=configs[-1]:
            raise ValueError("inconsistent inference configuration")
        outputs[arm]=keyed(read(run/f"{arm}.json"),[x["id"] for x in rows])
        metrics[arm]={x["id"]:item(x,outputs[arm][x["id"]]) for x in rows}
        summary[arm]={g:combine([metrics[arm][x["id"]] for x in cases]) for g,cases in groups.items()}
        summary[arm]["all"]["book_macro"]=mean(summary[arm][b]["断句F1"] for b in books)
        online=read(run/f"{arm}_summary.json")
        for k in ("断句F1","强弱F1","完全一致F1","accepted","unchanged","n","failed"):
            if summary[arm]["all"][k]!=online[k]:
                raise ValueError(f"recomputation failed for {arm}/{k}")
    differences={}
    for arm,ref in [("small","base"),("v2","small"),("v3","v2"),("v3","base"),("v3","fewshot")]:
        delta={}
        for g in BANDS:
            subset=groups[g]
            counts=[]
            for b in sorted({r["source"] for r in subset}):
                counts.append([combine([metrics[a][x["id"]] for x in subset if x["source"]==b])["hits"]
                               for a in (arm,ref)])
            diffs={x["id"]:metrics[arm][x["id"]]["f1"]-metrics[ref][x["id"]]["f1"] for x in subset}
            delta[g]=compare(summary[arm][g],summary[ref][g],list(diffs.values()),counts)
            delta[g].update(best=max(diffs,key=diffs.get),worst=min(diffs,key=diffs.get))
        differences[f"{arm}_vs_{ref}"]=delta
    perf={}
    if (folder/"v3/bench.json").exists():
        trials=read(folder/"v3/bench.json")
        for n in (1,8,24):
            t=checked_trials(trials,n)
            perf[str(n)]={k:median(x[k] for x in t) for k in ("tokens_s","elapsed_s","断句F1","unchanged","accepted","failed")}
            perf[str(n)]["trials"]=len(t)
        if (folder/"dynamic/bench.json").exists():
            hf=read(folder/"dynamic/bench.json")
            dynamic={k:median(x[k] for x in checked_trials(hf,8)) for k in ("tokens_s","elapsed_s","断句F1","unchanged","accepted","failed")}
            dynamic["single_s"]=median(x["elapsed_s"] for x in checked_trials(hf,1))
            if read(folder/"dynamic/config.json")["adapter_sha"]!=read(folder/"v3/config.json")["adapter_sha"]:
                raise ValueError("performance baseline uses different weights")
            dev_ids=[x["id"] for x in sorted(read(data/"v1/val.json")[:24],key=lambda x:x["n"])]
            runs=[read(folder/arm/"dev_8.json") for arm in ("v3","dynamic")]
            for run in runs:
                if [x["id"] for x in run]!=dev_ids:
                    raise ValueError("benchmark samples or order differ")
            perf["identical_at_8"]=sum(a["prediction"]==b["prediction"] for a,b in zip(*runs))
            perf["dynamic"]=dynamic
            perf["same_batch_speedup"]=perf["8"]["tokens_s"]/dynamic["tokens_s"]
    stats=dict(test_sha=sha,metrics=summary,differences=differences,perf=perf)
    return stats,rows,outputs,metrics


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("folder",type=Path)
    args=ap.parse_args()
    result,*_=analyze(args.data,args.folder)
    (args.folder/"stats.json").write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding="utf8")
    for arm in ARMS:
        print(arm,result["metrics"][arm]["all"])
    print(result["differences"]["v3_vs_v2"],result["perf"])
