"""V8 training and validation support. The only model instantiated here is Qwen."""
import gc, hashlib, json, math, random, sys, time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from heads import V8Heads

HERE = Path(__file__).resolve().parent
TAG = "v8_10k_01"
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"code/v7_siku_01"), str(ROOT/"code/v6_qwen_tag_01")]
from validation import constrained, prediction
import model as v6
from dataset import read, lines, need, sha

DATA = ROOT/"data"/TAG
OUT = ROOT/"outputs/tagger"/TAG
RES = ROOT/"results"/TAG
CFG = read(HERE/"experiment.json")
T = CFG["training"]
OPT = CFG["optimizer"]
def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
def log(*args):
    print(stamp(), *args, flush=True)
def write(path, obj):
    temp=path.with_suffix(path.suffix+".part")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)
def sha_text(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def corpus():
    need(sha(DATA/"train.jsonl")=="282ab635dc3a8790253ff18540553edbc9c1882699a1384b118ae693e7b72ffe","training file drift")
    profile=read(HERE/"profile.json")
    info=read(DATA/"info.json")
    manifest=read(DATA/"manifest.json")
    labels=read(DATA/"labels.json")
    need(all(profile[k]==v for k,v in info.items()),"profile drift")
    need(sha_text(json.dumps(manifest,ensure_ascii=False,separators=(',',':')))==CFG["data"]["selection_sha"]==info["selection_sha"],"selection drift")
    need(sha(v6.DATA/"labels.json")==CFG["data"]["labels_sha"] and labels==read(v6.DATA/"labels.json") and len(labels)==89,"schema")
    need(CFG["data"]["genre_weights"]==info["genre_weights"] and CFG["data"]["type_weights"]==info["type_weights"],"weight drift")
    need(sha(v6.DATA/"freeze.json")=="e0c3847e6f375748de36f5eef8d521edc2311c4b3d8c292fb4fece9fd6a76e07","V6 metadata")
    need(sha(v6.DATA/"val.jsonl")==read(v6.DATA/"freeze.json")["files"]["val.jsonl"],"validation drift")
    need(sha(v6.BASE/"tokenizer.json")==v6.TOKENIZER,"tokenizer")
    tr=list(lines(DATA/"train.jsonl")); va=list(lines(v6.DATA/"val.jsonl"))
    need(len(tr)==len({r["id"] for r in tr})==10000 and len(va)==160,"split size")
    for r,m in zip(tr,manifest,strict=True):
        need(r["id"]==m[0]==sha_text(r["raw"]) and sha_text(r["ref"])==m[1],"text hash")
        need(m[2]==r["source"] and m[3]==r["genre"] and m[5]==len(r["raw"]),"metadata")
        need(len(r["ix"])==len(r["y"])==len(r["raw"])+1 and len(r["ids"])<=T["max_tokens"] and
             0<=r["ix"][0] and r["ix"][-1]<len(r["ids"]) and
             all(a<b for a,b in zip(r["ix"],r["ix"][1:])),"positions")
        need(min(r["y"])>=0 and v6.restore(r["raw"],[labels[j] for j in r["y"]])==r["ref"],"labels")
    need(not ({v["raw"] for v in va}&{v["raw"] for v in tr}),"validation overlap")
    return tr,va,labels,info


def create(arm,seed,labels,info):
    v6.set_seed(seed)
    log("LOADING",arm,seed)
    model=v6.Tagger()
    aux=CFG["arms"][arm]["auxiliary"]
    model.head=V8Heads(model.head,labels,info,auxiliary=aux)
    adapt=[p for p in model.net.parameters() if p.requires_grad]
    need(len(adapt)==496 and sum(p.numel() for p in model.head.parameters())==(426088 if aux else 364633),"model shape")
    decay=[p for p in model.head.parameters() if p.ndim>1]
    other=[p for p in model.head.parameters() if p.ndim==1]
    opt=torch.optim.AdamW([dict(params=adapt,lr=OPT["lora_lr"],base_lr=OPT["lora_lr"]),
                  dict(params=decay,lr=OPT["heads_lr"],base_lr=OPT["heads_lr"]),
                  dict(params=other,lr=OPT["heads_lr"],base_lr=OPT["heads_lr"],weight_decay=0.)],
                  weight_decay=OPT["weight_decay"])
    v6.set_seed(seed+10000)
    log("READY",arm,seed,"trainable",sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model,opt


def batches(tr,seed,epoch):
    order=list(tr)
    random.Random(seed+epoch).shuffle(order)
    size=T["effective_batch"]
    need(len(order)%size==0,"incomplete effective batch")
    return [sorted(order[i:i+size],key=lambda r:-len(r["ids"])) for i in range(0,len(order),size)]


def update(model,opt,batch,step,micro,smoke=False,check_grads=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    warm=OPT["warmup_steps"]
    factor=(0.25 if smoke else step/warm if step<=warm else
            .5*(1+math.cos(math.pi*(step-warm)/(T["max_steps"]-warm))))
    for pg in opt.param_groups:
        pg["lr"]=pg["base_lr"]*factor
    total=0.
    for k in range(0,len(batch),micro):
        rows=batch[k:k+micro]
        loss=model.head.loss(model(rows),rows,batch,weighted=True)
        value=loss.item()
        need(math.isfinite(value),"nonfinite training loss")
        loss.backward()
        total+=value
    if check_grads:
        need(all((p.grad is not None)==p.requires_grad for p in model.parameters()),"frozen or absent gradient")
        need(all(p.grad.norm().item()>0 for p in model.head.parameters()),"inactive classification head")
        need(any(p.grad.norm().item()>0 for p in model.net.parameters() if p.requires_grad),"inactive adapter")
    grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],OPT["max_grad_norm"],error_if_nonfinite=True)
    need(grad.item()>0,"zero gradient")
    opt.step()
    return dict(loss=total,grad=grad.item(),lr=opt.param_groups[0]["lr"],
                peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))


@torch.inference_mode()
def evaluate(model,rows,labels,micro=4):
    model.eval()
    items={}
    order=sorted(rows,key=lambda x:-len(x["ids"]))
    loss=0.; count=0
    for k in range(0,len(order),micro):
        chunk=order[k:k+micro]
        scores=model(chunk).float()
        need(torch.isfinite(scores).all().item(),"invalid scores")
        gold=v6.targets(chunk)
        loss+=F.cross_entropy(scores,gold,ignore_index=-100,reduction="sum").item()
        count+=(gold!=-100).sum().item()
        ids=scores.argmax(-1).tolist()
        values,ranks=scores.log_softmax(-1).sort(descending=True,stable=True)
        values,ranks=values.tolist(),ranks.tolist()
        pos=0
        for row in chunk:
            end=pos+len(row["ix"])
            raw=prediction(row,[labels[i] for i in ids[pos:end]])
            beam=constrained(row,labels,values[pos:end],ranks[pos:end],raw,width=CFG["decoder"]["width"])
            need(not beam["issue"] or beam["fallback"],"invalid decoder")
            items[row["id"]]=(raw,beam)
            pos=end
        need(pos==len(ids),"index mismatch")
    preds={name:[items[x["id"]][j] for x in rows] for j,name in enumerate(["raw","beam"])}
    metrics={"main_loss":loss/count}
    for name,arr in preds.items():
        sm=v6.measures(rows,arr)
        need(sm["unchanged"]==len(rows),"character drift")
        sm["fallback"]=sum(p.get("fallback",False) for p in arr)
        tp=nh=nr=full=0
        for row,p in zip(rows,arr,strict=True):
            ref=v6.split(row["ref"])[1];hyp=v6.split(p["prediction"])[1]
            for a,b in zip(ref,hyp,strict=True):
                tp+=int("；" in a and "；" in b)
                nh+=int("；" in b);nr+=int("；" in a)
                full+=int(a!=b)
        sm.update(errors_per_row=(sm["extra"]+sm["missing"])/len(rows),semicolon_F1=v6.score.f1(tp,nh,nr),
                  punctuation_differences=full/len(rows))
        metrics[name]=sm
    return metrics,preds


def snapshot(model,folder,desc,labels):
    folder.mkdir(parents=True,exist_ok=True)
    model.net.save_pretrained(str(folder),safe_serialization=True,save_embedding_layers=False)
    save_file({k:v.detach().cpu().contiguous() for k,v in model.head.state_dict().items()},str(folder/"heads.safetensors"))
    write(folder/"labels.json",labels)
    files={n:sha(folder/n) for n in ["adapter_model.safetensors","adapter_config.json","heads.safetensors","labels.json"]}
    write(folder/"run.json",dict(desc,files=files,base=str(v6.BASE),config=CFG))


def restore(model,folder):
    meta=read(folder/"run.json")
    need(meta["config"]==CFG,"weight config")
    for name,value in meta["files"].items():
        need(sha(folder/name)==value,"corrupt "+name)
    state=load_file(str(folder/"adapter_model.safetensors"))
    need(len(state)==496,"adapter tensor count")
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
    set_peft_model_state_dict(model.net,state,adapter_name="default")
    curr=get_peft_model_state_dict(model.net,save_embedding_layers=False)
    need(set(curr)==set(state) and all(torch.equal(curr[k].detach().cpu(),v) for k,v in state.items()),"adapter replay")
    model.head.load_state_dict(load_file(str(folder/"heads.safetensors")),strict=True)
    return meta
