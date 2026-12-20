"""Frozen Qwen3.5-9B with text-only LoRA. Read classification states before LM projection."""
from dataset import *
import torch,math,time
from torch import nn
from peft import get_peft_model,LoraConfig,PeftModel
from safetensors.torch import save_file,load_file
from transformers import Qwen3_5ForConditionalGeneration,set_seed
BASE_CFG=ROOT/'outputs/sft/v5_01_c8/v0-20261214-071424/checkpoint-500/adapter_config.json'
class Tagger(nn.Module):
    def __init__(self,ck=None):
        super().__init__()
        base=Qwen3_5ForConditionalGeneration.from_pretrained(str(BASE),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
        base.requires_grad_(False)
        self.head=nn.Linear(4096,89,dtype=torch.float32)
        self.drop=nn.Dropout(0.1)
        if ck is None:
            conf=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',target_modules=read(BASE_CFG)['target_modules'])
            self.net=get_peft_model(base,conf)
            self.text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        else:
            meta=read(ck/'run.json')
            need(meta['prefix']==P and meta['separator']==S and meta['tokenizer']==TOKENIZER,'checkpoint input')
            for name,v in meta['files'].items():need(sha(ck/name)==v,name)
            need(read(ck/'labels.json')==read(DATA/'labels.json'),'wrong label map')
            self.net=PeftModel.from_pretrained(base,str(ck),is_trainable=False)
            self.head.load_state_dict(load_file(str(ck/'head.safetensors')))
        self.cuda()
        n=sum(1 for k,p in self.net.named_parameters() if '.lora_A.' in k)
        need(n==248,'LoRA target count '+str(n))
        if ck is None:
            train=[(k,p) for k,p in self.net.named_parameters() if p.requires_grad]
            need(len(train)==496 and all('.lora_' in k and '.language_model.' in k for k,p in train),'LoRA isolation')
            print('LoRA layers',n,'params',sum(p.numel() for k,p in train),'head',sum(p.numel() for p in self.head.parameters()))
    @property
    def text(self):return self.net.get_base_model().model.language_model
    def forward(self,rows,extra=0):
        size=max(len(r['ids']) for r in rows)+extra
        ids=[];mask=[];batch=[];pos=[]
        for i,r in enumerate(rows):
            n=len(r['ids'])
            ids.append(r['ids']+[0]*(size-n))
            mask.append([1]*n+[0]*(size-n))
            pos.extend(r['ix']);batch.extend([i]*len(r['ix']))
        def tensor(a):return torch.tensor(a,dtype=torch.long,device='cuda')
        z=self.text(input_ids=tensor(ids),attention_mask=tensor(mask),use_cache=False,return_dict=True).last_hidden_state
        h=z[tensor(batch),tensor(pos)].float()
        return self.head(self.drop(h))
    def write(self,target,info):
        target.mkdir(parents=True,exist_ok=False)
        self.net.save_pretrained(str(target),safe_serialization=True,save_embedding_layers=False)
        save_file({k:t.detach().cpu().contiguous() for k,t in self.head.state_dict().items()},str(target/'head.safetensors'))
        save(target/'labels.json',read(DATA/'labels.json'))
        files={n:sha(target/n) for n in ['adapter_config.json','adapter_model.safetensors','head.safetensors','labels.json']}
        save(target/'run.json',dict(info,base=str(BASE),tokenizer=TOKENIZER,manifest=MANIFEST,freeze_sha=sha(DATA/'freeze.json'),prefix=P,separator=S,files=files))
def targets(chunk):
    return torch.tensor([y for x in chunk for y in x['y']],device='cuda',dtype=torch.long)
@torch.inference_mode()
def predict(m,rows,labels,batch=4):
    m.eval()
    output=[];loss=valid=0
    arr=sorted(rows,key=lambda x:-len(x['ids']))
    for start in range(0,len(arr),batch):
        chunk=arr[start:start+batch]
        logits=m(chunk)
        need(torch.isfinite(logits).all().item(),'nonfinite logits')
        if 'y' in chunk[0]:
            gold=targets(chunk)
            loss+=nn.functional.cross_entropy(logits,gold,reduction='sum').item()
            valid+=(gold!=-100).sum().item()
        pred=logits.argmax(-1).tolist()
        i=0
        for x in chunk:
            n=len(x['ix'])
            hyp=restore(x['raw'],[labels[j] for j in pred[i:i+n]])
            need(split(hyp)[0]==x['raw'],'changed text')
            output.append(dict(id=x['id'],prediction=hyp,finish='stop',issue=task.validate(x['raw'],hyp)))
            i+=n
        need(i==len(pred),'leftover predictions')
    lookup=analyze.keyed(output,[x['id'] for x in rows])
    return [lookup[x['id']] for x in rows],loss/max(valid,1)
def measures(rows,preds):
    need(all(x['id']==p['id'] for x,p in zip(rows,preds,strict=True)),'order')
    m=analyze.combine([analyze.item(x,p) for x,p in zip(rows,preds,strict=True)])
    t,p,r=m['hits']
    m.update(precision=t/max(p,1),recall=t/max(r,1),extra=p-t,missing=r-t)
    return m

