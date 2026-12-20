"""Single-user V9-A demo for an existing Linux GPU server. No network downloads."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import json
from pathlib import Path
import re

import task

HERE = Path(__file__).resolve().parent
DEFAULT = Path.cwd() / "punct_v1"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def prediction(row, gaps):
    text = gaps[0] + "".join(c+t for c, t in zip(row["raw"], gaps[1:], strict=True))
    return dict(prediction=text, issue=task.validate(row["raw"], text))


# From the project's code/v7_siku_01/validation.py. Only repair invalid greedy paths.
CLOSE = set(task.PAIRS.values())


@lru_cache(maxsize=8192)
def advance(stack, tag):
    for c in tag:
        if c in task.PAIRS:
            stack += task.PAIRS[c]
        elif c in CLOSE:
            if not stack or c != stack[-1]:
                return None
            stack = stack[:-1]
    return stack


def constrained(row, labels, values, indices, raw_pred, width=8):
    if not raw_pred["issue"]:
        return dict(raw_pred, fallback=False)
    terminal = [bool(set(tag).intersection("。？！")) for tag in labels]
    beam = [(0., "", False, [])]
    for pos, (vals, ids) in enumerate(zip(values, indices, strict=True)):
        last = pos == len(row["raw"])
        nxt = []
        for total, stack, end, path in beam:
            count = 0
            for v, idx in zip(vals, ids, strict=True):
                tag = labels[idx]
                if not pos and tag and tag[0] not in task.PAIRS:
                    continue
                left = advance(stack, tag)
                complete = end or terminal[idx]
                if left is None or (last and (left or not complete)):
                    continue
                nxt.append((total + v, left, complete, path+[tag]))
                count += 1
                if count == width:
                    break
        if not nxt:
            return dict(raw_pred, fallback=True)
        beam = sorted(nxt, key=lambda x: -x[0])[:width]
    pred = prediction(row, beam[0][-1])
    check(not pred["issue"], "invalid paired decoding")
    return dict(pred, fallback=False)


def raw_text(value):
    check(isinstance(value, str), "请输入一段未标点的古文。")
    text = "".join(value.split())
    check(1 <= len(text) <= 200, "请分成 1 至 200 字的小段。")
    check(re.fullmatch(r"[\u3400-\u9fff\U00020000-\U000323af]+", text),
          "请输入未标点的汉字，勿带数字、标点或注释。")
    return text


class Reader:
    def __init__(self, root):
        import torch
        from peft import PeftModel
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from transformers import Qwen3_5ForConditionalGeneration
        self.torch = torch
        ck = root / "outputs/tagger/v9_single_01/step_500"
        base = root.parent / "models/Qwen3.5-9B"
        meta = json.loads((ck/"run.json").read_text())
        check(meta["step"] == 500 and meta["arm"] == "V9-A", "wrong model")
        for f, expected in meta["files"].items():
            check(hashlib.sha256((ck/f).read_bytes()).hexdigest() == expected, f)
        check(hashlib.sha256((base/"tokenizer.json").read_bytes()).hexdigest() == TOKENIZER, "tokenizer")
        self.labels = json.loads((ck/"labels.json").read_text())
        self.tok = Tokenizer.from_file(str(base/"tokenizer.json"))
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(base), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        self.model = PeftModel.from_pretrained(model, str(ck), is_trainable=False).eval().cuda()
        self.head = torch.nn.Linear(4096, len(self.labels))
        state = load_file(str(ck/"heads.safetensors"))
        self.head.load_state_dict({k:state["main."+k] for k in ("weight","bias")})
        self.head.eval().cuda()

    def infer(self, value):
        raw = raw_text(value)
        enc = lambda s: self.tok.encode(s, add_special_tokens=False).ids
        # Same full-text prefix and character alignment as V6 Encoder and V9 training.
        ids = enc("为下文逐字标点。原文：\n") + enc(raw) + enc("\n逐字标注：\n")
        ix = [len(ids)-1]
        for c in raw:
            piece = enc(c)
            check(piece and self.tok.decode(piece, skip_special_tokens=False) == c, "分词失败，请核对原文。")
            ids.extend(piece)
            ix.append(len(ids)-1)
        check(len(ids) <= 1024, "超出编码长度，请缩短输入。")
        torch = self.torch
        with torch.inference_mode():
            t = torch.tensor([ids], dtype=torch.long, device="cuda")
            lm = self.model.get_base_model().model.language_model
            h = lm(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, return_dict=True).last_hidden_state
            z = self.head(h[0,ix].float())
            check(torch.isfinite(z).all().item(), "模型输出异常。")
            top = z.argmax(-1).tolist()
            v, j = z.log_softmax(-1).sort(descending=True, stable=True)
        row = dict(raw=raw)
        greedy = prediction(row, [self.labels[k] for k in top])
        answer = constrained(row, self.labels, v.tolist(), j.tolist(), greedy, width=8)
        check("".join(c for c in answer["prediction"] if c not in task.MARKS) == raw, "原文校验失败。")
        return dict(raw=raw, text=answer["prediction"], review=answer["issue"],
                    repaired=bool(greedy["issue"]) and not answer["issue"])


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, data, mime="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.reply(200, (HERE/"index.html").read_bytes(), "text/html")

    def do_POST(self):
        if self.path != "/infer" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers.get("Content-Length",0))
            check(0 < length <= 8192, "输入长度超限。")
            obj = json.loads(self.rfile.read(length))
            check(isinstance(obj,dict), "请输入文字。")
            answer = self.server.reader.infer(obj.get("text"))
            self.reply(200,json.dumps(answer).encode())
        except ValueError as e:
            self.reply(400,json.dumps(dict(error=str(e))).encode())
        except Exception:
            self.reply(500,json.dumps(dict(error="推理失败，请检查服务器。")).encode())
            raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=DEFAULT)
    ap.add_argument("--port",type=int,default=8765)
    ap.add_argument("--check",action="store_true",help="check saved examples, then release GPU")
    args = ap.parse_args()
    reader = Reader(args.root)
    if args.check:
        for x in json.loads((HERE/"examples.json").read_text()):
            result = reader.infer(x["raw"])
            print(x["id"], "matches saved text:", result["text"]==x["v9"], result, flush=True)
    else:
        with HTTPServer(("127.0.0.1",args.port), Handler) as server:
            server.reader = reader
            print(f"Ready on http://127.0.0.1:{args.port}/",flush=True)
            server.serve_forever()
