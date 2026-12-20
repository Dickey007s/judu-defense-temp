#!/usr/bin/env python3
"""古文断句标点打分。

单段：  python3 eval/punct/score.py ref.txt hyp.txt
整套：  python3 eval/punct/score.py --set eval/punct/testsets/hard6.json --hyp-dir <每段一个 01.txt、02.txt…的目录>

指标：
  保真率      模型输出的汉字和原文逐字对齐后，没被漏掉、增加或改动的比例
  断句 F1     该断的地方断了没有，不管用什么标点
  强弱 F1     断的地方强弱对不对：强断＝。？！；  弱断＝，、：
  完全一致 F1 每个位置的标点串（含引号、书名号、括号）完全相同
漏字、改字的位置按汉字对齐后跳过，不会让整段无法打分。
"""

import argparse
import difflib
import json
from pathlib import Path

PUNCT = set("，。、；：？！“”‘’《》〈〉（）【】·—…")
STRONG = set("。？！；")
WEAK = set("，、：")
NORM = str.maketrans({",": "，", ";": "；", ":": "：", "?": "？", "!": "！", "(": "（", ")": "）",
                      "「": "“", "」": "”", "『": "‘", "』": "’"})
KINDS = ("break", "class", "exact")


def split(text):
    """拆成：汉字串 + 每个字后面紧跟的标点串。"""
    chars, labels = [], []
    for ch in text.translate(NORM):
        if ch in PUNCT:
            if labels:
                labels[-1] += ch
        elif not ch.isspace():
            chars.append(ch)
            labels.append("")
    return "".join(chars), labels


def reduce(kind, lab):
    if kind == "break":
        return "B" if any(c in STRONG or c in WEAK for c in lab) else ""
    if kind == "class":
        return "S" if any(c in STRONG for c in lab) else ("W" if any(c in WEAK for c in lab) else "")
    return lab


def align(rc, hc, hl):
    """按汉字对齐，把模型的标点映射到参考答案的位置上，并统计漏字、增字、改字。"""
    mapped = [""] * len(rc)
    miss = extra = changed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, rc, hc, autojunk=False).get_opcodes():
        if tag == "insert":
            extra += j2 - j1
            continue
        if tag == "delete":
            miss += i2 - i1
            continue
        n = min(i2 - i1, j2 - j1)
        if tag == "replace":
            changed += n
            miss += (i2 - i1) - n
            extra += (j2 - j1) - n
        for k in range(n):
            mapped[i1 + k] = hl[j1 + k]
    return mapped, {"miss": miss, "extra": extra, "changed": changed}


def evaluate(ref, hyp):
    rc, rl = split(ref)
    hc, hl = split(hyp)
    ml, err = align(rc, hc, hl)
    res = {"n": len(rc), **err}
    for kind in KINDS:
        r = [reduce(kind, x) for x in rl]
        h = [reduce(kind, x) for x in ml]
        res[kind] = [sum(1 for a, b in zip(r, h) if a and a == b),  # 命中
                     sum(1 for b in h if b),                       # 模型标了几处
                     sum(1 for a in r if a)]                       # 参考有几处
    return res


def f1(tp, nh, nr):
    p = tp / nh if nh else 0.0
    r = tp / nr if nr else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def summary(res):
    bad = res["miss"] + res["extra"] + res["changed"]
    return {"字数": res["n"], "保真率": 1 - bad / res["n"] if res["n"] else 0.0,
            "漏": res["miss"], "增": res["extra"], "改": res["changed"],
            "断句F1": f1(*res["break"]), "强弱F1": f1(*res["class"]), "完全一致F1": f1(*res["exact"])}


def add(a, b):
    if not a:
        return json.loads(json.dumps(b))
    for k in ("n", "miss", "extra", "changed"):
        a[k] += b[k]
    for kind in KINDS:
        a[kind] = [x + y for x, y in zip(a[kind], b[kind])]
    return a


def row(name, s):
    return (f"{name:<28}{s['字数']:>6}{s['保真率']:>8.3f}{s['漏']:>4}{s['增']:>4}{s['改']:>4}"
            f"{s['断句F1']:>9.3f}{s['强弱F1']:>9.3f}{s['完全一致F1']:>11.3f}")


HEADER = f"{'段落':<26}{'字数':>4}{'保真率':>5}{'漏':>3}{'增':>3}{'改':>3}{'断句F1':>7}{'强弱F1':>7}{'完全一致F1':>7}"


def score_set(testset, hyp_dir, json_out=None):
    items = json.loads(Path(testset).read_text(encoding="utf-8"))
    total, per = {}, {}
    print(HEADER)
    for it in items:
        p = Path(hyp_dir) / f"{it['id']}.txt"
        if not p.exists():
            print(f"{it['id']} 缺少模型输出：{p}")
            continue
        r = evaluate(it["ref"], p.read_text(encoding="utf-8"))
        per[it["id"]] = summary(r)
        total = add(total, r)
        print(row(f"{it['id']} {it['kind']} {it['source'][:10]}", per[it["id"]]))
    if total:
        print(row("合计（按字数加权）", summary(total)))
    if json_out:
        Path(json_out).write_text(json.dumps({"per": per, "total": summary(total) if total else None},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", nargs="?")
    ap.add_argument("hyp", nargs="?")
    ap.add_argument("--set", help="测试集 json")
    ap.add_argument("--hyp-dir", help="模型输出目录，每段一个 <id>.txt")
    ap.add_argument("--json", help="把结果另存为 json")
    a = ap.parse_args()
    if a.set:
        score_set(a.set, a.hyp_dir, a.json)
    elif a.ref and a.hyp:
        r = evaluate(Path(a.ref).read_text(encoding="utf-8"), Path(a.hyp).read_text(encoding="utf-8"))
        print(HEADER)
        print(row("单段", summary(r)))
    else:
        ap.print_help()
