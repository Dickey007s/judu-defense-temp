"""Post-training comparison on validation only. Never opens the 800 test cases."""
import argparse
import json
from functools import lru_cache
from statistics import mean, stdev

from train import (ROOT, OUT, RES, SPEC, analyze, check, load_assets, now, prediction,
                   prepare, read, restore_model, scores, task, write)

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


def decode(model, rows, labels):
    raw, beam = [], []
    for batch, logits, _ in scores(model, rows):
        vals, ids = logits.log_softmax(-1).sort(descending=True, stable=True)
        for row, v, ix, best in zip(batch, vals.tolist(), ids.tolist(), logits.argmax(-1).tolist(), strict=True):
            n = len(row["raw"])+1
            pred = prediction(row, [labels[i] for i in best[:n]])
            raw.append(pred)
            beam.append(constrained(row, labels, v[:n], ix[:n], pred))
    return dict(raw=raw, beam=beam)


def evaluate(rows, preds):
    items = []
    for x, y in zip(rows, preds, strict=True):
        check(x["id"] == y["id"], "prediction order")
        items.append(analyze.item(x, y))
    result = analyze.combine(items)
    result["fallback"] = sum(x.get("fallback", False) for x in preds)
    check(result["unchanged"] == len(rows), "altered characters")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", choices=SPEC["arms"])
    args = ap.parse_args()
    cfg, vocab, state = load_assets()
    groups, labels, _ = prepare(vocab)
    val = groups["val"]
    with (ROOT / "data/v5_01/val.jsonl").open() as f:
        for r, line in zip(val, f, strict=True):
            r["ref"] = json.loads(line)["messages"][1]["content"]
    check(advance("", "“《") == "”》" and advance("”》","》。”") == "", "nested")
    check(advance("", "”") is None and advance("”", "》") is None, "invalid pair")
    details = {}
    for arm in ([args.one] if args.one else SPEC["arms"]):
        details[arm] = {}
        for seed in ([42] if args.one else SPEC["seeds"]):
            key = f"{arm}/seed_{seed}"
            report = read(RES / key / "verified.json")
            check(report["match"], "unverified checkpoint")
            best = report["best"]
            model = restore_model(cfg, state, arm, seed, OUT / key, best)
            preds = decode(model, val, labels)
            del model
            check(preds["raw"] == read(RES / key / f"val_{best['step']}.json"), "raw predictions changed")
            result = {k: evaluate(val, v) for k,v in preds.items()}
            write(RES / key / "val_beam.json", preds["beam"])
            write(RES / key / "val_metrics.json", result)
            details[arm][seed] = result
            print(now(), key, {k:(round(v["断句F1"],5),v["accepted"],v["fallback"]) for k,v in result.items()})
    if args.one:
        return
    lines = ["# V7 验证集对照", "", "每组独立训练三个种子，按原始验证断句 F1 选择检查点。以下仅为 160 段验证结果。", "",
             "|组别|解码|断句 F1 ± 标准差|标点串 F1|严格通过率|回退段数合计|",
             "|---|---|---:|---:|---:|---:|"]
    for arm, seeds in details.items():
        for kind in ["raw","beam"]:
            arr = [v[kind] for v in seeds.values()]
            f1 = [v["断句F1"] for v in arr]
            exact = mean(v["完全一致F1"] for v in arr)
            passed = mean(v["accepted"]/v["n"] for v in arr)
            fallback = sum(v["fallback"] for v in arr)
            lines.append(f"|{arm}|{kind}|{mean(f1):.2%} ± {stdev(f1):.2%}|{exact:.2%}|{passed:.2%}|{fallback}|")
    write(RES / "validation.json", details)
    (RES / "validation.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
