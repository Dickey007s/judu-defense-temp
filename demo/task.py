"""训练、离线推理与演示共用的任务定义。"""
PROMPT = ("请为下面的古文加上现代汉语标点（，。、；：？！“”《》（）），"
          "不得增加、删除或改动任何汉字，只输出加好标点的结果。\n\n{raw}")
MARKS = frozenset("，。、；：？！“”《》（）")
PAIRS = {"“": "”", "《": "》", "（": "）"}


def messages(raw, ref=None):
    result = [{"role": "user", "content": PROMPT.format(raw=raw)}]
    if ref is not None:
        result.append({"role": "assistant", "content": ref})
    return result


def validate(raw, text, finish="stop"):
    """空串表示可交付；不自动修正增删改字或丢弃未完成的结果。"""
    if finish != "stop":
        return "生成未正常结束"
    if not text or not raw:
        return "空输入或空回答"
    if "".join(c for c in text if c not in MARKS) != raw:
        return "原文不一致或含未允许的符号"
    if text[0] in MARKS - PAIRS.keys():
        return "异常段首标点"
    stack = []
    for c in text:
        if c in PAIRS:
            stack.append(PAIRS[c])
        elif c in PAIRS.values() and (not stack or stack.pop() != c):
            return "成对标点不匹配"
    if stack:
        return "成对标点不完整"
    if not any(c in "。！？" for c in text):
        return "缺少句末标点"
    return ""
