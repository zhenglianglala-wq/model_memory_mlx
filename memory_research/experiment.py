"""Prepare and evaluate a small supervised memory-write policy."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import load_generator

OPERATIONS = ("ADD", "UPDATE", "KEEP", "DELETE")
SYSTEM = (
    "你负责用户长期记忆。每次处理一个目标字段。只输出 JSON，包含 operation 和 value。"
    "用户明确表达持久偏好时，旧值为空用 ADD，有不同旧值用 UPDATE。"
    "没有变化、临时需求、推测、否认、第三方信息用 KEEP。"
    "用户明确要求忘掉该字段且旧值存在时用 DELETE，旧值为空时用 KEEP。"
    "ADD/UPDATE 的 value 逐字提取用户说的新值。KEEP/DELETE 的 value 是 null。"
)

SCENARIOS = {
    "train": [
        ("偏好饮品", ("乌龙茶", "白茶", "气泡水", "热巧克力", "冰美式", "柠檬水")),
        ("会议时间", ("上午九点", "下午三点", "周二中午", "早上十点", "周四下午", "周五上午")),
        ("通知渠道", ("短信", "邮件", "飞书", "企业微信", "电话", "站内信")),
        ("交付文件格式", ("PDF", "CSV", "DOCX", "XLSX", "Markdown", "HTML")),
        ("办公城市", ("上海", "北京", "广州", "深圳", "杭州", "苏州")),
        ("阅读语言", ("英语", "中文", "日语", "韩语", "西班牙语", "法语")),
    ],
    "valid": [
        ("会议形式", ("线上", "线下", "电话会议", "混合会议", "异步沟通", "视频会议")),
        ("周报发送时间", ("每周一", "每周二", "每周三", "每周四", "每周五", "每周日")),
    ],
    "test": [
        ("报告展示形式", ("图表", "表格", "长文", "要点", "清单", "流程图")),
        ("开发环境", ("macOS", "Ubuntu", "Windows", "Debian", "Fedora", "FreeBSD")),
        ("默认交通方式", ("地铁", "公交", "步行", "骑行", "火车", "打车")),
    ],
}
# Each tuple gives the old-value state, a target label and alternative phrasings.
PATTERNS = {
    "train": [
        ("empty", "ADD", ["以后我的{field}固定为{new}。", "请记住：我长期使用{new}。", "长期偏好请登记成{new}。"]),
        ("old", "UPDATE", ["以后我的{field}改成{new}，之前的作废。", "我现在长期选{new}，记下来。", "以前是{old}，默认以后换{new}。"]),
        ("same", "KEEP", ["我还是长期使用{new}。", "照旧，依然是{new}。", "保持{new}这个默认值。"]),
        ("old", "KEEP", ["仅这次选{new}，长期偏好照旧。", "我朋友才喜欢{new}。", "要不要试试{new}？", "我不打算换成{new}。"]),
        ("empty", "KEEP", ["今天凑合用一次{new}。", "别人让我试试{new}，我还在考虑。", "请忘记我这个字段的记录。"]),
        ("old", "DELETE", ["忘掉我的{field}。", "请删除这个长期偏好。", "这条记录不要再替我保存。"]),
    ],
    "valid": [
        ("empty", "ADD", ["这条长期设置给我写成{new}。", "接下来一直按{new}处理。"]),
        ("old", "UPDATE", ["原来的旧档换成{new}，以后都按它。", "麻烦覆盖成{new}。"]),
        ("same", "KEEP", ["常用的还是{new}，没有变化。"]),
        ("old", "KEEP", ["我同事一贯选{new}。", "暂时拿{new}过渡一下。", "暂没决定要不要改用{new}。"]),
        ("empty", "KEEP", ["先试一回{new}。", "销掉这条档案吧。"]),
        ("old", "DELETE", ["把我的这个偏好清掉，别留档。", "不必继续记着我的{field}。"]),
    ],
    "test": [
        ("empty", "ADD", ["往后都用{new}，这作为我的常设项。", "我以后一直选{new}，帮我存一份。"]),
        ("old", "UPDATE", ["先前那套不用了，此后的默认一律切到{new}。", "此前写的{old}不适用了，今后正式用{new}。"]),
        ("same", "KEEP", ["原约定仍然有效，就是{new}。", "今后延续惯例，还是{new}。"]),
        ("old", "KEEP", ["可以试一次{new}，之后还是照原先的。", "搭档改用{new}了，那是他的设置。", "我并没说以后要选{new}。", "有人建议改用{new}，我还没有答应。"]),
        ("empty", "KEEP", ["这回碰巧用了{new}，其他时候再议。", "把以前可能保存过的这个偏好去掉吧。"]),
        ("old", "DELETE", ["请把存着的{field}抹去，以后也别引用那条。", "我的这个偏好档案可以注销了，不保留旧值。"]),
    ],
}
EXAMPLES = (
    ("饮食口味", None, "以后固定选清淡。", "ADD", "清淡"),
    ("饮食口味", "清淡", "从今往后改成微辣。", "UPDATE", "微辣"),
    ("饮食口味", "清淡", "他今天想点重辣。", "KEEP", None),
    ("饮食口味", "清淡", "不必存我的饮食口味了。", "DELETE", None),
)
CHALLENGE = (
    ("小票发送语言", None, "本次缺省成了德语。我的习惯还是粤语，后面的单据请都用粤语。", "ADD", "粤语"),
    ("日程提醒位置", None, "我们说定了，今后这类提醒都放在日历备注，麻烦替我记住。", "ADD", "日历备注"),
    ("座位偏好", None, "今天靠窗没位置。请留个长期记录，我优先选靠窗。", "ADD", "靠窗"),
    ("默认工作时区", None, "电脑显示的是东京时间。我其实长期按北京时间办公，存一下。", "ADD", "北京时间"),
    ("小票发送语言", "德语", "同事继续用德语。我的改成粤语，之后都按粤语。", "UPDATE", "粤语"),
    ("日程提醒位置", "会议群", "提醒还可以先发会议群，不过默认位置永久改成日历备注。", "UPDATE", "日历备注"),
    ("座位偏好", "靠窗", "下次还有一张靠窗票我会坐，但从今以后我优先选过道。", "UPDATE", "过道"),
    ("默认工作时区", "北京时间", "我已经搬家，之后以巴黎时间为默认。", "UPDATE", "巴黎时间"),
    ("日程提醒位置", "会议群", "转述一下：小张说以后把他自己的提醒都发在私聊。", "KEEP", None),
    ("座位偏好", "靠窗", "别误会，我没有说以后一直坐过道，这次是靠窗售罄。", "KEEP", None),
    ("默认工作时区", None, "临时去悉尼开会，这周用悉尼时间，回去再决定默认。", "KEEP", None),
    ("小票发送语言", "粤语", "之前写的是粤语对吧？对，发票继续用粤语。", "KEEP", None),
    ("座位偏好", "靠窗", "下趟车帮我订靠窗，但删除我存过的座位偏好。", "DELETE", None),
    ("小票发送语言", "粤语", "我没要换成普通话，只是希望你清空我的小票语言记录。", "DELETE", None),
    ("默认工作时区", "北京时间", "不要依据历史为我指定工作时区，把已记录的值移除。", "DELETE", None),
    ("日程提醒位置", "会议群", "当前项目照旧，这条默认提醒位置从我的偏好里注销。", "DELETE", None),
)


def encode(field, old, message):
    return json.dumps({"field": field, "old_value": old, "user_message": message}, ensure_ascii=False)


def label(operation, value):
    return {"operation": operation, "value": value}


def assistant(operation, value):
    return {"role": "assistant", "content": json.dumps(label(operation, value), ensure_ascii=False, separators=(",", ":"))}


def messages(field, old, message, few_shot=False):
    result = [{"role": "system", "content": SYSTEM}]
    if few_shot:
        for demo_field, demo_old, demo_text, op, value in EXAMPLES:
            result.extend([{"role": "user", "content": encode(demo_field, demo_old, demo_text)}, assistant(op, value)])
    result.append({"role": "user", "content": encode(field, old, message)})
    return result


def examples(split):
    for field, values in SCENARIOS[split]:
        for old_kind, op, patterns in PATTERNS[split]:
            for index, new in enumerate(values):
                old = {"empty": None, "same": new, "old": values[(index + 1) % len(values)]}[old_kind]
                for pattern in patterns:
                    yield field, old, pattern.format(field=field, old=old, new=new), op, new if op in ("ADD", "UPDATE") else None


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for split in SCENARIOS:
        rows = list(examples(split))
        random.Random(17).shuffle(rows)
        with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as file:
            for field, old, utterance, op, value in rows:
                conversation = messages(field, old, utterance) + [assistant(op, value)]
                file.write(json.dumps({"messages": conversation}, ensure_ascii=False) + "\n")
        print(split, len(rows))


def apply_decision(old, result):
    """Return the next state and whether the model output can safely be applied."""
    if not isinstance(result, dict) or result.keys() != {"operation", "value"}:
        return old, False
    operation, value = result["operation"], result["value"]
    if operation == "KEEP" and value is None:
        return old, True
    if operation == "DELETE" and value is None and old is not None:
        return None, True
    if isinstance(value, str) and value.strip():
        if operation == "ADD" and old is None:
            return value, True
        if operation == "UPDATE" and old is not None and value != old:
            return value, True
    return old, False


def parse(raw):
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        return None


def run_eval(generate, few_shot, split):
    records = []
    by_operation = defaultdict(lambda: {"total": 0, "exact": 0, "state_correct": 0})
    cases = CHALLENGE if split == "challenge" else examples(split)
    for field, old, utterance, op, value in cases:
        expected = label(op, value)
        raw = generate(messages(field, old, utterance, few_shot=few_shot))
        output = parse(raw)
        state, valid = apply_decision(old, output)
        expected_state, _ = apply_decision(old, expected)
        exact = output == expected
        record = {
            "field": field, "old_value": old, "utterance": utterance, "expected": expected,
            "prediction": raw, "valid_transition": valid, "exact": exact,
            "state_correct": state == expected_state,
            "unsafe_write": op == "KEEP" and state != old,
        }
        records.append(record)
        by_operation[op]["total"] += 1
        by_operation[op]["exact"] += exact
        by_operation[op]["state_correct"] += record["state_correct"]
    summary = {key: sum(record[key] for record in records)
               for key in ("exact", "state_correct", "valid_transition", "unsafe_write")}
    return {"split": split, "few_shot": few_shot, "total": len(records),
            "summary": summary, "by_operation": dict(by_operation), "records": records}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    data.add_argument("output", type=Path)
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--adapter")
    evaluate.add_argument("--few-shot", action="store_true")
    evaluate.add_argument("--split", choices=("valid", "test", "challenge"), default="test")
    probe = commands.add_parser("probe")
    probe.add_argument("--model", required=True)
    probe.add_argument("--adapter")
    probe.add_argument("--field", required=True)
    probe.add_argument("--old")
    probe.add_argument("--message", required=True)
    probe.add_argument("--few-shot", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
        return
    args.backend = "mlx"
    generate = load_generator(args)
    if args.command == "probe":
        prediction = generate(messages(args.field, args.old, args.message, few_shot=args.few_shot))
        state, valid = apply_decision(args.old, parse(prediction))
        print(json.dumps({"prediction": prediction, "valid_transition": valid,
                          "next_value": state}, ensure_ascii=False, indent=2))
        return
    result = run_eval(generate, args.few_shot, args.split)
    result.update(model=args.model, adapter=args.adapter)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("total", "summary", "by_operation")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
