"""Python 标准库实现：训练、诊断、留出集评估与 HTML 报告。

示例：
    python3 python-lab/run.py --case 156
    python3 python-lab/run.py --case 156 --hide E_123 --html missing.html
    python3 python-lab/run.py --evaluate --html evaluation.html
    python3 python-lab/run.py --case 156 --json result.json
"""
from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, evaluate, predict, rules, tree_size

NOTICE = "仅用于教学，不构成任何形式的医疗建议或临床决策依据。"


def label_value(value):
    return {1: "是", 0: "否", None: "不知道"}.get(value, str(value))


def fmt_pct(probability: float) -> str:
    if probability >= 0.9995:
        return ">99.9%"
    if 0 < probability < 0.0005:
        return "<0.1%"
    return f"{probability:.1%}"


def render_html(result, features, labels) -> str:
    def fname(key):
        return escape(features.get(key, key))

    def lname(key):
        return escape(labels.get(key, key))

    posterior_rows = "".join(
        f"<div class='bar-row'><span>{lname(label)}</span>"
        f"<div class='track'><i style='width:{probability * 100:.2f}%'></i></div>"
        f"<b>{fmt_pct(probability)}</b></div>"
        for label, probability in result["bayes"]["posterior"]
    )

    path = " → ".join(
        f"{fname(step['feature'])} = {escape(label_value(step['value']))}"
        for step in result["tree"]["path"]
    )
    if not path:
        path = "根节点直接给出分类"
    if result["tree"]["fallback"]:
        path += "（未知值回退）"

    rule_rows = "".join(
        "<li>IF "
        + (" AND ".join(
            f"{fname(key)} = {escape(label_value(value))}"
            for key, value in rule["conditions"]
        ) or "TRUE")
        + f" THEN <b>{lname(rule['label'])}</b>"
        f"（覆盖 {rule['n']} 条，置信度 {rule['confidence']:.1%}）</li>"
        for rule in result["rules"]
    )

    evaluation = ""
    if "evaluation" in result:
        blocks = []
        for name, metrics in result["evaluation"].items():
            size = metrics.get("size")
            size_text = (
                f" · {size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}"
                if size
                else ""
            )
            heading = "".join(f"<th>{lname(label)}</th>" for label in labels)
            body = "".join(
                f"<tr><th>{lname(label)}</th>"
                + "".join(f"<td>{value}</td>" for value in row)
                + "</tr>"
                for label, row in zip(labels, metrics["matrix"])
            )
            blocks.append(
                f"<h3>{escape(name)} · 准确率 {metrics['accuracy']:.1%}"
                f" · 宏 F1 {metrics['macro_f1']:.1%}{size_text}</h3>"
                f"<table><thead><tr><th>真实 / 预测</th>{heading}</tr></thead>"
                f"<tbody>{body}</tbody></table>"
            )
        evaluation = "<h2>留出集评估</h2>" + "".join(blocks)

    evidence_text = "、".join(
        f"{fname(key)} = {escape(label_value(value))}"
        for key, value in result["evidence"].items()
    ) or "无"

    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DDXPlus 知识表达实验报告</title>
<style>
body{{font:15px/1.75 system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:920px;margin:32px auto;padding:0 20px;color:#172236;background:#f6f8fc}}
h1{{font-size:30px;margin-bottom:4px}} h2{{font-size:19px;margin-top:28px}}
section{{background:#fff;border:1px solid #e1e7f0;border-radius:14px;padding:18px 20px;margin:16px 0;box-shadow:0 10px 24px -22px #172236}}
.notice{{color:#92400e;background:#fffbeb;border-color:#fde68a}}
.bar-row{{display:grid;grid-template-columns:110px 1fr 62px;gap:12px;align-items:center;margin:7px 0}}
.bar-row span{{font-size:13px}} .bar-row b{{text-align:right;font-variant-numeric:tabular-nums}}
.track{{height:10px;background:#eef2f7;border-radius:999px;overflow:hidden}}
.track i{{display:block;height:100%;background:linear-gradient(90deg,#5eead4,#0f766e);border-radius:999px}}
table{{border-collapse:collapse;width:100%;margin:8px 0;font-size:12px}}
td,th{{border:1px solid #e4e9f1;padding:6px 8px;text-align:left}} th{{background:#f8fafc}}
code,pre{{font-family:ui-monospace,monospace}} pre{{background:#0f172a;color:#d1fae5;padding:12px;border-radius:10px;overflow:auto}}
details{{margin:8px 0}} summary{{cursor:pointer;font-weight:600}}
.small{{color:#667085;font-size:12px}}
</style>
<h1>DDXPlus 疾病诊断 · 知识表达实验</h1>
<p class="small">{NOTICE}</p>
<section>
  <p>病例 <b>{escape(result['case'])}</b> · 测试标签 <b>{lname(result['gold'])}</b></p>
  <p>输入证据：{evidence_text}</p>
</section>
<section>
  <h2>贝叶斯网络后验</h2>
  {posterior_rows}
  <p class="small">证据联合概率 Z = {result['bayes']['z']:.6g} ·
  消元 {len(result['bayes']['trace'])} 步 · 峰值因子 {result['bayes']['peak']} 行</p>
  <details><summary>展开变量消元轨迹</summary><pre>{escape(json.dumps(result['bayes']['trace'], ensure_ascii=False, indent=2))}</pre></details>
</section>
<section>
  <h2>决策树判定</h2>
  <p>{escape(path)} → <b>{lname(result['tree']['label'])}</b></p>
  <p class="small">叶样本 {result['tree']['n']} 条 · 叶内多数类占比 {result['tree']['confidence']:.1%}
   · 树规模 {result['tree_size']['nodes']} 节点 / {result['tree_size']['leaves']} 叶</p>
  <details><summary>展开全部 IF–THEN 规则</summary><ul>{rule_rows}</ul></details>
</section>
<section>{evaluation or '<p class="small">运行时加上 <code>--evaluate</code> 可生成 1,000 例留出集评估。</p>'}</section>
<p class="small">数据：DDXPlus（Tchango et al., NeurIPS 2022），课程呼吸道子集，CC BY 4.0。</p>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=156, help="测试集行号")
    parser.add_argument("--hide", nargs="+", default=[], metavar="FEATURE", help="把指定特征设为未观测")
    parser.add_argument("--depth", type=int, default=4, help="决策树最大深度")
    parser.add_argument("--min-leaf", type=int, default=8, help="最小叶样本数")
    parser.add_argument("--alpha", type=float, default=1.0, help="拉普拉斯平滑系数")
    parser.add_argument("--evaluate", action="store_true", help="在 1,000 例留出集上评估")
    parser.add_argument("--json", type=Path, help="输出 JSON 结果")
    parser.add_argument("--html", type=Path, help="输出 HTML 报告")
    args = parser.parse_args()

    train, test, features, labels = load_dataset()
    label_keys = list(labels)
    binary_features = list(features)
    all_features = binary_features + ["age", "sex"]
    all_names = dict(features, age="年龄段", sex="性别")

    if not 0 <= args.case < len(test):
        parser.error(f"病例行号须为 0–{len(test) - 1}")
    unknown = set(args.hide) - set(all_names)
    if unknown:
        parser.error("未知特征：" + "、".join(sorted(unknown)))

    network = estimate_network(train, binary_features, label_keys, args.alpha)
    tree = build_tree(train, all_features, label_keys, args.depth, args.min_leaf)
    case = test[args.case]
    evidence = {key: value for key, value in case["x"].items() if key not in args.hide}
    binary_evidence = {key: value for key, value in evidence.items() if key in features}

    posterior, z, trace = infer(network, "Disease", binary_evidence)
    prediction = predict(tree, evidence)

    # 预测路径和规则里含有树节点对象引用；导出前只保留可序列化的字段。
    clean_path = [
        {
            "feature": step["feature"],
            "value": step["value"],
            "fallback": step["fallback"],
        }
        for step in prediction["path"]
    ]
    clean_tree = {
        "label": prediction["label"],
        "path": clean_path,
        "n": prediction["n"],
        "counts": prediction["counts"],
        "confidence": prediction["confidence"],
        "fallback": prediction["fallback"],
    }
    clean_rules = [
        {
            "conditions": list(rule["conditions"]),
            "label": rule["label"],
            "n": rule["n"],
            "confidence": rule["confidence"],
        }
        for rule in rules(tree)
    ]

    result = {
        "notice": NOTICE,
        "case": case["id"],
        "gold": case["label"],
        "evidence": evidence,
        "bayes": {
            "posterior": posterior,
            "z": z,
            "trace": trace,
            "peak": max((step["product_rows"] for step in trace), default=5),
        },
        "tree": clean_tree,
        "rules": clean_rules,
        "tree_size": tree_size(tree),
    }

    if args.evaluate:
        baseline = build_tree(train, all_features, label_keys, None, 1)

        def bn_classify(x):
            ev = {key: x[key] for key in binary_features if key in x}
            return infer(network, "Disease", ev)[0][0][0]

        def tree_classify(x):
            return predict(tree, x)["label"]

        def baseline_classify(x):
            return predict(baseline, x)["label"]

        result["evaluation"] = {
            "贝叶斯网络": evaluate(test, label_keys, bn_classify),
            "预剪枝决策树": dict(
                evaluate(test, label_keys, tree_classify), size=tree_size(tree)
            ),
            "未剪枝决策树": dict(
                evaluate(test, label_keys, baseline_classify), size=tree_size(baseline)
            ),
        }

    print(f"病例 {result['case']} · 测试标签：{labels[result['gold']]}")
    print("证据：" + ("、".join(
        f"{all_names.get(key, key)}={label_value(value)}" for key, value in evidence.items()
    ) or "无"))
    print("贝叶斯后验：" + " | ".join(
        f"{labels[label]} {fmt_pct(probability)}" for label, probability in posterior
    ))
    print(f"  Z={z:.6g}，消元 {len(trace)} 步，峰值因子 {result['bayes']['peak']} 行")
    path_text = " → ".join(
        f"{all_names.get(step['feature'], step['feature'])}={label_value(step['value'])}"
        for step in prediction["path"]
    ) or "根节点"
    print(f"决策树：{path_text} → {labels[prediction['label']]}"
          f"（叶样本 {prediction['n']}，叶内占比 {prediction['confidence']:.1%}"
          f"{'，发生回退' if prediction['fallback'] else ''}）")
    print(f"树规模：{result['tree_size']['nodes']} 节点 / "
          f"{result['tree_size']['leaves']} 叶 / 深度 {result['tree_size']['depth']}")

    if "evaluation" in result:
        print("\n留出集评估（1,000 例）")
        for name, metrics in result["evaluation"].items():
            size = metrics.get("size")
            extra = (
                f"，{size['nodes']} 节点 / {size['leaves']} 叶" if size else ""
            )
            print(f"  {name}: 准确率 {metrics['accuracy']:.1%}，"
                  f"宏 F1 {metrics['macro_f1']:.1%}{extra}")

    # 生成 JSON 前把元组转成列表，便于其他程序读取。
    if args.json:
        serializable = json.loads(json.dumps(result, ensure_ascii=False, default=list))
        args.json.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已写入 {args.json}")

    if args.html:
        args.html.write_text(render_html(result, all_names, labels), encoding="utf-8")
        print(f"已写入 {args.html}")


if __name__ == "__main__":
    main()
