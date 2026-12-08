"""手写 ID3：信息熵、信息增益、深度 / 最小叶预剪枝、预测与规则。"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import log2


def entropy(rows) -> float:
    counts = Counter(row["label"] for row in rows)
    return -sum((count / len(rows)) * log2(count / len(rows)) for count in counts.values())


def split_score(rows, feature):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["x"][feature])].append(row)
    weighted = sum((len(group) / len(rows)) * entropy(group) for group in groups.values())
    return entropy(rows) - weighted, dict(groups)


def majority(counts, labels):
    """票数相同按 labels 顺序打破平局，保证与浏览器实现一致。"""
    order = list(labels)
    return max(order, key=lambda label: (counts.get(label, 0), -order.index(label)))


def build_tree(rows, features, labels, max_depth=4, min_leaf=8, min_gain=1e-9):
    if not rows:
        raise ValueError("训练集不能为空")
    if max_depth is not None and max_depth < 0:
        raise ValueError("max_depth 必须非负")
    if min_leaf < 1:
        raise ValueError("min_leaf 必须为正")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        node = {
            "label": majority(counts, labels),
            "counts": dict(counts),
            "n": len(subset),
            "depth": depth,
            "feature": None,
            "gain": 0.0,
            "children": None,
        }
        if (
            len(counts) <= 1
            or (max_depth is not None and depth >= max_depth)
            or not available
            or len(subset) < 2 * min_leaf
        ):
            return node

        candidates = []
        for feature in available:
            gain, groups = split_score(subset, feature)
            sizes = [len(group) for group in groups.values()]
            if len(groups) > 1 and min(sizes) >= min_leaf and gain > min_gain:
                candidates.append((gain, feature, groups))
        if not candidates:
            return node

        candidates.sort(key=lambda item: -item[0])
        gain, feature, groups = candidates[0]
        remaining = [key for key in available if key != feature]
        node.update(
            feature=feature,
            gain=gain,
            children={
                value: grow(group, remaining, depth + 1)
                for value, group in groups.items()
            },
        )
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    path = []
    while node["children"]:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(str(value)) if value is not None else None
        path.append(
            {
                "feature": feature,
                "value": value,
                "fallback": child is None,
                "node": node,
            }
        )
        if child is None:
            break
        node = child
    return {
        "label": node["label"],
        "path": path,
        "node": node,
        "n": node["n"],
        "counts": node["counts"],
        "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(tree, conditions=()):
    if not tree["children"]:
        return [
            {
                "conditions": conditions,
                "label": tree["label"],
                "n": tree["n"],
                "confidence": tree["counts"][tree["label"]] / tree["n"],
                "leaf": tree,
            }
        ]
    out = []
    for value, child in tree["children"].items():
        out.extend(rules(child, conditions + ((tree["feature"], value),)))
    return out


def tree_size(node):
    if not node["children"]:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }


def evaluate(rows, labels, classifier):
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for row in rows:
        predicted = classifier(row["x"])
        matrix[index[row["label"]]][index[predicted]] += 1
    correct = sum(matrix[i][i] for i in range(len(labels)))

    per_class = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(row[i] for r, row in enumerate(matrix) if r != i)
        fn = sum(value for c, value in enumerate(matrix[i]) if c != i)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {"label": label, "tp": tp, "fp": fp, "fn": fn, "f1": f1}
        )
    return {
        "accuracy": correct / len(rows),
        "matrix": matrix,
        "macro_f1": sum(item["f1"] for item in per_class) / len(labels),
        "per_class": per_class,
    }
