"""贝叶斯网络：估计 CPT + 通用离散变量消元。

结构：Disease（5 值）→ 16 个二值证据节点。
CPT 用元组作键，键的顺序与变量顺序一致：先父节点，再当前节点。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import reduce
from itertools import product


def estimate_network(rows, features, labels, alpha: float = 1.0):
    """只用训练集估计先验与 16 张条件概率表。"""
    if not rows or alpha <= 0:
        raise ValueError("需要非空训练集和正的平滑系数")

    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature)
        for row in rows
        for feature in features
        if row["x"][feature] == 1
    )

    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {
        "Disease": {
            "parents": (),
            "domain": tuple(labels),
            "cpt": prior,
        }
    }
    for feature in features:
        cpt = {}
        for label in labels:
            p_yes = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 1] = p_yes
            cpt[label, 0] = 1 - p_yes
        network[feature] = {
            "parents": ("Disease",),
            "domain": (0, 1),
            "cpt": cpt,
        }
    return network


def restrict(scope, table, evidence):
    """固定证据列，只保留与证据一致的行。"""
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    """连接共享变量取值一致的行，并把权重相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    shared = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for values_a, p_a in table_a.items():
        for values_b, p_b in table_b.items():
            if all(values_a[i] == values_b[j] for i, j in shared):
                table[values_a + tuple(values_b[i] for i in extra)] = p_a * p_b
    return scope, table


def sum_out(factor, variable):
    """对某个隐藏变量求和，把它从因子作用域中消去。"""
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, p in table.items():
        result[values[:index] + values[index + 1 :]] += p
    return scope[:index] + scope[index + 1 :], dict(result)


def infer(network, query, evidence: dict | None = None, order=None):
    """返回 (后验列表, 归一化常数, 消元轨迹)。未知证据直接省略。"""
    evidence = evidence or {}
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")

    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序必须恰好包含全部隐藏变量")

    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]
    trace = []
    for variable in order:
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        trace.append(
            {
                "variable": variable,
                "input_scopes": [factor[0] for factor in bucket],
                "product_rows": len(product[1]),
                "result_scope": scope,
                "result_rows": len(table),
            }
        )
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为 0，后验无定义")
    posterior = [
        (value, final.get((value,), 0.0) / normalizer)
        for value in network[query]["domain"]
    ]
    posterior.sort(key=lambda item: -item[1])
    return posterior, normalizer, trace


def enumerate_posterior(network, query, evidence: dict | None = None):
    """独立枚举 oracle：枚举所有完整赋值，用于校验变量消元。"""
    evidence = evidence or {}
    variables = [key for key in network if key != query]
    totals = defaultdict(float)
    normalizer = 0.0

    for query_value in network[query]["domain"]:
        for assignment in product(*(network[key]["domain"] for key in variables)):
            full = dict(zip(variables, assignment))
            full.update(evidence)
            if any(full[key] != value for key, value in evidence.items()):
                continue
            full[query] = query_value
            joint = 1.0
            for key, node in network.items():
                parent_values = tuple(full[parent] for parent in node["parents"])
                joint *= node["cpt"][parent_values + (full[key],)]
            if joint <= 0:
                continue
            totals[query_value] += joint
            normalizer += joint

    if normalizer <= 0:
        raise ValueError("证据联合概率为 0，后验无定义")
    return sorted(
        ((value, totals[value] / normalizer) for value in network[query]["domain"]),
        key=lambda item: -item[1],
    )
