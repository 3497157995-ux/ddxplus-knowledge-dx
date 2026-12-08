"""读取课程 DDXPlus 子集，并把位掩码拆成可读特征。

原始一行：[年龄, 性别编码, 疾病索引, 证据位掩码]
- 位掩码第 j 位对应 features[j]；
- 性别沿用课程约定：0 = 女，1 = 男；
- 疾病索引对应 diseases 数组。

只解析 JSON，不执行数据文件里的脚本。
"""
from __future__ import annotations

import json
from pathlib import Path

AGE_GROUPS = ("未成年", "18–39", "40–64", "65+")


def age_group(age: int) -> str:
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


def load_dataset(path: Path | None = None):
    """返回 train, test, features, labels。

    每个病例是 {"id", "age", "sex", "x", "label"}，
    其中 x 同时包含 16 个二元证据和 age / sex 两个离散特征。
    """
    if path is None:
        path = Path(__file__).resolve().parents[1] / "data" / "ddxplus.js"
    source = Path(path).read_text(encoding="utf-8")
    _, marker, payload = source.partition("window.DDXPLUS =")
    if not marker:
        raise ValueError("未找到 window.DDXPLUS 数据")
    raw = json.loads(payload.strip().removesuffix(";"))

    feature_items = [(item["k"], item["n"]) for item in raw["features"]]
    label_items = [(item["k"], item["n"]) for item in raw["diseases"]]
    features = dict(feature_items)
    labels = dict(label_items)
    label_keys = [key for key, _ in label_items]

    def decode(split: str):
        rows = []
        for index, (age, sex_code, label_index, mask) in enumerate(raw[split]):
            x = {key: (mask >> bit) & 1 for bit, (key, _) in enumerate(feature_items)}
            x["age"] = age_group(age)
            x["sex"] = "男" if sex_code else "女"
            rows.append(
                {
                    "id": f"{split}-{index}",
                    "age": age,
                    "sex": x["sex"],
                    "x": x,
                    "label": label_keys[label_index],
                }
            )
        return rows

    return decode("train"), decode("test"), features, labels
