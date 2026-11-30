# -*- coding: utf-8 -*-
"""signal_task —— 第 8 章 8.3 / 8.4 两节共用的数据准备

任务：**这条蛋白有没有信号肽（signal peptide）？信号肽到哪里结束？**

数据来自 `RflyUT/biollm-protein-function` 的 `protein_residue.jsonl`
（7.9 节用的同一份）。每条记录带：

* `seq`         氨基酸序列
* `tags`        逐残基标签，`0`=其它 `1`=信号肽 `2`=跨膜段
* `evidence`    `exp`（实验证据）/ `pred`（另一个软件预测）← 8.1 §五
* `feat_types`  `['Signal']` / `['Transmembrane']` / 两者都有

这里只提供**数据 + 规则基线 + 指标**。模型标注者在 8.3 的 notebook 里
当场训练，因为那部分代码本身就是要讲的内容。
"""
from __future__ import annotations

import json
import os
import random
import collections
from typing import Dict, List, Optional, Tuple

__all__ = ["load_rows", "build_items", "kd_rule", "nterm_probe",
           "span_iou", "KD", "first_span"]

# Kyte-Doolittle 疏水性标度（1982）。7.9 节的规则基线用的就是它。
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
      "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
      "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
      "Y": -1.3, "V": 4.2}


def load_rows(path: Optional[str] = None) -> List[dict]:
    """读 protein_residue.jsonl。path 为空时从魔搭下载（会命中缓存）。"""
    if path is None:
        from modelscope import snapshot_download
        d = snapshot_download("RflyUT/biollm-protein-function", repo_type="dataset")
        path = os.path.join(d, "protein_residue.jsonl")
    return [json.loads(l) for l in open(path)]


def first_span(tags: List[int], cls: int) -> Optional[Tuple[int, int]]:
    """第一个值为 cls 的连续区间 [start, end)，没有就返回 None。"""
    start = None
    for i, t in enumerate(tags):
        if t == cls and start is None:
            start = i
        elif t != cls and start is not None:
            return (start, i)
    return (start, len(tags)) if start is not None else None


def build_items(rows: List[dict], n: int = 2000, seed: int = 0,
                max_len: int = 400) -> List[dict]:
    """抽 n 条，整理成标注用的 item。

    ⭐ 注意 `evidence` 被保留了下来 —— 8.1 §五 的纪律：
    **建数据的时候就把来源字段留下，丢了补不回来。**
    """
    rnd = random.Random(seed)
    pool = [r for r in rows if len(r["seq"]) <= max_len]
    rnd.shuffle(pool)
    items = []
    for i, r in enumerate(pool[:n]):
        tags = r["tags"]
        sp = first_span(tags, 1)
        items.append({
            "id": r["acc"],
            "seq": r["seq"],
            "tags": tags,
            "gold_has_signal": "yes" if sp else "no",
            "gold_span": sp,
            "evidence": r["evidence"],
            "feat_types": sorted(set(r["feat_types"])),
            "length": len(r["seq"]),
        })
    return items


# ----------------------------------------------------------------- 规则基线
def kd_rule(seq: str, window: int = 9, thr: float = 1.6,
            scan: int = 40, min_len: int = 12) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Kyte-Doolittle 规则：N 端前 `scan` 个残基里找一段连续疏水区。

    返回 (yes/no, span)。这就是 7.9 节那个"1982 年的规则"的信号肽版本。
    """
    s = seq[:scan]
    if len(s) < window:
        return "no", None
    prof = [sum(KD.get(c, 0.0) for c in s[i:i + window]) / window
            for i in range(len(s) - window + 1)]
    hits = [i for i, v in enumerate(prof) if v >= thr]
    if not hits:
        return "no", None
    # 把相邻的窗口合成一段
    start, prev = hits[0], hits[0]
    best = (start, prev + window)
    for i in hits[1:]:
        if i - prev <= 2:
            prev = i
        else:
            if prev + window - start > best[1] - best[0]:
                best = (start, prev + window)
            start, prev = i, i
    if prev + window - start > best[1] - best[0]:
        best = (start, prev + window)
    if best[1] - best[0] < min_len:
        return "no", None
    return "yes", best


def nterm_probe(train_items: List[dict], n_term: int = 30):
    """第三个标注者：N 端 30 个残基的氨基酸组成 + 逻辑回归。

    便宜、确定性、和上面的规则**用的是不同的信息**
    （组成 vs 疏水性滑窗），所以它们的分歧是有意义的。
    返回一个 `predict(seq) -> "yes"/"no"` 的函数。
    """
    import warnings
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    AA = "ACDEFGHIKLMNPQRSTVWY"

    def feat(seq):
        head = seq[:n_term]
        c = collections.Counter(head)
        L = max(len(head), 1)
        return [c.get(a, 0) / L for a in AA]

    X = np.array([feat(it["seq"]) for it in train_items])
    y = np.array([1 if it["gold_has_signal"] == "yes" else 0 for it in train_items])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=3000).fit(X, y)

    def predict(seq: str) -> str:
        return "yes" if clf.predict([feat(seq)])[0] == 1 else "no"

    predict.clf = clf                      # 方便外面看系数
    return predict


# ----------------------------------------------------------------- 指标
def span_iou(a: Optional[Tuple[int, int]], b: Optional[Tuple[int, int]]) -> float:
    """两个区间的 IoU。都为 None 算 1.0（都说"没有"也是一致）。"""
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union else 1.0
