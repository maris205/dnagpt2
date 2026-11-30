# -*- coding: utf-8 -*-
"""minilabel —— 本课程自带的极简标注层（第 8 章用）

它故意**照抄 Argilla v2 的数据模型**，但不需要任何服务器：

    Settings  = fields + questions + guidelines + min_submitted
    Record    = fields + metadata + suggestions + responses
    Dataset   = Settings + [Record]，可存成一个 JSONL 文件

**保留的设计（这些是标注工具真正值得抄的部分）**

1. ``suggestion``（机器预标注）和 ``response``（人的回答）**分开存**。
   这一条是整个数据模型里最重要的：只有分开存，你才能回答
   "人到底改了多少"、"预标注有没有把人锚定住"。
2. 一条记录可以有**多个** response（来自不同标注者），
   所以可以算标注者一致性（8.4 节）。
3. response 有 ``status``（submitted / draft / discarded），
   记录的完成状态由 ``min_submitted`` 决定 —— 和 Argilla 的
   ``OverlapTaskDistribution(min_submitted=n)`` 语义一致。

**砍掉的部分**：搜索、向量检索、用户权限、工作区、增量同步、Web 服务。
需要这些就用真的 Argilla（8.2 节讲怎么部署）。

典型用法::

    from minilabel import Settings, Field, Question, Record, Suggestion, Dataset

    st = Settings(
        fields=[Field("sequence", "蛋白序列")],
        questions=[Question("has_signal", "label", labels=["yes", "no"])],
        guidelines="见 8.2 节",
        min_submitted=2,
    )
    ds = Dataset("sp-demo", st)
    ds.log([Record(id="P1", fields={"sequence": "MKT..."},
                   suggestions=[Suggestion("has_signal", "yes", 0.9, "rule")])])
    ds.submit("P1", user="alice", answers={"has_signal": "yes"})
    ds.to_jsonl("sp-demo.jsonl")
"""
from __future__ import annotations

import json
import collections
from dataclasses import dataclass, field as _dc_field, asdict
from typing import Any, Dict, List, Optional, Sequence, Callable

__all__ = ["Field", "Question", "Settings", "Suggestion", "Response",
           "Record", "Dataset", "KINDS", "STATUSES"]

KINDS = ("label", "multi_label", "span", "rating", "text")
STATUSES = ("submitted", "draft", "discarded")


# --------------------------------------------------------------- schema
@dataclass
class Field:
    """要给标注者看的一段内容。对应 Argilla 的 ``rg.TextField``。"""
    name: str
    title: Optional[str] = None


@dataclass
class Question:
    """要标注者回答的一个问题。对应 Argilla 的 ``rg.*Question``。

    kind:
      ``label``       单选，对应 ``rg.LabelQuestion``
      ``multi_label`` 多选，对应 ``rg.MultiLabelQuestion``
      ``span``        在某个 field 上划区间，对应 ``rg.SpanQuestion``
      ``rating``      打分，对应 ``rg.RatingQuestion``
      ``text``        自由文本，对应 ``rg.TextQuestion``
    """
    name: str
    kind: str = "label"
    labels: Optional[Sequence[str]] = None
    field: Optional[str] = None            # span 必填：在哪个 field 上划
    title: Optional[str] = None
    description: Optional[str] = None
    required: bool = True
    values: Optional[Sequence[int]] = None  # rating 用

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind 必须是 {KINDS} 之一，收到 {self.kind!r}")
        if self.kind in ("label", "multi_label", "span") and not self.labels:
            raise ValueError(f"{self.kind} 问题必须给 labels")
        if self.kind == "span" and not self.field:
            raise ValueError("span 问题必须指定 field（在哪一段文本上划区间）")
        if self.kind == "rating" and not self.values:
            self.values = [1, 2, 3, 4, 5]

    def validate(self, value) -> None:
        """检查一个回答是否合法 —— 这是自制标注脚本最容易漏掉的一步。"""
        if self.kind == "label":
            if value not in self.labels:
                raise ValueError(f"{self.name}: {value!r} 不在 {list(self.labels)} 里")
        elif self.kind == "multi_label":
            bad = [v for v in value if v not in self.labels]
            if bad:
                raise ValueError(f"{self.name}: {bad} 不在标签集里")
        elif self.kind == "span":
            for sp in value:
                if sp.get("label") not in self.labels:
                    raise ValueError(f"{self.name}: 区间标签 {sp.get('label')!r} 非法")
                if not (0 <= sp["start"] < sp["end"]):
                    raise ValueError(f"{self.name}: 非法区间 {sp}")
        elif self.kind == "rating":
            if value not in self.values:
                raise ValueError(f"{self.name}: {value!r} 不在 {list(self.values)} 里")


@dataclass
class Settings:
    fields: List[Field]
    questions: List[Question]
    guidelines: str = ""
    min_submitted: int = 1
    """一条记录需要几份 submitted 回答才算 completed。

    对应 Argilla 的 ``rg.Settings(distribution=rg.TaskDistribution(min_submitted=n))``。
    想算标注者一致性就必须 > 1，而且**不能超过标注者人数**。
    """

    def question(self, name: str) -> Question:
        for q in self.questions:
            if q.name == name:
                return q
        raise KeyError(name)


# --------------------------------------------------------------- records
@dataclass
class Suggestion:
    """机器给的预标注。**不是**人的回答。"""
    question_name: str
    value: Any
    score: Optional[float] = None
    agent: Optional[str] = None


@dataclass
class Response:
    """一个标注者对一个问题的回答。"""
    question_name: str
    value: Any
    user: str
    status: str = "submitted"

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status 必须是 {STATUSES} 之一")


@dataclass
class Record:
    id: str
    fields: Dict[str, Any]
    metadata: Dict[str, Any] = _dc_field(default_factory=dict)
    suggestions: List[Suggestion] = _dc_field(default_factory=list)
    responses: List[Response] = _dc_field(default_factory=list)

    def suggestion(self, question_name: str) -> Optional[Suggestion]:
        for s in self.suggestions:
            if s.question_name == question_name:
                return s
        return None

    def responses_for(self, question_name: str, status="submitted") -> List[Response]:
        return [r for r in self.responses
                if r.question_name == question_name
                and (status is None or r.status == status)]

    def users(self, status="submitted") -> List[str]:
        return sorted({r.user for r in self.responses
                       if status is None or r.status == status})


# --------------------------------------------------------------- dataset
class Dataset:
    def __init__(self, name: str, settings: Settings,
                 records: Optional[List[Record]] = None):
        self.name = name
        self.settings = settings
        self.records: List[Record] = list(records or [])
        self._by_id = {r.id: r for r in self.records}

    # ---- 增删查
    def log(self, records: Sequence[Record]) -> "Dataset":
        for r in records:
            if r.id in self._by_id:          # 同 id 覆盖，和 Argilla 的 upsert 一致
                self.records[self.records.index(self._by_id[r.id])] = r
            else:
                self.records.append(r)
            self._by_id[r.id] = r
        return self

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        return self._by_id[key] if isinstance(key, str) else self.records[key]

    # ---- 状态
    def status(self, record: Record) -> str:
        """pending / completed —— 由 min_submitted 决定（和 Argilla 同义）。

        简化：这里数的是"至少回答过一个问题的不同标注者人数"。
        真的 Argilla 以**整条记录的 response** 为单位计数
        （一个标注者一次回答完所有问题）。
        """
        n = len({r.user for r in record.responses if r.status == "submitted"})
        return "completed" if n >= self.settings.min_submitted else "pending"

    def progress(self) -> Dict[str, int]:
        c = collections.Counter(self.status(r) for r in self.records)
        return {"total": len(self.records),
                "completed": c["completed"], "pending": c["pending"]}

    def filter(self, status: Optional[str] = None) -> List[Record]:
        if status is None:
            return list(self.records)
        return [r for r in self.records if self.status(r) == status]

    # ---- 标注
    def submit(self, record_id: str, user: str, answers: Dict[str, Any],
               status: str = "submitted") -> Record:
        rec = self._by_id[record_id]
        for qname, val in answers.items():
            q = self.settings.question(qname)
            if status == "submitted":
                q.validate(val)              # 只在真正提交时校验
            rec.responses = [r for r in rec.responses
                             if not (r.user == user and r.question_name == qname)]
            rec.responses.append(Response(qname, val, user, status))
        return rec

    def annotate_with(self, fn: Callable[[Record], Dict[str, Any]], user: str,
                      limit: Optional[int] = None,
                      hide_suggestions: float = 0.0, seed: int = 0) -> int:
        """用一个函数当"标注者"——本课程用它模拟两个机器标注者。

        hide_suggestions: 随机对这个比例的记录**不给**预标注（见 8.2 §五，
        用来量锚定效应）。被隐藏的记录会在 metadata 里打上 ``_no_suggestion``。
        """
        import random as _r
        rng = _r.Random(seed)
        n = 0
        for rec in self.records[:limit]:
            hidden = rng.random() < hide_suggestions
            rec.metadata["_no_suggestion"] = bool(hidden)
            view = rec
            if hidden:                       # 复制一份、抹掉 suggestion 再给标注者
                view = Record(rec.id, dict(rec.fields), dict(rec.metadata), [], [])
            ans = fn(view)
            if ans:
                self.submit(rec.id, user, ans)
                n += 1
        return n

    # ---- 汇总
    def responses_table(self, question_name: str) -> Dict[str, Dict[str, Any]]:
        """{record_id: {user: value}}，只取 submitted。"""
        out = {}
        for rec in self.records:
            rs = rec.responses_for(question_name)
            if rs:
                out[rec.id] = {r.user: r.value for r in rs}
        return out

    def aggregate(self, question_name: str, how: str = "majority"):
        """把多人回答合成一个标签。

        majority: 多数投票，平票返回 None
        strict:   全体一致才要，否则 None（"丢掉分歧样本"）
        soft:     返回 {标签: 比例}，用于软标签训练
        """
        out = {}
        for rid, per_user in self.responses_table(question_name).items():
            vals = list(per_user.values())
            cnt = collections.Counter(map(_hashable, vals))
            if how == "soft":
                tot = sum(cnt.values())
                out[rid] = {k: v / tot for k, v in cnt.items()}
            elif how == "strict":
                out[rid] = list(cnt)[0] if len(cnt) == 1 else None
            elif how == "majority":
                top = cnt.most_common()
                out[rid] = None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]
            else:
                raise ValueError(how)
        return out

    # ---- 持久化（一个 JSONL：第一行是 settings，其余每行一条 record）
    def to_jsonl(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"_settings": asdict(self.settings),
                                "_name": self.name}, ensure_ascii=False) + "\n")
            for r in self.records:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        return path

    @classmethod
    def from_jsonl(cls, path: str) -> "Dataset":
        with open(path, encoding="utf-8") as f:
            head = json.loads(f.readline())
            st = head["_settings"]
            settings = Settings(
                fields=[Field(**d) for d in st["fields"]],
                questions=[Question(**d) for d in st["questions"]],
                guidelines=st.get("guidelines", ""),
                min_submitted=st.get("min_submitted", 1))
            recs = []
            for line in f:
                d = json.loads(line)
                recs.append(Record(
                    id=d["id"], fields=d["fields"], metadata=d.get("metadata", {}),
                    suggestions=[Suggestion(**s) for s in d.get("suggestions", [])],
                    responses=[Response(**r) for r in d.get("responses", [])]))
        return cls(head["_name"], settings, recs)

    def to_training_rows(self, question_name: str, how: str = "majority"):
        """导出成训练用的 (fields, label) 列表 —— 跳过 None（平票/有分歧）。"""
        agg = self.aggregate(question_name, how)
        rows = []
        for rec in self.records:
            v = agg.get(rec.id)
            if v is None:
                continue
            rows.append({**rec.fields, "label": v, "id": rec.id})
        return rows

    # ---- 可选的 ipywidgets 界面（给真人用）
    def annotate_ui(self, user: str, limit: int = 20):
        try:
            import ipywidgets as W
            from IPython.display import display
        except ImportError:                 # pragma: no cover
            print("没装 ipywidgets，用 ds.submit(...) 手动提交，或 pip install ipywidgets")
            return
        todo = [r for r in self.filter("pending")][:limit]
        if not todo:
            print("没有待标注的记录（都 completed 了）")
            return
        state = {"i": 0}
        out = W.Output()
        q = self.settings.questions[0]
        choices = W.ToggleButtons(options=list(q.labels or []), description=q.name)
        info = W.HTML()
        bar = W.IntProgress(min=0, max=len(todo), description="进度")

        def render():
            rec = todo[state["i"]]
            sug = rec.suggestion(q.name)
            seq = str(list(rec.fields.values())[0])
            info.value = (f"<b>{state['i']+1}/{len(todo)}</b> &nbsp; id={rec.id}<br>"
                          f"<code style='word-break:break-all'>{seq[:200]}</code><br>"
                          + (f"预标注: <b>{sug.value}</b> (score={sug.score}, "
                             f"agent={sug.agent})" if sug else "（无预标注）"))
            if sug and sug.value in (q.labels or []):
                choices.value = sug.value
            bar.value = state["i"]

        def go(_=None, status="submitted"):
            rec = todo[state["i"]]
            self.submit(rec.id, user, {q.name: choices.value}, status=status)
            state["i"] += 1
            if state["i"] >= len(todo):
                with out:
                    print("标完了：", self.progress())
                bar.value = len(todo)
                return
            render()

        b_ok = W.Button(description="提交 (submit)", button_style="success")
        b_dr = W.Button(description="存草稿 (draft)")
        b_no = W.Button(description="丢弃 (discard)", button_style="warning")
        b_ok.on_click(lambda _: go(status="submitted"))
        b_dr.on_click(lambda _: go(status="draft"))
        b_no.on_click(lambda _: go(status="discarded"))
        render()
        display(W.VBox([W.HTML(f"<b>标注指南</b><br>{self.settings.guidelines}"),
                        info, choices, W.HBox([b_ok, b_dr, b_no]), bar, out]))


def _hashable(v):
    if isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _hashable(x)) for k, x in v.items()))
    return v
