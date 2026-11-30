"""第 11 章的可验证任务集。

为什么要单独一个模块：强化学习的前提是**奖励能程序化算出来**。
本模块把"题目生成"和"答案判定"放在一起，保证两件事：
  1. 每道题的标准答案由代码算出，不依赖任何标注；
  2. 奖励函数 reward(prompt, completion) 与生成过程完全解耦，
     因此同一套奖励既能用于 GRPO 训练，也能用于评估、也能用于 DPO 造偏好对。

设计约束（第 11 章正文会反复用到）：
  - 奖励必须**连续可分级**。只有 0/1 的奖励在组内常常全 0，
    组相对优势就恒为 0 → 没有梯度。见 11.4。
  - 题目难度必须**可调**。难度决定组内奖励的方差，
    而方差就是 GRPO 的梯度来源。见 11.4 §四。
"""
import random, re

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def rand_seq(n, rng):
    return "".join(rng.choice("ATCG") for _ in range(n))


# ---------------------------------------------------------------- 五个任务
# 每个任务给出：题干模板、标准答案（由代码算）、把模型输出解析成答案、打分
def t_gc(seq):
    return round(100 * sum(c in "GC" for c in seq) / len(seq))


def t_count(seq, motif="ATG"):
    return sum(1 for i in range(len(seq) - len(motif) + 1) if seq[i:i + len(motif)] == motif)


def t_len(seq):
    return len(seq)


def t_rc(seq):
    return "".join(COMP[c] for c in reversed(seq))


def t_first(seq, motif="ATG"):
    i = seq.find(motif)
    return i + 1 if i >= 0 else 0          # 1-based；找不到记 0


TASKS = {
    "gc":    dict(q="这段 DNA 的 GC 含量是百分之几？只回答一个整数。\n{seq}",
                  ans=t_gc, kind="int"),
    "count": dict(q="这段 DNA 里出现了几次 ATG？只回答一个整数。\n{seq}",
                  ans=t_count, kind="int"),
    "len":   dict(q="这段 DNA 有多少个碱基？只回答一个整数。\n{seq}",
                  ans=t_len, kind="int"),
    "first": dict(q="这段 DNA 里第一个 ATG 出现在第几个碱基（从 1 开始数）？"
                    "没有就回答 0。只回答一个整数。\n{seq}",
                  ans=t_first, kind="int"),
    "rc":    dict(q="写出这段 DNA 的反向互补序列，只输出序列本身。\n{seq}",
                  ans=t_rc, kind="seq"),
}


def make_items(task, n, seq_len, seed=0):
    """生成 n 道题。seq_len 控制难度 —— 这是 11.4 要扫的那个旋钮。

    seq_len 可以是整数，也可以是 (lo, hi) 区间。
    ⚠️ 对 len 任务**必须**用区间 —— 固定长度时标准答案是常数，
    "永远答同一个数"就能拿满分，这个任务也就失去了意义。见 11.1 §2.1。
    """
    rng = random.Random(seed)
    spec = TASKS[task]
    out = []
    for _ in range(n):
        L = rng.randint(*seq_len) if isinstance(seq_len, (tuple, list)) else seq_len
        s = rand_seq(L, rng)
        out.append({"task": task, "seq": s, "prompt": spec["q"].format(seq=s),
                    "answer": spec["ans"](s)})
    return out


# ---------------------------------------------------------------- 常数基线
def best_constant(items, candidates=None, fit_items=None):
    """⭐ 本模块最重要的一个函数：求"永远答同一个数"能拿多少分。

    第 7 章的纪律是"一个数字要能和它的基线比，才算数"。
    在这些任务上，最省力的基线不是随机，而是**常数** ——
    因为答案分布高度集中（60 碱基里出现几次 ATG？多半是 0 或 1）。

    ⚠️ **常数要在独立样本上选，在 items 上评**，否则就是拿答案去挑常数
    （那样得到的是基线的上界，不是一个诚实的基线）。
    fit_items 就是用来选常数的那批题；不传时退化成"在同一批题上选"，
    此时返回的是**上界**，正文里必须说清楚。

    返回 (最佳常数, 严格命中率, 分级奖励均值)。
    ⚠️ 不报这个数就谈模型"学会了"，结论很可能是反的。见 11.1 §四、11.5 §五。
    """
    if TASKS[items[0]["task"]]["kind"] == "seq":
        return None, 0.0, 0.0              # 序列任务没有常数基线
    fit = fit_items if fit_items is not None else items
    if candidates is None:
        candidates = sorted(set(it["answer"] for it in fit))
    # 1) 在 fit 上挑常数
    c_best, rw_best = None, -1.0
    for c in candidates:
        rw = sum(score(it, str(c))[0] for it in fit) / len(fit)
        if rw > rw_best:
            c_best, rw_best = c, rw
    # 2) 在 items 上评它
    ex = sum(1 for it in items if it["answer"] == c_best) / len(items)
    rw = sum(score(it, str(c_best))[0] for it in items) / len(items)
    return c_best, ex, rw


def constant_fit_set(task, seq_len, n=600, seed=99991):
    """给 best_constant 用的独立拟合集：同任务同难度，但题目和测试集不重叠。"""
    return make_items(task, n, seq_len, seed=seed)


# ---------------------------------------------------------------- 解析 + 奖励
def parse_int(text):
    m = re.search(r"-?\d+", text)
    return int(m.group(0)) if m else None


def parse_seq(text):
    m = re.search(r"[ATCGatcg]{4,}", text)
    return m.group(0).upper() if m else None


def reward_int(pred, gold, tol):
    """整数任务：分级奖励。完全正确 1.0，越近越高，解析失败 0。

    ⚠️ 这里刻意**不用** 0/1 奖励。理由见 11.4：
    0/1 奖励在模型几乎全错时组内全 0，优势恒 0，训练一步也走不动。
    """
    if pred is None:
        return 0.0
    err = abs(pred - gold)
    if err == 0:
        return 1.0
    return max(0.0, 0.5 * (1 - err / tol))          # 误差 >= tol 给 0


def reward_seq(pred, gold):
    """序列任务：逐位对齐正确率，长度不对按较短的算并罚长度差。"""
    if pred is None:
        return 0.0
    n = min(len(pred), len(gold))
    hit = sum(a == b for a, b in zip(pred[:n], gold[:n]))
    return (hit / len(gold)) * (n / max(len(pred), len(gold)))


def score(item, completion, tol=None):
    """统一入口：给一条 completion 打分，返回 (reward, parsed)。"""
    kind = TASKS[item["task"]]["kind"]
    if kind == "int":
        pred = parse_int(completion)
        if tol is None:                             # 默认容差：答案量级的 20%，至少 2
            tol = max(2, 0.2 * max(1, abs(item["answer"])))
        return reward_int(pred, item["answer"], tol), pred
    pred = parse_seq(completion)
    return reward_seq(pred, item["answer"]), pred


def exact(item, completion):
    """严格命中（只用于报告，不用于训练奖励）。"""
    _, pred = score(item, completion)
    return pred is not None and pred == item["answer"]
