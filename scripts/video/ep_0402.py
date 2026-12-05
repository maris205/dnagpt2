#!/usr/bin/env python3
"""样片：4.2 训练自己的分词器。

分镜顺序刻意**和网页那五块一样**（概念 → 思路 → 跑一下 → 提示词）。
把最炸的 CpG 那一段提到前面会更「短视频」，但课程的教学顺序是页面定的，
视频不该偷偷换掉它 —— 所以 CpG 放在「跑一下」，因为那里它是真的印在输出里。

图不在这里重新声明：直接取 lite_content 里那一节的 Fig，`.at(t)` 拿中间帧。
内容只有一处真相，视频和网页永远不会漂移。
"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lite_content.ch04 import SECTIONS                        # noqa: E402

S = [x for x in SECTIONS if x["num"] == "4.2"][0]

EP = dict(num=S["num"], title=S["title"], chapter="第 4 章 · 分词器",
          hook="BPE 就是反复合并最高频的那一对，在 DNA 上你能看清它每一步。",
          brand="从头学习大模型 · 速成版")

CODE = ("tokenizer.pre_tokenizer = None   # DNA 没有空格，这行不能省\n"
        "tokenizer.train(files, trainer)\n"
        "print(tokenizer.model.get_merges()[-5:])")

# ⚠️ 这几行输出是按课程里的结论摆的示意，不是本机跑出来的。
# 上服务器跑过 4.2 之后，用真实输出替换掉 —— manifest.json 里标了 needs_real_output。
OUT = ["[('T','A'), ('A','T'), ('G','A'), ('A','G'), ('C','G')]"]

SHOTS = [
    dict(kind="hook", dur=6.0, chip="这一节讲什么",
         subs=[("BPE 就是反复合并最高频的那一对。在 DNA 上，你能看清它每一步。", 6.0)]),

    # 这张图在网页上是横着的三步链，放进 9:16 只占中间一条 —— 竖屏走 vertical
    dict(kind="fig", dur=26.0, chip="① 概念", fig=S["concept"]["fig"],
         figkw=dict(vertical=True),
         cap=S["concept"]["cap"], anim=(0.04, 0.70),
         subs=[("先从最小的词表开始 —— A、C、G、T，一共四个 token。", 8.0),
               ("然后统计所有相邻字符对的频次，把出现最多的那一对合并成一个新 token。", 9.0),
               ("重复这一步，直到词表够大为止。合并规则按顺序存下来，分词时照着重放一遍。", 9.0)]),

    dict(kind="fig", dur=24.0, chip="② 思路", fig=S["idea"]["fig"],
         cap=S["idea"]["cap"], anim=(0.04, 0.72),
         subs=[("方法上只有一个要你拍板的参数：词表多大。", 5.0),
               ("词表翻倍，压缩比换不来翻倍 —— 生物序列上通常两千到八千就够。", 8.0),
               ("再往上，覆盖率和显存都要跟着付账。", 5.0),
               ("这是个经验值，不是公式 —— 所以它值得你自己跑一次。", 6.0)]),

    dict(kind="code", dur=31.0, chip="③ 跑一下", code=CODE, out=OUT,
         type_dur=7.0, out_at=9.0,
         subs=[("代码里只有一行是必须记住的：pre_tokenizer 必须设成 None。", 7.0),
               ("自然语言分词器默认先按空格切词，而 DNA 没有空格 —— 不设，整条序列会被当成一个巨大的词。", 10.0),
               ("训完先看合并规则的最后几条。", 4.0),
               ("CG 出现在最后 —— 算法只是在数频率，却自己撞上了 CpG 缺失这个生物学现象。", 10.0)]),

    dict(kind="prompt", dur=16.0, chip="④ 提示词", prompt=S["prompt"],
         subs=[("想直接做出来，把这条提示词整段贴给 AI。", 5.0),
               ("注意最后一句：让它在蛋白质序列上再训一份，对比两者的差别 —— 这才是你学会了的证据。", 11.0)]),

    dict(kind="outro", dur=5.0, chip="⑤ 想深入",
         subs=[("公式推导和全部实测数据，在完整版的这一节。", 5.0)]),
]
