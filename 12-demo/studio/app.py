
# -*- coding: utf-8 -*-
# 核心启动子预测 —— 魔搭创空间入口文件。
# 《从头学习大模型：以生物序列数据为载体》第 12 章配套。
import os, re

# ⚠️⚠️ 这四行必须在 import transformers **之前**，否则模型会去 HuggingFace 找，
#      在国内直接 401 / 连不上。这是第 6 章起全课程的规矩，而 app.py 不是 notebook、
#      没有那个标准环境 cell，所以**特别容易漏**。12.5 节第 4 小节就是漏了它才发现的。
if os.environ.get("COURSE_HUB", "modelscope") == "modelscope":
    from modelscope import patch_hub
    patch_hub()

import torch, gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = os.environ.get("MODEL_ID", "RflyUT/biollm-promoter-demo")
MAX_BP, MAX_LEN, VALID = 300, 128, set("ACGTN")

# ---- 差别 3：模型在模块顶层加载一次，不在请求函数里
torch.set_num_threads(int(os.environ.get("N_THREADS", "2")))   # 免费实例 2 vCPU
tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
clf = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, trust_remote_code=True).eval()
ID2LABEL = clf.config.id2label
MAJORITY = os.environ.get("MAJORITY_LABEL", "promoter")        # 12.7 节：基线
BASE_RATE = float(os.environ.get("BASE_RATE", "0.5"))


def clean_and_validate(raw):
    # 12.2 节的校验层：可清洗的清洗并告知，不可接受的拒绝，超长的截断并报告。
    notes, s = [], raw or ""
    if s.lstrip().startswith(">"):
        s = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(">"))
        notes.append("已忽略 FASTA 头部行")
    s2 = re.sub(r"\s+", "", s)
    if s2 != s:
        notes.append("已删除空格和换行")
    s = s2
    if s != s.upper():
        notes.append("已统一为大写")
    s = s.upper()
    if "U" in s and "T" not in s:
        s = s.replace("U", "T")
        notes.append("检测到 RNA（U），已按 U→T 转成 DNA")
    if not s:
        return None, ["输入为空，请粘贴一条 DNA 序列"]
    illegal = sorted(set(s) - VALID)
    if illegal:
        frac = sum(c not in VALID for c in s) / len(s)
        hint = ("这看起来像蛋白质序列（氨基酸单字母码），本工具只接受 DNA"
                if frac > 0.3 and set(s) & set("EFILPQZ")
                else "含有非 A/C/G/T/N 字符：" + "".join(illegal[:10]))
        return None, ["❌ 无法处理：" + hint]
    if len(s) < 20:
        return None, ["❌ 序列太短（%d bp），至少需要 20 bp" % len(s)]
    if len(s) > MAX_BP:
        notes.append("⚠️ 输入 %d bp，只分析前 %d bp（模型的训练长度）" % (len(s), MAX_BP))
        s = s[:MAX_BP]
    if len(set(s)) <= 2:
        notes.append("⚠️ 序列只含 %d 种碱基，属于低复杂度区域，结果不可靠" % len(set(s)))
    n_frac = s.count("N") / len(s)
    if n_frac > 0.1:
        notes.append("⚠️ %.0f%% 的位置是 N（未定碱基），结果不可靠" % (100 * n_frac))
    return s, notes


@torch.no_grad()
def predict(raw):
    seq, notes = clean_and_validate(raw)
    if seq is None:
        return {}, "\n".join(notes), ""
    b = tok(seq, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    p = clf(**b).logits.softmax(-1)[0]
    scores = {ID2LABEL[i]: float(p[i]) for i in range(len(p))}
    notes.insert(0, "✅ 已分析 %d bp" % len(seq))
    # 12.7 节的纪律：界面上必须有基线
    top = max(scores, key=scores.get)
    baseline = ("对照基线：永远答 “%s” 的准确率是 %.3f。\n本条预测 %s（%.3f）%s"
                % (MAJORITY, BASE_RATE, top, max(scores.values()),
                   "，和基线答案一致 —— 这一条本身不构成模型有用的证据"
                   if top == MAJORITY else ""))
    return scores, "\n".join(notes), baseline


EXAMPLES = [
    ["CGGAAGTGACGTCACGTGACCGCATTAGCCTGATCGGTACGATCGGATCCGATTACGGATCGGCATTAGCCGGATCGATCGGCATTAGGCTAGCTAGGCTA"],
    ["atgcgtacgtagctagctagcatcgatcgatcgtagctagctagcatcgatcgatcgtagctagctagcatcgatcg"],
    [">chr1:1000-1100\nCGGAAGTGACGTCACGTGACCGCATTAGCC\nTGATCGGTACGATCGGATCCGATTACGGAT"],
    ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"],
]

# ---- 跨版本垫片：4.x 叫 allow_flagging，5.x 起叫 flagging_mode
_FLAG = ({"flagging_mode": "never"} if int(gr.__version__.split(".")[0]) >= 5
         else {"allow_flagging": "never"})

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="DNA 序列",
                      placeholder="A/C/G/T/N，20–300 bp；FASTA 头和换行会自动清理",
                      info="超过 300 bp 的部分不会被读取，界面会明确告知"),
    outputs=[gr.Label(num_top_classes=2, label="预测"),
             gr.Textbox(label="输入是怎么被处理的", lines=3),
             gr.Textbox(label="和基线比", lines=3)],
    title="核心启动子预测",
    description=("输入一条人类基因组 DNA 序列，判断它是否为核心启动子区域。"
                 "免费 CPU 实例（2 vCPU），实例休眠后第一次访问需要等冷启动。"),
    examples=EXAMPLES,
    cache_examples=False,     # 见 12.6 节：缓存会把冷启动变长
    **_FLAG,
)

# ---- 差别 4：2 vCPU 上并发额度就是 2；队列设上限，满了快速失败
demo.queue(max_size=20, default_concurrency_limit=2)

if __name__ == "__main__":
    # ---- 差别 1、2：阻塞运行 + 监听 0.0.0.0
    demo.launch(server_name="0.0.0.0",
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
