# -*- coding: utf-8 -*-
"""第 9 章 轻量版内容。每节四块：概念 / 思路 / 跑一下 / 想深入。"""
import svgkit as k

SECTIONS = [
dict(num="9.1", title="分类微调 vs 指令微调", nb="9.1-cls-vs-sft.ipynb",
 hook="一句话：<b>换范式之前先算账</b> —— 参数 82.5 倍 × token 3.0 倍 ≈ 250 倍计算。",
 concept=dict(
  text="<p>结构上的差别只有一处：<b>分类微调在模型顶上加一个头</b>（输出 2 个数），"
       "<b>指令微调让模型用词表生成答案</b>（输出一段文本）。</p>"
       "<p>后者更通用（一个模型做多任务），但贵得多，而且答案要解析。</p>",
  fig=k.compare(("分类微调", ["加一个头", "输出 2 个数", "不用解析"]),
                ("指令微调", ["用词表生成", "输出文本", "要解析，可能失败"])),
  cap="一处结构差别，带来全部成本差别"),
 idea=dict(
  text="<p>这一节最实用的是<b>那笔账只要十分钟就能算</b>：</p>"
       "<p><b>参数 82.5 倍 × token 3.0 倍 ≈ 250 倍计算量。</b>"
       "这个数算出来之后，「该不该上大模型」就不是一个感觉问题了。</p>"
       "<p>再加两个基线数：<b>零样本 MCC −0.0768</b>（199/200 都答 yes，比瞎猜还差）、"
       "<b>base 模型解析失败率 100%</b>（它根本不按格式回答）。"
       "<b>「大模型零样本就能做」这句话在专业任务上经常是不成立的。</b></p>",
  fig=k.bars([("专用小模型", 1, "hi"), ("大模型指令微调", 250, "bad")], unit=" × 计算"),
  cap="250 倍 —— 换来的提升得配得上这个数"),
 run="print(p_big/p_small, tok_big/tok_small, (p_big/p_small)*(tok_big/tok_small))",
 runnote="三个数，十分钟。决定要不要换范式，先看它。"),

dict(num="9.2", title="对话模板", nb="9.2-chat-template.ipynb",
 hook="一句话：<b>「有模板」≠「会对话」</b>，而模板出错的方式全都很安静。",
 concept=dict(
  text="<p><code>apply_chat_template</code> 把 "
       "<code>[{'role':'user','content':...}]</code> 渲染成模型期望的那串特殊标记。"
       "每个模型的模板不一样，<b>渲染错了模型就不认</b>。</p>",
  fig=k.flow([("messages", "role + content"), ("模板渲染", "特殊标记"), ("模型", "认得的格式")],
             labels=["apply", ""], kinds=["n", "hi", "ok"]),
  cap="模板是约定，不是功能"),
 idea=dict(
  text="<p>三个坑，全都不报错：</p>"
       "<p>① <b>base 模型也有模板，但它不会对话</b> —— base 和 Instruct 的模板"
       "有时只差一句默认 system。<b>有模板只说明文件里写了模板。</b><br>"
       "② <b>base 的 eos 和模板不一致 → <code>generate</code> 不停</b>，"
       "而修这个的同步动作发生在 <code>train()</code> 里（所以不训练就看不到）。<br>"
       "③ 模板缺 <code>{% generation %}</code> 时，"
       "<code>return_assistant_tokens_mask</code> <b>静默返回全 0 掩码</b> —— "
       "<b>loss mask 等于没加</b>，而下一节会告诉你这意味着什么。</p>",
  fig=k.compare(("以为", ["有模板 ⇒ 会对话", "掩码返回了 ⇒ 生效了"]),
                ("实际", ["base 有模板但不会对话", "全 0 掩码，等于没 mask"])),
  cap="第三条最贵：它让下一节的优化彻底失效"),
 run="print(tok.apply_chat_template(msgs, tokenize=False))   # 先把渲染结果打出来看",
 runnote="训练前肉眼看一遍渲染后的字符串。90% 的模板问题在这一步暴露。"),

dict(num="9.3", title="用 SFTTrainer 微调", nb="9.3-sft-trainer.ipynb",
 hook="一句话：<b>output 只占 token 的 1.37%</b>，所以 loss mask 不是优化，是必须。",
 concept=dict(
  text="<p><code>SFTTrainer</code> 吃 <code>prompt</code> / <code>completion</code> 两列，"
       "自动拼接、渲染模板、做 padding。</p>"
       "<p><b>loss mask</b> 指的是：只在答案（completion）那段位置上算 loss，"
       "提示词那段不算。</p>",
  fig=k.bars([("prompt（输入）", 98.6, "bad"), ("output（答案）", 1.4, "hi")], unit=" % token"),
  cap="不做 mask，98.6% 的梯度在训「复述输入」"),
 idea=dict(
  text="<p>这就是本节最硬的一条：<b><code>output</code> 只占 token 的 1.37%</b>，"
       "所以「只对答案算 loss」<b>不是优化而是必须</b> —— "
       "<b>HF 第 11 章完全没提这件事。</b></p>"
       "<p>还有一个很容易中的误读：<b>两种掩码下的 loss 数值不可比。</b>"
       "不 mask 的 loss 看起来更低，<b>那是因为「复述刚看过的输入」本来就容易</b>，"
       "不是因为训得更好。</p>"
       "<p>所以判断 mask 有没有用，<b>只能看下游指标，不能看 loss</b>。</p>",
  fig=k.compare(("不 mask", ["loss 更低", "但在训复述输入"]),
                ("mask", ["loss 更高", "下游更好"])),
  cap="loss 高的那个才是对的 —— 两个数不可比"),
 run="print((labels != -100).float().mean())   # 真正参与 loss 的 token 占比",
 runnote="这个数接近 1，说明 mask 没生效（见第 9.2 节第三坑）。"),

dict(num="9.4", title="LoRA 原理与实战", nb="9.4-lora.ipynb",
 hook="一句话：<b>「LoRA 省显存不省算力」要改成「显存不够时，显存就是算力」</b>。",
 concept=dict(
  text="<p>LoRA 不改原权重，而是在旁边加一对小矩阵：<b>W + (α/r)·BA</b>。"
       "只训 B 和 A，参数量降到千分之几。</p>"
       "<p>训完可以 <code>merge_and_unload</code> 合并回去，推理时没有额外开销。</p>",
  fig=k.flow([("冻结的 W", "不动"), ("+ (α/r)·BA", "只训这个"), ("合并", "推理无开销")],
             labels=["旁路", "merge"], kinds=["mut", "hi", "ok"]),
  cap="旁路低秩更新"),
 idea=dict(
  text="<p>常见说法是「LoRA 省显存不省算力」。本机实测把这句话修正了："
       "<b>全量 99.9 秒/step vs LoRA 5.4 秒/step —— 18.6 倍</b>，"
       "而<b>这 18.6 倍全部来自换页</b>（显存不够，系统在和磁盘倒腾）。</p>"
       "<p>所以准确说法是：<b>显存不够时，显存就是算力。</b></p>"
       "<p>两条纪律：<b>合并必须三重验证</b>（logits / 生成 / 下游指标）—— "
       "因为合并是加法，<b>永远不报错</b>；<b>先验证底座再选微调方式</b> —— "
       "LoRA 冻住底座，<b>底座的全部缺陷都被继承下来</b>（第 7.17 节那个坍缩的骨干就是例子）。</p>",
  fig=k.bars([("全量微调", 99.9, "bad"), ("LoRA", 5.4, "hi")], unit=" 秒/step"),
  cap="18.6 倍，全部来自换页 —— 换台大显存的机器这个差距会小很多"),
 run="merged = model.merge_and_unload()\nassert torch.allclose(merged(x).logits, model(x).logits, atol=1e-4)",
 runnote="合并是加法，永远不报错。这一行断言是唯一的防线。"),

dict(num="9.5", title="评估", nb="9.5-evaluation.ipynb",
 hook="一句话：<b>答案是固定短选项时，比 logit 不要生成</b> —— 解析失败率恒为 0。",
 concept=dict(
  text="<p>指令模型的评估难点在于<b>答案要从文本里解析出来</b>，"
       "而模型可能不按格式回答。</p>"
       "<p>解法有三档：受约束解码、<b>直接比选项的 logit</b>、兜底规则。</p>",
  fig=k.compare(("生成再解析", ["可能失败", "慢", "没有概率"]),
                ("直接比 logit", ["失败率恒为 0", "快", "顺手拿到概率"])),
  cap="选项固定时，右边完全占优"),
 idea=dict(
  text="<p>最容易中的一条：<b>「丢掉解析失败的样本」是默认做法，也是错的。</b></p>"
       "<p>因为<b>解析失败不是随机发生的</b> —— 模型越不确定越容易乱答，"
       "所以被丢掉的恰恰是难样本。丢完之后指标自然好看，"
       "<b>而这和第 8.3 节「不确定性采样采出来的不能当测试集」是同一件事的镜像</b>。</p>"
       "<p>本节还有一张<b>与第 7 章专用小模型的公平对比表</b>，"
       "结论是<b>专用小模型更好</b> —— 课程把它写进正文而不是绕开。"
       "指令微调真正值得的五个场景里（一模多任务、输出解释、开放式任务、标注极少、与人交互），"
       "<b>没有一条是「准确率更高」</b>。</p>",
  fig=k.stack([("解析失败的样本", "恰好是难样本"),
               ("丢掉它们", "指标变好看"),
               ("正确做法", "按错误计入，或改用 logit 比较")],
              note="和第 8.3 节那条是镜像"),
  cap="丢样本是最隐蔽的一种指标美化"),
 run="score = logits[:, [tok('yes').id, tok('no').id]].argmax(-1)   # 不生成",
 runnote="短选项任务上，这一行同时解决了失败率、速度和概率三个问题。"),

dict(num="9.6", title="本章小结", nb="9.6-summary.ipynb",
 hook="一句话：<b>换范式之前先算账，而那笔账只要十分钟</b>。",
 concept=dict(
  text="<p>十条纪律、三个新增的破坏性对照、本课程第三个必修 bug（MPS 批量生成）、"
       "HF 课程三处在 TRL 0.24 上的不兼容，加十道小测验。</p>",
  fig=k.stack([("先算账", "参数 × token ≈ 计算量"),
               ("再验证底座", "LoRA 会继承它的缺陷"),
               ("再谈效果", "和专用小模型公平对比")],
              note="顺序错了就会白花算力"),
  cap="这一章的决策顺序"),
 idea=dict(
  text="<p>第 7 章教「怎么判断一个数字能不能相信」，第 8 章教「数字的来源靠不靠得住」，"
       "第 9 章问的是：<b>换一套范式之后，前两章的纪律还适用吗。</b></p>"
       "<p>答案是<b>全部适用</b>，而且形式几乎一样：基线（零样本 MCC −0.0768）、"
       "阴性对照（删掉 input 还能答 51.41%）、"
       "指标诚实度（别丢解析失败的样本）、泄漏（模板泄漏）。</p>"
       "<p><b>范式会换，这些纪律不换</b> —— 这也是这门课敢说「学的是通用方法」的依据。</p>",
  fig=k.compare(("第 7/8 章的纪律", ["基线", "阴性对照", "泄漏检查", "指标诚实"]),
                ("换成 SFT 之后", ["零样本基线", "删 input 对照", "模板泄漏", "别丢失败样本"])),
  cap="同一套纪律，换了身衣服"),
 run="# 新范式上手第一件事：把这四项各找到对应形式\n# 基线 / 阴性对照 / 泄漏 / 指标诚实",
 runnote="这四项在任何范式上都有对应物。找不到，说明还没想清楚。"),

dict(num="9.7", title="章末习题", nb="9.7-interview-quiz.ipynb",
 hook="10 道面试题 + 2 道动手题。主题：<b>LoRA 的 r 和 alpha 不独立。</b>",
 concept=dict(
  text="<p>动手题一：算出回答在样本里的 token 占比 —— 自己量一遍，"
       "就明白<b>不 mask 等于几乎没在训答案</b>。</p>"
       "<p>动手题二测 LoRA 的 <b>r 和 alpha 的关系</b>，这是面试高频题。</p>",
  fig=k.flow([("改 r", "4 → 64"), ("看 ‖ΔW‖", "更新的幅度"), ("alpha 要不要跟着改", "")],
             labels=["", "⇒"], kinds=["n", "hi", "ok"]),
  cap="一个两行就能做的实验"),
 idea=dict(
  text="<p>实测结果：<b>在 α/r 缩放下，r 从 4 加到 64，<code>‖ΔW‖</code> 从 5.12 掉到 1.28</b>；"
       "而换成 <b>α/√r 缩放，<code>‖ΔW‖</code> 恒定</b>。</p>"
       "<p>结论：<b>r 和 alpha 不独立。</b>你以为只调了「容量」（r），"
       "实际上<b>同时改变了更新的幅度</b> —— 所以扫 r 的时候 alpha 不跟着调，"
       "<b>你扫出来的是两个变量的混合效应</b>，而不是 r 的效应。</p>"
       "<p>这是整门课「受控实验」那条纪律在超参上的版本。</p>",
  fig=k.bars([("r=4", 512, "hi"), ("r=16", 256), ("r=64", 128, "bad")], unit=" ‖ΔW‖×100"),
  cap="α/r 缩放下，调 r 同时在调幅度"),
 run="print(r, (alpha / r) * (B @ A).norm().item())",
 runnote="扫超参前先确认你只动了一个变量 —— LoRA 这里很容易以为只动了一个。"),
]
