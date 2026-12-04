# -*- coding: utf-8 -*-
"""第 5 章 轻量版内容。每节四块：概念 / 思路 / 跑一下 / 想深入。"""
import svgkit as k

SECTIONS = [
dict(num="5.1", title="数据预处理", nb="5.1-preprocessing.ipynb",
 hook="一句话：<b>把序列变成模型能吃的张量</b>，三个必踩的坑都不报错。",
 concept=dict(
  text="<p>预处理就四步：<b>加载 → 分词 → padding → 转张量</b>。"
       "padding 有两种：静态（全部补到最大长度）和<b>动态</b>（每个 batch 内补到本 batch 最长）。</p>",
  fig=k.flow([("原始数据", "csv / 文本"), ("分词", "input_ids"), ("动态 padding", "按 batch"), ("张量", "喂进模型")],
             labels=["tokenize", "collator", ""], kinds=["n", "n", "hi", "ok"]),
  cap="四步，动态 padding 在 collator 里做"),
 idea=dict(
  text="<p>本节有个很好的「<b>优化值不值得做，要看你的数据</b>」的例子："
       "<b>动态 padding 的收益完全取决于长度分布</b>。课程的启动子数据是定长的，"
       "<b>几乎省不到</b>；本节特意换了一份真实蛋白质数据（长度 50~3000），"
       "才量出 <b>2/3 以上</b>的节省。</p>"
       "<p>三个必踩的坑，<b>全都不报错或报错不指向原因</b>："
       "<code>label</code> 没改名成 <code>labels</code>（Trainer 找不到标签）、"
       "字符串字段没删（转张量时报错）、<b><code>label</code> 是 float</b>"
       "（模型当成回归任务，损失算错）。</p>"
       "<p>还有个隐性副作用：<b>定长数据集对「忘带 attention_mask」免疫</b> —— "
       "那个 bug 会一直潜伏到有人换成变长数据。</p>",
  fig=k.bars([("定长数据（本课程）", 3, "bad"), ("变长蛋白质数据", 67, "hi")], unit=" % 节省"),
  cap="同一个优化，两份数据，收益差 20 倍"),
 run="print(ds.column_names, ds[0]['labels'], type(ds[0]['labels']))",
 runnote="三件事一次查完：列名对不对、标签叫 labels 没、是不是 int。",
 prompt="帮我把一份生物序列分类数据预处理成能直接喂进 Trainer 的形式。\n处理完逐项确认三件事：列名对不对、标签列是不是叫 labels、标签是不是 int。\n这三个坑都不报错，所以请显式断言，不要只说「处理好了」。",
 promptnote="标签列名写错，Trainer 不会报错，它只会算出一个没有意义的 loss。"),

dict(num="5.2", title="用 Trainer 微调", nb="5.2-trainer-api.ipynb",
 hook="一句话：<b>微调 DNABERT-2 约 90%，从零训练最好 83.6%</b> —— 迁移学习值多少，量出来了。",
 concept=dict(
  text="<p><code>Trainer</code> 把训练循环、评估、保存、分布式全包了。你只要给三样："
       "<b>模型、<code>TrainingArguments</code>、数据集</b>，再给一个算指标的函数。</p>"
       "<p>生物任务的主指标通常用 <b>MCC</b>（马修斯相关系数）而不是准确率 —— 它对类别不平衡稳健。</p>",
  fig=k.bars([("从零训练（第 4.5 节最好）", 83.6), ("微调 DNABERT-2", 90, "hi")], unit=" %"),
  cap="微调只用了约 3000 条数据，Apple Silicon 上 3-4 分钟"),
 idea=dict(
  text="<p>本节最该记住的是那条<b>「随机初始化」警告要逐个参数名扫一眼</b>：</p>"
       "<p>出现 <code>classifier.*</code> / <code>pooler.*</code> 是<b>正常的</b>（新加的头）；"
       "但出现 <code>encoder.layer.*</code> / <code>embeddings.*</code> 就说明"
       "<b>基座权重没加载上</b> —— 这时训出来的东西和从零训练没区别，<b>而且一样不会报错</b>。</p>"
       "<p>另一个坑：<b><code>trust_remote_code</code> 模型 <code>save_pretrained()</code> 存不全。</b>"
       "实测它拷了 <code>configuration_bert.py</code> 却<b>漏了 <code>bert_layers.py</code></b>，"
       "重新加载直接失败。<b>半拷不拷最容易迷惑人</b> —— 你看到目录里有 <code>.py</code> 就以为没问题。</p>",
  fig=k.compare(("警告里出现这些 = 正常", ["classifier.weight", "pooler.dense.*"]),
                ("出现这些 = 基座没加载", ["encoder.layer.*", "embeddings.*"])),
  cap="同一条警告，两种含义，差一次完整的训练"),
 run="# 加载时把警告原文留着，逐个参数名看一眼\nmodel = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)",
 runnote="别把警告折叠掉。它是本课程唯一能告诉你「基座有没有真的加载」的信号。",
 prompt="帮我用 Trainer 微调一个生物序列分类模型，并同时跑一个对照：\n同样的架构、同样的数据、同样的步数，但权重随机初始化。两个分数一起给我。\n另外：加载预训练权重时的那些警告不许折叠，原样贴给我看。",
 promptnote="那段警告是唯一能告诉你「基座到底有没有加载上」的信号，折叠掉就瞎了。"),

dict(num="5.3", title="手写完整训练循环", nb="5.3-training-loop.ipynb",
 hook="一句话：<b>Trainer 就是这七步加日志和保存，没有魔法</b>。",
 concept=dict(
  text="<p>七步：取一个 batch → 前向 → 算 loss → <code>backward()</code> → 梯度裁剪 → "
       "<code>optimizer.step()</code> → <code>zero_grad()</code>。调度器再管学习率怎么变。</p>"
       "<p>实用建议：<b>训练不收敛时先换成手写循环</b>，把中间量打出来，定位完再换回 Trainer。</p>",
  fig=k.flow([("batch", ""), ("forward", "loss"), ("backward", "grad"), ("clip + step", "更新"), ("zero_grad", "清零")],
             labels=["", "", "", ""], kinds=["n", "n", "n", "hi", "ok"]),
  cap="七步循环，Trainer 包的就是这个"),
 idea=dict(
  text="<p>本节实测直接推翻了一个直觉：<b><code>grad_norm</code> 均值约 7、最大超过 40、"
       "近九成的步数都触发了裁剪</b> —— 而这次训练<b>完全健康</b>（验证准确率 90%+）。</p>"
       "<p>所以<b>「裁剪率高」本身不是问题</b>，裁剪正在做它该做的事。真正要看的是"
       "<b>梯度范数和 loss 的组合</b>。</p>"
       "<p>微调时梯度偏大很常见，因为<b>随机初始化的分类头</b>一开始产生很大的梯度 —— "
       "<b>这正是 warmup 存在的理由</b>。</p>",
  fig=k.compare(("偏大 + loss 稳定下降", ["正常，别动"]),
                ("偏大 + loss 震荡不降", ["学习率太大"])),
  cap="单看梯度范数没结论，要和 loss 一起看。持续 <0.001 是梯度消失，突然飙升是坏样本"),
 run="print(f'{step} loss={loss.item():.4f} gn={grad_norm:.2f}')",
 runnote="这两个数一起打，是整门课性价比最高的一行调试代码。",
 prompt="帮我把 Trainer 换成手写训练循环，七步写全：前向、算损失、反向、裁剪、step、\nzero_grad、调度器。每个 epoch 打印训练损失和验证损失两个数，不要只打一个。\n写完和 Trainer 的结果对一遍，差距要能解释。",
 promptnote="两个损失一起打，是整门课性价比最高的一行调试代码。"),

dict(num="5.4", title="读懂学习曲线", nb="5.4-learning-curves.ipynb",
 hook="一句话：<b>曲线健康只说明训练过程正常，不保证评估是诚实的</b>。",
 concept=dict(
  text="<p>训练 loss 和验证 loss 画在一起，形状就能诊断问题：两条都降 = 正常；"
       "训练降验证升 = 过拟合；两条都不降 = 学习率或数据有问题。</p>"
       "<p>本节的做法是<b>逐个制造病症看形状</b> —— 故意把学习率调大、把数据调少、把标签打乱，"
       "记住每种病的样子。</p>",
  fig=k.compare(("过拟合", ["train 降, valid 升", "加数据 / 正则 / 早停"]),
                ("卡在 50%", ["两条都不降", "先查数据和标签，不是调超参"])),
  cap="「卡在 50%」的首选动作是查数据，不是调参"),
 idea=dict(
  text="<p>诊断速查表八行，而<b>最后一行最容易被忽略也最致命</b>："
       "<b>「曲线很健康但实际效果差」⇒ 数据泄漏。</b></p>"
       "<p>这是第 3.3 节那件事的另一面：<b>曲线健康只说明训练过程正常，不保证评估是诚实的。</b></p>"
       "<p>另外两条纪律：<b>别用测试集早停</b>（那样测试集就参与了模型选择，分数不再无偏，"
       "要三分 train/valid/test）；<b>数据量曲线能告诉你该不该加数据</b>"
       "（还在升就加，平了就换方法）。调参优先级：<b>学习率 > 其他一切</b>。</p>",
  fig=k.stack([("曲线健康 + 效果好", "正常"),
               ("曲线健康 + 实际效果差", "查泄漏 —— 最容易漏的一行"),
               ("曲线不健康", "反而好办，照速查表")],
              note="健康的曲线不是「没问题」的证明"),
  cap="速查表最后一行"),
 run="# 阳性对照：把标签打乱重训，曲线应该学不动\n# 如果照样很漂亮，问题在评估流程",
 runnote="第 3.3 节那条检查在这里换了个形式 —— 它该是每个项目的例行动作。",
 prompt="帮我画训练曲线并解读：过拟合、欠拟合、学习率过大各长什么样。\n但别停在「曲线健康」—— 再跑一次标签打乱的对照，确认评估本身是诚实的。\n曲线好看而打乱后分数照样高，说明问题不在训练，在划分。",
 promptnote="曲线健康只说明训练过程正常，它对评估诚不诚实一无所知。"),

dict(num="5.5", title="常见面试题", nb="5.5-interview-questions.ipynb",
 hook="10 道面试题 + 2 道动手题。主题：<b>「能过拟合一个 batch」这条检查只是单侧检验。</b>",
 concept=dict(
  text="<p>面试高频题：「怎么快速确认训练代码是对的？」通行答案是"
       "<b>「先用一个 batch 过拟合，loss 应该降到接近 0」</b>。</p>"
       "<p>这条是对的，但本节亲手把它<b>证伪了一半</b>。</p>",
  fig=k.stack([("通行答案", "能过拟合一个 batch ⇒ 代码通了"),
               ("本课程实测", "标签完全打乱，照样到训练集准确率 1.0000")],
              note="它查的是「梯度能不能流」，不是「标签对不对」"),
  cap="同一条检查，第二层把它的适用范围砍掉一半"),
 idea=dict(
  text="<p>实测：<b>标签完全打乱，训练集准确率照样 1.0000</b>（loss 0.0013）。"
       "这条检查<b>完全查不到标签侧</b>。</p>"
       "<p>补一个<b>留出集对照</b>才看得出来：正常数据 <b>+0.4000</b>，"
       "打乱标签 <b>−0.0425</b> —— <b>符号相反</b>。</p>"
       "<p>第二道动手题是同一个形状：不平衡数据上 <b>Accuracy 0.9500</b> "
       "把「永远预测多数类」放过去了，而 <b>F1 / MCC 都是 0.0000</b>。</p>",
  fig=k.bars([("打乱标签 · 训练集", 100, "bad"), ("打乱标签 · 留出集提升", 0, "hi"),
              ("正常数据 · 留出集提升", 40)], unit=" %"),
  cap="同一个实验，看训练集全是满分，看留出集才分得开"),
 run="print('acc', acc, 'f1', f1, 'mcc', mcc)   # 三个一起打",
 runnote="不平衡数据上只看 acc，等于把「永远预测多数类」当成好模型。",
 prompt="我想确认我的训练代码是对的。常见做法是「用一个 batch 过拟合，loss 降到接近 0」。\n帮我跑这个检查，同时再跑一个版本：标签完全打乱之后，同样过拟合一个 batch。\n如果两次都能到 1.0 准确率，告诉我这条检查实际上证明了什么、没证明什么。",
 promptnote="它查的是梯度能不能流，不是标签对不对。所以它只是单侧检验。"),
]
