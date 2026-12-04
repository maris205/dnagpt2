# -*- coding: utf-8 -*-
"""第 2 章 轻量版内容。每节四块：概念 / 思路 / 跑一下 / 想深入。"""
import svgkit as k

SECTIONS = [
dict(num="2.1", title="大模型能做什么", nb="2.1-what-can-llm-do.ipynb",
 hook="一句话：<b>一个 <code>pipeline</code> 就能把四类任务跑起来</b>，架构其实是同一套。",
 concept=dict(
  text="<p><code>pipeline</code> 是「输入文本 → 输出结果」的一键封装。换个任务名，"
       "它背后换的只是<b>模型顶上那个头</b>，底下的基座一模一样。</p>"
       "<p>蛋白质掩码填空、DNA 分类、特征提取、文本生成 —— 四类任务，同一个架构。</p>",
  fig=k.flow([("同一个基座", "Transformer"), ("换一个头", "分类/生成/回归"), ("四类任务", "都能跑")],
             labels=["+head", ""], kinds=["n", "hi", "ok"]),
  cap="换任务 = 换头，不是换模型"),
 idea=dict(
  text="<p>本节最漂亮的一个发现：<b>DNABERT-2 的 BPE 分词器把 <code>ATG</code> 切成了一个独立 token</b>。"
       "没人告诉它这是起始密码子，纯粹因为 <code>ATG</code> 在真实基因组里足够高频 —— "
       "<b>算法自己发现了领域知识。</b></p>"
       "<p>但同一条序列里<b>第二个 <code>ATG</code> 没有</b>被切成独立 token（被切成 "
       "<code>CCGGA</code>+<code>TGAAA</code>）。原因是 <b>BPE 是贪心的、从左到右的</b> —— "
       "同一个子串在不同上下文里切法不同。</p>",
  fig=k.compare(("第一个 ATG", ["切成独立 token", "像是「懂」生物学"]),
                ("第二个 ATG", ["被切散了", "贪心切分的副作用"])),
  cap="同一个子串，两种切法 —— 别过度解读「算法懂生物」"),
 run="from transformers import pipeline\npipeline('fill-mask', model='facebook/esm2_t6_8M_UR50D')('MKTV<mask>RQE')",
 runnote="先看到效果，再去拆原理 —— 这是本章的顺序。",
 prompt="帮我用 transformers 的 pipeline 把四类任务各跑一个最小例子：\n掩码填空、序列分类、特征提取、文本生成，输入都用生物序列。\n跑完告诉我这四个任务在架构上的差别到底有多大 —— 我怀疑比看起来小。",
 promptnote="先看到效果再拆原理。四个任务跑完你会发现换的主要是脑袋，不是身子。"),

dict(num="2.2", title="pipeline 背后发生了什么", nb="2.2-behind-pipeline.ipynb",
 hook="一句话：<b>分词器 → 模型 → 后处理</b>，三步，每步都能单独打印出来看。",
 concept=dict(
  text="<p>把 <code>pipeline</code> 拆开，只有三步：分词器把字符变成 id，模型把 id 变成 "
       "<b>logits</b>（未归一化的分数），后处理把 logits 变成人看得懂的结果。</p>"
       "<p>模型本身又分两半：<b>基座</b>（出每个位置的向量）+ <b>头</b>（把向量变成任务输出）。</p>",
  fig=k.flow([("文本", "ATGGCG"), ("input_ids", "分词器"), ("logits", "模型"), ("结果", "softmax/argmax")],
             labels=["tokenize", "forward", "post"], kinds=["n", "n", "hi", "ok"]),
  cap="三步流水线，每一步的中间结果都该打印一次"),
 idea=dict(
  text="<p>本节最值钱的一条：<b><code>model_max_length</code> 这个字段会骗你。</b></p>"
       "<p>它来自 <code>tokenizer_config.json</code>，很多模型根本没写，这时 transformers 填哨兵值 "
       "<code>1e30</code>。<b>实测本课程用到的模型全是哨兵值</b>，而真实上限在 "
       "<code>config.max_position_embeddings</code> 里：ESM2 是 1026、BERT 是 512、GPT-2 是 1024。</p>"
       "<p>信了前者，你会以为能吃无限长的序列，然后在位置编码处索引越界。</p>",
  fig=k.bars([("model_max_length（哨兵）", 1000, "bad"), ("ESM2 真实上限 1026", 103, "hi"),
              ("GPT-2 1024", 102), ("BERT 512", 51)], unit=""),
  cap="左边那个数不是上限，是「没填」的占位符"),
 run="print(tok.model_max_length, model.config.max_position_embeddings)",
 runnote="两个数不一致时，信后面那个。前面那个等于 1e30 就是没填。",
 prompt="帮我把一个 pipeline 拆成三步手写出来：分词器、模型前向、后处理，每步都把中间结果打印出来，\n并和 pipeline 的输出逐一对上。\n顺便打印 tok.model_max_length 和 model.config.max_position_embeddings，两个数不一致时告诉我信哪个。",
 promptnote="model_max_length 等于 1e30 就是没填 —— 这种「看起来有值」的字段最坑。"),

dict(num="2.3", title="注意力机制从零实现", nb="2.3-attention-from-scratch.ipynb",
 hook="一句话：<b>注意力就是「用相似度当权重做加权平均」</b>，三行就能写完。",
 concept=dict(
  text="<p>每个位置出三个向量：Q（我要找什么）、K（我是什么）、V（我能提供什么）。"
       "<b>Q 和每个 K 做点积得到相似度，缩放后 softmax 成权重，再对 V 加权求和。</b></p>"
       "<p>缩放要除以 √d：维度越高点积越大，不缩放 softmax 会饱和成 one-hot，梯度消失。</p>",
  fig=k.flow([("Q·Kᵀ", "相似度"), ("÷√d", "缩放"), ("softmax", "权重"), ("×V", "加权求和")],
             labels=["", "", ""], kinds=["n", "hi", "n", "ok"]),
  cap="四步，就是注意力的全部"),
 idea=dict(
  text="<p>本节有个<b>故意设计成会失败</b>的实验：按碱基 embedding + 注意力 + 平均池化，"
       "实测准确率只有 <b>57%</b>，注意力也没落在 <code>ATG</code> 上。</p>"
       "<p>原因讲透了注意力的边界：<b>每个位置只编码「我是哪个碱基」</b>。"
       "注意力擅长建立<b>位置之间的关联</b>，但不负责提取<b>局部的组合模式</b>。"
       "改成重叠 3-mer（让每个位置自带局部上下文）后才学得会。</p>"
       "<p>另外：注意力权重<b>不等于</b>因果解释 —— 第 7.19 节量过，注意力 vs 遮挡四次全为负相关。</p>",
  fig=k.bars([("单碱基 embedding", 57, "bad"), ("改成重叠 3-mer", 85, "hi"), ("随机基线", 50)], unit=" %"),
  cap="失败的那一版，失败在输入表示上，不在注意力上"),
 run="w = (Q @ K.T / d**0.5).softmax(-1); out = w @ V",
 runnote="阴性对照：把 √d 去掉，看权重是不是塌成 one-hot —— 这是验证缩放作用的最快办法。",
 prompt="帮我从零手写缩放点积注意力，不许调用 scaled_dot_product_attention。\n写完和官方实现在同一份输入上对数值，相对误差要小于 1e-5。\n然后配一个阴性对照：故意把 √d 那个缩放去掉，看注意力权重是不是塌成 one-hot。",
 promptnote="只有阳性对照说明你写对了；加上阴性对照，才说明这个测试有分辨力。"),

dict(num="2.4", title="位置编码与长序列", nb="2.4-positional-encoding.ipynb",
 hook="一句话：<b>注意力本身不知道顺序</b>，位置信息得单独加进去。",
 concept=dict(
  text="<p>把输入序列打乱，注意力的输出只是跟着换了顺序 —— <b>它对位置是不敏感的</b>。"
       "所以必须显式注入位置信息。</p>"
       "<p>四种方案：可学习（每个位置一个向量）、正弦（固定公式）、RoPE（旋转 Q/K）、"
       "ALiBi（给注意力分数加一个随距离衰减的偏置）。</p>",
  fig=k.compare(("要学参数", ["可学习位置编码", "不能外推：超长度直接报错"]),
                ("用数学结构", ["正弦 / RoPE / ALiBi", "零参数，能外推"])),
  cap="位置编码的趋势：用数学结构代替记忆"),
 idea=dict(
  text="<p>本节的方法论比知识点更重要：<b>「config 会撒谎，源码不会」</b> —— "
       "想确认 DNABERT-2 用的是 ALiBi，本节直接读源码，而不是信 config 字段。</p>"
       "<p>这和第 13.2 节量到的那件事是同一个：<b>同一个 <code>max_position_embeddings=512</code>，"
       "一代是硬上限，二代只是偏置矩阵的初始尺寸。</b></p>"
       "<p>长序列四条路线里<b>最实用的是工程优化</b>：FlashAttention 不改 O(n²) 的复杂度，"
       "改的是不把 n×n 矩阵写进显存。</p>",
  fig=k.stack([("改复杂度", "稀疏 / 线性注意力，效果有损"),
               ("改实现", "FlashAttention：复杂度不变，显存降一个量级"),
               ("换架构", "HyenaDNA / Caduceus：直接做长序列"),
               ("切开再拼", "最笨但最稳")],
              note="实践中第二条性价比最高"),
  cap="长序列的四条路"),
 run="print(open(hf_hub_path + '/bert_layers.py').read().count('alibi'))",
 runnote="验证一个架构细节，读源码比读 config 可靠 —— 这条在第 13.2 节又验证了一遍。",
 prompt="帮我对比三种位置编码：正弦、可学习、ALiBi，说清各自假设了什么。\n然后验证某个具体模型到底用的哪一种 —— 不要只看 config，去读它的建模源码，\n搜 alibi / rotary 这类关键字，把证据贴给我。",
 promptnote="config 会撒谎（字段可能根本没被用），源码不会。"),

dict(num="2.5", title="三类架构", nb="2.5-architectures.ipynb",
 hook="一句话：<b>编码器 / 解码器 / seq2seq，核心差异只是注意力掩码</b>。",
 concept=dict(
  text="<p>编码器（BERT 类）双向可见，训练目标是<b>把被挡住的位置填回来</b>（MLM）；"
       "解码器（GPT 类）只能看左边，训练目标是<b>预测下一个</b>（CLM）；seq2seq 两者都有。</p>"
       "<p>解码器能并行训练，是因为因果掩码让一次前向同时算出了所有位置的「下一个」预测。</p>",
  fig=k.compare(("编码器 · MLM", ["双向可见", "适合理解类任务", "ESM2 / DNABERT"]),
                ("解码器 · CLM", ["只看左边", "适合生成类任务", "GPT-2 / ProtGPT2"])),
  cap="差别写在掩码里，不在别的地方"),
 idea=dict(
  text="<p>实测把同一条蛋白序列分别过 ESM2（编码器）和 ProtGPT2（解码器），"
       "<b>两者输出的「概率」含义完全不同</b>：</p>"
       "<p>编码器给的是「这个位置是什么」的后验（双向可见）；解码器给的是「下一个是什么」的预测"
       "（只能看左边）。<b>把两者的数字放在一起比是没有意义的</b> —— 这个错很常见，"
       "因为两边打印出来都是一个 0~1 的数。</p>"
       "<p>另一条纪律：<b>别一上来就用最大的模型</b>。第 13.3 节实测 ESM2 的尺度是<b>非单调</b>的，"
       "150M 比 8M 和 650M 都差。</p>",
  fig=k.bars([("ESM2 8M", 78), ("ESM2 150M", 71, "bad"), ("ESM2 650M", 83, "hi")], unit=" 分"),
  cap="尺度非单调：更大不一定更好（第 13.3 节实测形状）"),
 run="print(type(model).__name__, model.config.is_decoder)",
 runnote="看一个模型属于哪类，看它的掩码和 is_decoder，而不是看名字。",
 prompt="帮我在同一份输入上跑编码器、解码器、seq2seq 三类模型各一个，\n把它们的注意力掩码形状和 is_decoder 打印出来，用掩码解释三者的核心差别。\n不要靠模型名字判断类别 —— 名字里带 BERT 的不一定是编码器。",
 promptnote="三类架构的差别浓缩成一件事：谁能看见谁。"),

dict(num="2.6", title="生成策略与模型局限", nb="2.6-generation-and-limits.ipynb",
 hook="一句话：<b>纯贪心会彻底退化</b>，而「top-p 是最佳实践」这条常识在这里被推翻了。",
 concept=dict(
  text="<p>生成就是反复「从下一个 token 的分布里挑一个」。挑法有五种："
       "greedy（挑最大）、beam（留多条）、top-k（只在前 k 个里挑）、top-p（只在累计概率 p 内挑）、"
       "temperature（调分布的尖锐程度）。</p>",
  fig=k.flow([("logits", "一个分布"), ("截断/调温", "k / p / T"), ("采样", "挑一个"), ("接上去", "再来一轮")],
             labels=["", "", "循环"], kinds=["n", "hi", "n", "ok"]),
  cap="生成 = 分布 → 截断 → 采样，循环"),
 idea=dict(
  text="<p>三个实测结论，有两个是反常识的：</p>"
       "<p>① <b>贪心彻底退化</b>：生成的序列只有 <b>1 种</b>不同的 3-mer（真实语料 64 种），"
       "GC 含量 <b>0%</b> —— 一长串完全相同的碱基。</p>"
       "<p>② <b>纯采样反而最接近真实分布</b>，和常识相反。原因查清了：<b>模型本身很弱</b>"
       "（困惑度 3.77，随机猜是 4.0），它的输出接近语料的边缘分布，而 top-p/top-k 会"
       "<b>截断尾部</b>，反而偏离真实统计。<b>结论取决于你要「单条质量」还是「整体分布」。</b></p>"
       "<p>③ <b>「模型总是过度自信」被推翻</b>：真实蛋白 ~36%、随机氨基酸序列只有 ~11%"
       "（模型其实察觉到了异常）、<b>全 A 同聚物高达 ~97%</b> ⇒ 危险的不是「对一切都自信」，"
       "而是<b>「对能套用简单规则的异常输入特别自信」</b>。噪声容易被发现，"
       "<b>有结构但不合理的输入最危险。</b></p>",
  fig=k.bars([("真实蛋白", 36), ("随机氨基酸", 11), ("全 A 同聚物", 97, "bad")], unit=" %"),
  cap="模型的置信度：最高的那一栏是最离谱的输入"),
 run="model.generate(ids, do_sample=True, top_p=1.0)   # 先跑纯采样当参照",
 runnote="在你的任务上，先把纯采样当基线量一遍，再决定要不要截断。",
 prompt="帮我在同一个生物序列模型上对比四种生成策略：贪心、beam、top-k、top-p，\n再加一个纯采样（do_sample=True, top_p=1.0）当参照。\n每种都统计生成结果的碱基分布和去重后的 k-mer 数，和真实数据的分布比一比。\n我想知道的不是哪个「看起来好」，而是哪个最接近真实分布。",
 promptnote="贪心会退化到只剩一种 3-mer。而「top-p 是最佳实践」这条常识，在这里是反的。"),

dict(num="2.7", title="常见面试题", nb="2.7-interview-questions.ipynb",
 hook="10 道面试题 + 2 道动手题。主题：<b>一个数字对不对，和它是否测到了那个机制，是两件事。</b>",
 concept=dict(
  text="<p>动手题一：手写注意力，和官方 <code>scaled_dot_product_attention</code> 对一遍，"
       "<b>并配一个故意写错缩放的阴性对照</b> —— 不配对照，你不知道「对上了」是因为写对了还是因为巧合。</p>",
  fig=k.stack([("阳性对照", "手写 vs 官方，差值应 < 1e-6"),
               ("阴性对照", "故意去掉 √d，差值必须变大")],
              note="两个都做了，才算验证过"),
  cap="验证一个实现，需要两个方向"),
 idea=dict(
  text="<p>动手题二测「注意力耗时随长度的指数」。全局拟合很接近理论值 <b>2.0</b>，"
       "但<b>局部指数实测散布在 2.0~2.5</b>。</p>"
       "<p>教训是：<b>一个拟合指数像不像理论值，和它是否测到了那个机制是两件事。</b>"
       "更极端的版本在第 13.5 节 —— 短序列下这个指数甚至能量到 0.04（因为被预热和缓存淹没了）。</p>",
  fig=k.compare(("全局拟合", ["指数 ≈ 2.0", "看起来完美印证理论"]),
                ("逐段局部指数", ["2.0 ~ 2.5 散布", "说明还混着别的开销"])),
  cap="同一份数据，两种读法，一个像真理一个像噪声"),
 run="import numpy as np; print(np.polyfit(np.log(ns), np.log(ts), 1)[0])",
 runnote="拟合完一定再看残差和逐段斜率 —— 单一个斜率数字说服力很有限。",
 prompt="帮我验证注意力的复杂度到底是不是 O(n²)：固定模型，只改序列长度，测耗时并做 log-log 拟合。\n拿到斜率之后不要就此收工 —— 再看残差和逐段斜率，\n并检查 x 轴用的是碱基数还是 token 数（分词器可能把长度压了好几倍）。",
 promptnote="一个拟合斜率就敢下结论，是这门课反复提醒的那种错。"),
]
