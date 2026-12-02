# -*- coding: utf-8 -*-
"""第 4 章 轻量版内容。每节四块：概念 / 思路 / 跑一下 / 想深入。"""
import svgkit as k

SECTIONS = [
dict(num="4.1", title="分词算法总览", nb="4.1-tokenization-overview.ipynb",
 hook="一句话：<b>分词决定了序列有多长，而注意力的代价是长度的平方</b>。",
 concept=dict(
  text="<p>分词就是把序列切成模型词表里的单元。生物序列上有六种常见方案："
       "字符级、重叠 k-mer、非重叠 k-mer、BPE、WordPiece、密码子。</p>"
       "<p>衡量一个方案只要一个数：<b>压缩比 = 碱基数 / token 数</b>。压缩比越高，序列越短。</p>",
  fig=k.bars([("重叠 6-mer", 111), ("字符级", 100), ("非重叠 3-mer", 300),
              ("BPE", 445, "hi")], unit=" %"),
  cap="压缩比（相对字符级）：BPE 把序列缩到约 1/4.45"),
 idea=dict(
  text="<p><b>重叠 k-mer 不压缩序列</b>：实测压缩比只有 <b>1.11</b>，却要 4096 的词表 —— "
       "你付了词表的代价，没拿到长度的好处。而 <b>BPE 压缩比 4.45</b>，"
       "注意力计算量降到约 <b>1/20</b>（第 13.1 节在真实模型上量到 1.02 vs 4.72，同一结论）。</p>"
       "<p>然后是全章最重要的一条铁律：<b>用预训练模型时必须用它自己的分词器。</b>"
       "换一个 = 换一套 id 映射 = 学到的全部失效，<b>而且不报错。</b></p>"
       "<p>实测过一个极端例子：<code>DNA_bert_6</code> 需要把序列预切成 6-mer，否则整条变 "
       "<code>[UNK]</code>。第 13.2 节拿它真训了一遍：loss 降到 0.7015 看起来在学，"
       "<b>准确率 0.5200 恰好等于常数基线</b>。</p>",
  fig=k.compare(("会报错的错", ["词表大小不匹配", "id 越界"]),
                ("不报错的错", ["换了分词器", "整条变 [UNK]", "loss 在降，准确率 = 基线"])),
  cap="分词器用错属于右边，代价是一次完整的训练"),
 run="print(len(tok(seq)['input_ids']), len(seq))   # 压缩比 = 后者 / 前者",
 runnote="再加一行：print(tok.tokenize(seq)[:10]) —— 全是 [UNK] 的话，分词器就是错的。"),

dict(num="4.2", title="训练自己的分词器", nb="4.2-train-tokenizer.ipynb",
 hook="一句话：<b>BPE 就是反复合并最高频的那一对</b>，在 DNA 上你能看清它每一步。",
 concept=dict(
  text="<p>从字符级词表开始，<b>统计所有相邻对的频次，把最高频的那一对合并成一个新 token</b>，"
       "重复到词表大小够了为止。合并规则按顺序存下来，分词时照着重放。</p>",
  fig=k.flow([("A C G T", "初始 4 个"), ("数相邻对", "AT 最多"), ("合并 AT", "词表 +1"), ("重复", "到目标大小")],
             labels=["", "", "循环"], kinds=["n", "n", "hi", "ok"]),
  cap="BPE 的全部：数频率、合并、重复"),
 idea=dict(
  text="<p>本节最漂亮的结果：<b>BPE 自己「发现」了 CpG 缺失。</b></p>"
       "<p>它只是在数频率，但因为 <code>CG</code> 在真实基因组里确实稀少（甲基化导致的突变偏好），"
       "它就把 <code>CG</code> 排到了<b>最后才合并</b> —— 而这个现象我们在第 1.3 节就测到过。</p>"
       "<p>结论是通用的：<b>你不需要把领域知识硬编码进模型，只要数据里有规律，算法就能找到它。</b></p>"
       "<p>一个必踩的坑：<b>生物序列分词器必须显式设 <code>pre_tokenizer = None</code></b> —— "
       "自然语言分词器默认先按空格切词，而 DNA 没有空格，整条序列会被当成一个巨大的「词」。</p>",
  fig=k.stack([("词表翻倍", "压缩比换不来翻倍 —— 通常 2k~8k 就够"),
               ("embedding 参数量", "正比于词表大小"),
               ("低频 token", "训不好，不如不要"),
               ("要用预训练权重", "必须对齐，没得选")],
              note="词表大小的四个考虑"),
  cap="选词表大小时该想的四件事"),
 run="tokenizer.pre_tokenizer = None   # DNA 没有空格，这行不能省",
 runnote="训完先看合并规则的前 20 条和最后 20 条 —— CG 在最后出现，就是数据真实的证据。"),

dict(num="4.3", title="手写三种分词算法", nb="4.3-implement-algorithms.ipynb",
 hook="一句话：<b>BPE / WordPiece / Unigram 是同一个框架的三种打分函数</b>。",
 concept=dict(
  text="<p>三种算法干的是同一件事：<b>决定词表里该有哪些子词</b>。区别只在准则：</p>"
       "<p><b>BPE</b> 看频次（合并最高频对）；<b>WordPiece</b> 看似然增益，等价于 "
       "<code>freq(ab)/(freq(a)·freq(b))</code>，偏好「两部分单独不常见、合起来常见」；"
       "<b>Unigram</b> 反着来 —— 从一个大词表出发，用 EM 估概率，再裁掉损害最小的。</p>",
  fig=k.compare(("自下而上", ["BPE：按频次合并", "WordPiece：按似然增益合并"]),
                ("自上而下", ["Unigram：从大词表往下删", "删掉损害最小的"])),
  cap="三种算法，两种方向"),
 idea=dict(
  text="<p>为什么要手写一遍？因为<b>放在同一本里横向对比，比拆成三节更容易看出它们是同一个框架</b>。</p>"
       "<p>WordPiece 那个打分函数值得多看一眼：除以两部分各自的频次，"
       "意味着它<b>不奖励「两个都很常见的字符凑在一起」</b>。"
       "在 DNA 上这个差别很具体 —— BPE 会先合并 <code>AA</code>、<code>TT</code> 这种高频但没信息量的对，"
       "WordPiece 更倾向于合并真正有统计关联的对。</p>",
  fig=k.flow([("数频率", "freq(a), freq(b), freq(ab)"), ("打分", "三种公式"), ("选一个合并/删除", "更新词表")],
             labels=["", "重复"], kinds=["n", "hi", "ok"]),
  cap="换掉中间那个打分函数，就换了一种算法"),
 run="score = freq_ab / (freq_a * freq_b)   # WordPiece 和 BPE 的唯一区别",
 runnote="手写版和 tokenizers 库跑同一份语料，前 50 条合并规则应当一致 —— 这是验证实现的办法。"),

dict(num="4.4", title="逐块构建分词器", nb="4.4-build-from-blocks.ipynb",
 hook="一句话：<b>分词器是五段流水线</b>，每一段都能单独换。",
 concept=dict(
  text="<p>五段：<b>normalizer</b>（大小写、去杂字符）→ <b>pre-tokenizer</b>（先粗切）→ "
       "<b>model</b>（BPE/WordPiece/Unigram）→ <b>post-processor</b>（加特殊 token）→ "
       "<b>decoder</b>（拼回字符串）。</p>"
       "<p>另外还有 <b>offset mapping</b>：每个 token 对应原串里的哪一段。</p>",
  fig=k.stack([("normalizer", "统一大小写"), ("pre-tokenizer", "DNA 要设成 None"),
               ("model", "BPE / WordPiece / Unigram"), ("post-processor", "加 [CLS] / [SEP]"),
               ("decoder", "拼回字符串")],
              note="五段，各管一件事"),
  cap="分词器的五段流水线"),
 idea=dict(
  text="<p><b>offset mapping 是把 token 级预测映射回碱基级的唯一正确办法</b> —— 别自己数长度。</p>"
       "<p>实测结果给出了「选字符级」的一个硬理由：<b>BPE（vocab 2048）下有相当比例的 token "
       "内部标签不一致，字符级则完全没有。</b>做逐碱基标注时，变长 token 会让标签对齐变复杂。</p>"
       "<p>还有一个伪装得极好的坑：<b>post-processor 决定特殊 token 插不插</b>。不设它，"
       "<code>[CLS]</code> 永远不会被加上，而<b>下游照样能跑</b> —— "
       "第 7.17 节复盘过，这个坑当时伪装成了「CLS 池化不如 mean 池化」这个「理论结论」。</p>",
  fig=k.compare(("以为得到的结论", ["CLS 池化不如 mean 池化", "有理论解释，很可信"]),
                ("实际原因", ["post-processor 没设", "[CLS] 根本没插进去"])),
  cap="一个配置漏项，伪装成了一条理论结论"),
 run="print(tok(seq, return_offsets_mapping=True)['offset_mapping'][:5])",
 runnote="第一个 offset 不是 (0,0) 的话，说明特殊 token 被插进来了 —— 顺手确认 post-processor 生效。"),

dict(num="4.5", title="k-mer vs BPE 受控实验", nb="4.5-kmer-vs-bpe.ipynb",
 hook="一句话：<b>最朴素的方案赢了</b> —— 但这一节真正想教的不是这个结论。",
 concept=dict(
  text="<p>同一个任务、同一个模型、只换分词方案，四组头对头，重复多次确认稳定。"
       "这就是「受控实验」：<b>只有一个变量在变。</b></p>",
  fig=k.bars([("非重叠 3-mer", 100, "hi"), ("BPE-256", 97), ("BPE-1024", 91, "bad"),
              ("字符级", 86, "bad")], unit=" 分"),
  cap="四种方案的相对准确率（字符级还慢 5 倍）"),
 idea=dict(
  text="<p>结果：<b>非重叠 3-mer 最高</b>，BPE-256 接近，<b>BPE-1024 反而下降</b>"
       "（词表过大、低频 token 训不充分），字符级最低且<b>最慢（5×）</b>。</p>"
       "<p>但本节明确<b>克制结论</b>：这是一次实验、一个任务、一个规模，换个任务或规模排名"
       "完全可能反转。<b>真正想教的不是「3-mer 最好」，而是分词方案必须做实验验证，"
       "而这个实验很便宜 —— 四组几分钟。</b></p>"
       "<p>三条能搬走的经验：<b>压缩不只是省显存</b>（序列短 → O(n²) 降 → 小模型也能学好）、"
       "<b>词表大小要和数据量匹配</b>、<b>分词器提供的是「先验」</b>"
       "（数据算力充足时不重要，受限时很值钱）。</p>",
  fig=k.compare(("错的读法", ["3-mer 最好，以后都用它"]),
                ("对的读法", ["这个实验四组几分钟", "你的任务上自己跑一遍"])),
  cap="一个便宜的实验，比一个借来的结论值钱"),
 run="for scheme in ['3mer', 'bpe256', 'bpe1024', 'char']: run(scheme)   # 几分钟",
 runnote="便宜到没有理由不做。顺便：密码子分词在实践中很难用 —— 真实基因组里你不知道阅读框从哪开始，那正是要预测的东西之一。"),

dict(num="4.6", title="章末习题", nb="4.6-interview-quiz.ipynb",
 hook="10 道面试题 + 2 道动手题。主题：<b>掩码目标有平凡解，而 loss 曲线不会告诉你。</b>",
 concept=dict(
  text="<p>动手题一：手写 BPE 的合并循环，量出重叠 k-mer 的压缩率 <b>1.02</b>"
       "（和第 13.1 节在真实模型上量的一致）。</p>"
       "<p>动手题二更狠：测<b>被遮住的 token 能不能从邻居直接拼出来</b>。</p>",
  fig=k.flow([("重叠 k-mer", "相邻 token 共享 k−1 个碱基"), ("遮住一个", "邻居还在"),
              ("直接拼回来", "不需要理解")],
             labels=["", "⇒"], kinds=["n", "n", "bad"]),
  cap="重叠切分让掩码任务有了一条捷径"),
 idea=dict(
  text="<p>实测结果：<b>被遮 token 的邻居重建率 241/241 = 100%</b>，"
       "阴性对照 19.5%（正好是碰巧猜对最后一个碱基的 1/4）。</p>"
       "<p>也就是说：<b>重叠 k-mer 上的掩码预训练有一个平凡解</b> —— "
       "模型可以完全不理解序列，只靠拼接邻居就把任务做掉。而 <b>loss 曲线会漂亮地下降</b>，"
       "什么都不会告诉你。</p>"
       "<p>写这道题时我<b>重建公式取错一位</b>（用了 <code>right[-1]</code> 而不是 "
       "<code>right[-2]</code>），算出 19.5% 而不是 100%，<b>差点把一个真结论自己否掉</b>。</p>",
  fig=k.bars([("邻居重建率", 100, "bad"), ("阴性对照（随机）", 19.5, "hi")], unit=" %"),
  cap="100% 意味着这个预训练目标可以被绕过"),
 run="assert recon == tokens[i], (recon, tokens[i])   # 先让它在已知例子上成立",
 runnote="得到一个「太好」或「太差」的数字时，先怀疑自己的计算 —— 我这次差一位，结论就反了。"),
]
