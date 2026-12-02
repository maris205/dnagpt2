# -*- coding: utf-8 -*-
"""第 0 章 轻量版内容。每节四块：概念 / 思路 / 跑一下 / 想深入。"""
import svgkit as k

SECTIONS = [
dict(num="0.1", title="课程导论", nb="0.1-course-intro.ipynb",
 hook="一句话：<b>把 DNA 当成一种只有 4 个字母的语言</b>，然后用处理语言的办法处理它。",
 concept=dict(
  text="<p>大模型本质上做的是一件事：<b>看过海量序列之后，预测下一个（或被挡住的那个）符号是什么</b>。</p>"
       "<p>它不在乎符号是汉字、英文单词，还是 A/C/G/T。所以把基因组喂进去，同一套方法照样跑 —— "
       "碱基像字符，基因像句子，基因组像语料。</p>",
  fig=k.compare(("自然语言", ["几万个汉字/词", "字 → 句 → 文章"]),
                ("生物序列", ["4 个碱基 / 20 个氨基酸", "碱基 → 基因 → 基因组"])),
  cap="换的只是字母表，流程一模一样"),
 idea=dict(
  text="<p>为什么用生物数据学大模型？因为<b>字母表小到你能把中间每一步都打印出来看</b>。</p>"
       "<p>自然语言一个词表就几万维，分词器干了什么、注意力落在哪里，肉眼根本看不清；"
       "DNA 只有 4 个字母，每一步都能摊开检查。<b>学会的方法是通用的，换回文本任务直接能用。</b></p>",
  fig=k.flow(["看到效果", "拆开原理", "手写验证", "换个领域复用"],
             labels=["为什么", "真的吗", "搬过去"], kinds=["hi", "n", "n", "hi"]),
  cap="这门课的推进方式：先跑通，再拆开，最后手写一遍确认"),
 run="pip install -r scripts/requirements-course.txt",
 runnote="这份清单钉死了 20 个版本，是全课程实测结果的产生环境。"),

dict(num="0.2", title="环境安装", nb="0.2-setup-env.ipynb",
 hook="国内最顺的一条路：<b>魔搭自带的免费 Notebook</b>，什么都不用装。",
 concept=dict(
  text="<p>跑大模型要三样东西：<b>Python 包、模型权重、算力</b>。装环境的全部麻烦都来自后两样太大、"
       "而且默认都放在国外。</p>"
       "<p>所以「装环境」的真实含义是：<b>把下载源换到国内，把缓存放到够大的盘上。</b></p>",
  fig=k.stack([("Python 包", "pip，几百 MB"), ("模型权重", "几百 MB ~ 几十 GB"),
               ("算力", "CPU 能跑大半，GPU 更快")],
              note="越往下越贵，也越容易卡住"),
  cap="三层依赖，麻烦集中在下面两层"),
 idea=dict(
  text="<p>五条路都能用，但差别很大。实测在魔搭 Notebook 上 "
       "<b><code>huggingface.co</code> 和 <code>github.com</code> 都是不通的</b>（TIMEOUT），"
       "而魔搭自己的源秒连。</p>"
       "<p>所以结论很直接：<b>国内就用魔搭 Notebook，别折腾</b>。免费 CPU 实例长期有效，GPU 有 36 小时额度。</p>",
  fig=k.bars([("魔搭源", 100, "hi"), ("github codeload", 2, "bad"), ("huggingface.co", 0, "bad")],
             unit=" 分"),
  cap="同一台魔搭实例上三个源的可达性（实测）"),
 run="from modelscope import dataset_snapshot_download\nd = dataset_snapshot_download('RflyUT/dnagpt2-course')",
 runnote="实测 13.8 秒拿到全套 113 本 notebook。"),

dict(num="0.3", title="魔搭快速上手", nb="0.3-modelscope-quickstart.ipynb",
 hook="两行 <code>patch_hub()</code>，让写着 HuggingFace 标准代码的程序从国内直接跑通。",
 concept=dict(
  text="<p>魔搭是国内的模型与数据托管平台，和 HuggingFace 一一对应：模型库、数据集库、创空间。</p>"
       "<p>关键在于<b>它的 API 是和 transformers 兼容的</b> —— 你不需要改正文代码，只需要把"
       "「去哪儿下载」这一层换掉。</p>",
  fig=k.flow([("你的代码", "标准 HF 写法"), ("下载层", "被替换"), ("魔搭", "国内直连")],
             labels=["不改", "patch"], kinds=["n", "hi", "ok"]),
  cap="只换中间那一层，上层代码一个字都不动"),
 idea=dict(
  text="<p>四种换源办法里，前三种都要改正文（改环境变量、改 repo_id、先手动下载再加载），"
       "<b>只有打补丁这一种能让同一份代码两边都跑</b>。</p>"
       "<p>还有一条纪律：<b>token 绝不写进 notebook</b>。进了 git 历史就删不掉，只能去平台吊销。"
       "全课程统一从环境变量读。</p>",
  fig=k.compare(("改正文的三种办法", ["改环境变量", "改 repo_id", "先下载再加载"]),
                ("打补丁", ["正文保持标准写法", "一份代码两边都能跑"])),
  cap="代价差别在于：正文代码要不要被改"),
 run="from modelscope import patch_hub\npatch_hub()   # 之后照常 from_pretrained(...) 即可",
 runnote="之后所有 transformers 的下载都会走魔搭。"),

dict(num="0.4", title="PyTorch 速成", nb="0.4-pytorch-crash-course.ipynb",
 hook="只要四件事：张量、广播、自动求导、一个训练循环。",
 concept=dict(
  text="<p>深度学习框架干的事可以压成一句：<b>你写前向计算，它帮你算梯度。</b></p>"
       "<p>张量是带维度的数组；广播让不同形状的张量能直接运算；自动求导记录你做过的运算，"
       "反过来算出每个参数该往哪个方向调。</p>",
  fig=k.flow(["前向：算出 loss", "反向：算梯度", "更新参数"],
             labels=["backward()", "step()"], kinds=["n", "hi", "ok"]),
  cap="训练循环的三步，框架只帮你做中间那步"),
 idea=dict(
  text="<p>真正要记的不是 API，是<b>两个不报错的坑</b>：</p>"
       "<p>① <b>广播会掩盖 bug</b> —— 形状 (N,1) 和 (N,) 相减会变成 (N,N)，loss 照样算出一个数。<br>"
       "② <b>忘了 <code>zero_grad()</code> 不报错</b> —— 梯度会一直累加，等效于学习率越来越大。</p>"
       "<p>这就是整门课反复讲的那件事：<b>「没报错」离「对了」很远。</b></p>",
  fig=k.compare(("会报错的错", ["形状对不上", "类型不匹配", "显存不够"]),
                ("不报错的错", ["广播成了 (N,N)", "梯度没清零", "标签全是同一个值"])),
  cap="右边这一类才是真正花时间的"),
 run="loss.backward(); print(w.grad)   # 和数值微分对一下，确认梯度是对的",
 runnote="给 autograd 配一个阳性对照：用 (f(w+e)-f(w-e))/2e 验证，相对误差应当小于 1e-6。"),

dict(num="0.5", title="章末习题", nb="0.5-interview-quiz.ipynb",
 hook="8 道面试高频题，答案分两层：<b>通行答案</b> + <b>本课程实测</b>。",
 concept=dict(
  text="<p>每章最后一节都是习题，但不考课程内容的复述，<b>考的是面试和比赛里会怎么问</b>。</p>"
       "<p>答案给两层：面试官想听的那个版本，以及这门课量出来的数据对它的修正。</p>",
  fig=k.stack([("通行答案", "背得出来"), ("本课程实测", "能说出一个自己量过的数")],
              note="第二层才是这门课能给、题库给不了的"),
  cap="每章习题答案的两层结构"),
 idea=dict(
  text="<p>举一个：<b>「一个 1.5B 模型全参微调要多少显存？」</b></p>"
       "<p>通行答案是每参数 16 字节（参数 4 + 梯度 4 + Adam 两个动量各 4），1.5e9 × 16 = 24×10⁹ 字节。</p>"
       "<p>实测补的那一句：<b>那是 22.4 GiB，而显卡标的 24 GB 是 24 GiB</b> —— 装得下模型状态，"
       "只剩 1.6 GiB 给激活值，所以实际还是会 OOM。</p>",
  fig=k.bars([("参数 fp32", 6, "n"), ("梯度 fp32", 6, "n"),
              ("Adam 动量 ×2", 12, "hi"), ("激活值（另算）", 8, "bad")], unit=" GB"),
  cap="1.5B 模型的显存构成：优化器状态才是大头"),
 run="python3 -c \"print(1.5e9*16/1024**3, 'GiB')\"",
 runnote="先算再改 —— OOM 是预算问题，不是运气问题。"),
]
