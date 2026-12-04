# 从头学习大模型：以生物序列数据为载体

> 一门**通用大模型课程**。生物序列只是教学载体 —— 把 DNA 和蛋白质当成一种"只有 4 个字母或 20 个字母的语言"，
> 你学到的分词、预训练、微调、对齐、部署，全部是可以直接搬到任何文本任务上的东西。

**15 章 · 113 本 Jupyter notebook · 图 + 文字 + 代码 · 每章末尾一本常见面试题 · 全程走魔搭（ModelScope），国内直连**

---

## 这门课和别的大模型课不一样的地方

**每一节都先写下编号预判，再去实测，数据推翻预判时两个版本都留在正文里。**

这不是写作风格，是课程的主要内容。十四章一共写了上百条预判，其中几十条被我自己的数据推翻 ——
而被推翻的过程比正确的结论有用得多。举几个真实的例子：

| 看起来很对的说法 | 实测 |
|---|---|
| "报错先看最后一行" | 六个真实报错里，末行提到你自己代码中任何名字的只有 **1/6** |
| "先用一个 batch 过拟合，过不了就是管道有问题" | 把标签**完全打乱**照样 60 步压到 loss 0.0013、准确率 1.0000 |
| "用 SOTA 预训练模型总比朴素方法强" | `3–4-mer 频率 + 逻辑回归` **0.8900** 打赢 DNABERT 一代的 **0.8420** |
| "生成的序列氨基酸组成像真的，说明模型学到了东西" | bigram 采样器的组成比**两批真实蛋白之间**还接近 |
| "按同源性划分数据集" | 实测随机划分和分组划分只差 **0.0001** —— 这是条**有条件**的建议 |

所以这门课反复在讲同一件事：

> **"没报错"离"对了"很远。** 一个数必须和一个"什么都没学到"的参照物同屏出现。

---

## 在线阅读（不用装任何东西）

**👉 [魔搭灵感流 · RflyUT/biollm-course](https://modelscope.cn/gallery/RflyUT/biollm-course)**

113 本 notebook 渲染成的静态站点，**一节一页**，左侧有按章折叠、可搜索的课程目录，国内直连。
想先看看这门课讲什么、再决定要不要跑代码的，从这里开始最省事。

> 这个站点由 [`scripts/build_site.py`](scripts/build_site.py) 从 notebook 生成。
> 上线这一版用的是 `--flat --inline --entry 00-setup.html`：
> 114 页、CSS/JS 内联（无外部依赖）、单页平均 112 KB。
>
> 两个参数是被平台逼出来的，记在这里省得下次再撞：
> **①** 创建作品的上传框一次最多 100 个文件，而一节一页是 116 个（含 `_static` 两个）——
> `--inline` 把样式和脚本内联掉降到 114，剩下的从代码工作区补
> （见下面[「怎么把站点发到灵感流」](#怎么把站点发到灵感流流程备忘)，那条路不限 100 个）。
> **②** 灵感流创建之后**改不了入口文件**，它默认取字母序第一个。
> 所以 `--entry` 反过来把**首页**命名成 `00-setup.html`，让那个默认值正好指向首页。

### 另一套：轻量版（短剧式）

**👉 [魔搭灵感流 · RflyUT/biollm-course-lite](https://modelscope.cn/gallery/RflyUT/biollm-course-lite)**

> 全站 114 页已经传齐。创建表单一次只收 100 个，剩下的 14 节是在代码工作区补的 ——
> 流程见下面[「怎么把站点发到灵感流」](#怎么把站点发到灵感流流程备忘)。

同一个章节结构，**114 节，每节 3 分钟读完**，只讲两件事：

```
概念    —— 最简单最直接的说法 + 一张图
思路    —— 方法从哪来、最硬核的是什么 + 一张图
跑一下  —— 最小复现，一行命令
提示词  —— 一段能直接贴给 AI 的话，把这一节真做一遍
想深入  —— 指向这一节的 notebook（完整版交给页尾那个显眼的按钮）
```

「提示词」是闭环的那一环：前三块让你看懂，这一块让你做出来。
114 条提示词每条都把本节的那个对照组或那个坑写了进去 ——
贴给 AI 跑出来的才是这门课教的东西，而不是一份普通教程。

不讲具体的函数、类和编程流程 —— 真要动手的，上面那套完整版一个字都没少。

那 114 个「跑一下」代码块另外收成了**一本** notebook：
[`lite/lite-run-all.ipynb`](lite/lite-run-all.ipynb)（242 格，`scripts/build_lite_nb.py` 生成）。
不是 113 本的压缩版 —— 轻量版本来就不讲代码流程，这本只是把散在网页里的最小复现
收到一处，能搜能改能跑。装环境、下载数据、纯算术那几格直接能跑；多数片段要接
本节自己的上下文，所以每格上面都挂着那一节完整版 notebook 的链接。

```bash
python3 scripts/build_lite.py course_lite --entry 00-setup.html
```

> 由 [`scripts/build_lite.py`](scripts/build_lite.py) 生成，内容写在
> [`scripts/lite_content/`](scripts/lite_content/)（一章一个 `.py`）。
> 五个区块各有一个描边图标和一种颜色（原来的 ①②③ 圈数字太小、彼此太像）。
> 226 张图全部是 [`scripts/svgkit.py`](scripts/svgkit.py) 按四种版式
> （`flow` / `compare` / `stack` / `bars`）生成的内联 SVG，颜色走 CSS 变量，
> **零外部依赖**，所以单个 html 双击就能看。单页约 21 KB。
>
> **两套站点完全独立**，互不影响：完整版 `build_site.py` → `course_site/` 从 notebook 渲染，
> 轻量版 `build_lite.py` → `course_lite/` 从 `lite_content/` 渲染。

### 第三种：两套合一（`course_all/`）

```bash
python3 scripts/build_all.py course_all
```

把轻量版和完整版打进同一个站点，**229 个文件**，入口是速成首页：

```
course_all/
  00-setup.html                           ← 入口：速成首页
  00-setup__0-0.html  …                   ← 轻量版 114 节（平铺在根）
  full/00-setup.html                      ← 完整版首页
  full/00-setup__0.1-course-intro.html  … ← 完整版 113 节
```

关键不是放在一起，是**两边同一节互相指向对方的那一节**，不是只跳首页：
轻量版 7.17 顶栏的「完整版 ↗」直接落在 `full/07-pretrain-tasks__7.17-extract-representations.html`，
反过来也一样。所以「先看三分钟，想深入就一键进完整版」是真的一键。

> 由 [`scripts/build_all.py`](scripts/build_all.py) 调两个生成器完成：
> 完整版建到 `full/` 并加 `--lite-base ..`，轻量版建到根并加 `--full-base full`。
> 实测 229 个文件、**内部断链 0**、229 页顶栏切换链接全部到位、总计 15.2 MB。

---

### 怎么把站点发到灵感流（流程备忘）

**结论先写：创建时只传入口文件那一个，之后所有文件都在代码工作区里拖进去。**
创建表单那个 100 的上限只管「出生」那一次，工作区不限文件数，也不用连运行时。

一个灵感流作品 = **一组静态文件** + **一份出生时定死的元数据**：

| 字段 | 完整版 | 轻量版 | 建完能改吗 |
|---|---|---|---|
| `Gid` | `f7a63e29-0e49-46b7-b5d2-f47bfd54558e` | `0d5e5156-4996-42a0-81d2-6a5bb8edb1b8` | — |
| `Category` | `website` | `website` | ❌ |
| **`EntryFile`** | `00-setup.html` | `00-setup.html` | ❌ |
| 文件 | 132 个 | 114 个 | ✅ 随便改 |

`Category=website` 决定它按网页渲染，`EntryFile` 决定打开看到哪一页。
**这两个改不了**，所以第一次就得定对；文件侧是个虚拟文件系统，可以有子目录。

#### 第一次：`/gallery/create`，**只传一个文件**

必填项是五个：**源文件、名称、所有者、是否公开、封面图** —— 源文件带红星，
所以**空作品建不出来**，至少得传一个。

而入口文件由平台取**字母序第一个**。两件事合起来，最省事的建法是：

> 创建时**只传 `00-setup.html` 这一个文件**，拿到 Gid，剩下的全在工作区补。

只传一个，它必然就是入口，既绕开了表单 100 个的上限，入口也不可能选错。
`--entry 00-setup.html` 这个参数就是为这一步服务的 —— 它把**首页**改成这个名字。
（名称字段是 ASCII-only。）

#### 以后每次：代码工作区

```
https://modelscope.cn/code/workspace?type=edit&gid=<上表的 Gid>
```

（也可以从作品页点「编辑源文件」进去。）**它不属于作品**，是个通用的网页 IDE，
`gid` 只是把那个作品的文件系统挂进来当一个文件夹。左边树里有两个根：

```
> ModelScope Workspace     ← 运行时实例的盘，没连运行时就是空的
> Gallery: RflyUT/xxx      ← 作品本身，要改的是这个
```

**把本机的 html 直接拖到 `Gallery:` 那一行上**，再点右上角「**提交编辑**」写回作品。
不用连运行时，不用压缩包，不用终端。

**这条路不受 100 个的限制。** 2026-12-03 实测：作品原有 100 个文件，
一次拖进 14 个 html，提交后接口报 114 个，**14 个文件的字节数与本机逐一相同**，
页面渲染正常。（完整版那 132 个文件里也有 116 个是同一分钟一次写进去的。）

所以日常就两步：

```bash
python3 scripts/build_lite.py course_lite --entry 00-setup.html   # 或 build_site.py
```

然后把 `course_lite/` 里的 html 全选，拖进工作区的 `Gallery:` 根，点「提交编辑」。
入口文件名始终保持 `00-setup.html` 不动，就不会再碰上那个坑。

> **不需要连运行时。** 曾经以为要「连运行时 → 传 zip → 终端解压 → 拷进作品」，
> 实测是多余的四步 —— 直接拖文件就行。
>
> 运行时的作用是给你终端和一台 DSW 实例的盘，但**终端操作的是实例盘**
> （`/mnt/workspace`），够不着作品的文件系统（那是 VS Code 的虚拟 FS），
> 就是上面两个根的区别。所以它解决不了上传，只在你要真跑代码时才有用。
>
> 传 zip 进去会不会自动解压，仍然没验过 —— 既然平铺拖拽已经够了，也不用验了。

---

## 快速开始

### 0. 国内用户：直接用魔搭免费 Notebook ⭐

这门课的模型和数据全在魔搭，所以**最顺的一条路是魔搭自己的免费 Notebook**
（免费 24G GPU 36 小时 + CPU 实例长期有效）：

1. 打开 https://modelscope.cn/my/mynotebook ，绑定阿里云账号，启动实例
2. 在里面开个终端或 notebook，一行拿到全套课程：

```python
from modelscope import dataset_snapshot_download
course = dataset_snapshot_download("RflyUT/dnagpt2-course")   # 实测 13.8 秒，113 本 notebook
```

平台已经预装了 torch / transformers / datasets / modelscope / peft / trl，**不用装任何东西**。

> ⚠️ 那台机器上 **`huggingface.co` 和 `github.com` 都是不通的**（实测 TIMEOUT）。
> 这正是本课程 0.3 节那两行 `patch_hub()` 的用武之地 ——
> **在一台 huggingface.co 超时的机器上，写着 HF 标准代码的 notebook 照样跑通**（已实测）。
> 另外只有 `/mnt/workspace` 是持久化的，单次最长 10 小时、空闲 1 小时自动关。
> 细节全在 [0.2 环境安装](00-setup/0.2-setup-env.ipynb) 的「方案零」。

### 1. 装环境（本地 / 其他云）

```bash
pip install -r scripts/requirements-course.txt
```

这份清单钉死了 20 个版本（torch 2.8.0 / transformers 4.57.6 / trl 0.24.0 …），
是本课程全部实测结果的产生环境。**版本很重要** —— 第 14.3 节记录了 6 处结论会随库版本改变的地方。

### 2. 打开第一本

```bash
jupyter lab 00-setup/0.1-course-intro.ipynb
```

每本 notebook 开头都有一个**统一的环境 cell**，自动装缺的依赖、把模型源切到魔搭。
不需要 HuggingFace 账号，也不需要任何 token —— 课程用到的模型和数据集都是魔搭上的公开仓库。

### 3. 卡住了就翻第 14 章

`14-troubleshooting/14.5-error-lookup.ipynb` 是一张查阅表：
按报错信息查（15 条）、按"不报错但结果不对"查（27 条 + 5 条工具自身的坑）、按管道阶段查。
每一条都标了它出自课程哪一节。

开训之前还可以跑一遍体检：

```python
import sys; sys.path.insert(0, "scripts")      # 在仓库根目录下运行
from course_doctor import doctor

doctor(tok, model, texts=train_texts, labels=train_labels,
       eval_texts=test_texts, eval_labels=test_labels, max_length=128)
```

它把"不报错的错"变成"会报错的错"——10 项检查，每条都对应课程里一个真实踩过的坑。

---

## 课程地图

| 章 | 目录 | 内容 | 本数 |
|---|---|---|---|
| **0** | [`00-setup/`](00-setup/) | 环境准备与魔搭入门；PyTorch 速成 | 5 |
| **1** | [`01-biodata/`](01-biodata/) | 读懂生物序列数据（给程序员的分子生物学） | 4 |
| **2** | [`02-transformer/`](02-transformer/) | Transformer 原理与 Transformers 库 | 7 |
| **3** | [`03-datasets/`](03-datasets/) | 数据集处理：Datasets 库 | 5 |
| **4** | [`04-tokenizer/`](04-tokenizer/) | 分词器：Tokenizers 库 | 6 |
| **5** | [`05-finetune-cls/`](05-finetune-cls/) | 分类微调：第一个完整训练 | 5 |
| **6** | [`06-hub/`](06-hub/) | 模型分享与魔搭 Hub | 4 |
| **7** | [`07-pretrain-tasks/`](07-pretrain-tasks/) | 从零预训练与任务全景 | 21 |
| **8** | [`08-data-quality/`](08-data-quality/) | 数据质量与标注 | 7 |
| **9** | [`09-sft/`](09-sft/) | 指令微调 | 7 |
| **10** | [`10-scaling/`](10-scaling/) | 训练工程：分布式与持续预训练 | 9 |
| **11** | [`11-alignment/`](11-alignment/) | 对齐与推理模型（DPO / GRPO） | 9 |
| **12** | [`12-demo/`](12-demo/) | 模型演示：Gradio 与魔搭创空间 | 9 |
| **13** | [`13-sota-kaggle/`](13-sota-kaggle/) | SOTA 模型、Kaggle 实战与结业项目 | 9 |
| **14** | [`14-troubleshooting/`](14-troubleshooting/) | 排错、调试与求助（工具箱） | 6 |

每章最后一本是**常见面试题**（`X.N-interview-questions.ipynb`），共 15 本：

| 部分 | 内容 |
|---|---|
| 一、面试高频题 | 8–10 题。答案分两层：**通行答案**（面试官想听的）+ **本课程实测**（这门课量出来的数据对它的修正） |
| 二、动手题 | 1–2 题，纯 numpy / torch，**不下载模型、不用 GPU**，全部 15 本跑完一共 29 秒 |
| 三、面试答题要点 | 一张表，「别只说 X，要补这一句 Y」 |

第二层才是重点。很多面试题的标准答案是背的，而这门课能让你说出一个**自己量过的数**：

| 常见问法 | 通行答案 | 本课程实测补的那一句 |
|---|---|---|
| 为什么要除以 √d_k | 控制点积方差，防 softmax 梯度消失 | 缩放因子是 **Key 维度**的平方根，**和序列长度无关** |
| 困惑度越低越好吗 | 是 | 分词器不同**不可比**；换 bits/碱基后，有个模型比信息论下限还低 **25 倍** |
| 过拟合一个 batch | 必做的管道检查 | **单侧检验** —— 标签完全打乱照样压到 loss 0.0013、准确率 1.0000 |
| LoRA 的 r 越大越好吗 | 看任务 | **r 和 alpha 不独立**；alpha/r 缩放下 r 变大会压低有效更新幅度（实测 `‖ΔW‖` 5.12 → 1.28） |
| 生物数据要按同源划分 | 必须 | **条件建议**；实测随机 − 分组 = **−0.0001**，因为 94.8% 的同源组内标签是混合的 |

> 第 7、8、9、11、12 章的小结 notebook 里**另有一套 10 题小测验**，考的是本课程自己的实测结论。
> 两套互补：小结里那套问「这门课量出了什么」，常见面试题那套问「面试和比赛里会怎么问」。

---

**[📋 COURSE_OUTLINE.md](COURSE_OUTLINE.md)** —— 完整大纲，**每一节的实测结论都写在里面**。
想知道某一章到底量出了什么，看这份，比翻 notebook 快。

课程结构参照 [HuggingFace LLM Course](https://huggingface.co/learn/llm-course/zh-CN/chapter0/1)，
有三处顺序调整（数据和分词提到微调之前、HF 1+2 合并、"寻求帮助"挪到最末），理由写在大纲开头。

---

## 课程数据与模型

全部在魔搭 [`RflyUT`](https://modelscope.cn/organization/RflyUT) 组织下，**公开仓库，下载不需要 token**。

### 数据集

| 数据集 | 内容 | 用在 |
|---|---|---|
| `RflyUT/biollm-pretrain-dna` | 10 万条 DNA 序列 | ch4, ch7 |
| `RflyUT/biollm-pretrain-protein` | 10 万条蛋白质序列 | ch4, ch7 |
| `RflyUT/biollm-dna-protein-interaction` | 1.6 万条序列对（二分类） | ch5, ch7 |
| `RflyUT/biollm-protein-stability` | 6.9 万条回归数据 | ch7, ch11 |
| `RflyUT/biollm-gene-instruction` | 19.8 万条指令数据（4 个任务） | ch9 |

```python
from modelscope import dataset_snapshot_download
from datasets import load_dataset

d = dataset_snapshot_download("RflyUT/biollm-pretrain-dna")
ds = load_dataset("text", data_files=f"{d}/dna_1g.txt", split="train")
```

### 模型

镜像的第三方模型：`DNABERT-2-117M`、`DNA_bert_6`、`ProtGPT2`、`caduceus-ps-seqlen-131k-d256-l16`、`hyenadna-small-32k-seqlen-hf`

课程自己训出来的：`biollm-dna-bert-small`、`biollm-protein-lm-small`、`biollm-promoter-demo`

> **数据只用公开的生物序列数据**，不涉及个人数据，也不涉及任何湿实验数据。
> 蛋白质序列来自 UniProt（CC BY 4.0），署名写在各数据集卡片里。

---

## 关于算力

这门课的实测是在一台 **Apple Silicon Mac** 上跑完的，所以：

- **每一节都能在笔记本上跑完**，规模参数（样本数、步数、生成长度）都压到了几分钟到几十分钟的量级。
- 需要大规模才有意义的部分，正文给出代码和验证方法，并**明确声明未实测**，同时附一张
  "搬到 GPU 服务器要改哪几个参数"的表。
- 有两处本机限制被写进了正文，因为它们本身就是知识点：
  **MPS + 填充 + SDPA 会静默输出垃圾**（第 9.1 节，必须 `attn_implementation="eager"`）；
  **统一内存机器超长序列不抛 OOM 而是换页**，表现为 0% CPU 卡住（第 13.5 / 14.1 节）。

想换到 GPU 服务器：把各节"搬到服务器"那张表里的参数调大即可，代码不用改。

---

## 仓库里的其他东西

| 路径 | 是什么 |
|---|---|
| [`COURSE_OUTLINE.md`](COURSE_OUTLINE.md) | 完整大纲 + 每节实测结论 |
| [`MODELSCOPE_GUIDE.md`](MODELSCOPE_GUIDE.md) | 魔搭使用指南（镜像、缓存、上传） |
| [`MIRROR_PLAN.md`](MIRROR_PLAN.md) | 镜像台账 + **踩坑过程记录**。想看"这些结论是怎么被推翻的"，看这份 |
| `scripts/course_doctor.py` | 开训前的管道体检，10 项检查 |
| `scripts/check_notebooks.py` | notebook 五道校验（语法 / placeholder / 交叉引用 / 表格列数 / 仓库代码是否等于已执行代码） |
| `scripts/requirements-course.txt` | 钉死 20 个版本的实测环境 |
| `scripts/download_data.py` | 从魔搭批量拉取课程数据 |
| `.env.example` | 环境变量模板。**只有上传模型才需要 token**；复制成 `.env` 填写，`.env` 已被 gitignore |

> ⚠️ **token 绝不写进 notebook。** 全课程统一 `os.environ.get("MODELSCOPE_API_TOKEN")`，
> 上传代码都由 `CAN_UPLOAD = TOKEN is not None` 守着。这条纪律的理由写在第 0.3 节。

---

## 原 dnagpt2 项目的内容

本仓库是从 [maris205/dnagpt2](https://github.com/maris205/dnagpt2) 发展来的。
下面这 5 个目录是**原项目的内容，不属于本课程**，保留在这里供对照：

`01-data_env/`　`02-gpt2_bert/`　`03-gene-task/`　`04-gene-sft/`　`05-sota-model/`

注意它们的编号和课程章节会撞车（比如 `01-` 和 `02-` 各有两个目录）——
**课程请走上面那张地图里的目录名**。另外 `05-sota-model/` 的 6 本 notebook 是空文件
（每本 1 个 cell、0 个字符），所以第 13 章是从零写的，不是改编。

> ⚠️ **这 5 个目录只保留了 notebook 和图，数据文件和训练产物已从仓库历史中移除**
> （`01-data_env/data/`、`03-gene-task/data/`、`04-gene-sft/{train_data,sft_data,data}/`、
> 各个 `*_dict/` 分词器等，合计 408 MB）。原因：它们占了克隆体积的 97%，而**本课程一个都不用** ——
> 课程的数据全部从魔搭 dataset 拉取（见上面「课程数据与模型」）。
> 所以这 5 个目录里的 notebook **按原样是跑不起来的**，它们在这里只供阅读对照。
> 对应的公开数据在魔搭：`RflyUT/biollm-pretrain-dna`、`RflyUT/biollm-pretrain-protein`、
> `RflyUT/biollm-dna-protein-interaction` 等。

原项目的英文说明保留在 [`README-dnagpt2-upstream.md`](README-dnagpt2-upstream.md)。

> 📦 **B 站课程的原始版本完整保留在 [`bilibili-course`](../../tree/bilibili-course) 分支**（本课程开始之前的仓库原状）。
> 本分支（`main`）是新课程。

---

## 许可

课程内容（notebook 与文档）沿用原仓库许可。
蛋白质序列数据来自 UniProt，**CC BY 4.0**，署名见各数据集卡片。
镜像的第三方模型各自遵循其原始许可，见对应模型卡片。
