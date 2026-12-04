#!/usr/bin/env python3
"""把课程的 113 本 notebook 生成一个静态站点（魔搭灵感流 Category=website 用）。

用法:
    python3 scripts/build_site.py [输出目录]      # 默认 course_site/

产物:
    <out>/index.html                 入口页（灵感流的 EntryFile 指这里）
    <out>/_static/style.css
    <out>/<章目录>/<节>.html          每本 notebook 一页

设计取舍（写下来是因为它们都影响可用性）:
  * 不下载任何资源到本地：课程 notebook 实测 0 处图片引用，所以只差公式。
    MathJax 用 CDN 固定版本引用 —— 离线机器上公式会退化成 LaTeX 源码，正文会提示。
  * 侧边栏按章折叠 + 纯前端搜索，不依赖任何框架（113 节平铺会没法用）。
  * 代码高亮用 pygments 在构建时生成 CSS，不引外部样式。
"""
import json, os, re, sys, html, shutil

CHAPTERS = [
    ("00-setup",           "第 0 章　环境准备与魔搭入门"),
    ("01-biodata",         "第 1 章　读懂生物序列数据"),
    ("02-transformer",     "第 2 章　Transformer 原理与 Transformers 库"),
    ("03-datasets",        "第 3 章　数据集处理：Datasets 库"),
    ("04-tokenizer",       "第 4 章　分词器：Tokenizers 库"),
    ("05-finetune-cls",    "第 5 章　分类微调：第一个完整训练"),
    ("06-hub",             "第 6 章　模型分享与魔搭 Hub"),
    ("07-pretrain-tasks",  "第 7 章　从零预训练与任务全景"),
    ("08-data-quality",    "第 8 章　数据质量与标注"),
    ("09-sft",             "第 9 章　指令微调"),
    ("10-scaling",         "第 10 章　训练工程：分布式与持续预训练"),
    ("11-alignment",       "第 11 章　对齐与推理模型"),
    ("12-demo",            "第 12 章　模型演示：Gradio 与魔搭创空间"),
    ("13-sota-kaggle",     "第 13 章　SOTA 模型、Kaggle 实战与结业项目"),
    ("14-troubleshooting", "第 14 章　排错、调试与求助"),
]

BRAND = "从头学习大模型 · 以生物序列数据为载体"
GITHUB = "https://github.com/maris205/dnagpt2"
MATHJAX = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"

# 合并站点时用：轻量版放在同一个站点的哪个相对路径下（例如 ".."）。
# None 表示不出「速成版」这个切换链接。
LITE_BASE = None


def lite_link(chdir=None, num=None):
    """同一节在轻量版里的地址。轻量版的文件名是 章节目录__节号(点换成横线).html。"""
    if not LITE_BASE:
        return ""
    tail = f"{chdir}__{num.replace(chr(46), chr(45))}.html" if (chdir and num) else "00-setup.html"
    return f'<a class="sw" href="{LITE_BASE}/{tail}">速成版 ↗</a>'


def lite_cta(chdir=None, num=None):
    """页尾右下角的速成版入口，和轻量版那边的「完整版」按钮对称。

    顶栏的 .sw 链接太轻，读完一节不会特意回头找 —— 两个方向都得有个撞得上的出口。
    """
    if not LITE_BASE:
        return ""
    if chdir and num:
        tail = f"{chdir}__{num.replace(chr(46), chr(45))}.html"
        lab, sub = "看这一节的速成版 ↗", "三分钟读完：一句话 + 两张图 + 一条提示词"
    else:
        tail = "00-setup.html"
        lab, sub = "看速成版 ↗", "114 节，每节 3 分钟；先搞懂再决定要不要深入"
    return (f'<aside class="cta"><a href="{LITE_BASE}/{tail}">{lab}'
            f'<span>{html.escape(sub)}</span></a></aside>')


def secnum(fn):
    m = re.match(r"(\d+)\.(\d+)-", os.path.basename(fn))
    return (int(m.group(1)), int(m.group(2))) if m else (999, 999)

def collect():
    import glob
    out = []
    for d, title in CHAPTERS:
        nbs = sorted(glob.glob(os.path.join(d, "*.ipynb")), key=secnum)
        items = []
        for f in nbs:
            base = os.path.basename(f)[:-6]
            nb = json.load(open(f, encoding="utf-8"))
            t = None
            for c in nb["cells"]:
                if c["cell_type"] == "markdown":
                    for ln in "".join(c["source"]).split("\n"):
                        if ln.strip().startswith("# "):
                            t = ln.strip()[2:].strip(); break
                if t: break
            anchor = "s" + ".".join(str(x) for x in secnum(f)).replace(".", "-")
            items.append(dict(path=f, slug=base, chdir=d, href=f"{d}/{base}.html",
                              flat_href=f"{d}__{base}.html",
                              chap_href=f"{d}.html#{anchor}", anchor=anchor,
                              num=".".join(str(x) for x in secnum(f)),
                              title=t or base))
        out.append(dict(dir=d, title=title, items=items))
    return out

def sidebar(chapters, cur_href, per_chapter=False):
    parts = ['<aside class="sidebar"><input class="search" type="search" placeholder="搜索章节…" aria-label="搜索章节">',
             '<h2>课程目录</h2>']
    for ch in chapters:
        open_ = any(it["href"].split("#")[0] == cur_href.split("#")[0] for it in ch["items"])
        parts.append(f'<details class="chap"{" open" if open_ else ""}>')
        head = html.escape(ch["title"])
        if per_chapter:
            head = f'<a class="chaplink" href="{ch["dir"]}.html">{head}</a>'
        parts.append(f'<summary>{head} <span class="cnt">{len(ch["items"])}</span></summary><ul>')
        for it in ch["items"]:
            depth = cur_href.count("/")   # flat 模式下为 0
            rel = ("../" * depth) + it["href"]
            cls = ' class="active"' if it["href"] == cur_href else ""
            parts.append(f'<li><a{cls} href="{rel}">{html.escape(it["title"])}</a></li>')
        parts.append("</ul></details>")
    parts.append('<p class="empty">没有匹配的章节</p></aside>')
    return "\n".join(parts)

SHELL = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — {brand}</title>
{css}
<script>window.MathJax={{tex:{{inlineMath:[['$','$'],['\\\\(','\\\\)']],displayMath:[['$$','$$'],['\\\\[','\\\\]']]}},options:{{enableMenu:false}}}};</script>
<script defer src="{mathjax}"></script>
</head><body>
<header class="topbar">
  <button class="menu" aria-label="打开目录">☰</button>
  <a class="brand" href="{root}{home}">{brand}</a>
  <nav class="toplinks">
    {switch}<a href="{github}" target="_blank" rel="noopener">GitHub</a>
  </nav>
</header>
{sidebar}
<main>
{crumb}
<article class="notebook">{body}</article>
{nav}
</main>
{js}
</body></html>
"""


def fix_links(body, it, nbmap):
    """把 notebook 之间的 .ipynb 链接改写成站内页面；仓库里的其他文件指向 GitHub。

    为什么需要：正文里的「下一节」「见 x.y 节」全是 `*.ipynb` 相对链接，
    直接转成 HTML 后它们会 404（实测 148 处）。

    两个基准不能混：链接是**相对 notebook 原始目录**写的（it["chdir"]），
    而输出路径取决于站点布局（分目录 or 扁平），所以解析用前者、算相对路径用后者。
    扁平模式下第一版就是混了这两个，126 处没改到。
    """
    srcdir = it["chdir"]
    pagedir = os.path.dirname(it["href"])
    def rep(m):
        attr, u = m.group(1), m.group(2)
        if u.startswith(("http://", "https://", "#", "mailto:", "data:", "_static/")):
            return m.group(0)
        frag = ""
        if "#" in u:
            u, frag = u.split("#", 1); frag = "#" + frag
        tgt = os.path.normpath(os.path.join(srcdir, u))
        if tgt in nbmap:                      # 站内的另一本 notebook
            dst = nbmap[tgt]
            rel = os.path.relpath(dst, pagedir) if pagedir else dst
            return f'{attr}="{rel}{frag}"'
        if os.path.exists(tgt):               # 仓库里真实存在的其他文件 -> GitHub
            return f'{attr}="{GITHUB}/blob/main/{tgt}{frag}"'
        return m.group(0)
    return re.sub(r'(href|src)="([^"]+)"', rep, body)

def build(outdir="course_site", flat=False, per_chapter=False, inline=False, entry=None):
    """flat    : 所有页面平铺在一个目录（`<章>__<节>.html`），便于网页端一次多选上传。
    per_chapter : 一章一页（文件少，但单页很长）。
    inline  : 把 CSS/JS 内联进每一页，不再生成 _static/ —— 少两个文件，
              而且每页自包含，分批上传也不会因为缺样式而半残。
    entry   : 首页的文件名。默认 index.html；魔搭灵感流创建后**改不了入口文件**，
              它默认取字母序第一个，所以可以反过来把首页命名成那个名字。"""
    from nbconvert import HTMLExporter
    from pygments.formatters import HtmlFormatter

    chapters = collect()
    total = sum(len(c["items"]) for c in chapters)
    if flat:
        for ch in chapters:
            for it in ch["items"]:
                it["href"] = it["flat_href"]
    elif per_chapter:
        for ch in chapters:
            for it in ch["items"]:
                it["href"] = it["chap_href"]
    order = [it for c in chapters for it in c["items"]]
    if os.path.isdir(outdir):
        shutil.rmtree(outdir)
    os.makedirs(os.path.join(outdir, "_static"), exist_ok=True)

    nbmap = {os.path.normpath(it["path"]): it["href"] for it in order}
    pyg = HtmlFormatter(style="friendly").get_style_defs(".highlight")
    home = entry or "index.html"
    # 注意：CSS 里有大量 {}，不能走 str.format，所以这里用函数直接拼。
    _css_inline = "<style>\n" + CSS + "\n" + pyg + "\n</style>"
    _js_inline = "<script>\n" + JS + "\n</script>"

    def assets(up):
        if inline:
            return _css_inline, _js_inline
        return (f'<link rel="stylesheet" href="{up}_static/style.css">',
                f'<script src="{up}_static/site.js" defer></script>')

    exp = HTMLExporter(template_name="basic")
    exp.exclude_input_prompt = True
    exp.exclude_output_prompt = True

    if per_chapter:
        # 一章一页：合并该章全部 notebook，小节用锚点。
        # 动机很具体 —— 魔搭创建作品的上传框**最多 100 个文件**，
        # 而一节一页是 116 个。合并后 15 章页 + 首页 + 2 个静态文件 = 18 个。
        for ci, ch in enumerate(chapters):
            secs = []
            toc = ['<nav class="chaptoc"><b>本章小节</b><ol>']
            for it in ch["items"]:
                body, _ = exp.from_filename(it["path"])
                body = fix_links(body, it, nbmap)
                secs.append(f'<section id="{it["anchor"]}" class="sec">\n'
                            f'<div class="secnum">{it["num"]}</div>\n'
                            f'<article class="notebook">{body}</article>\n'
                            f'<p class="backtop"><a href="#top">↑ 回到本章顶部</a></p></section>')
                toc.append(f'<li><a href="#{it["anchor"]}">{html.escape(it["title"])}</a></li>')
            toc.append("</ol></nav>")
            crumb = (f'<div class="crumb" id="top"><a href="{home}">课程首页</a> / '
                     f'{html.escape(ch["title"])}</div>'
                     f'<h1 class="page-title">{html.escape(ch["title"])}</h1>')
            prev_ = chapters[ci-1] if ci else None
            next_ = chapters[ci+1] if ci+1 < len(chapters) else None
            nav = [lite_cta(), '<nav class="pager">']
            nav.append(f'<a class="prev" href="{prev_["dir"]}.html">← {html.escape(prev_["title"])}</a>' if prev_ else "<span></span>")
            nav.append(f'<a class="next" href="{next_["dir"]}.html">{html.escape(next_["title"])} →</a>' if next_ else "<span></span>")
            nav.append("</nav>")
            page = SHELL.format(title=html.escape(ch["title"]), brand=html.escape(BRAND), switch=lite_link(),
                                root="", home=home, css=assets("")[0], js=assets("")[1], mathjax=MATHJAX, github=GITHUB,
                                sidebar=sidebar(chapters, ch["dir"] + ".html", per_chapter=True),
                                crumb=crumb + "\n" + "\n".join(toc),
                                body="\n".join(secs), nav="\n".join(nav))
            open(os.path.join(outdir, ch["dir"] + ".html"), "w", encoding="utf-8").write(page)
    else:
        for i, it in enumerate(order):
            body, _ = exp.from_filename(it["path"])
            body = fix_links(body, it, nbmap)
            sub = os.path.dirname(it["href"])
            if sub:
                os.makedirs(os.path.join(outdir, sub), exist_ok=True)
            ch = next(c for c in chapters if c["dir"] == it["chdir"])
            up = "" if flat else "../"
            crumb = (f'<div class="crumb"><a href="{up}{home}">课程首页</a> / '
                     f'{html.escape(ch["title"])} / {html.escape(it["title"])}</div>')
            prev_ = order[i-1] if i else None
            next_ = order[i+1] if i+1 < len(order) else None
            nav = [lite_cta(it["chdir"], it["num"]), '<nav class="pager">']
            nav.append(f'<a class="prev" href="{up}{prev_["href"]}">← {html.escape(prev_["title"])}</a>' if prev_ else "<span></span>")
            nav.append(f'<a class="next" href="{up}{next_["href"]}">{html.escape(next_["title"])} →</a>' if next_ else "<span></span>")
            nav.append("</nav>")
            page = SHELL.format(title=html.escape(it["title"]), brand=html.escape(BRAND),
                                switch=lite_link(it["chdir"], it["num"]),
                                root=up, home=home, css=assets(up)[0], js=assets(up)[1], mathjax=MATHJAX, github=GITHUB,
                                sidebar=sidebar(chapters, it["href"]), crumb=crumb,
                                body=body, nav="\n".join(nav))
            open(os.path.join(outdir, it["href"]), "w", encoding="utf-8").write(page)

    # ---- 首页 ----
    # 这两个链接不能写死：扁平模式下路径不一样（第一版写死了，断链 2 处）
    by_num = {it["num"]: it["href"] for it in order}
    first_href = by_num["0.1"]
    lookup_href = by_num["14.5"]
    rows = []
    for ch in chapters:
        rows.append(f'<h3>{html.escape(ch["title"])} <span class="cnt">{len(ch["items"])} 本</span></h3><ul class="toc">')
        for it in ch["items"]:
            rows.append(f'<li><a href="{it["href"]}">{html.escape(it["title"])}</a></li>')
        rows.append("</ul>")
    intro = f"""
<h1>{html.escape(BRAND)}</h1>
<p class="lead">一门<b>通用大模型课程</b>。生物序列只是教学载体 —— 把 DNA 和蛋白质当成一种
“只有 4 个字母或 20 个字母的语言”，你学到的分词、预训练、微调、对齐、部署，
全部可以直接搬到任何文本任务上。</p>
<p><b>15 章 · {total} 本 notebook · 每章末尾一本常见面试题 · 全程走魔搭，国内直连</b></p>
<div class="callout"><p><b>这门课和别的大模型课不一样的地方：</b>
每一节都先写下编号预判，再去实测，<b>数据推翻预判时两个版本都留在正文里</b>。
上百条预判里有几十条被自己的数据推翻 —— 而被推翻的过程比正确的结论有用得多。</p>
<table><thead><tr><th>看起来很对的说法</th><th>实测</th></tr></thead><tbody>
<tr><td>“报错先看最后一行”</td><td>六个真实报错里，末行提到你自己代码中任何名字的只有 <b>1/6</b></td></tr>
<tr><td>“先用一个 batch 过拟合”</td><td>把标签<b>完全打乱</b>照样 60 步压到 loss 0.0013、准确率 1.0000</td></tr>
<tr><td>“用 SOTA 预训练模型总比朴素方法强”</td><td><code>3–4-mer 频率 + 逻辑回归</code> <b>0.8900</b> 打赢 DNABERT 一代 <b>0.8420</b></td></tr>
<tr><td>“按同源性划分数据集”</td><td>实测随机划分和分组划分只差 <b>0.0001</b> —— 这是条<b>有条件</b>的建议</td></tr>
</tbody></table>
<p>所以这门课反复在讲同一件事：<b>“没报错”离“对了”很远。</b>
一个数必须和一个“什么都没学到”的参照物同屏出现。</p></div>
<h2>怎么开始</h2>
<ol>
<li>点右上角 <b>运行</b>（或在魔搭 Notebook 里打开本空间），CPU 实例就能跑大部分内容；</li>
<li>从 <a href="{first_href}">0.1 课程导论</a> 开始，按顺序往下；</li>
<li>卡住了翻 <a href="{lookup_href}">14.5 常见报错速查表</a>；</li>
<li>每章最后一本是<b>常见面试题</b>，答案分“通行答案”和“本课程实测”两层。</li>
</ol>
<p class="note">⚠️ 公式用 CDN 版 MathJax 渲染。完全离线的机器上公式会显示成 LaTeX 源码，不影响正文和代码。</p>
<h2>课程地图</h2>
"""
    page = SHELL.format(title="课程首页", brand=html.escape(BRAND), root="", home=home, switch=lite_link(),
                        css=assets("")[0], js=assets("")[1], mathjax=MATHJAX,
                        github=GITHUB, sidebar=sidebar(chapters, home, per_chapter),
                        crumb="", body=intro + "\n".join(rows), nav=lite_cta())
    open(os.path.join(outdir, home), "w", encoding="utf-8").write(page)

    if inline:
        os.rmdir(os.path.join(outdir, "_static"))
    else:
        open(os.path.join(outdir, "_static", "style.css"), "w", encoding="utf-8").write(CSS + "\n" + pyg)
        open(os.path.join(outdir, "_static", "site.js"), "w", encoding="utf-8").write(JS)
    return total, outdir

CSS = """
:root{--bg:#fff;--fg:#1f2328;--mut:#656d76;--line:#d9dee3;--acc:#0969da;--code:#f6f8fa;--side:#fafbfc}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--mut:#9198a1;--line:#30363d;--acc:#4493f8;--code:#161b22;--side:#010409}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",Segoe UI,sans-serif}
.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:16px;height:52px;padding:0 16px;background:var(--bg);border-bottom:1px solid var(--line)}
.topbar .brand{font-weight:600;color:var(--fg);text-decoration:none;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.topbar .toplinks{margin-left:auto;display:flex;gap:14px}
.topbar a{color:var(--acc);text-decoration:none;font-size:14px}
.menu{display:none;background:none;border:0;font-size:20px;color:var(--fg);cursor:pointer}
.sidebar{position:fixed;top:52px;left:0;width:300px;height:calc(100vh - 52px);overflow:auto;padding:14px;background:var(--side);border-right:1px solid var(--line)}
.sidebar h2{font-size:13px;color:var(--mut);margin:14px 0 8px;letter-spacing:.05em}
.sidebar .search{width:100%;padding:7px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font-size:14px}
.chap>summary{cursor:pointer;font-size:14px;font-weight:600;padding:6px 2px;list-style:none}
.chap>summary::-webkit-details-marker{display:none}
.chap>summary::before{content:"▸";display:inline-block;width:1em;color:var(--mut)}
.chap[open]>summary::before{content:"▾"}
.chap .cnt{color:var(--mut);font-weight:400;font-size:12px}
.sidebar ul{list-style:none;margin:2px 0 8px;padding-left:16px}
.sidebar li a{display:block;padding:4px 8px;font-size:13.5px;color:var(--fg);text-decoration:none;border-radius:5px;line-height:1.5}
.sidebar li a:hover{background:var(--code)}
.sidebar li a.active{background:var(--acc);color:#fff}
.empty{display:none;color:var(--mut);font-size:13px;padding:8px}
main{margin-left:300px;padding:28px 40px 80px;max-width:1000px}
.crumb{font-size:13px;color:var(--mut);margin-bottom:12px}
.crumb a{color:var(--acc);text-decoration:none}
.lead{font-size:17px;color:var(--mut)}
.callout{border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:6px;padding:4px 18px;background:var(--side);margin:20px 0}
.note{color:var(--mut);font-size:14px}
h1,h2,h3,h4{line-height:1.35}
h1{font-size:30px;margin:.4em 0 .6em}
h2{font-size:23px;margin-top:1.6em;padding-bottom:.25em;border-bottom:1px solid var(--line)}
h3{font-size:18px;margin-top:1.4em}
a{color:var(--acc)}
table{border-collapse:collapse;margin:1em 0;display:block;overflow-x:auto;font-size:14.5px}
th,td{border:1px solid var(--line);padding:6px 11px;text-align:left;vertical-align:top}
th{background:var(--code)}
code{background:var(--code);padding:.15em .35em;border-radius:4px;font-size:.88em}
pre{background:var(--code);padding:13px 15px;border-radius:7px;overflow-x:auto;border:1px solid var(--line)}
pre code{background:none;padding:0}
blockquote{margin:1em 0;padding:.1em 16px;border-left:3px solid var(--line);color:var(--mut)}
.toc{list-style:none;padding-left:0;columns:2;column-gap:28px}
.toc li{break-inside:avoid;margin:2px 0}
.cnt{color:var(--mut);font-size:13px;font-weight:400}
.cta{display:flex;justify-content:flex-end;margin:34px 0 0}
.cta a{display:inline-block;text-align:right;padding:12px 18px;border-radius:10px;background:var(--acc);
 color:#fff;text-decoration:none;font-weight:600;font-size:15px;line-height:1.45;box-shadow:0 1px 4px rgba(9,105,218,.26)}
.cta a span{display:block;font-weight:400;font-size:13px;opacity:.88;margin-top:1px}
.cta a:hover{filter:brightness(1.08)}
@media (prefers-color-scheme:dark){.cta a{color:#0d1117;box-shadow:none}}
@media (max-width:640px){.cta{justify-content:stretch}.cta a{width:100%;text-align:left}}
.pager{display:flex;justify-content:space-between;gap:16px;margin-top:48px;padding-top:18px;border-top:1px solid var(--line);font-size:14px}
.pager a{text-decoration:none;max-width:46%}
.jp-OutputArea-output,.output_subarea{overflow-x:auto}
.jp-RenderedText pre,.output pre{background:var(--code);border-color:var(--line)}
div.output_stderr pre{background:#fff5f5}

/* ---- 一章一页模式 ---- */
.page-title{margin:.2em 0 .6em;font-size:28px}
.chaptoc{border:1px solid var(--line);border-radius:8px;padding:12px 18px;background:var(--side);margin:0 0 28px}
.chaptoc b{font-size:13px;color:var(--mut);letter-spacing:.05em}
.chaptoc ol{margin:8px 0 0;padding-left:22px;columns:2;column-gap:28px}
.chaptoc li{break-inside:avoid;margin:3px 0}
.chaptoc a{text-decoration:none}
.sec{padding-top:26px;margin-top:40px;border-top:2px solid var(--line);position:relative}
.sec:first-of-type{border-top:0;margin-top:0}
.secnum{display:inline-block;font:600 12px/1 ui-monospace,SFMono-Regular,Menlo,monospace;
        color:#fff;background:var(--acc);padding:5px 9px;border-radius:5px;margin-bottom:6px}
.backtop{margin:24px 0 0;font-size:13px}
.backtop a{text-decoration:none;color:var(--mut)}
.sidebar .chaplink{color:inherit;text-decoration:none}
.sidebar .chaplink:hover{color:var(--acc);text-decoration:underline}
@media (max-width:900px){.chaptoc ol{columns:1}}
@media (max-width:900px){
 .menu{display:block}
 .sidebar{transform:translateX(-100%);transition:transform .2s;z-index:20;width:280px}
 body.nav-open .sidebar{transform:none}
 main{margin-left:0;padding:20px 16px 60px}
 .toc{columns:1}
}
"""

JS = """
document.querySelector('.menu')?.addEventListener('click',()=>document.body.classList.toggle('nav-open'));
const box=document.querySelector('.sidebar .search');
if(box){box.addEventListener('input',()=>{
  const q=box.value.trim().toLowerCase();let any=false;
  document.querySelectorAll('.sidebar .chap').forEach(ch=>{
    let hit=0;
    ch.querySelectorAll('li').forEach(li=>{
      const m=!q||li.textContent.toLowerCase().includes(q);
      li.style.display=m?'':'none'; if(m)hit++;
    });
    const chHit=hit>0||(q&&ch.querySelector('summary').textContent.toLowerCase().includes(q));
    ch.style.display=chHit?'':'none';
    if(q&&chHit){ch.open=true;any=true}
    if(!q){ch.open=ch.querySelector('a.active')!==null}
  });
  document.querySelector('.sidebar .empty').style.display=(q&&!any)?'block':'none';
});}
document.querySelector('.sidebar a.active')?.scrollIntoView({block:'center'});
// 侧边栏里章标题是放在 <summary> 内的链接，而 <summary> 会把点击吃掉（只切换折叠），
// 实测在魔搭灵感流里点章标题没反应。这里显式接管。
document.querySelectorAll('.sidebar .chaplink').forEach(a=>{
  a.addEventListener('click',e=>{e.preventDefault();e.stopPropagation();location.href=a.href;});
});
"""

if __name__ == "__main__":
    argv = sys.argv[1:]
    entry = None
    if "--entry" in argv:
        i = argv.index("--entry"); entry = argv[i+1]; del argv[i:i+2]
    if "--lite-base" in argv:
        i = argv.index("--lite-base"); LITE_BASE = argv[i+1]; del argv[i:i+2]
    flags = {"--flat", "--per-chapter", "--inline"}
    args = [a for a in argv if a not in flags]
    out = args[0] if args else "course_site"
    pc = "--per-chapter" in argv
    n, out = build(out, flat="--flat" in argv, per_chapter=pc,
                   inline="--inline" in argv, entry=entry)
    nfiles = len([f for r, _, fs in os.walk(out) for f in fs])
    mode = "一章一页" if pc else ("一节一页·扁平" if "--flat" in argv else "一节一页")
    print(f"✅ {n} 本 notebook -> {out}/  模式：{mode}  共 {nfiles} 个文件")
