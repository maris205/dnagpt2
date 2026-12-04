#!/usr/bin/env python3
"""轻量版（短剧式）课程站点生成器。

定位：**3 分钟一节**。只讲概念和思路，各配一张图，再给一行能跑的复现命令。
具体的函数、类、参数、工程流程一律不讲 —— 那些在完整版里。

用法:
    python3 scripts/build_lite.py [输出目录] [--entry 文件名]

每节的结构固定成五块，写的时候不用再想版式：
    ① 概念  —— 最直接的说法 + 一张图
    ② 思路  —— 方法从哪来、最硬核的是什么 + 一张图
    ③ 跑一下 —— 最小复现，一行命令或五行以内
    ④ 提示词 —— 一条能直接粘给 AI 的指令，把本节的对照组写进去
    ⑤ 想深入 —— 指向这一节的 notebook（完整版交给页尾那个按钮）
"""
import importlib, os, sys, html, glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CHAPTERS = [
    ("00-setup", "第 0 章　环境准备与魔搭入门"),
    ("01-biodata", "第 1 章　读懂生物序列数据"),
    ("02-transformer", "第 2 章　Transformer 原理"),
    ("03-datasets", "第 3 章　数据集处理"),
    ("04-tokenizer", "第 4 章　分词器"),
    ("05-finetune-cls", "第 5 章　分类微调"),
    ("06-hub", "第 6 章　模型分享与 Hub"),
    ("07-pretrain-tasks", "第 7 章　从零预训练与任务全景"),
    ("08-data-quality", "第 8 章　数据质量与标注"),
    ("09-sft", "第 9 章　指令微调"),
    ("10-scaling", "第 10 章　训练工程"),
    ("11-alignment", "第 11 章　对齐与推理模型"),
    ("12-demo", "第 12 章　模型演示与部署"),
    ("13-sota-kaggle", "第 13 章　SOTA 模型与 Kaggle"),
    ("14-troubleshooting", "第 14 章　排错与调试"),
]

BRAND = "大模型速成 · 生物序列版"
FULL_SITE = "https://modelscope.cn/gallery/RflyUT/biollm-course"
GH = "https://github.com/maris205/dnagpt2/blob/main"
DATASET = "https://modelscope.cn/datasets/RflyUT/dnagpt2-course"

# 合并站点时用：完整版放在同一个站点的哪个子目录下。None 表示完整版在站外，
# 「完整版」链接退回指向魔搭上那个独立作品。
FULL_BASE = None


def full_href(chdir, nb):
    """同一节在完整版里的地址。完整版扁平模式的文件名是 章节目录__notebook名.html。"""
    if not FULL_BASE:
        return FULL_SITE
    if not nb:
        return f"{FULL_BASE}/00-setup.html"
    return f'{FULL_BASE}/{chdir}__{nb[:-6]}.html'


def nb_url(chdir, nb):
    """这一节的 notebook 在魔搭数据集里的地址。

    不用 GitHub：这门课的读者默认在国内，github.com 在魔搭实例上实测是不通的。
    """
    return f"{DATASET}/file/view/master/{chdir}%2F{nb}"


def cta(fh, tgt, lab="看这一节的完整版",
        sub="公式推导 · 编号预判 · 全部实测数据，一节一本 notebook"):
    """页尾右下角的完整版入口。顶栏那个太小，读者看完一节容易找不到。"""
    return (f'<aside class="cta"><a href="{fh}"{tgt}>{html.escape(lab)} ↗'
            f'<span>{html.escape(sub)}</span></a></aside>')



def load():
    """从 scripts/lite_content/chNN.py 读各章内容；没写的章节跳过。"""
    out = []
    for d, title in CHAPTERS:
        mod = "lite_content.ch" + d[:2]
        try:
            m = importlib.import_module(mod)
            importlib.reload(m)
            secs = m.SECTIONS
        except ModuleNotFoundError:
            secs = []
        out.append(dict(dir=d, title=title, secs=secs))
    return out


def slug(d, num):
    return f"{d}__{num.replace('.', '-')}.html"


def sidebar(chs, cur):
    p = ['<aside class="sidebar"><input class="search" type="search" placeholder="搜索章节…" aria-label="搜索章节">',
         '<h2>目录</h2>']
    for ch in chs:
        if not ch["secs"]:
            p.append(f'<details class="chap"><summary class="todo">{html.escape(ch["title"])}'
                     f' <span class="cnt">待写</span></summary></details>')
            continue
        op = any(slug(ch["dir"], s["num"]) == cur for s in ch["secs"])
        p.append(f'<details class="chap"{" open" if op else ""}>')
        p.append(f'<summary>{html.escape(ch["title"])} <span class="cnt">{len(ch["secs"])}</span></summary><ul>')
        for s in ch["secs"]:
            href = slug(ch["dir"], s["num"])
            a = ' class="active"' if href == cur else ""
            p.append(f'<li><a{a} href="{href}"><b>{s["num"]}</b> {html.escape(s["title"])}</a></li>')
        p.append("</ul></details>")
    p.append('<p class="empty">没有匹配的章节</p></aside>')
    return "\n".join(p)


# 五个区块各一个图标。原来用 ①②③ 的圈数字，字小、彼此太像，扫一眼分不出来。
# 都是 24x24 的描边图标，stroke 走 currentColor，所以跟着主题色和深浅色走。
ICONS = {
    "concept": '<path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.6.7 1 1.5 1 2.5h6c0-1 .4-1.8 1-2.5A6 6 0 0 0 12 3z"/>',
    "idea": '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5z"/>',
    "run": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="m7 9 3 3-3 3M13 15h4"/>',
    "prompt": '<path d="M20 4H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3v4l5-4h8a1 1 0 0 0 1-1V5a1 1 0 0 0-1-1z"/><path d="M8 9h8M8 12h5"/>',
    "deep": '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v18H6.5A2.5 2.5 0 0 0 4 22z"/><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>',
}


def head(kind, name):
    return (f'<h2><span class="no {kind}">'
            f'<svg viewBox="0 0 24 24" aria-hidden="true">{ICONS[kind]}</svg>'
            f'</span>{name}</h2>')


def block(kind, name, b):
    cap = f'<figcaption>{html.escape(b.get("cap", ""))}</figcaption>' if b.get("cap") else ""
    return (f'<section class="blk">'
            f'{head(kind, name)}'
            f'<div class="say">{b["text"]}</div>'
            f'<figure>{b["fig"]}{cap}</figure>'
            f'</section>')


def prompt_block(s):
    """④ 提示词。没写的节直接不出这一块，方便一章一章补。"""
    pr = s.get("prompt")
    if not pr:
        return ""
    note = s.get("promptnote", "")
    return (f'<section class="blk prompt">{head("prompt", "提示词")}'
            f'<button class="copy" type="button">复制</button>'
            f'<pre><code>{html.escape(pr)}</code></pre>'
            + (f'<p class="runnote">{note}</p>' if note else "")
            + '</section>')


SHELL = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — {brand}</title>
<style>{css}</style></head><body>
<header class="topbar"><button class="menu" aria-label="目录">☰</button>
<a class="brand" href="{home}">{brand}</a>
<nav class="toplinks">{switch}</nav></header>
{sidebar}
<main>{body}</main>
<script>{js}</script></body></html>
"""


def build(outdir="course_lite", entry=None):
    chs = load()
    flat = [(ch, s) for ch in chs for s in ch["secs"]]
    home = entry or "index.html"
    import shutil
    if os.path.isdir(outdir):
        shutil.rmtree(outdir)
    os.makedirs(outdir)

    for i, (ch, s) in enumerate(flat):
        href = slug(ch["dir"], s["num"])
        prev_ = flat[i - 1] if i else None
        next_ = flat[i + 1] if i + 1 < len(flat) else None
        nav = ['<nav class="pager">']
        nav.append(f'<a href="{slug(prev_[0]["dir"], prev_[1]["num"])}">← {prev_[1]["num"]} {html.escape(prev_[1]["title"])}</a>'
                   if prev_ else "<span></span>")
        nav.append(f'<a href="{slug(next_[0]["dir"], next_[1]["num"])}">{next_[1]["num"]} {html.escape(next_[1]["title"])} →</a>'
                   if next_ else "<span></span>")
        nav.append("</nav>")
        nb = s.get("nb") or ""
        fh = full_href(ch["dir"], nb)
        tgt = "" if FULL_BASE else ' target="_blank" rel="noopener"'
        # 完整版的链接不放这里：页尾的 cta() 按钮已经指过去了，重复两遍反而削弱它
        deep = []
        if nb:
            deep.append(f'<a href="{nb_url(ch["dir"], nb)}" target="_blank" rel="noopener">'
                        f'在魔搭打开这一节的 notebook</a>')
        body = (f'<div class="crumb"><a href="{home}">速成首页</a> / {html.escape(ch["title"])}</div>'
                f'<h1><span class="num">{s["num"]}</span>{html.escape(s["title"])}</h1>'
                f'<p class="hook">{s["hook"]}</p>'
                + block("concept", "概念", s["concept"])
                + block("idea", "思路", s["idea"])
                + f'<section class="blk run">{head("run", "跑一下")}'
                  f'<pre><code>{html.escape(s["run"])}</code></pre>'
                  f'<p class="runnote">{s.get("runnote","")}</p></section>'
                + prompt_block(s)
                + (f'<section class="blk deep">{head("deep", "想深入")}'
                   f'<p>{" · ".join(deep)}</p></section>' if deep else "")
                + (cta(fh, tgt) if nb else
                   cta(fh, tgt, "看完整版",
                       "113 本 notebook，图 + 文字 + 代码，公式推导一个不少"))
                + "\n".join(nav))
        page = SHELL.format(title=f'{s["num"]} {html.escape(s["title"])}', brand=html.escape(BRAND),
                            home=home, switch=f'<a class="sw" href="{fh}"{tgt}>完整版 ↗</a>',
                            css=CSS, js=JS,
                            sidebar=sidebar(chs, href), body=body)
        open(os.path.join(outdir, href), "w", encoding="utf-8").write(page)

    done = sum(1 for ch in chs if ch["secs"])
    rows = []
    for ch in chs:
        if not ch["secs"]:
            rows.append(f'<h3 class="todo">{html.escape(ch["title"])} <span class="cnt">待写</span></h3>')
            continue
        rows.append(f'<h3>{html.escape(ch["title"])} <span class="cnt">{len(ch["secs"])} 节</span></h3><ul class="toc">')
        for s in ch["secs"]:
            rows.append(f'<li><a href="{slug(ch["dir"], s["num"])}"><b>{s["num"]}</b> {html.escape(s["title"])}</a></li>')
        rows.append("</ul>")
    intro = f"""<h1>{html.escape(BRAND)}</h1>
<p class="hook">一节 <b>3 分钟</b>。只讲两件事：<b>这是什么</b>、<b>为什么这么做</b>，各配一张图，
再给一行能跑起来的命令。函数怎么调、参数怎么填、工程怎么搭 —— 这里一律不讲。</p>
<div class="callout"><p><b>这个版本是给「先搞懂、再决定要不要深入」的人用的。</b>
真想动手做的，看 <a href="{full_href("", "")}"{"" if FULL_BASE else ' target="_blank" rel="noopener"'}>完整版</a> ——
113 本 notebook，每一节都有编号预判和实测数据，数据推翻预判时两个版本都留在正文里。</p>
<p>两个版本章节号一一对应，随时可以从这里跳过去。</p></div>
<h2>目录<span class="cnt">（已写 {done} / 15 章）</span></h2>
"""
    hh = full_href("", "")
    page = SHELL.format(title="速成首页", brand=html.escape(BRAND), home=home,
                        switch=(f'<a class="sw" href="{hh}">完整版 ↗</a>' if FULL_BASE else
                                f'<a class="sw" href="{FULL_SITE}" target="_blank" rel="noopener">完整版 ↗</a>'),
                        css=CSS, js=JS, sidebar=sidebar(chs, home),
                        body=intro + "\n".join(rows)
                             + cta(hh, "" if FULL_BASE else ' target="_blank" rel="noopener"',
                                   "看完整版",
                                   "113 本 notebook，图 + 文字 + 代码，公式推导一个不少"))
    open(os.path.join(outdir, home), "w", encoding="utf-8").write(page)
    return len(flat), done, outdir


CSS = """
:root{--bg:#fff;--fg:#1a1d21;--mut:#6b7280;--line:#e2e6ea;--acc:#2563eb;--acc2:#0ea5e9;
 --code:#f5f7fa;--side:#fafbfc;--hi:#dbeafe;--bad:#fee2e2;--ok:#dcfce7;
 --i1:#2563eb;--i2:#0891b2;--i3:#16a34a;--i4:#7c3aed;--i5:#64748b}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--mut:#9198a1;--line:#2b313a;
 --acc:#60a5fa;--acc2:#38bdf8;--code:#161b22;--side:#010409;--hi:#1e3a5f;--bad:#4a1d1d;--ok:#14532d;
 --i1:#3b82f6;--i2:#06b6d4;--i3:#22c55e;--i4:#a78bfa;--i5:#94a3b8}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:17px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",Segoe UI,sans-serif}
.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:14px;height:52px;
 padding:0 16px;background:var(--bg);border-bottom:1px solid var(--line)}
.topbar .brand{font-weight:700;color:var(--fg);text-decoration:none}
.topbar .toplinks{margin-left:auto}
.topbar .sw{font-weight:600}
.topbar a{color:var(--acc);text-decoration:none;font-size:14px}
.menu{display:none;background:none;border:0;font-size:20px;color:var(--fg);cursor:pointer}
.sidebar{position:fixed;top:52px;left:0;width:280px;height:calc(100vh - 52px);overflow:auto;
 padding:14px;background:var(--side);border-right:1px solid var(--line)}
.sidebar h2{font-size:12px;color:var(--mut);margin:14px 0 8px;letter-spacing:.08em}
.sidebar .search{width:100%;padding:7px 10px;border:1px solid var(--line);border-radius:6px;
 background:var(--bg);color:var(--fg);font-size:14px}
.chap>summary{cursor:pointer;font-size:14px;font-weight:600;padding:6px 2px;list-style:none}
.chap>summary::-webkit-details-marker{display:none}
.chap>summary::before{content:"▸";display:inline-block;width:1em;color:var(--mut)}
.chap[open]>summary::before{content:"▾"}
.chap>summary.todo{color:var(--mut);font-weight:400;cursor:default}
.cnt{color:var(--mut);font-weight:400;font-size:12px}
.sidebar ul{list-style:none;margin:2px 0 8px;padding-left:14px}
.sidebar li a{display:block;padding:4px 8px;font-size:13.5px;color:var(--fg);text-decoration:none;
 border-radius:5px;line-height:1.5}
.sidebar li a b{color:var(--acc);font-weight:600;margin-right:4px}
.sidebar li a:hover{background:var(--code)}
.sidebar li a.active{background:var(--acc);color:#fff}
.sidebar li a.active b{color:#fff}
.empty{display:none;color:var(--mut);font-size:13px;padding:8px}
main{margin-left:280px;padding:30px 44px 80px;max-width:860px}
.crumb{font-size:13px;color:var(--mut);margin-bottom:10px}
.crumb a{color:var(--acc);text-decoration:none}
h1{font-size:30px;line-height:1.3;margin:.1em 0 .5em}
h1 .num{display:inline-block;background:var(--acc);color:#fff;font-size:16px;font-weight:700;
 padding:3px 10px;border-radius:6px;margin-right:12px;vertical-align:middle}
.hook{font-size:18px;color:var(--mut);margin:0 0 6px;line-height:1.75}
.blk{margin-top:38px}
.blk h2{font-size:20px;margin:0 0 10px;display:flex;align-items:center;gap:10px}
.blk h2 .no{display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;
 border-radius:50%;background:var(--acc);color:#fff;flex:none}
.blk h2 .no svg{width:17px;height:17px;fill:none;stroke:currentColor;stroke-width:2;
 stroke-linecap:round;stroke-linejoin:round}
.no.concept{background:var(--i1)}.no.idea{background:var(--i2)}.no.run{background:var(--i3)}
.no.prompt{background:var(--i4)}.no.deep{background:var(--i5)}
.blk.prompt{position:relative}
.blk.prompt pre{background:var(--side);border:1px dashed var(--line);border-radius:8px;
 padding:12px 14px;overflow:auto;font-size:13.5px;line-height:1.7;white-space:pre-wrap}
.blk.prompt .copy{position:absolute;top:2px;right:0;font:inherit;font-size:12.5px;cursor:pointer;
 color:var(--mut);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:3px 10px}
.blk.prompt .copy:hover{color:var(--fg);border-color:var(--i4)}
.say p{margin:.5em 0}
.say b{color:var(--fg)}
figure{margin:18px 0 0;padding:14px 10px 6px;background:var(--side);border:1px solid var(--line);border-radius:10px}
figcaption{margin-top:6px;text-align:center;font-size:13.5px;color:var(--mut)}
svg.fig{display:block;width:100%;height:auto}
svg.fig .bx{fill:var(--code);stroke:var(--line);stroke-width:1.5}
svg.fig .bx.hi{fill:var(--hi);stroke:var(--acc)}
svg.fig .bx.mut{fill:var(--side)}
svg.fig .bx.bad{fill:var(--bad)}
svg.fig .bx.ok{fill:var(--ok)}
svg.fig .col{fill:none;stroke:var(--line);stroke-dasharray:4 4}
svg.fig .bt{fill:var(--fg);font-size:15px;text-anchor:middle;font-weight:600}
svg.fig .bt.sm{font-size:13px;font-weight:500}
svg.fig .bt.lf{text-anchor:start}
svg.fig .bs{fill:var(--mut);font-size:12px;text-anchor:middle}
svg.fig .ct{fill:var(--mut);font-size:13px;text-anchor:middle;letter-spacing:.06em}
svg.fig .ar{stroke:var(--mut);stroke-width:1.6;fill:none}
svg.fig .ah{fill:var(--mut)}
svg.fig .al{fill:var(--mut);font-size:12.5px;text-anchor:middle}
svg.fig .al.lf{text-anchor:start}
svg.fig .bar.track{fill:var(--code)}
svg.fig .bar.n{fill:var(--mut);opacity:.55}
svg.fig .bar.hi{fill:var(--acc)}
svg.fig .bar.bad{fill:#ef4444}
.run pre{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:12px 14px;
 overflow-x:auto;font-size:14px;margin:0}
.run .runnote{font-size:13.5px;color:var(--mut);margin:.6em 0 0}
.deep p{font-size:14.5px}
.callout{border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:8px;
 padding:2px 18px;background:var(--side);margin:22px 0}
h2{font-size:21px;margin-top:1.6em}
h3{font-size:16px;margin:1.5em 0 .4em}
h3.todo{color:var(--mut);font-weight:500}
a{color:var(--acc)}
.toc{list-style:none;padding-left:0;columns:2;column-gap:26px;margin:.2em 0}
.toc li{break-inside:avoid;margin:2px 0}
.toc a{text-decoration:none}
.toc b{color:var(--acc);margin-right:4px}
.cta{display:flex;justify-content:flex-end;margin:30px 0 0}
.cta a{display:inline-block;text-align:right;padding:12px 18px;border-radius:10px;
 background:var(--acc);color:#fff;text-decoration:none;font-weight:600;line-height:1.45;
 box-shadow:0 1px 4px rgba(37,99,235,.28)}
.cta a span{display:block;font-weight:400;font-size:13px;opacity:.88;margin-top:1px}
.cta a:hover{filter:brightness(1.08)}
@media (prefers-color-scheme:dark){.cta a{color:#0d1117;box-shadow:none}}
@media (max-width:640px){.cta{justify-content:stretch}.cta a{width:100%;text-align:left}}
.pager{display:flex;justify-content:space-between;gap:16px;margin-top:52px;padding-top:18px;
 border-top:1px solid var(--line);font-size:14px}
.pager a{text-decoration:none;max-width:46%}
@media (max-width:900px){
 .menu{display:block}
 .sidebar{transform:translateX(-100%);transition:transform .2s;z-index:20}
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
    const t=ch.querySelector('summary').textContent.toLowerCase();
    const show=hit>0||(q&&t.includes(q));
    ch.style.display=show?'':'none';
    if(q&&show){ch.open=true;any=true}
    if(!q){ch.open=ch.querySelector('a.active')!==null}
  });
  document.querySelector('.sidebar .empty').style.display=(q&&!any)?'block':'none';
});}
document.querySelector('.sidebar a.active')?.scrollIntoView({block:'center'});
document.querySelectorAll('.blk.prompt .copy').forEach(b=>b.addEventListener('click',async()=>{
  const t=b.closest('section').querySelector('code').innerText;
  try{await navigator.clipboard.writeText(t);b.textContent='已复制'}
  catch(e){const r=document.createRange();r.selectNodeContents(b.closest('section').querySelector('code'));
    const sel=getSelection();sel.removeAllRanges();sel.addRange(r);b.textContent='已选中，按 Cmd+C'}
  setTimeout(()=>b.textContent='复制',1800);
}));
"""

if __name__ == "__main__":
    argv = sys.argv[1:]
    # noqa: PLW0603
    entry = None
    if "--entry" in argv:
        i = argv.index("--entry"); entry = argv[i + 1]; del argv[i:i + 2]
    if "--full-base" in argv:
        i = argv.index("--full-base"); FULL_BASE = argv[i + 1]; del argv[i:i + 2]
    out = argv[0] if argv else "course_lite"
    n, done, out = build(out, entry=entry)
    print(f"✅ 轻量版：{done}/15 章已写，共 {n} 节 -> {out}/  （{len(os.listdir(out))} 个文件）")
