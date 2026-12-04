#!/usr/bin/env python3
"""把一节课排成竖屏视频的一帧：1080×1920 的 SVG，里面嵌 svgkit 那张图。

为什么一帧就是一个 SVG：这门课的 228 张图本来就是 svgkit 用代码生成的 SVG，
`fig.at(t)` 能给出任意进度的中间帧。那么整帧也用 SVG 排版，渲染就只剩一步
（resvg → PNG），而且**同一个 t 永远出同一张图** —— 确定性，可重跑，可批量。

不用 SMIL / CSS 动画：时间轴要由口播稿说了算，必须由外部驱动。
不用 AE / PPT：114 集 × 改一个字就得重做，手工流程撑不住。

版式（竖屏，1080×1920）：
    0   ─ 220    章节标签 + 节标题
    220 ─ 340    钩子一句话
    340 ─ 1470   舞台：图 / 代码 / 提示词
    1470─ 1810   字幕（口播稿同步上字）
    1860─        进度条
"""
import re

W, H = 1080, 1920
M = 64                      # 左右安全边距
SIDE = W - 2 * M

PAL = dict(
    bg="#0d1117", fg="#e6edf3", mut="#8b949e", acc="#58a6ff",
    line="#30363d", code="#161b22", hi="#172554", ok="#064e3b", bad="#4c1d1d",
    side="#11161d", sub="#f0f6fc", cur="#58a6ff",
)

CJK = "PingFang SC, Heiti SC, Hiragino Sans GB, sans-serif"
MONO = "Menlo, SF Mono, PingFang SC, monospace"

# 图里的 class 和课程站点同名，只是换成视频用的深色值、字号整体放大
CSS = """
text{{font-family:{cjk}}}
.fg{{fill:{fg}}} .mut{{fill:{mut}}} .acc{{fill:{acc}}}
.fig .bx{{fill:{code};stroke:{line};stroke-width:1.6}}
.fig .bx.hi{{fill:{hi};stroke:{acc};stroke-width:2}}
.fig .bx.mut{{fill:{side}}}
.fig .bx.bad{{fill:{bad}}}
.fig .bx.ok{{fill:{ok}}}
.fig .col{{fill:none;stroke:{line};stroke-dasharray:4 4}}
.fig .bt{{fill:{fg};font-size:17px;text-anchor:middle;font-weight:600}}
.fig .bt.sm{{font-size:14.5px;font-weight:500}}
.fig .bt.lf{{text-anchor:start}}
.fig .bs{{fill:{mut};font-size:13px;text-anchor:middle}}
.fig .ct{{fill:{mut};font-size:14px;text-anchor:middle;letter-spacing:.06em}}
.fig .ar{{stroke:{mut};stroke-width:1.8;fill:none}}
.fig .ah{{fill:{mut}}}
.fig .al{{fill:{mut};font-size:13.5px;text-anchor:middle}}
.fig .al.lf{{text-anchor:start}}
.fig .bar.track{{fill:{code}}}
.fig .bar.n{{fill:{mut};opacity:.55}}
.fig .bar.hi{{fill:{acc}}}
.fig .bar.bad{{fill:#ef4444}}
"""


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def cw(ch, size):
    """一个字符占多宽。中日韩方块字按一个字宽算，ASCII 大约 0.55。"""
    return size * (1.0 if ord(ch) > 0x2E80 else 0.55)


_WORD = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


def wrap(s, size, width):
    """按像素宽度折行。中文没有空格，只能逐字累加。

    两条让它读起来像人排的版：标点不甩到行首，英文单词和标识符不拦腰截断
    （`token` 被切成 `t` / `oken` 是最显眼的廉价感）。
    """
    lines, cur, x = [], "", 0.0
    for ch in str(s):
        if ch == "\n":
            lines.append(cur); cur, x = "", 0.0; continue
        w = cw(ch, size)
        if x + w > width and cur:
            if ch in "，。、；：）」』”？！%":          # 标点不另起一行
                cur += ch; lines.append(cur); cur, x = "", 0.0; continue
            if ch in _WORD:                          # 把整个单词一起带到下一行
                i = len(cur)
                while i > 0 and cur[i-1] in _WORD:
                    i -= 1
                if 0 < i < len(cur) and len(cur) - i <= 20:
                    head, tail = cur[:i], cur[i:]
                    lines.append(head.rstrip())
                    cur = tail + ch
                    x = sum(cw(c, size) for c in cur)
                    continue
            if ch == " ":                            # 折行处的空格丢掉，别顶在行首
                lines.append(cur); cur, x = "", 0.0; continue
            lines.append(cur); cur, x = ch, w
        else:
            cur += ch; x += w
    if cur:
        lines.append(cur)
    return lines


def text(s, x, y, size, cls="fg", anchor="start", weight=400, lh=1.5, width=None, font=None):
    """一段文字，必要时自动折行。返回 (svg, 实际高度)。"""
    lines = wrap(s, size, width) if width else [str(s)]
    f = f';font-family:{font}' if font else ''
    out = []
    for i, ln in enumerate(lines):
        out.append(f'<text class="{cls}" x="{x}" y="{y + i*size*lh + size*0.8}" '
                   f'style="font-size:{size}px;font-weight:{weight};text-anchor:{anchor}{f}">'
                   f'{esc(ln)}</text>')
    return "".join(out), len(lines) * size * lh


def place_fig(fig, y, h_band, width=W - 48):
    """把 svgkit 的图放到舞台上：等比放大、水平居中、在舞台带里垂直居中。

    竖屏上图要尽量占满宽度 —— 这些图本来是 720 宽的网页图，横幅又宽又扁，
    不放大的话中间一条、上下全是空的。返回 (svg, 图的底边 y)。
    """
    m = re.match(r'<svg([^>]*?)viewBox="0 0 (\d+) ([\d.]+)"([^>]*)>', fig)
    if not m:
        raise ValueError("这不像是 svgkit 画出来的图")
    vw, vh = float(m.group(2)), float(m.group(3))
    sc = min(width / vw, h_band / vh)
    dw, dh = vw * sc, vh * sc
    # 贴着带顶放，不居中：一集里图有高有矮，居中会让画面在每一幕之间上下跳
    x, yy = (W - dw) / 2, y + 10
    # 用 g + transform 而不是嵌套 <svg>：嵌套 svg 的 viewBox 缩放在 resvg 里不生效，
    # 图会按 720 的原尺寸画出来，在 1080 宽的竖屏上小得没法看。
    body = fig[m.end():].rsplit("</svg>", 1)[0]
    return (f'<g class="fig" transform="translate({x:.1f} {yy:.1f}) scale({sc:.4f})">'
            f'{body}</g>'), yy + dh


def chip(label, x, y, color=None):
    """舞台上方那个小胶囊：标出这一幕是五块里的哪一块。"""
    c = color or PAL["acc"]
    w = sum(cw(ch, 26) for ch in label) + 44
    return (f'<rect x="{x}" y="{y}" width="{w:.0f}" height="48" rx="24" '
            f'fill="{c}" fill-opacity="0.14" stroke="{c}" stroke-opacity="0.5"/>'
            f'<text x="{x + w/2:.0f}" y="{y+32}" style="font-size:26px;font-weight:600;'
            f'text-anchor:middle;fill:{c}">{esc(label)}</text>')


def code(src, p, out_lines=(), p_out=0.0, y_band=0, h_band=1000):
    """代码打字机：敲到 p 的位置，光标跟着走；敲完再淡入真实输出。

    字号由最长那行反推 —— 代码一旦超出右边缘就等于没写，宁可小一号。
    整块在舞台带里垂直居中。
    """
    full = src.split("\n")
    inner = SIDE - 56
    # 先按未折行的最长行定字号，再按这个字号折输出 —— 反过来会多折出一行孤字
    longest = max([sum(cw(c, 100) for c in ln) for ln in full + list(out_lines)] or [1])
    size = max(20.0, min(34.0, 100 * inner / longest))
    outw = [w for ln in out_lines for w in wrap(ln, size, inner)]
    lh = 1.62
    nl = len(full) + (len(outw) + 0.6 if outw else 0)
    bh = nl * size * lh + 56
    y = y_band + 10                     # 和图一样贴顶，幕与幕之间位置才稳

    n = int(round(len(src) * max(0.0, min(1.0, p))))
    lines = src[:n].split("\n")
    s = [f'<rect x="{M}" y="{y:.0f}" width="{SIDE}" height="{bh:.0f}" rx="18" '
         f'fill="{PAL["code"]}" stroke="{PAL["line"]}"/>']
    for i, ln in enumerate(lines):
        ty = y + 28 + i * size * lh + size * 0.8
        if "#" in ln:                      # 注释压暗，和代码本体分开
            a, b = ln.split("#", 1)
            body = (f'{esc(a)}<tspan fill="{PAL["mut"]}">#{esc(b)}</tspan>')
        else:
            body = esc(ln)
        s.append(f'<text x="{M+28}" y="{ty:.0f}" style="font-size:{size:.1f}px;'
                 f'font-family:{MONO};fill:{PAL["fg"]}">{body}</text>')
    if n < len(src):                       # 光标
        lx = M + 28 + sum(cw(c, size) for c in lines[-1])
        ly = y + 28 + (len(lines) - 1) * size * lh
        s.append(f'<rect x="{lx:.0f}" y="{ly:.0f}" width="{size*0.42:.0f}" '
                 f'height="{size:.0f}" fill="{PAL["cur"]}" fill-opacity="0.85"/>')
    if outw and p_out > 0:
        oy = y + 28 + (len(full) + 0.5) * size * lh
        s.append(f'<g opacity="{min(1.0, p_out):.2f}">'
                 f'<line x1="{M+28}" y1="{oy-size*0.5:.0f}" x2="{W-M-28}" y2="{oy-size*0.5:.0f}" '
                 f'stroke="{PAL["line"]}"/>')
        for i, ln in enumerate(outw):
            s.append(f'<text x="{M+28}" y="{oy + i*size*lh + size*0.8:.0f}" '
                     f'style="font-size:{size:.1f}px;font-family:{MONO};fill:{PAL["acc"]}">'
                     f'{esc(ln)}</text>')
        s.append('</g>')
    return "".join(s), y + bh


def frame(ep, stage, sub="", prog=0.0, cap="", cap_y=1400):
    """拼出完整一帧。stage 是已经排好的舞台 SVG 片段，sub 是这一刻的字幕。"""
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}">',
         f'<style>{CSS.format(cjk=CJK, **PAL)}</style>',
         f'<rect width="{W}" height="{H}" fill="{PAL["bg"]}"/>']
    # 页头
    t1, _ = text(ep["chapter"], M, 76, 30, "mut", width=SIDE)
    t2, _ = text(f'{ep["num"]}　{ep["title"]}', M, 124, 58, "fg", weight=700, width=SIDE)
    s += [t1, t2]
    t3, _ = text(ep["hook"], M, 234, 34, "mut", width=SIDE, lh=1.45)
    s.append(t3)
    s.append(stage)
    if cap:
        c, _ = text(cap, W / 2, cap_y, 28, "mut", anchor="middle", width=SIDE)
        s.append(c)
    # 字幕
    if sub:
        ls = wrap(sub, 40, SIDE - 48)
        bh = len(ls) * 40 * 1.5 + 40
        s.append(f'<rect x="{M}" y="{1800 - bh:.0f}" width="{SIDE}" height="{bh:.0f}" rx="16" '
                 f'fill="{PAL["side"]}" stroke="{PAL["line"]}"/>')
        for i, ln in enumerate(ls):
            s.append(f'<text x="{W/2}" y="{1800 - bh + 20 + i*60 + 32:.0f}" '
                     f'style="font-size:40px;font-weight:500;text-anchor:middle;'
                     f'fill:{PAL["sub"]}">{esc(ln)}</text>')
    # 进度条 + 署名
    s.append(f'<rect x="{M}" y="1862" width="{SIDE}" height="6" rx="3" fill="{PAL["line"]}"/>')
    # 取整到像素：差半个像素看不出来，但能让停顿段落的帧完全相同，渲染时整段省掉
    s.append(f'<rect x="{M}" y="1862" width="{int(SIDE*max(0.0,min(1.0,prog)))}" height="6" '
             f'rx="3" fill="{PAL["acc"]}"/>')
    b, _ = text(ep.get("brand", ""), W - M, 1884, 24, "mut", anchor="end")
    s.append(b)
    s.append("</svg>")
    return "".join(s)
