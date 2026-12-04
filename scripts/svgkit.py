#!/usr/bin/env python3
"""给轻量版课程用的极简图形库：几种固定版式，每张图 3-5 行规格。

为什么不手写 SVG：轻量版 113 节 × 2 张图 = 226 张，手写不可能统一、也不可能维护。
为什么不用 mermaid / d3：那要引外部 JS，而课程站点的一条纪律是**零外部依赖**
（现在只剩一个 MathJax，而且已经写明离线会退化）。

所有图都是内联 SVG，颜色走 CSS 变量，跟着浅色/深色自动变。
"""
import html as _h

W = 720  # 画布标准宽度


def _esc(s):
    return _h.escape(str(s))


def _wrap(inner, h, title=""):
    t = f"<title>{_esc(title)}</title>" if title else ""
    return (f'<svg class="fig" viewBox="0 0 {W} {h}" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="{_esc(title)}">{t}{inner}</svg>')


def _box(x, y, w, h, label, kind="n", sub=""):
    cls = {"n": "bx", "hi": "bx hi", "mut": "bx mut", "bad": "bx bad", "ok": "bx ok"}[kind]
    lines = str(label).split("\n")
    n = len(lines)
    ty = y + h / 2 - (n - 1) * 9 + 5 - (7 if sub else 0)
    txt = "".join(f'<tspan x="{x + w/2}" dy="{0 if i == 0 else 18}">{_esc(l)}</tspan>'
                  for i, l in enumerate(lines))
    s = (f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="7"/>'
         f'<text class="bt" x="{x + w/2}" y="{ty}">{txt}</text>')
    if sub:
        s += f'<text class="bs" x="{x + w/2}" y="{y + h - 9}">{_esc(sub)}</text>'
    return s


def _arrow(x1, y, x2, label=""):
    s = f'<line class="ar" x1="{x1}" y1="{y}" x2="{x2 - 7}" y2="{y}" marker-end="url(#ah)"/>'
    if label:
        s += f'<text class="al" x="{(x1 + x2)/2}" y="{y - 8}">{_esc(label)}</text>'
    return s


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto"><path class="ah" d="M0,1 L9,5 L0,9 z"/></marker></defs>')


def flow(items, title="", labels=None, kinds=None):
    """横向流程链：items 是方框文字，labels 是箭头上的字。"""
    n = len(items)
    gap = 44
    bw = (W - 20 - gap * (n - 1)) / n
    h = 110
    y = 28
    bh = 54
    out = [DEFS]
    for i, it in enumerate(items):
        x = 10 + i * (bw + gap)
        k = (kinds or ["n"] * n)[i]
        sub = ""
        if isinstance(it, (list, tuple)):
            it, sub = it[0], it[1]
        out.append(_box(x, y, bw, bh, it, k, sub))
        if i < n - 1:
            lab = (labels or [""] * (n - 1))[i] if labels else ""
            out.append(_arrow(x + bw, y + bh / 2, x + bw + gap, lab))
    return _wrap("".join(out), h, title)


def compare(left, right, title=""):
    """左右对比：left/right 都是 (标题, [条目...]) ，右边默认高亮。"""
    lt, li = left
    rt, ri = right
    rows = max(len(li), len(ri))
    h = 58 + rows * 30 + 14
    cw = (W - 40) / 2
    out = [DEFS]
    for j, (t, items, k) in enumerate([(lt, li, "mut"), (rt, ri, "hi")]):
        x = 10 + j * (cw + 20)
        out.append(f'<rect class="col" x="{x}" y="14" width="{cw}" height="{h - 24}" rx="8"/>')
        out.append(f'<text class="ct" x="{x + cw/2}" y="40">{_esc(t)}</text>')
        for i, it in enumerate(items):
            yy = 58 + i * 30
            out.append(f'<rect class="bx {k}" x="{x + 14}" y="{yy}" width="{cw - 28}" height="23" rx="5"/>')
            out.append(f'<text class="bt sm" x="{x + cw/2}" y="{yy + 16}">{_esc(it)}</text>')
    return _wrap("".join(out), h, title)


def stack(items, title="", note=""):
    """自上而下的分层，items 可以是 文字 或 (文字, 右侧小注)。"""
    n = len(items)
    h = 20 + n * 42 + (22 if note else 0)
    out = [DEFS]
    for i, it in enumerate(items):
        sub = ""
        if isinstance(it, (list, tuple)):
            it, sub = it[0], it[1]
        y = 10 + i * 42
        out.append(_box(90, y, W - 180, 34, it, "hi" if i == 0 else "n"))
        if sub:
            out.append(f'<text class="al lf" x="{W - 80}" y="{y + 22}">{_esc(sub)}</text>')
        if i < n - 1:
            out.append(f'<line class="ar" x1="{W/2}" y1="{y + 34}" x2="{W/2}" y2="{y + 42 - 2}" '
                       f'marker-end="url(#ah)" transform="rotate(90 {W/2} {y+38})"/>')
    if note:
        out.append(f'<text class="al" x="{W/2}" y="{h - 6}">{_esc(note)}</text>')
    return _wrap("".join(out), h, title)


def bars(pairs, title="", unit=""):
    """数值条形图：pairs 是 (标签, 数值) 或 (标签, 数值, 'hi'/'bad')。"""
    vals = [p[1] for p in pairs]
    mx = max(vals) or 1
    h = 18 + len(pairs) * 34 + 10
    lw = 190
    bw = W - lw - 90
    out = []
    for i, p in enumerate(pairs):
        lab, v = p[0], p[1]
        k = p[2] if len(p) > 2 else "n"
        y = 16 + i * 34
        out.append(f'<text class="al lf" x="0" y="{y + 17}">{_esc(lab)}</text>')
        out.append(f'<rect class="bar track" x="{lw}" y="{y + 4}" width="{bw}" height="19" rx="4"/>')
        out.append(f'<rect class="bar {k}" x="{lw}" y="{y + 4}" width="{max(3, bw * v / mx)}" '
                   f'height="19" rx="4"/>')
        out.append(f'<text class="al lf" x="{lw + bw + 10}" y="{y + 18}">'
                   f'{_esc(("%g" % v) + unit)}</text>')
    return _wrap("".join(out), h, title)


def mindmap(root, branches, title=""):
    """课程结构脑图：root 是中心词，branches 是 [(阶段名, [条目...]), ...]。

    左中右三列：中心 → 阶段 → 条目，连线用贝塞尔曲线，保持零外部依赖。
    """
    CH, CG, SG = 26, 6, 22          # 条目高 / 条目间距 / 阶段间距
    x0, w0 = 6, 92                  # 中心列
    x1, w1 = 118, 126               # 阶段列
    x2 = 266
    w2 = W - x2 - 6                 # 条目列
    hs = [len(items) * CH + (len(items) - 1) * CG for _, items in branches]
    h = sum(hs) + SG * (len(branches) - 1) + 20
    cy = h / 2
    out = []
    y = 10
    for (name, items), bh in zip(branches, hs):
        sy = y + bh / 2                                  # 阶段框中心
        out.append(f'<path class="ar" d="M{x0+w0} {cy} C{x0+w0+34} {cy} {x1-34} {sy} {x1} {sy}"/>')
        out.append(_box(x1, sy - 19, w1, 38, name, "hi"))
        for i, it in enumerate(items):
            iy = y + i * (CH + CG)
            out.append(f'<path class="ar" d="M{x1+w1} {sy} C{x1+w1+22} {sy} {x2-22} {iy+CH/2} '
                       f'{x2} {iy+CH/2}"/>')
            out.append(f'<rect class="bx" x="{x2}" y="{iy}" width="{w2}" height="{CH}" rx="6"/>')
            out.append(f'<text class="bt sm lf" x="{x2+12}" y="{iy+17}">{_esc(it)}</text>')
        y += bh + SG
    out.append(_box(x0, cy - 27, w0, 54, root, "ok"))
    return _wrap("".join(out), h, title)
