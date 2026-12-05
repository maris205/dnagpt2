#!/usr/bin/env python3
"""给轻量版课程用的极简图形库：几种固定版式，每张图 3-5 行规格。

为什么不手写 SVG：轻量版 113 节 × 2 张图 = 226 张，手写不可能统一、也不可能维护。
为什么不用 mermaid / d3：那要引外部 JS，而课程站点的一条纪律是**零外部依赖**
（现在只剩一个 MathJax，而且已经写明离线会退化）。

所有图都是内联 SVG，颜色走 CSS 变量，跟着浅色/深色自动变。

## 动画

每个版式都多收一个 `t`（0→1 的进度），用来给短视频逐帧出图：箭头自己画出去、
条形从 0 长、脑图支线依次展开。**t=1.0 时输出和加动画之前一个字节都不差** ——
网页端那 228 张图永远走 t=1，这条不变量由 `scripts/anim_check.py` 守着。

动画不用 SMIL / CSS 关键帧，而是外部驱动 t 再逐帧渲染：这样时间轴由口播稿说了算，
而且渲染是确定性的，同一个 t 永远出同一张图。
"""
import functools
import html as _h

W = 720  # 画布标准宽度


def _esc(s):
    return _h.escape(str(s))


# ---------------------------------------------------------------- 动画基元

def _p(t, a, b):
    """元素的局部进度：全局进度 t 落在 [a,b] 区间里时，0 → 1。"""
    if t >= 1:
        return 1.0
    if b <= a:
        return 1.0 if t >= b else 0.0
    return max(0.0, min(1.0, (t - a) / (b - a)))


def _ease(p):
    """缓出：末段慢下来，元素落位才不像被弹开。"""
    return 1 - (1 - p) ** 3


def _slices(n, overlap=0.45):
    """把 [0,1] 切成 n 段，相邻段重叠一点，不然逐个出现会很生硬。"""
    d = 1.0 / max(1, n)
    w = d * (1 + overlap)
    return [(i * d, min(1.0, i * d + w)) for i in range(n)]


def _fade(s, p, dy=8):
    """淡入 + 轻微上浮。p>=1 原样返回 —— 静态图的零差异就靠这一行。"""
    if p >= 1:
        return s
    if p <= 0:
        return ""
    e = _ease(p)
    return (f'<g opacity="{e:.3f}" transform="translate(0 {dy*(1-e):.2f})">{s}</g>')


def _bezlen(p0, p1, p2, p3, n=24):
    """三次贝塞尔的弧长，采样近似。只为了算 stroke-dasharray，精度够用。"""
    def at(u):
        v = 1 - u
        return (v*v*v*p0[0] + 3*v*v*u*p1[0] + 3*v*u*u*p2[0] + u*u*u*p3[0],
                v*v*v*p0[1] + 3*v*v*u*p1[1] + 3*v*u*u*p2[1] + u*u*u*p3[1])
    L, prev = 0.0, at(0)
    for i in range(1, n + 1):
        cur = at(i / n)
        L += ((cur[0]-prev[0])**2 + (cur[1]-prev[1])**2) ** 0.5
        prev = cur
    return L


def _drawn(s, p, length):
    """让一条线/曲线自己画出来：dasharray + dashoffset，不依赖渲染器的额外特性。"""
    if p >= 1:
        return s
    if p <= 0:
        return ""
    e = _ease(p)
    return (f'<g stroke-dasharray="{length:.1f} {length:.1f}" '
            f'stroke-dashoffset="{length*(1-e):.1f}">{s}</g>')


# ---------------------------------------------------------------- 可回放的渲染结果

class Fig(str):
    """一张画好的图，同时记着自己是怎么画出来的：`fig.at(0.4)` 给同一张图的 40% 进度。

    为什么非要这样：113 节的图写在 `lite_content/` 里，形如 `fig=k.flow(...)`，
    导入时就求值成字符串了。做短视频要的是同一张图的中间帧，而把那 228 处规格
    再抄一份是最糟的方案 —— 内容会立刻漂移。Fig 是 str 的子类，所有老的消费者
    （拼 HTML、写 notebook）一行都不用改，只是多了一个 `.at()`。
    """

    def at(self, t, **over):
        """同一张图在进度 t 的样子。over 临时改渲染参数，比如 vertical=True 换竖排。"""
        return self._fn(*self._args, **dict(self._kw, t=t, **over))


def _replayable(fn):
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        r = Fig(fn(*a, **kw))
        r._fn, r._args, r._kw = fn, a, kw
        return r
    return wrapped


# ---------------------------------------------------------------- 零件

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


def _arrow(x1, y, x2, label="", p=1.0):
    if p <= 0:
        return ""
    L = abs((x2 - 7) - x1) or 1.0
    # 箭头没画完就先不挂 marker：marker 不吃 dasharray，会提前在终点冒出来
    mk = ' marker-end="url(#ah)"' if p >= 1 else ''
    s = _drawn(f'<line class="ar" x1="{x1}" y1="{y}" x2="{x2 - 7}" y2="{y}"{mk}/>', p, L)
    if label:
        s += _fade(f'<text class="al" x="{(x1 + x2)/2}" y="{y - 8}">{_esc(label)}</text>',
                   min(1.0, p * 1.6), 4)
    return s


def _varrow(cx, y1, y2, label="", p=1.0):
    """竖向箭头，给竖排流程用。标签放右边而不是上方 —— 上方会撞到上一个方框。"""
    if p <= 0:
        return ""
    L = abs((y2 - 7) - y1) or 1.0
    mk = ' marker-end="url(#ah)"' if p >= 1 else ''
    s = _drawn(f'<line class="ar" x1="{cx}" y1="{y1}" x2="{cx}" y2="{y2 - 7}"{mk}/>', p, L)
    if label:
        s += _fade(f'<text class="al lf" x="{cx + 24}" y="{(y1 + y2)/2 + 5}">{_esc(label)}</text>',
                   min(1.0, p * 1.6), 4)
    return s


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto"><path class="ah" d="M0,1 L9,5 L0,9 z"/></marker></defs>')


def _wrap(inner, h, title=""):
    t = f"<title>{_esc(title)}</title>" if title else ""
    return (f'<svg class="fig" viewBox="0 0 {W} {h}" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="{_esc(title)}">{t}{inner}</svg>')


# ---------------------------------------------------------------- 五种版式

@_replayable
def flow(items, title="", labels=None, kinds=None, t=1.0, vertical=False):
    """横向流程链：items 是方框文字，labels 是箭头上的字。

    动起来：方框依次落位，箭头在两框之间自己一笔画过去。

    vertical=True 是给竖屏短视频用的同内容竖排版：横幅放进 9:16 只占中间窄窄一条，
    上下全是黑的。竖排把同样的方框自上而下摆，能把画面填满，方框也更大更好认。
    网页端永远走横版，这个参数不进 lite_content。
    """
    n = len(items)
    sl = _slices(max(1, 2 * n - 1))
    if vertical:
        bw, bh, gap = 470, 74, 74
        x = (W - bw) / 2
        h = 20 + n * bh + (n - 1) * gap
        out = [DEFS]
        for i, it in enumerate(items):
            y = 10 + i * (bh + gap)
            k = (kinds or ["n"] * n)[i]
            sub = ""
            if isinstance(it, (list, tuple)):
                it, sub = it[0], it[1]
            out.append(_fade(_box(x, y, bw, bh, it, k, sub), _p(t, *sl[2 * i])))
            if i < n - 1:
                lab = (labels or [""] * (n - 1))[i] if labels else ""
                out.append(_varrow(W / 2, y + bh, y + bh + gap, lab, p=_p(t, *sl[2 * i + 1])))
        return _wrap("".join(out), h, title)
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
        out.append(_fade(_box(x, y, bw, bh, it, k, sub), _p(t, *sl[2 * i])))
        if i < n - 1:
            lab = (labels or [""] * (n - 1))[i] if labels else ""
            out.append(_arrow(x + bw, y + bh / 2, x + bw + gap, lab, p=_p(t, *sl[2 * i + 1])))
    return _wrap("".join(out), h, title)


@_replayable
def compare(left, right, title="", t=1.0):
    """左右对比：left/right 都是 (标题, [条目...]) ，右边默认高亮。

    动起来：左栏先整体出来，再逐条；到一半换右栏 —— 对比的节奏是分两拍给的。
    """
    lt, li = left
    rt, ri = right
    rows = max(len(li), len(ri))
    h = 58 + rows * 30 + 14
    cw = (W - 40) / 2
    out = [DEFS]
    for j, (tt, items, k) in enumerate([(lt, li, "mut"), (rt, ri, "hi")]):
        x = 10 + j * (cw + 20)
        base = j * 0.5
        sl = [(base + a * 0.5, base + b * 0.5) for a, b in _slices(len(items) + 1)]
        out.append(_fade(
            f'<rect class="col" x="{x}" y="14" width="{cw}" height="{h - 24}" rx="8"/>'
            f'<text class="ct" x="{x + cw/2}" y="40">{_esc(tt)}</text>',
            _p(t, *sl[0]), 6))
        for i, it in enumerate(items):
            yy = 58 + i * 30
            out.append(_fade(
                f'<rect class="bx {k}" x="{x + 14}" y="{yy}" width="{cw - 28}" height="23" rx="5"/>'
                f'<text class="bt sm" x="{x + cw/2}" y="{yy + 16}">{_esc(it)}</text>',
                _p(t, *sl[i + 1]), 6))
    return _wrap("".join(out), h, title)


@_replayable
def stack(items, title="", note="", t=1.0):
    """自上而下的分层，items 可以是 文字 或 (文字, 右侧小注)。

    动起来：一层层往下堆，连接线跟着下一层出现。
    """
    n = len(items)
    h = 20 + n * 42 + (22 if note else 0)
    sl = _slices(n + (1 if note else 0))
    out = [DEFS]
    for i, it in enumerate(items):
        sub = ""
        if isinstance(it, (list, tuple)):
            it, sub = it[0], it[1]
        y = 10 + i * 42
        s = _box(90, y, W - 180, 34, it, "hi" if i == 0 else "n")
        if sub:
            s += f'<text class="al lf" x="{W - 80}" y="{y + 22}">{_esc(sub)}</text>'
        out.append(_fade(s, _p(t, *sl[i])))
        if i < n - 1:
            # 连接线归下一层：先有层，再有线
            out.append(_drawn(
                f'<line class="ar" x1="{W/2}" y1="{y + 34}" x2="{W/2}" y2="{y + 42 - 2}" '
                f'marker-end="url(#ah)" transform="rotate(90 {W/2} {y+38})"/>',
                _p(t, *sl[i + 1]), 8))
    if note:
        out.append(_fade(f'<text class="al" x="{W/2}" y="{h - 6}">{_esc(note)}</text>',
                         _p(t, *sl[-1]), 4))
    return _wrap("".join(out), h, title)


@_replayable
def bars(pairs, title="", unit="", t=1.0):
    """数值条形图：pairs 是 (标签, 数值) 或 (标签, 数值, 'hi'/'bad')。

    动起来：条形从 0 长到目标值，末尾那个数字跟着跳 —— 对比是长出来的，不是摆出来的。
    """
    vals = [p[1] for p in pairs]
    mx = max(vals) or 1
    h = 18 + len(pairs) * 34 + 10
    lw = 190
    bw = W - lw - 90
    sl = _slices(len(pairs))
    out = []
    for i, p in enumerate(pairs):
        lab, v = p[0], p[1]
        k = p[2] if len(p) > 2 else "n"
        y = 16 + i * 34
        pp = _p(t, *sl[i])
        if pp <= 0:
            continue
        head = min(1.0, pp * 3)          # 标签和底槽先出来，条形才有地方长
        out.append(_fade(f'<text class="al lf" x="0" y="{y + 17}">{_esc(lab)}</text>', head, 4))
        out.append(_fade(f'<rect class="bar track" x="{lw}" y="{y + 4}" width="{bw}" '
                         f'height="19" rx="4"/>', head, 4))
        if pp >= 1:
            out.append(f'<rect class="bar {k}" x="{lw}" y="{y + 4}" '
                       f'width="{max(3, bw * v / mx)}" height="19" rx="4"/>')
            out.append(f'<text class="al lf" x="{lw + bw + 10}" y="{y + 18}">'
                       f'{_esc(("%g" % v) + unit)}</text>')
        else:
            e = _ease(pp)
            out.append(f'<rect class="bar {k}" x="{lw}" y="{y + 4}" '
                       f'width="{max(3.0, bw * v / mx * e):.2f}" height="19" rx="4"/>')
            shown = v * e
            txt = ("%g" % round(shown, 2 if mx < 10 else 0)) + unit
            out.append(_fade(f'<text class="al lf" x="{lw + bw + 10}" y="{y + 18}">'
                             f'{_esc(txt)}</text>', head, 0))
    return _wrap("".join(out), h, title)


@_replayable
def mindmap(root, branches, title="", t=1.0):
    """课程结构脑图：root 是中心词，branches 是 [(阶段名, [条目...]), ...]。

    左中右三列：中心 → 阶段 → 条目，连线用贝塞尔曲线，保持零外部依赖。
    动起来：中心词先出，五条支线依次画出去，每条上的条目再逐个弹进来。
    """
    CH, CG, SG = 26, 6, 22          # 条目高 / 条目间距 / 阶段间距
    x0, w0 = 6, 92                  # 中心列
    x1, w1 = 118, 126               # 阶段列
    x2 = 266
    w2 = W - x2 - 6                 # 条目列
    hs = [len(items) * CH + (len(items) - 1) * CG for _, items in branches]
    h = sum(hs) + SG * (len(branches) - 1) + 20
    cy = h / 2
    bsl = [(0.08 + a * 0.92, 0.08 + b * 0.92) for a, b in _slices(len(branches))]
    out = []
    y = 10
    for bi, ((name, items), bh) in enumerate(zip(branches, hs)):
        sy = y + bh / 2                                  # 阶段框中心
        a, b = bsl[bi]
        isl = [(a + sa * (b - a), a + sb * (b - a)) for sa, sb in _slices(len(items) + 1)]
        ps = _p(t, *isl[0])
        out.append(_drawn(
            f'<path class="ar" d="M{x0+w0} {cy} C{x0+w0+34} {cy} {x1-34} {sy} {x1} {sy}"/>',
            ps, _bezlen((x0+w0, cy), (x0+w0+34, cy), (x1-34, sy), (x1, sy))))
        out.append(_fade(_box(x1, sy - 19, w1, 38, name, "hi"), min(1.0, ps * 1.5), 6))
        for i, it in enumerate(items):
            iy = y + i * (CH + CG)
            pi = _p(t, *isl[i + 1])
            out.append(_drawn(
                f'<path class="ar" d="M{x1+w1} {sy} C{x1+w1+22} {sy} {x2-22} {iy+CH/2} '
                f'{x2} {iy+CH/2}"/>', pi,
                _bezlen((x1+w1, sy), (x1+w1+22, sy), (x2-22, iy+CH/2), (x2, iy+CH/2))))
            out.append(_fade(
                f'<rect class="bx" x="{x2}" y="{iy}" width="{w2}" height="{CH}" rx="6"/>'
                f'<text class="bt sm lf" x="{x2+12}" y="{iy+17}">{_esc(it)}</text>',
                min(1.0, pi * 1.4), 5))
        y += bh + SG
    out.append(_fade(_box(x0, cy - 27, w0, 54, root, "ok"), _p(t, 0.0, 0.1), 0))
    return _wrap("".join(out), h, title)
