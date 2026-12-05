#!/usr/bin/env python3
"""守一条不变量：svgkit 的五个版式在 t=1.0 时，输出和不传 t 一模一样。

网页端那 228 张图永远走 t=1。动画是额外加的一层，不该改动静态课程站点的任何一个字节。
顺手检查中间帧是合法 XML、且进度单调推进（画出来的形状只会越来越多）。

只数 rect / text / line / path 这些真正画出东西的叶子节点：动画用的那层 <g> 包装
在 t=1 时按设计会消失，数全部节点的话最后一帧反而变少。

    python3 scripts/anim_check.py
"""
import os, sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svgkit as k                                            # noqa: E402

LEAF = {"rect", "text", "line", "path", "tspan"}   # 真正画出东西的节点

CASES = [
    ("flow", lambda t=1.0: k.flow([("数频率", "相邻对"), "合并最高频", "重复"],
                                  labels=["取 max", "写进规则"], kinds=["n", "hi", "n"], t=t)),
    ("flow·竖排", lambda t=1.0: k.flow([("数频率", "相邻对"), "合并最高频", "重复"],
                                     labels=["取 max", "写进规则"], t=t, vertical=True)),
    ("compare", lambda t=1.0: k.compare(("字符级", ["词表 4", "序列很长"]),
                                        ("BPE", ["词表 4k", "序列短 3 倍", "规则可读"]), t=t)),
    ("stack", lambda t=1.0: k.stack([("词表翻倍", "压缩比换不来翻倍"), "覆盖率", "显存"],
                                    note="通常 2k~8k 就够", t=t)),
    ("bars", lambda t=1.0: k.bars([("字符级", 1.0), ("BPE 2k", 2.8, "hi"),
                                   ("BPE 8k", 3.4, "bad")], unit="×", t=t)),
    ("mindmap", lambda t=1.0: k.mindmap("分词器",
                                        [("定词表", ["字符级", "BPE"]),
                                         ("训练", ["数频率", "合并", "存规则"])], t=t)),
]


def main():
    bad = 0
    for name, fn in CASES:
        base = fn()
        if fn(1.0) != base:
            print(f"❌ {name}: t=1.0 的输出和静态版不一致")
            bad += 1
            continue
        n_prev, mono = -1, True
        for i in range(21):
            s = fn(i / 20)
            try:
                n = sum(1 for e in ET.fromstring(s).iter()
                        if e.tag.rsplit("}", 1)[-1] in LEAF)
            except ET.ParseError as e:
                print(f"❌ {name}: t={i/20:.2f} 不是合法 XML（{e}）")
                bad += 1
                break
            if n < n_prev:
                mono = False
            n_prev = n
        else:
            flag = "✅" if mono else "⚠️ 元素数非单调"
            print(f"{flag} {name}: t=1 零差异，21 个中间帧都是合法 XML")
            if not mono:
                bad += 1
    print("—— 全部通过" if not bad else f"—— {bad} 项不通过")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
