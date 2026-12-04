#!/usr/bin/env python3
"""把轻量版 113 节的「跑一下」代码块收成一本 notebook。

为什么是一本而不是 113 本：轻量版的定位就是不讲函数、类和工程流程，
一节一本会产出 113 本几乎空的 notebook。但那 113 个「最小复现」是真代码，
散在网页里没法跑，收成一本就能搜、能改、能跑。

用法:
    python3 scripts/build_lite_nb.py [输出路径]      # 默认 lite/lite-run-all.ipynb
"""
import importlib, json, os, re, sys, html

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_lite import CHAPTERS, BRAND, FULL_SITE, nb_url      # noqa: E402

LITE_SITE = "https://modelscope.cn/gallery/RflyUT/biollm-course-lite"

# 这些开头的片段是 shell，要加 ! 才能在 notebook 里跑
SHELL = ("pip ", "python3 ", "python ", "bash ", "git ", "ls ", "cd ", "curl ",
         "wget ", "accelerate ", "nvidia-smi", "du ", "grep ", "export ")


def strip_tags(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def as_shell(line):
    return line.strip().startswith(SHELL)


def code_cell(run):
    lines = run.split("\n")
    out = [("!" + l if as_shell(l) else l) for l in lines]
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": "\n".join(out)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def build(out="lite/lite-run-all.ipynb"):
    cells = [md(
        f"# 「跑一下」代码册 · {BRAND}\n\n"
        f"[轻量版站点]({LITE_SITE})　·　[完整版站点]({FULL_SITE})\n\n"
        "这里是轻量版 **113 节**每节那个「跑一下」代码块，按章顺序收在一起。\n\n"
        "**先说清楚它不是什么**：这不是 113 本 notebook 的压缩版，轻量版本来就不讲\n"
        "函数、类和工程流程。这些片段是每节的**最小复现** —— 一节一个，\n"
        "用来确认那一节讲的那个数字是真的。\n\n"
        "**哪些能直接跑**：装环境、下载数据、纯算术那几类，照着顺序跑就行。\n"
        "**哪些不能**：多数片段要接本节自己的上下文（`model` / `tok` / `ds` 这些变量\n"
        "在完整版的 notebook 里建好）。所以每一格上面都挂着那一节的完整版 notebook 链接，\n"
        "跑不动就点过去。\n\n"
        "> 本文件由 `scripts/build_lite_nb.py` 生成，内容源是 `scripts/lite_content/`。\n"
        "> 改内容请改那边，不要直接改这本。\n")]
    n = 0
    for d, title in CHAPTERS:
        try:
            mod = importlib.import_module(f"lite_content.ch{d[:2]}")
        except ModuleNotFoundError:
            continue
        cells.append(md(f"---\n\n## {title}"))
        for s in mod.SECTIONS:
            link = (f"\n\n[这一节的完整版 notebook]({nb_url(d, s['nb'])})"
                    if s.get("nb") else "")
            cells.append(md(
                f"### {s['num']}　{s['title']}\n\n"
                f"> {strip_tags(s['hook'])}\n\n"
                f"{strip_tags(s['runnote'])}" + link))
            cells.append(code_cell(s["run"]))
            n += 1
    doc = {"cells": cells,
           "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                       "name": "python3"},
                        "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    sh = sum(1 for c in cells if c["cell_type"] == "code" and c["source"].startswith("!"))
    print(f"✅ {n} 节 -> {out}（{len(cells)} 格，其中 {sh} 格是 shell）")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "lite/lite-run-all.ipynb")
