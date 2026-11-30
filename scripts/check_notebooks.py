#!/usr/bin/env python3
"""课程 notebook 四道校验。用法: python3 scripts/check_notebooks.py <目录> [<已执行副本目录>]

四道检查对应四类曾经真实放过问题的失效（见 11.8 / 12.8 节）：
  1. 语法：每个 code cell 都能 ast.parse
  2. placeholder：正文里不能剩 PH_xxx
  3. 交叉引用：引用的 x.y 节必须存在
  4. 表格：markdown 表格列数要和表头一致（认转义竖线和行内代码）
给出第二个参数时，再加第五道：仓库里的 code cell 必须和已执行副本逐字节一致。
"""
import ast, json, os, re, sys, glob

def cols(line):
    s = re.sub(r"\\\|", "\x00", line.strip())
    s = re.sub(r"`[^`]*`", lambda m: m.group(0).replace("|", "\x00"), s)
    return len(s.strip("|").split("|"))

def check(d, execdir=None):
    files = sorted(glob.glob(os.path.join(d, "*.ipynb")))
    exist = {m.group(1) for f in glob.glob(os.path.join(d, "..", "*", "*.ipynb"))
             for m in [re.match(r"(\d+\.\d+)-", os.path.basename(f))] if m}
    bad = 0
    for f in files:
        nb = json.load(open(f, encoding="utf-8"))
        name, probs = os.path.basename(f), []
        for i, c in enumerate(nb["cells"]):
            src = "".join(c["source"])
            if c["cell_type"] == "code":
                try:
                    ast.parse(src)
                except SyntaxError as e:
                    probs.append(f"cell{i} 语法: {e}")
            else:
                probs += [f"cell{i} 残留 {m}" for m in re.findall(r"PH_[A-Z0-9_]+", src)]
                probs += [f"cell{i} 死链 {r}" for r in re.findall(r"第?\s?(\d+\.\d+)\s?节", src)
                          if exist and r not in exist]
                L = src.split("\n"); j = 0
                while j < len(L):
                    if L[j].strip().startswith("|") and j + 1 < len(L) and \
                       re.match(r"^\s*\|[\s:|-]+\|\s*$", L[j + 1]):
                        n = cols(L[j]); k = j + 2
                        while k < len(L) and L[k].strip().startswith("|"):
                            if cols(L[k]) != n:
                                probs.append(f"cell{i} 表格列数 {cols(L[k])}≠{n}")
                            k += 1
                        j = k
                    else:
                        j += 1
        if execdir:
            v = os.path.join(execdir, name)
            if os.path.exists(v):
                a = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
                b = ["".join(c["source"]) for c in
                     json.load(open(v, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
                if a != b:
                    probs.append("仓库代码与已执行副本不一致（跑完之后又改过代码？）")
        print(f"{name:44s}{'OK' if not probs else probs[0]}")
        for p in probs[1:]:
            print(f"{'':44s}{p}")
        bad += len(probs)
    print(f"\n共 {len(files)} 本，{bad} 处问题")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
