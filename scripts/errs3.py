import json, sys, os, re
MARK = re.compile(r"❌|Traceback \(most recent call last\)|没起来|FAILED|FAIL\b|Error:|Exception")
BENIGN = re.compile(r"❌ 无法处理|❌ 序列太短|❌ 太短|拒绝|无法处理：|输入为空")
for d in sys.argv[1:]:
    for f in sorted(os.listdir(d)):
        if not f.endswith(".ipynb"): continue
        nb = json.load(open(os.path.join(d, f)))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        err = sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error")
        empty = [i for i, c in enumerate(code) if not c.get("outputs")]
        hits = []
        for i, c in enumerate(code):
            txt = ""
            for o in c.get("outputs", []):
                txt += "".join(o.get("text", []) or [])
                txt += "".join(o.get("data", {}).get("text/plain", []) or [])
            for line in txt.split("\n"):
                if MARK.search(line) and not BENIGN.search(line):
                    hits.append((i, line.strip()[:90]))
        st = []
        if err: st.append(f"❗ {err} 个 error cell")
        if empty: st.append(f"⚠️ {len(empty)}/{len(code)} cell 无输出 {empty}")
        if hits: st.append(f"🔎 输出里有 {len(hits)} 行失败标记")
        print(f"{f:<44}{'  '.join(st) if st else 'OK'}")
        for i, l in hits[:6]:
            print(f"      cell{i}: {l}")
