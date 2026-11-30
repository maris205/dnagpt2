import re, sys
def cols(line):
    s=line.strip()
    s=re.sub(r"\\\|","\x00",s)
    s=re.sub(r"`[^`]*`", lambda m: m.group(0).replace("|","\x00"), s)
    return len(s.strip("|").split("|"))
bad=0
for path in sys.argv[1:]:
    lines=open(path,encoding="utf-8").read().split("\n"); i=0; b=[]
    while i<len(lines):
        if lines[i].strip().startswith("|") and i+1<len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i+1]):
            n=cols(lines[i]); j=i+2
            while j<len(lines) and lines[j].strip().startswith("|"):
                m=cols(lines[j])
                if m!=n: b.append((j+1,n,m,lines[j][:80]))
                j+=1
            i=j
        else: i+=1
    print(f"{path}: {len(b)} 处列数不符")
    for x in b: print("   行",x[0],"表头",x[1],"实际",x[2],"|",x[3]); bad+=1
sys.exit(1 if bad else 0)
