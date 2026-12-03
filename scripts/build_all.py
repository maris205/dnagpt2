#!/usr/bin/env python3
"""把轻量版和完整版打进同一个站点，顶栏一键互跳。

布局（入口是速成首页，所以轻量版平铺在根）：

    course_all/
      00-setup.html                  ← 入口：速成首页
      00-setup__0-1.html  …          ← 轻量版 113 节
      full/00-setup.html             ← 完整版首页
      full/00-setup__0.1-course-intro.html  …   ← 完整版 113 节

两边同一节互相指向对方的<b>那一节</b>，不是只跳首页：
轻量版 7.17 的「完整版 ↗」直接落在 full/07-pretrain-tasks__7.17-….html。

用法:
    python3 scripts/build_all.py [输出目录]      # 默认 course_all
"""
import os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(args):
    r = subprocess.run([PY] + args, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"失败：{' '.join(args)}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip().splitlines()[-1]


def main(out="course_all"):
    if os.path.isdir(out):
        shutil.rmtree(out)
    # 完整版先建到子目录，它的「速成版 ↗」指回上一层
    print(run([os.path.join(HERE, "build_site.py"), os.path.join(out, "full"),
               "--flat", "--inline", "--entry", "00-setup.html", "--lite-base", ".."]))
    # 轻量版建到根（入口在这里），它的「完整版 ↗」指向 full/
    tmp = out + "__lite"
    print(run([os.path.join(HERE, "build_lite.py"), tmp,
               "--entry", "00-setup.html", "--full-base", "full"]))
    for f in os.listdir(tmp):
        shutil.move(os.path.join(tmp, f), os.path.join(out, f))
    os.rmdir(tmp)
    n = sum(len(fs) for _, _, fs in os.walk(out))
    print(f"✅ 合并站点 -> {out}/   共 {n} 个文件（入口 00-setup.html）")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "course_all")
