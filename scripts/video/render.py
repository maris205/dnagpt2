#!/usr/bin/env python3
"""把一集分镜渲成竖屏 mp4：逐帧出 SVG → resvg 转 PNG → ffmpeg 拼。

为什么是这条土路而不是剪辑软件：
  · 确定性 —— 同一份分镜永远出同一个文件，改一个字重跑就行，114 集也一样；
  · 内容唯一真相 —— 图直接取 lite_content 里的 Fig，视频和网页不可能漂移；
  · 零黑盒 —— 每一帧都是一个能打开看的 SVG。

省算力的关键：**只有真正变了的帧才渲染**。一集 108 秒里真正在动的大概 20 秒，
其余是静止的停顿；按 SVG 内容去重后，实际调用 resvg 的次数通常只有总帧数的三成。

本机不做 TTS。这一步只出无声视频 + 烧死的字幕，用来判断节奏；
口播稿同时写成 narration.txt 和 manifest.json，交给 Colab 那半批量合成。

    python3 scripts/video/render.py ep_0402 [输出目录]
"""
import hashlib, importlib, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import vkit as v                                              # noqa: E402

FPS = 30
STAGE_Y, STAGE_H = 352, 1020          # 舞台区域（页头之下、字幕之上）
BAND_Y, BAND_H = STAGE_Y + 76, 900    # 胶囊之下，留 40px 给图注


def _stage_fig(sh, p):
    fig = sh["fig"]
    a, b = sh.get("anim", (0.0, 0.8))
    t = max(0.0, min(1.0, (p - a) / (b - a))) if b > a else 1.0
    inner = fig.at(t, **sh.get("figkw", {})) if hasattr(fig, "at") else fig
    svg, bottom = v.place_fig(inner, BAND_Y, BAND_H)
    return v.chip(sh["chip"], v.M, STAGE_Y) + svg, bottom + 28


def _stage_code(sh, p, dur):
    tp = min(1.0, (p * dur) / sh.get("type_dur", 6.0))
    po = min(1.0, max(0.0, (p * dur - sh.get("out_at", 8.0)) / 0.8))
    body, _ = v.code(sh["code"], tp, sh.get("out", ()), po, BAND_Y, BAND_H)
    return v.chip(sh["chip"], v.M, STAGE_Y) + body


def _stage_text(sh, p, big, size=56, weight=700):
    """钩子和片尾：一句话居中，逐行淡入。"""
    lines = v.wrap(big, size, v.SIDE - 40)
    out = [v.chip(sh["chip"], v.M, STAGE_Y)]
    y0 = STAGE_Y + (STAGE_H - len(lines) * size * 1.5) / 2
    for i, ln in enumerate(lines):
        op = min(1.0, max(0.0, p * len(lines) * 2.2 - i * 0.9))
        if op <= 0:
            continue
        out.append(f'<text x="{v.W/2}" y="{y0 + i*size*1.5 + size*0.8:.0f}" opacity="{op:.2f}" '
                   f'style="font-size:{size}px;font-weight:{weight};text-anchor:middle;'
                   f'fill:{v.PAL["fg"]}">{v.esc(ln)}</text>')
    return "".join(out)


def _stage_prompt(sh, p):
    """提示词：按句逐条推上来，像真的在一行行打给 AI。"""
    paras = [x for x in str(sh["prompt"]).split("\n") if x.strip()]
    out = [v.chip(sh["chip"], v.M, STAGE_Y)]
    y = STAGE_Y + 96
    for i, para in enumerate(paras):
        op = min(1.0, max(0.0, p * len(paras) * 1.9 - i * 0.95))
        body, h = v.text(para, v.M + 28, y + 22, 34, "fg", width=v.SIDE - 56, lh=1.5)
        if op > 0:
            out.append(f'<g opacity="{op:.2f}" transform="translate(0 {12*(1-op):.1f})">'
                       f'<rect x="{v.M}" y="{y}" width="{v.SIDE}" height="{h+40:.0f}" rx="14" '
                       f'fill="{v.PAL["code"]}" stroke="{v.PAL["line"]}"/>{body}</g>')
        y += h + 56
    return "".join(out)


def sub_at(sh, tt):
    """这一刻该上哪条字幕。"""
    acc = 0.0
    for text, d in sh.get("subs", []):
        if tt < acc + d:
            return text
        acc += d
    return sh["subs"][-1][0] if sh.get("subs") else ""


def build_frames(ep, shots):
    total = sum(s["dur"] for s in shots)
    frames, done = [], 0.0
    for sh in shots:
        n = int(round(sh["dur"] * FPS))
        for i in range(n):
            tt = i / FPS                       # 本幕已过秒数
            p = (i + 1) / n                    # 本幕进度
            k, cap_y = sh["kind"], 1400
            if k == "fig":
                stage, cap_y = _stage_fig(sh, p)
            elif k == "code":
                stage = _stage_code(sh, p, sh["dur"])
            elif k == "prompt":
                stage = _stage_prompt(sh, p)
            elif k == "hook":
                stage = _stage_text(sh, p, ep["hook"], 56)
            else:
                stage = _stage_text(sh, p, "完整版有公式推导、编号预判和全部实测数据", 48, 600)
            frames.append(v.frame(ep, stage, sub_at(sh, tt),
                                  (done + tt) / total, sh.get("cap", ""), cap_y))
        done += sh["dur"]
    return frames, total


def main(mod_name, outdir=None):
    mod = importlib.import_module(mod_name)
    ep, shots = mod.EP, mod.SHOTS
    outdir = outdir or os.path.join(HERE, "out", mod_name)
    fdir = os.path.join(outdir, "frames")
    shutil.rmtree(fdir, ignore_errors=True)
    os.makedirs(fdir, exist_ok=True)

    frames, total = build_frames(ep, shots)
    print(f"分镜 {len(shots)} 幕 / {total:.0f} 秒 / {len(frames)} 帧 @ {FPS}fps")

    seen, nrender = {}, 0
    for i, svg in enumerate(frames):
        h = hashlib.sha1(svg.encode()).hexdigest()
        png = os.path.join(fdir, "f%05d.png" % i)
        if h in seen:                          # 静止段落：硬链到已经渲好的那一帧
            os.link(seen[h], png)
            continue
        sp = os.path.join(fdir, "_%s.svg" % h[:12])
        open(sp, "w", encoding="utf-8").write(svg)
        r = subprocess.run(["resvg", sp, png, "--width", str(v.W)],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"resvg 失败（第 {i} 帧）：{r.stderr.strip()[:400]}")
        os.remove(sp)
        seen[h] = png
        nrender += 1
        if nrender % 100 == 0:
            print(f"  渲染 {nrender} 张…")
    print(f"实渲 {nrender} 张 / 共 {len(frames)} 帧（去重省掉 "
          f"{100*(1-nrender/max(1,len(frames))):.0f}%）")

    mp4 = os.path.join(outdir, f"{mod_name}.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS),
                        "-i", os.path.join(fdir, "f%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        "-movflags", "+faststart", mp4], capture_output=True, text=True)
    if r.returncode:
        sys.exit("ffmpeg 失败：" + r.stderr.strip()[-800:])

    # 交给 Colab 那半的东西：口播稿 + 时间轴
    segs, acc = [], 0.0
    for si, sh in enumerate(shots):
        t0 = acc
        for text, d in sh.get("subs", []):
            segs.append(dict(shot=si, chip=sh["chip"], start=round(t0, 2),
                             dur=d, text=text))
            t0 += d
        acc += sh["dur"]
    with open(os.path.join(outdir, "narration.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(s["text"] for s in segs) + "\n")
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(episode=mod_name, num=ep["num"], title=ep["title"],
                       fps=FPS, seconds=round(total, 2),
                       size=[v.W, v.H], frames=len(frames), rendered=nrender,
                       needs_real_output=any(sh.get("out") for sh in shots),
                       segments=segs), f, ensure_ascii=False, indent=1)
    size = os.path.getsize(mp4) / 1e6
    print(f"✅ {mp4}  {total:.0f} 秒 · {size:.1f} MB\n   旁白 {len(segs)} 段 -> narration.txt / manifest.json")
    return mp4


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ep_0402",
         sys.argv[2] if len(sys.argv) > 2 else None)
