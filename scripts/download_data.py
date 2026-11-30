#!/usr/bin/env python3
"""课程数据下载脚本 —— 从魔搭按需拉取，替代把大文件塞进 git。

用法：
    python scripts/download_data.py              # 下载全部（约 334 MB）
    python scripts/download_data.py --list       # 只看清单，不下载
    python scripts/download_data.py dna          # 只下载名字含 dna 的
    python scripts/download_data.py --ch 7       # 只下载第 7 章需要的
    python scripts/download_data.py --hub hf     # 从 HuggingFace 下（海外）

下载公开数据集**不需要 token**。
"""
import argparse
import os
import sys

# (本地目录, 魔搭 dataset_id, 章节, 说明, 约计 MB)
DATASETS = [
    ("data/pretrain/dna",      "RflyUT/biollm-pretrain-dna",
     [6, 7], "DNA 预训练语料，10 万条序列", 96),
    ("data/pretrain/protein",  "RflyUT/biollm-pretrain-protein",
     [6, 7], "蛋白质预训练语料，10 万条序列", 98),
    ("data/task/dna-protein",  "RflyUT/biollm-dna-protein-interaction",
     [7, 10], "DNA-蛋白质序列对二分类，1.6 万条", 29),
    ("data/task/stability",    "RflyUT/biollm-protein-stability",
     [10, 15], "蛋白质稳定性回归，6.9 万条", 6),
    ("data/sft/instruction",   "RflyUT/biollm-gene-instruction",
     [14], "基因任务指令数据，19.8 万条，4 个任务", 105),
]

# 英文语料不自建镜像：它是 WikiText-103（维基百科来源，CC BY-SA），
# 魔搭上已有官方镜像，直接用上游的，license 更干净。
UPSTREAM_NOTE = """
英文对照语料（第 7.5 节多模态混合预训练）请直接用上游数据集，不在本脚本范围：

    from modelscope.msdatasets import MsDataset
    ds = MsDataset.load('Salesforce/wikitext', subset_name='wikitext-103-raw-v1')

或走标准 datasets 库（配合 patch_hub）：

    from modelscope import patch_hub; patch_hub()
    from datasets import load_dataset
    ds = load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1')
"""


def human(mb):
    return f"{mb/1024:.1f} GB" if mb >= 1024 else f"{mb} MB"


def show_list(items):
    print(f"\n{'本地目录':<26} {'章节':<10} {'大小':>8}  说明")
    print("-" * 86)
    for local, _, chs, desc, mb in items:
        print(f"{local:<26} {'ch' + ','.join(map(str, chs)):<10} {human(mb):>8}  {desc}")
    print("-" * 86)
    print(f"{'合计':<26} {'':<10} {human(sum(d[4] for d in items)):>8}")
    print(UPSTREAM_NOTE)


def main():
    ap = argparse.ArgumentParser(description="下载课程数据集")
    ap.add_argument("filter", nargs="?", default="",
                    help="只下载 dataset_id 或目录名含该关键字的")
    ap.add_argument("--ch", type=int, help="只下载指定章节需要的数据")
    ap.add_argument("--list", action="store_true", help="只列清单，不下载")
    ap.add_argument("--hub", choices=["modelscope", "hf"], default="modelscope",
                    help="数据源，默认魔搭")
    ap.add_argument("--root", default=".", help="下载根目录，默认当前目录")
    args = ap.parse_args()

    todo = [
        d for d in DATASETS
        if (not args.filter or args.filter.lower() in (d[0] + d[1]).lower())
        and (args.ch is None or args.ch in d[2])
    ]
    if not todo:
        print("没有匹配的数据集。用 --list 看全部清单。")
        return 1

    if args.list:
        show_list(todo)
        return 0

    print(f"将下载 {len(todo)} 个数据集，约 {human(sum(d[4] for d in todo))}，源：{args.hub}\n")

    if args.hub == "modelscope":
        try:
            from modelscope import dataset_snapshot_download
        except ImportError:
            print("缺少 modelscope，请先：pip install modelscope")
            return 1
        fetch = lambda ds_id, out: dataset_snapshot_download(ds_id, local_dir=out)
    else:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            print("缺少 huggingface_hub，请先：pip install huggingface_hub")
            return 1
        fetch = lambda ds_id, out: snapshot_download(
            ds_id, repo_type="dataset", local_dir=out)

    failed = []
    for local, ds_id, _, desc, mb in todo:
        out = os.path.join(args.root, local)
        print(f"[{ds_id}] -> {out}   ({desc})")
        os.makedirs(out, exist_ok=True)
        try:
            fetch(ds_id, out)
            print("   ✅ 完成\n")
        except Exception as e:
            print(f"   ❌ 失败: {type(e).__name__}: {str(e)[:160]}\n")
            failed.append(ds_id)

    if failed:
        print(f"有 {len(failed)} 个失败：{', '.join(failed)}")
        print("网络问题可重跑本脚本，已下载的文件会跳过。")
        return 1
    print("全部完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
