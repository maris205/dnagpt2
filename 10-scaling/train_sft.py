#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第 10 章用的单卡训练脚本 —— 也是 10.3（DeepSpeed）/ 10.4（Accelerate）改造的起点。

设计目标：**一份脚本，四种跑法，代码一行不改。**

    # ① 单卡（Mac/MPS 或单张 GPU）
    python train_sft.py --n_train 1600

    # ② 单机多卡 DDP（Accelerate 起）
    accelerate launch --multi_gpu --num_processes 4 train_sft.py --n_train 50000

    # ③ 单机多卡 FSDP（配置见 10.4 的 accelerate_fsdp.yaml）
    accelerate launch --config_file accelerate_fsdp.yaml train_sft.py --full_finetune

    # ④ DeepSpeed ZeRO-2 / ZeRO-3
    deepspeed --num_gpus 4 train_sft.py --deepspeed ds_zero2.json --full_finetune

为什么一行不用改：`Trainer`/`SFTTrainer` 内部已经处理了分布式初始化、
数据采样器切分、梯度同步。**要改的只有启动命令和配置文件。**
这正是 10.4 节的主题。

⚠️ 本脚本在 Mac(MPS) 上实测跑得通（LoRA + bf16）；
   多卡部分需要 GPU 服务器 —— 本课程没有条件实测，所以标注为"未实测"。
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch


def find_up(rel: str, up: int = 5):
    here = os.path.abspath(os.getcwd())
    for _ in range(up + 1):
        p = os.path.join(here, rel)
        if os.path.exists(p):
            return p
        here = os.path.dirname(here)
    return None


def load_promoter_rows():
    """启动子数据：优先用仓库里的，没有就从魔搭下载"""
    path = find_up("04-gene-sft/data/dna_promoter_300.jsonl")
    if path is None:
        from modelscope import snapshot_download
        path = os.path.join(
            snapshot_download("RflyUT/biollm-gene-instruction", repo_type="dataset"),
            "core_promoter_300.jsonl")
    return [json.loads(l) for l in open(path)]


INSTR = "这段 DNA 序列是核心启动子吗？只回答 yes 或 no。"
SYS = "你是生物信息学助手。"


def to_prompt_completion(rows):
    """TRL 的 conversational prompt-completion 格式（9.2 §四 的理由）"""
    from datasets import Dataset
    return Dataset.from_list([{
        "prompt": [{"role": "system", "content": SYS},
                   {"role": "user", "content": f"{INSTR}\n{r['input'].upper()}"}],
        "completion": [{"role": "assistant",
                        "content": "yes" if r["output"] == "promoter" else "no"}],
    } for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--n_train", type=int, default=1600)
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--out", default="sft_out")
    ap.add_argument("--full_finetune", action="store_true",
                    help="不用 LoRA，做全量微调（需要显存，见 10.1 §一）")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="梯度检查点：省激活显存，慢 30~50%（10.1 §三）")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    # ⚠️ --deepspeed 由 HF TrainingArguments 自己认，不用我们解析
    ap.add_argument("--deepspeed", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    use_cuda = torch.cuda.is_available()
    use_mps = (not use_cuda) and torch.backends.mps.is_available()
    bf16_ok = use_cuda or use_mps
    dtype = torch.bfloat16 if bf16_ok else torch.float32

    rows = load_promoter_rows()
    random.seed(args.seed)
    random.shuffle(rows)
    ds_train = to_prompt_completion(rows[: args.n_train])
    ds_eval = to_prompt_completion(
        rows[args.n_train: args.n_train + args.n_eval]) if args.n_eval else None

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=max(args.batch, 8),
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_length=args.max_length,
        eos_token="<|im_end|>",          # ⭐⭐ base 模型必须改（9.2 §三）
        bf16=bf16_ok,
        packing=False,                    # 长度都接近 max_length，打包无收益（10.1 §四）
        gradient_checkpointing=args.grad_ckpt,
        eval_strategy="epoch" if ds_eval is not None else "no",
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        deepspeed=args.deepspeed,         # None 时就是普通训练
    )

    peft_config = None
    if not args.full_finetune:
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
            bias="none", target_modules="all-linear", task_type="CAUSAL_LM")

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds_train,
                         eval_dataset=ds_eval, processing_class=tok,
                         peft_config=peft_config)

    n_tr = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in trainer.model.parameters())
    # ⭐ 10.3 §五：在多卡上打印这一行，能验证分片是不是真的生效了
    if trainer.args.process_index == 0:
        print(f"[rank0] 可训练 {n_tr:,} / 本进程持有 {n_all:,} "
              f"= {n_tr / max(n_all, 1):.4%}")
        print(f"[rank0] world_size={trainer.args.world_size}  "
              f"等效 batch={args.batch * args.accum * trainer.args.world_size}")

    trainer.train()
    if ds_eval is not None:
        print("eval:", trainer.evaluate())

    save_dir = os.path.join(args.out, "adapter" if peft_config else "model")
    trainer.save_model(save_dir)
    tok.save_pretrained(save_dir)
    if trainer.args.process_index == 0:
        print("saved to", save_dir)


if __name__ == "__main__":
    main()
