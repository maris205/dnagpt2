#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""手写训练循环 + Accelerate —— 10.4 节用来展示"到底要改几行"。

这份脚本故意**不用** Trainer，而是手写循环，这样才能看清
Accelerate 实际接管了哪几件事（一共五处，代码里用 ★ 标出来）。

    # ① 单进程（Mac/MPS 或单卡，本课程实测跑得通）
    accelerate launch --num_processes 1 train_manual.py --steps 20

    # ② 单机多卡 DDP
    accelerate launch --multi_gpu --num_processes 4 train_manual.py

    # ③ FSDP（配置见同目录 accelerate_fsdp.yaml）
    accelerate launch --config_file accelerate_fsdp.yaml train_manual.py --full_finetune

对比：用 Trainer/SFTTrainer 的 train_sft.py **一行代码都不用改**，
只换启动命令。两者的取舍见 10.4 §三。
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
from torch.utils.data import DataLoader, Dataset


INSTR = "这段 DNA 序列是核心启动子吗？只回答 yes 或 no。"
SYS = "你是生物信息学助手。"


def find_up(rel: str, up: int = 5):
    here = os.path.abspath(os.getcwd())
    for _ in range(up + 1):
        p = os.path.join(here, rel)
        if os.path.exists(p):
            return p
        here = os.path.dirname(here)
    return None


class PromoterSFT(Dataset):
    """自己做 tokenize + 只对答案算 loss 的掩码（9.3 §一 的手工版）"""

    def __init__(self, rows, tok, max_length=256):
        self.rows, self.tok, self.max_length = rows, tok, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ans = "yes" if r["output"] == "promoter" else "no"
        prompt = self.tok.apply_chat_template(
            [{"role": "system", "content": SYS},
             {"role": "user", "content": f"{INSTR}\n{r['input'].upper()}"}],
            tokenize=False, add_generation_prompt=True)
        full = prompt + ans + "<|im_end|>"
        ids = self.tok(full, add_special_tokens=False,
                       truncation=True, max_length=self.max_length)["input_ids"]
        n_prompt = len(self.tok(prompt, add_special_tokens=False)["input_ids"])
        labels = list(ids)
        labels[:min(n_prompt, len(labels))] = [-100] * min(n_prompt, len(labels))
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        k = n - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * k)
        out["labels"].append(b["labels"] + [-100] * k)
        out["attention_mask"].append([1] * len(b["input_ids"]) + [0] * k)
    return {k: torch.tensor(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--full_finetune", action="store_true")
    args = ap.parse_args()

    # ★1 建一个 Accelerator —— 它从启动命令/配置文件里读出该用什么并行方式
    from accelerate import Accelerator
    accelerator = Accelerator(gradient_accumulation_steps=args.accum)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if accelerator.device.type != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if not args.full_finetune:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
            target_modules="all-linear", task_type="CAUSAL_LM"))

    path = find_up("04-gene-sft/data/dna_promoter_300.jsonl")
    if path is None:
        from modelscope import snapshot_download
        path = os.path.join(
            snapshot_download("RflyUT/biollm-gene-instruction", repo_type="dataset"),
            "core_promoter_300.jsonl")
    rows = [json.loads(l) for l in open(path)]
    random.seed(0)
    random.shuffle(rows)
    ds = PromoterSFT(rows[: args.n_train], tok)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr)

    # ★2 把 model / optimizer / dataloader 交给 Accelerate
    #    它会：把模型搬到正确的设备、按 world_size 切分数据、包上 DDP/FSDP
    model, opt, dl = accelerator.prepare(model, opt, dl)

    model.train()
    step = 0
    for epoch in range(100):
        for batch in dl:
            # ★3 梯度累积交给它管（它知道什么时候该同步梯度）
            with accelerator.accumulate(model):
                out = model(**batch)
                # ★4 用 accelerator.backward 而不是 loss.backward()
                #    （混合精度的 scaler、FSDP 的钩子都在这里）
                accelerator.backward(out.loss)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                step += 1
                # ★5 只在主进程打印；跨进程求平均用 accelerator.gather
                loss = accelerator.gather(out.loss.detach().float()).mean().item()
                accelerator.print(f"step {step:>4}  loss {loss:.4f}")
                if step >= args.steps:
                    accelerator.print(
                        f"\n完成。world_size={accelerator.num_processes}  "
                        f"device={accelerator.device}  "
                        f"等效 batch={args.batch * args.accum * accelerator.num_processes}")
                    return
    # 真实脚本里还要：accelerator.wait_for_everyone() +
    #                 accelerator.unwrap_model(model).save_pretrained(...)


if __name__ == "__main__":
    main()
