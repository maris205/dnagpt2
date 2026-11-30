"""course_doctor —— 训练管道体检。

这门课从第 7 章到第 13 章一共踩出几十个**不报错**的错。
这个模块把其中能自动检出的那些做成一组检查，在你开始训练之前跑一遍。

用法：
    from course_doctor import doctor
    doctor(tok, model, texts=train_texts, labels=train_labels,
           eval_texts=test_texts, eval_labels=test_labels, max_length=128)

每条检查都标了它出自课程哪一节 —— 看不懂结论就回去翻那一节。
设计原则：**宁可多报 WARN，不要漏 FAIL**；每条 FAIL 都对应一个曾经
让我写出错误结论的真实 bug。
"""
import math
from collections import Counter

PASS, WARN, FAIL, SKIP = "✅ PASS", "⚠️  WARN", "❌ FAIL", "—  SKIP"


class _R(list):
    def add(self, status, name, detail, ref):
        self.append((status, name, detail, ref))

    def report(self):
        w = max(len(r[1]) for r in self) if self else 10
        print(f"{'':<9}{'检查项':<{w}}  说明")
        print("-" * (w + 80))
        for st, name, detail, ref in self:
            print(f"{st:<9}{name:<{w}}  {detail}")
            print(f"{'':<9}{'':<{w}}  └ 出处：{ref}")
        n_fail = sum(1 for r in self if r[0] == FAIL)
        n_warn = sum(1 for r in self if r[0] == WARN)
        print("-" * (w + 80))
        print(f"{len(self)} 项检查：{len(self)-n_fail-n_warn} 通过，{n_warn} 警告，{n_fail} 失败")
        if n_fail:
            print("\n❌ 有 FAIL —— 先修掉再训练。这些都是**不会自己报错**的问题，")
            print("   现在不修，它会变成一个你信了的分数。")
        return n_fail


def doctor(tok, model=None, texts=None, labels=None,
           eval_texts=None, eval_labels=None, max_length=128,
           task="classification", verbose=True):
    r = _R()
    sample = list(texts[:200]) if texts else None

    # ---- 1. [UNK] 占比 ------------------------------------------------
    # 13.2：DNA_bert_6 收到未切分的原始序列，整条变成一个 [UNK]，不报错，
    #       训练正常，准确率等于常数基线。
    if sample is not None:
        unk = getattr(tok, "unk_token_id", None)
        if unk is None:
            r.add(SKIP, "[UNK] 占比", "这个 tokenizer 没有 unk_token", "13.2")
        else:
            keep = set(tok.all_special_ids) - {unk}   # ⚠️ [UNK] 自己也在 all_special_ids 里
            fr = []
            for t in sample[:50]:
                ids = [i for i in tok(t, truncation=True, max_length=max_length)["input_ids"]
                       if i not in keep]
                fr.append(sum(1 for i in ids if i == unk) / max(len(ids), 1))
            f = sum(fr) / len(fr)
            st = FAIL if f > 0.5 else (WARN if f > 0.01 else PASS)
            r.add(st, "[UNK] 占比", f"序列内容里 {f:.1%} 的 token 是 [UNK]"
                  + ("（模型等于没看到输入）" if f > 0.5 else ""), "13.2 §1")

    # ---- 2. 一条序列被切成几个 token -----------------------------------
    if sample is not None:
        n = [len(tok(t, truncation=False)["input_ids"]) for t in sample[:50]]
        avg = sum(n) / len(n)
        # ⚠️ 阈值原来写的是 `< 3`，于是 `[CLS] [UNK] [SEP]` 这种**恰好 3 个 token**
        #    的病态情况（13.2 那个坑）被判成 PASS —— 边界把要抓的东西漏在了外面。
        #    这是 14.5 节表 B 第 21 条的同一个形状：排除集/阈值排除了被测对象。
        st = FAIL if avg < 5 else PASS
        r.add(st, "平均 token 数", f"{avg:.1f} 个/条"
              + ("（太少：几乎肯定是分词方式不对）" if avg < 5 else ""), "4.1 / 13.2")

    # ---- 3. 特殊 token 真的加上了吗 ------------------------------------
    # 7.3 / 7.20：自己训的 tokenizer 忘了 post_processor，默认 null，静默跳过，
    #             编码里没有 [CLS]/[SEP]，于是 h[:,0] 取到第一个真实 token。
    if sample is not None and getattr(tok, "cls_token_id", None) is not None:
        ids = tok(sample[0], truncation=True, max_length=max_length)["input_ids"]
        has = ids and ids[0] == tok.cls_token_id
        r.add(PASS if has else FAIL, "[CLS] 在第 0 位",
              "编码首位是 [CLS]" if has else
              f"首位是 {tok.convert_ids_to_tokens([ids[0]])[0]!r} —— post_processor 可能是 null，"
              "cls 池化会取到第一个真实 token", "7.3 §3 / 7.20")

    # ---- 4. token id 没超出模型词表 ------------------------------------
    # 2.2 / 4.1 / 7.10：用了另一个模型的 tokenizer。CPU 上是 IndexError，
    #                   但同族模型词表够大时**不报错**，只是 id 映射全错。
    if sample is not None and model is not None:
        try:
            emb = model.get_input_embeddings().num_embeddings
            mx = max(max(tok(t, truncation=True, max_length=max_length)["input_ids"])
                     for t in sample[:50])
            st = FAIL if mx >= emb else (WARN if mx < emb * 0.1 else PASS)
            r.add(st, "token id ≤ 词表", f"最大 id {mx}，模型 embedding {emb}"
                  + ("（越界，必崩）" if mx >= emb else
                     "（只用到词表的一小角，确认 tokenizer 配对）" if mx < emb * 0.1 else ""),
                  "2.2 / 7.10")
        except Exception as e:
            r.add(SKIP, "token id ≤ 词表", f"取不到 embedding 尺寸：{e}", "2.2")

    # ---- 5. 截断损失 ---------------------------------------------------
    # 8.1：截断是**静默的信息丢失**。
    if sample is not None:
        n = [len(tok(t, truncation=False)["input_ids"]) for t in sample]
        cut = sum(1 for x in n if x > max_length) / len(n)
        lost = sum(max(0, x - max_length) for x in n) / max(sum(n), 1)
        st = FAIL if lost > 0.3 else (WARN if cut > 0.05 else PASS)
        r.add(st, "截断损失", f"{cut:.1%} 的样本被截断，丢掉全部 token 的 {lost:.1%}",
              "8.1 §2")

    # ---- 6. pad token --------------------------------------------------
    if getattr(tok, "pad_token_id", None) is None:
        r.add(WARN, "pad_token", "没有 pad_token。batch 里长度不齐就会出问题；"
              "GPT 系常用 pad_token = eos_token", "9.1")
    else:
        r.add(PASS, "pad_token", f"id={tok.pad_token_id}", "9.1")

    # ---- 7. 标签分布与常数基线 ------------------------------------------
    # 11.1 / 13.3：分数脱离基线可以表示任何东西。
    if labels is not None:
        c = Counter(labels)
        base = max(c.values()) / len(labels)
        st = WARN if base > 0.9 else PASS
        r.add(st, "常数基线", f"{dict(sorted(c.items()))} → 永远答多数类 = {base:.4f}"
              + ("（极不平衡，别用准确率，用 MCC/macro-F1）" if base > 0.9 else ""),
              "7.8 §5 / 11.1")

    # ---- 8. 训练/测试重叠 ----------------------------------------------
    # 3.3 / 8.1：泄漏不报错，指标反而更好看。
    if texts is not None and eval_texts is not None:
        a, b = set(map(str.strip, texts)), set(map(str.strip, eval_texts))
        ov = len(a & b)
        st = FAIL if ov else PASS
        r.add(st, "训练/测试重叠", f"{ov} 条完全相同的序列同时出现在两边"
              + ("（指标会虚高，而且不报错）" if ov else ""), "3.3 / 8.1 §3")

    # ---- 9. 初始 loss 对不对 -------------------------------------------
    # 14.2：分类头随机初始化时，初始 loss 应该 ≈ ln(类别数)。
    #       明显偏离 ⇒ 头没随机初始化，或者标签/logits 对不上。
    if model is not None and sample is not None and labels is not None and task == "classification":
        try:
            import torch
            k = len(set(labels))
            b = tok(sample[:8], truncation=True, max_length=max_length,
                    padding=True, return_tensors="pt")
            with torch.no_grad():
                out = model(**b, labels=torch.tensor(list(labels[:8])))
            L, exp = float(out.loss), math.log(k)
            st = PASS if abs(L - exp) < 0.35 else WARN
            r.add(st, "初始 loss ≈ ln(k)", f"实测 {L:.4f}，理论 ln({k})={exp:.4f}"
                  + ("（偏离较大：头可能不是随机初始化，或标签没对上）"
                     if st is WARN else ""), "14.2 §3")
        except Exception as e:
            r.add(SKIP, "初始 loss ≈ ln(k)", f"算不出来：{type(e).__name__}: {e}", "14.2")

    # ---- 10. 基座权重真的加载上了吗 -------------------------------------
    # 5.2：只有分类头该是新初始化的。基座也新初始化 = 从零训练，一样不报错。
    if model is not None:
        import re
        names = [n for n, _ in model.named_parameters()]
        body = [n for n in names if not re.search(r"(classifier|score|lm_head|cls\.)", n)]
        r.add(PASS if body else WARN, "基座参数存在",
              f"{len(body)} 个非头部参数。**加载模型时那条 'newly initialized' 警告里"
              f"只应该出现头部的名字** —— 出现 encoder/embeddings 就是基座没加载上",
              "5.2 §1")

    if verbose:
        return r.report()
    return r


if __name__ == "__main__":
    print(__doc__)
