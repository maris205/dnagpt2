# ModelScope（魔搭）国内化方案 —— 实测结论

> 实测环境：`modelscope 1.37.1` + `transformers 4.57.6` + `datasets 4.5.0`，2026-11-24。
> 下面所有代码都在本机真实跑通过，不是从文档抄的（ModelScope 的在线文档是 JS 渲染的，抓不到正文；GitHub 上的 README 还停留在旧版 `pipeline` 时代，已经过时，不要参考）。

## 一、结论：完全可行，而且有三种写法

ModelScope SDK 内部有一个 `hf_util` 补丁层（`modelscope/utils/hf_util/patcher.py`），专门做 transformers 兼容。三种用法，推荐度从高到低：

### 方案 A：`patch_hub()` —— 原有代码零改动（**课程主推**）

```python
from modelscope import patch_hub
patch_hub()          # 之后所有 from_pretrained 自动走魔搭

# 下面全是标准 HF 写法，一个字都不用改
from transformers import AutoTokenizer, AutoConfig, AutoModelForMaskedLM
tok = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
```

实测输出：`EsmTokenizer | model_type esm | layers 12 | hidden 480` ✅

### ⚠️ 致命陷阱：`patch_hub()` 必须在 `import transformers` **之前**调用

这个坑实测踩过，而且**症状极具迷惑性**，一定要写在最前面。

```python
# ❌ 错误：transformers 已经被导入了，patch 不完全生效
import transformers
from modelscope import patch_hub
patch_hub()
from transformers import pipeline
pipeline("text-generation", model="AI-ModelScope/gpt2")
# OSError: AI-ModelScope/gpt2 is not a valid model identifier listed on 'https://huggingface.co/models'

# ✅ 正确：patch 先行
from modelscope import patch_hub
patch_hub()
from transformers import pipeline      # 之后再导入
pipeline("text-generation", model="AI-ModelScope/gpt2")    # 正常
```

**为什么迷惑**：错误顺序下 `huggingface_hub.hf_hub_download` **看起来已经被 patch 了**
（`__module__` 显示 `modelscope.utils.hf_util.patcher`），而且**两边都有的模型照样能下载成功**
（比如 `facebook/esm2_*`，它会悄悄走 HuggingFace）。
只有遇到**魔搭独有的仓库**（`AI-ModelScope/*`、你自己上传的仓库）才会暴露，
而且 `AutoTokenizer` 往往还能用，偏偏 `pipeline()` 会失败。

**在 notebook 里尤其容易中招**：很多人写的"环境检查 cell"长这样 ——

```python
# ❌ 这个写法会导入 transformers，破坏后面的 patch_hub
import importlib
for mod in ["transformers", "datasets", "modelscope", "torch"]:
    try:
        importlib.import_module(mod)        # ← 这里就把 transformers 导入了
    except ImportError:
        pip_install(mod)
```

**正确写法：用 `find_spec` 只检查不导入。**

```python
import importlib.util
_need = [p for m, p in [("transformers","transformers"), ("torch","torch")]
         if importlib.util.find_spec(m) is None]     # ← 只查，不导入
if _need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_need], check=True)

from modelscope import patch_hub
patch_hub()
import torch                                          # torch 无所谓，transformers 才关键
```

本课程所有 notebook 的标准环境 cell 都按这个写法（见第六节）。

---

它的原理是 monkey-patch 掉 `huggingface_hub` 的下载函数。还有一个上下文管理器版本，作用域更干净：

```python
from modelscope.utils.hf_util import patch_context
with patch_context():
    model = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t6_8M_UR50D")
```

**这个方案对课程最重要**：notebook 里的代码和 HF 官方课程、和所有英文教程、和学员以后在公司/论文里看到的代码**完全一致**，只在最开头多两行。学员学到的是通用技能，不是"魔搭专用写法"。

### 方案 B：改 import

```python
from modelscope import AutoTokenizer, AutoModelForMaskedLM   # 把 transformers 换成 modelscope
tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
```

实测：`EsmTokenizer, vocab_size=33`，分词 `MKTVRQERLK` → `['M','K','T','V','R','Q','E','R','L','K']` ✅

注意：`modelscope` 并不是真的自己实现了这些类，而是 lazy 地从 `transformers / peft / diffusers / kernels` 里取出来再打补丁（见 `__init__.py` 的 `try_import_from_hf`）。所以**transformers 仍然必须装**。

### 方案 C：先下载再本地加载（最稳，适合离线/集群）

```python
from modelscope import snapshot_download
path = snapshot_download("facebook/esm2_t6_8M_UR50D",
                         allow_patterns=["*.json", "*.safetensors", "*.txt"])
tok = AutoTokenizer.from_pretrained(path)      # 纯本地，和魔搭再无关系
```

实测返回 `./ms_cache/models/facebook/esm2_t6_8M_UR50D`，含 `config.json / vocab.txt / tokenizer_config.json …` ✅

`snapshot_download` 实测签名（关键参数）：

```python
snapshot_download(model_id=None, revision=None, cache_dir=None,
                  local_dir=None, allow_patterns=None, ignore_patterns=None,
                  allow_file_pattern=None, ignore_file_pattern=None,
                  max_workers=None, repo_id=None, repo_type='model',
                  token=None, endpoint=None, local_files_only=False) -> str
```

> 注意它同时支持 `model_id` 和 `repo_id` 两种叫法，`repo_type` 可取 `'model'` / `'dataset'`。

### 命令行（和 huggingface-cli 几乎一一对应）

```bash
modelscope download --model facebook/esm2_t6_8M_UR50D --local_dir ./esm2
modelscope download --dataset <user>/<ds> --local_dir ./data
modelscope upload <user>/<repo> ./local_dir --repo-type model
modelscope login --token <YOUR_TOKEN>
```

`modelscope --help` 实测子命令：`create, download, upload, login, clear-cache, scan-cache, model, modelcard, pipeline, server, plugin, skills, llamafile`。

## 二、数据集：建议绕开 `MsDataset`

`MsDataset.load()` 能用，但它会拉一堆额外依赖（实测缺 `addict`、`simplejson`、`sortedcontainers`、`oss2` 才能 import 成功），而且 API 和 HF `datasets` 不一样，学员学了用不到别处。

**课程统一用这个写法**（下载 + 原生 datasets 加载）：

```python
from modelscope import dataset_snapshot_download
from datasets import load_dataset

d = dataset_snapshot_download("dnagpt/dna_pretrain", local_dir="./data/dna")
ds = load_dataset("text", data_files=f"{d}/dna_1g.txt")       # 标准 HF 写法
```

好处同方案 A：学员学的是 `datasets` 库本身。

## 三、模型可得性实测（`api.repo_exists`）

| 模型 | 魔搭 repo_id | 有没有 |
|---|---|---|
| ESM2 8M | `facebook/esm2_t6_8M_UR50D` | ✅ |
| ESM2 35M | `facebook/esm2_t12_35M_UR50D` | ✅ |
| ESM2 150M | `facebook/esm2_t30_150M_UR50D` | ✅ |
| ESM2 650M | `facebook/esm2_t33_650M_UR50D` | ✅ |
| ESM2 3B | `facebook/esm2_t36_3B_UR50D` | ✅ |
| ESM-1b | `facebook/esm1b_t33_650M_UR50S` | ✅ |
| ESMFold | `facebook/esmfold_v1` | ✅ |
| Evo 1 8k | `togethercomputer/evo-1-8k-base` | ✅ |
| GPT-2 | `AI-ModelScope/gpt2` | ✅ |
| BERT base | `AI-ModelScope/bert-base-uncased` | ✅ |
| Qwen3 0.6B | `Qwen/Qwen3-0.6B` | ✅ |
| Qwen2.5 0.5B | `Qwen/Qwen2.5-0.5B` | ✅ |
| Llama 3 8B | `LLM-Research/Meta-Llama-3-8B` | ✅ |
| **DNABERT-2** | — | ❌ 需自己镜像 |
| **DNABERT (6-mer)** | — | ❌ 需自己镜像 |
| **Nucleotide Transformer** | — | ❌ 需自己镜像 |
| **ProtGPT2** | — | ❌ 需自己镜像 |
| **ProtBert / ProstT5** | — | ❌ 需自己镜像 |
| **LucaOne** | — | ❌ 需自己镜像 |
| **dnagpt2 课程产物** | — | ❌ 需自己上传 |

好消息：蛋白质侧（ESM 全家族）和通用 LLM 侧**全都现成**，第 2、3、8、10、16 章的大部分 notebook 直接就能跑。
要镜像的主要是 **DNA 侧的专用模型**，以及课程自己训练的产物。

> 命名规律：魔搭把 HF 模型按**原始命名空间**镜像（`facebook/...`、`Qwen/...`），不是统一塞进 `AI-ModelScope/`。所以 `AI-ModelScope/esm2_*` 全部不存在，别猜。要确认就用 `api.repo_exists(repo_id, repo_type="model")`，一行搞定。

## 四、Token 管理（重要）

**token 绝不写进 notebook。** 课程要发公开 GitHub 仓库，token 一旦进了 git 历史，`git rm` 也删不掉，必须去魔搭后台吊销重发。

统一做法：

1. 仓库根目录放 `.env.example`（进版本库，不含真实值）。
2. 本地 `.env`（已在 `.gitignore` 里）填真实 token。
3. notebook 里统一这样读：

```python
import os
token = os.environ.get("MODELSCOPE_API_TOKEN")
if not token:
    from getpass import getpass          # Colab / Kaggle 上交互输入
    token = getpass("ModelScope Token: ")
```

4. 只有**上传**才需要 token；下载公开模型/数据集不需要。所以绝大多数 notebook 根本不碰 token。

实测登录可用：

```python
from modelscope.hub.api import HubApi
api = HubApi()
api.login(token)          # 返回 (csrf_token, cookies)，已验证通过 ✅
```

上传相关方法实测签名：

```python
api.create_model(model_id, visibility=5, license='Apache License 2.0',
                 chinese_name=None, original_model_id='', token=None)
api.create_dataset(dataset_name, namespace, chinese_name='', license='Apache License 2.0',
                   visibility=5, description='', token=None)
api.push_model(model_id, model_dir, visibility=5, license='Apache License 2.0',
               chinese_name=None, commit_message='upload model', revision='master', token=None)
api.upload_folder(repo_id=..., folder_path=..., path_in_repo='', repo_type='model',
                  commit_message=None, allow_patterns=None, ignore_patterns=None,
                  max_workers=8, revision='master', token=None)
api.repo_exists(repo_id, repo_type=None, token=None) -> bool
```

> `visibility=5` 是**公开**，`1` 是私有。镜像别人的模型时记得在 `create_model` 里填 `original_model_id` 和正确的 `license`，并在模型卡片里写清出处 —— 这是尊重原作者，也避免许可纠纷（比如 Llama 系列有自己的协议，ESM2 是 MIT）。

## 五、环境依赖（课程 requirements）

```
modelscope>=1.37.0
transformers>=4.50.0
datasets>=3.0.0
torch>=2.1.0
```

两个踩过的坑：

1. **`modelscope` 不会自动装 `transformers`。** 兼容层是从 transformers 里取类再打补丁，所以两个都得装。
2. **只装 `pip install modelscope` 是"瘦"版本**，`numpy` 都没有。用到 `MsDataset` 还要 `addict simplejson sortedcontainers oss2`。课程既然绕开 `MsDataset`（见第二节），瘦版 + transformers + datasets 就够了。

缓存位置用 `MODELSCOPE_CACHE` 环境变量控制（实测生效）：

```python
import os
os.environ["MODELSCOPE_CACHE"] = "/root/autodl-tmp/ms_cache"   # 放数据盘，别塞系统盘
```

## 六、课程落地方案

每本 notebook 开头统一一个 **cell 0（环境自适应）**，自动判断在哪跑、走哪个源：

```python
# ===== 课程标准环境 cell =====
import os, sys, subprocess, importlib.util

# 只检查是否安装，不导入 —— patch_hub() 必须赶在 transformers 被导入之前生效
_need = [pkg for mod, pkg in [("transformers", "transformers"), ("datasets", "datasets"),
         ("modelscope", "modelscope"), ("matplotlib", "matplotlib"), ("torch", "torch")]
         if importlib.util.find_spec(mod) is None]
if _need:
    print("安装依赖:", ", ".join(_need))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_need], check=True)

if os.path.isdir("/root/autodl-tmp"):                      # 云服务器：缓存放数据盘
    os.environ.setdefault("MODELSCOPE_CACHE", "/root/autodl-tmp/ms_cache")

HUB = os.environ.get("COURSE_HUB", "modelscope")
if HUB == "modelscope":
    from modelscope import patch_hub
    patch_hub()                                            # ← 必须在 import transformers 之前
    print("✅ 模型源：魔搭 ModelScope（国内直连）")
else:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    print("✅ 模型源：HuggingFace（hf-mirror）")

import torch
print("   torch", torch.__version__,
      "| device:", "cuda" if torch.cuda.is_available()
      else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
      else "cpu")
```

这样一套 notebook 同时服务国内外，正文代码只有一份，不用维护两个版本。

## 七、待做：镜像清单

需要用写 token 传到魔搭的东西：

**模型**（第 16 章要用）
- DNABERT-2 117M、DNABERT 6-mer
- Nucleotide Transformer（50M multi-species 一个就够入门）
- ProtGPT2、ProtBert
- LucaOne

**数据集**
- 课程预训练语料：`dna_1g.txt` / `protein_1g.txt` / `english_500m.txt`（现在躺在 git 里 250M，正好借这次搬到魔搭，仓库瘦身）
- 下游任务数据：启动子、二级结构、稳定性、相互作用、功能注释
- 课程自训模型产物：DNA-GPT2、DNA-BERT、LLaMA-gene

**阻塞项**：需要确认上传用的**命名空间**（魔搭的用户名或组织名）。`api.repo_exists("dnagpt/dnagpt2")` 返回 False，说明魔搭上还没有 `dnagpt` 这个账号下的同名仓库。token 的用户信息接口 401（这个接口不对外），所以我没法自动探到用户名。另外 `visibility` 默认是公开，建仓库这事我想先跟你确认再动手。
