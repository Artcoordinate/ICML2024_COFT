# COFT 复现 · 实验设置卡

> 老师问"怎么跑的、跑多久、多大算力、多少数据"时，照这张卡答。
> 一句话总览：**纯 CPU、无 GPU、单机 66 秒跑完 120 次 API 调用**。

---

## 1. 硬件与软件环境

| 项目 | 取值 |
|---|---|
| 机器 | 普通笔记本，无独立显卡，**CPU 推理** |
| 操作系统 | Windows 10/11 |
| Python | 3.10.22（conda 环境 `nlp-seg`） |
| PyTorch | 2.14.1+cpu |
| Transformers | 5.20.2 |
| OpenAI SDK | 3.35.1（走 DeepSeek 兼容接口） |
| CUDA | 不可用（`torch.cuda.is_available()` → False） |

**为什么强调 CPU**：原论文用 Llama-7B 算自信息，需要 GPU；
我们换成 GPT-2（124M），CPU 上单条 0.4 秒、20 条 8 秒。
这是"轻量化复现"的核心工作量所在。

---

## 2. 数据量级

| 层级 | 数量 |
|---|---|
| 原仓库总样本 `all.jsonl` | 847 条（5 个领域） |
| science 领域 `science.jsonl` | 125 条 |
| 其中参考文本非空、可跑全链路 | 70 条 |
| 第一轮实验 | 10 条 → 60 个判定单元（可用 46） |
| **本轮扩展实验** | **20 条 → 123 个判定单元**（真 98 / 假 25） |
| 实际触发高亮的样本 | 14 / 20（6 条实体命中不足） |

**量级说法**：不是"20 条数据太少"，而是**20 条回答展开了 123 个事实性判定单元**，
每个单元是一次独立的真假判断——统计单位是单元，不是条。

---

## 3. 完整运行流程（四步）

```bash
cd D:\DSH\111\work\coft_exp

# ① 造子集：从 science.jsonl 取前 20 条有参考文本的，重新编号
D:\miniconda3\envs\nlp-seg\python.exe experiment.py prep

# ② 打分：GPT-2 算命中的实体分（本地，CPU，约 8 秒）
D:\miniconda3\envs\nlp-seg\python.exe experiment.py score

# ③ 自检：不调 API，检查高亮覆盖与提示词差异
D:\miniconda3\envs\nlp-seg\python.exe experiment.py check

# ④ 主实验：2 模式 × 20 条 × 3 次重复 = 120 次调用
set DEEPSEEK_API_KEY=sk-...
D:\miniconda3\envs\nlp-seg\python.exe experiment.py run
```

**PowerShell 写法**（别用 `set`）：
```powershell
$env:DEEPSEEK_API_KEY="sk-..."
& D:\miniconda3\envs\nlp-seg\python.exe experiment.py run
```

---

## 4. 耗时与成本

| 阶段 | 耗时 | 说明 |
|---|---|---|
| GPT-2 打分 | **8 秒** | 20 条，CPU，模型加载占大头 |
| 120 次 API 调用 | **66 秒** | 并发度 1，串行；单次约 0.55 秒 |
| 端到端 | **约 2 分钟** | 含数据加载与写盘 |

- 调用量：120 次（2 模式 × 20 条 × 3 重复）
- token 量级：每次输入约 1–2k token（prompt + 回答分段 + 参考文本）
- 费用：**约 0.2 元**，可忽略
- 若要扩到 70 条 × 3 次：约 420 次调用、4 分钟、0.7 元

---

## 5. 实验设计要点（为什么这么设）

1. **对照组**：vanilla = 原文直接判；coft = 加【】高亮后判。唯一变量是高亮。
2. **重复 3 次**：`temperature=0` 仍会抖动（实测同 prompt 两次 F1 可差 30 个点），
   单次结果不可信，必须报均值±标准差。
3. **修了原脚本的 bug**：`evaluation.py:126` 用 `str(i)` 查 int 键，
   导致所有样本都用了第 1 条的实体。本轮 `--fix-entity` 修正。
   （保留 `--bug-compat` 可复刻第一轮结果，用于对照。）
4. **补齐 TN**：原脚本只统计 TP/FP/FN，不统计 TN，导致无法判断模型是否"只会说真"。
5. **基线**：同时报"全判真"的 F1（0.8869），防止把"模型倾向说真"误读成方法有效。

---

## 6. 被追问时的答法

**Q：为什么用 GPT-2 不用 Llama？**
> 没有 GPU，7B 在本机跑不动；GPT-2 同样是因果语言模型，算自信息的公式一字不差，
> 只是分词更粗。这是算力约束下的替代，代价已写进局限。

**Q：20 条够吗？**
> 统计单位是 123 个判定单元，不是 20 个；而且要报的是均值±标准差和基线对比，
> 不是单点显著性结论。真要下强结论需要上百条 × 多领域，我们在局限里写明了。

**Q：跑一次多久？**
> 打分 8 秒，120 次调用 66 秒，端到端两分钟，纯 CPU。

**Q：花了多少钱？**
> 两毛钱左右。成本不是瓶颈，样本标注和领域覆盖才是。

**Q：为什么和讲稿上的数字不一样？**
> 讲稿是 10 条单次、且带实体查表 bug 的结果；这轮是 20 条 × 3 次、修了 bug。
> 两轮不可比，属于补做实验。

---

## 7. 产物位置

| 文件 | 说明 |
|---|---|
| `D:\DSH\111\work\coft_exp\experiment.py` | 主脚本（prep/score/check/run） |
| `D:\DSH\111\work\coft_exp\exp_science20.jsonl` | 20 条子集 |
| `D:\DSH\111\work\coft_exp\scorered_exp20.json` | 实体打分结果 |
| `D:\DSH\111\work\coft_exp\results\detail.csv` | 120 行逐样本明细 |
| `D:\DSH\111\work\coft_exp\results\summary.json` | 汇总 |
| `D:\DSH\111\work\coft_exp\results\raw_outputs.jsonl` | 每次调用原始返回 |
| `D:\DSH\111\work\coft_exp\结果表-COFT扩展实验.md` | 结果表 |
| `D:\DSH\111\work\coft_exp\参数手册-COFT.md` | 参数含义 |
