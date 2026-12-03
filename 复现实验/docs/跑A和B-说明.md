# A / B 两件事怎么跑

脚本：`D:\DSH\111\work\coft_exp\experiment.py`
解释器：`D:\miniconda3\envs\nlp-seg\python.exe`
全部在 **纯 CPU** 上跑，不需要显卡。

---

## 先做的事：设 API Key（每人自己申请一个）

**cmd 窗口：**
```bat
set DEEPSEEK_API_KEY=sk-你的key
```
**PowerShell 窗口：**
```powershell
$env:DEEPSEEK_API_KEY="sk-你的key"
```

> key 只在当前窗口有效；换窗口要重设。充 10 元足够跑很多轮。

---

## B：逐单元多数投票（0 秒，不花钱）

已有 20 条的数据可以直接重算：

```bat
cd /d D:\DSH\111\work\coft_exp
D:\miniconda3\envs\nlp-seg\python.exe experiment.py vote --samples 20
```

输出三行：

| 子集 | 条数 | Vanilla F1 | COFT F1 | 差值 |
|---|---|---|---|---|
| 全部 | 20 | 0.8995 | 0.8229 | −0.0766 |
| 真高亮 | 14 | 0.9577 | 0.9650 | +0.0073 |
| 未高亮 | 6 | 0.7234 | 0.1875 | −0.5359 |

**只看"真高亮"那一行。** 未高亮那行的两个 prompt 完全一样，差值必定是噪声。

为什么 B 有意义：单次调用里 38/120 会整条判 False，投票能让单个单元的判定稳定一些。

---

## A：扩到 70 条（约 4 分钟，约 0.7 元）

前两步（选样本、GPT-2 打分）我已经跑完了，**你只需要跑最后一步**：

```bat
D:\miniconda3\envs\nlp-seg\python.exe experiment.py run --samples 70
```

一次跑完：70 条 × 2 模式 × 3 次 = **420 次调用**，自动输出：

- 逐次汇总（vanilla / coft 的 P、R、F1 均值±标准差）
- 自动接着打印 B 方案的投票结果（全部 / 真高亮 / 未高亮）

产物在 `results70\`：
- `detail.csv`：420 行逐样本明细
- `raw_outputs.jsonl`：每次调用的原始返回
- `summary.json`：逐次汇总
- `summary_vote.json`：投票汇总

### 已经确认的前置数据

| 项 | 值 |
|---|---|
| 有参考文本的 science 样本 | 70 条（science.jsonl 里全部） |
| 判定单元 | 393 个（真 321 / 假 72） |
| **预计真正高亮** | **51 条**（check 实测） |
| 平均参考文本长度 | 1475 字符 |
| GPT-2 打分耗时 | 42 秒 |

真高亮样本从 14 条涨到 51 条，这才是 A 的价值。

---

## 看结果时的三个判断标准

1. **看"真高亮"行的差值**——这是方法唯一可能生效的地方。
2. **看三次重复是否同号**——两次正一次负，说明还是噪声。
3. **看未高亮行**——它的差值是噪声的标尺。真高亮行的差值如果比它还小，就别下结论。

---

## 常见报错

| 报错 | 原因 | 解决 |
|---|---|---|
| `未找到 DEEPSEEK_API_KEY` | 新开的窗口没继承 | 在当前窗口重新 set |
| `ModuleNotFoundError: openai` | 用了系统 python | 必须用 `D:\miniconda3\envs\nlp-seg\python.exe` |
| `找不到 ... raw_outputs.jsonl` | 还没跑 run | 先跑 run 再跑 vote |
| GPT-2 下载卡住 | 网络 | 设 HF 镜像或换个网络 |
| 打印中文全是问号 | 控制台编码 | 不用管，结果在文件里 |

---

## 和之前 20 条结果的关系

`results20\` 是 20 条的结果，`results70\` 是 70 条的，互不覆盖。
答辩时优先用 70 条那套，20 条可以作为"小样本预实验"提一句。
