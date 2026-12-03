# COFT 本地复现实验（70 条 × 2 模式 × 5 次）

## 一句话结论

高亮的方向是对的，幅度测不出来：真正触发高亮的 51 条上 F1 +2.31pp、召回 0.857→0.902；
但全量 70 条只有 +0.80pp（p=0.44），落在我们实测的 ±4pp 链路噪声带内，
**复现不出论文的 32.1% 相对提升**。原因见 docs/结果表-COFT扩展实验.md。

## 目录结构

```
复现实验/
├─ experiment.py              主脚本（prep / score / check / run / vote）
├─ an70.py, analyze.py        70 条逐单元多数投票与配对检验
├─ verify_prompt.py           验证"未高亮样本两模式 prompt 是否逐字节相同"
├─ 跑A_70条.bat               双击即可跑（Windows）
├─ exp_science70.jsonl        70 条子集（重新编号 index 0-69）
├─ scorered_exp70.json        GPT-2 实体重要性打分结果
├─ results70/                 主结果（detail.csv / raw_outputs.jsonl / summary*.json / orders.json）
├─ results70_batched/         旧版"按模式整批跑"的存档，仅用于对照说明
├─ results20/                 20 条试点
├─ docs/                      参数手册、实验设置卡、结果表、跑法说明、答辩材料
└─ logs/                      运行日志
```

## 怎么跑

```bat
cd /d D:\\python\\111\\pythonProject3\\ICML2024_COFT\\复现实验
set DEEPSEEK_API_KEY=你的key
D:\\miniconda3\\envs\\nlp-seg\\python.exe experiment.py run --samples 70
```

- 只想看高亮效果、不花钱：`experiment.py check --samples 70`
- 已有结果重新统计：`experiment.py vote --samples 70`
- 70 条 × 2 模式 × 5 次 = 700 次调用，约 11 分钟、1.5 元。

## 关键数字（逐单元多数投票）

| 子集 | 条数 | Vanilla F1 | COFT F1 | Δ | 检验 |
|---|---|---|---|---|---|
| 全部 | 70 | 0.8643 | 0.8723 | +0.80pp | McNemar 16/11, p=0.44 |
| 真高亮 | 51 | 0.8889 | 0.9120 | +2.31pp | 16/6, p=0.052 |
| 未高亮（对照） | 19 | 0.8000 | 0.7625 | −3.75pp | 0/5, 纯噪声 |

全判真多数类基线 F1 = 0.8992（393 单元中 321 个真）。
对照组两模式 prompt 逐字节相同，它的 −3.75pp 就是这条链路的噪声标尺。

## 结果文件怎么读

- `detail.csv`：一次运行一行，列 `repeat,mode,sample,units,tp,fp,fn,tn,P,R,F1,highlighted,order`
- `raw_outputs.jsonl`：每次调用的原始返回，列 `repeat,mode,sample,output,preds,highlighted,order`
- `summary.json`：按重复次数聚合的均值/标准差
- `summary_vote.json`：逐单元多数投票后的结果（对外报数用这个）

## 已知问题（答辩也算素材）

1. `experiment.py:26` 的 `ROOT` 写死指向本仓库；换机器要改。
2. 31% 的调用会整条返回 `[False, False, False]`，是 DeepSeek 判分器抖动的主因。
3. 实体由 GPT-2 产出，多为子词碎片（`rap`/`ers`），整词匹配下 70 条里只有 51 条真高亮。
4. `--bug-compat` 可复刻原 `evaluation.py` 的 `str(i)` 键不匹配 bug，仅用于对照。
5. `vote` 默认只统计前 3 次重复；本目录是 5 次数据，重算必须写 `--repeats 5`，否则数字对不上。
