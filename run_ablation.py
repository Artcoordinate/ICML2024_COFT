"""COFT 复现 A/B 跑分脚本：vanilla（不高亮） vs coft（高亮），一次输出 P/R/F1。

用法（必须在本文件所在目录执行，因为要读同目录的 jsonl）：
    set DEEPSEEK_API_KEY=sk-xxxx
    python run_ablation.py                # 两种模式都跑
    python run_ablation.py --mode coft    # 只跑高亮组
    python run_ablation.py --limit 1      # 只跑第 1 条（省钱/验证环境）
    python run_ablation.py --dry-run      # 不调 API，只打印高亮前后文本
    python run_ablation.py --fix-entity   # 修正 str(i) 实体查表的 bug（会改变结果）

结果同时写入 run_log.txt，供答辩现场展示。
"""
import argparse
import ast
import json
import os
import re
import sys
import time
from datetime import datetime

# Windows 控制台默认 GBK，强制 UTF-8 输出，避免 emoji/箭头导致 UnicodeEncodeError
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""
os.environ["all_proxy"] = ""

BASE_URL = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-chat"


def sent_tokenize(text):
    return re.split(r'(?<=[.!?]) +', text)


def word_tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())


def annotate_text(text, entity_list, annotate_by='sentence'):
    """与 evaluation.py:38 保持一致的句子级高亮，总高亮长度 <= 全文 50%。"""
    text_units = sent_tokenize(text) if annotate_by == 'sentence' else text.split('\n')
    entity_presence = []
    for i, unit in enumerate(text_units):
        unit_words = word_tokenize(unit)
        count = sum(unit_words.count(e.lower()) for e in entity_list)
        if count > 0:
            entity_presence.append((i, count))
    entity_presence.sort(key=lambda x: x[1], reverse=True)

    annotations, total = set(), 0
    for index, _ in entity_presence:
        unit = text_units[index]
        if total + len(unit) <= len(text) * 0.5:
            annotations.add(index)
            total += len(unit)
            if annotate_by == 'sentence' and len(annotations) >= len(text_units) * 0.5:
                break

    out = [f"【{u}】" if i in annotations else u for i, u in enumerate(text_units)]
    return ' '.join(out) if annotate_by == 'sentence' else '\n'.join(out)


def build_prompt(question, segments, reference, n_labels):
    prompt_add = 'Please do not directly judge vague information as false.'
    return ("I will show you a question, a list of text segments, and a reference text. "
            "All the segments can be concatenated to form a complete answer to the question. "
            "Your task is to assess whether each text segment contains factual errors or not based on the reference text. "
            "Please do not directly judge vague information as false. "
            "Please pay close attention to the content in the symbol【 】in the reference text." + prompt_add +
            "\nPlease generate using the following format:"
            "\nAnswer: List the judgment results for each segments, such as: [True, False, ...]. "
            "Please only output the list, no more details. Note that the length of the list should be " + str(n_labels) +
            "\nBelow are my inputs:"
            "\nQuestion: " + question +
            "\nSegments:\n" + str(segments) +
            "\nReference text: " + reference + "\n")


def parse_preds(response, n):
    start, end = response.index("["), response.index("]") + 1
    out = ast.literal_eval(response[start:end])
    return [bool(x) for x in out][:n]


def load_entities(_unused=None):
    """读 scorered_mini.json，返回 {int id: [实体]}（保留原始 int 键）。"""
    table = {}
    with open('scorered_mini.json', 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            table[item['id']] = [k for k, v in item["entity"].items() if v > 0 and len(k) > 2]
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['vanilla', 'coft', 'both'], default='both')
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 条，0 表示全部')
    ap.add_argument('--dry-run', action='store_true', help='不调 API，只打印高亮前后对比')
    ap.add_argument('--fix-entity', action='store_true', help='修正 str(i) 查表 bug')
    args = ap.parse_args()

    rows = [json.loads(l) for l in open('mini_test.jsonl', encoding='utf-8') if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    id_entity = load_entities(args.fix_entity)

    modes = ['vanilla', 'coft'] if args.mode == 'both' else [args.mode]

    client = None
    if not args.dry_run:
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            print("【错误】未设置 DEEPSEEK_API_KEY。先执行：set DEEPSEEK_API_KEY=sk-xxxx")
            sys.exit(1)
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=BASE_URL)

    log_lines = [f"# {datetime.now():%Y-%m-%d %H:%M:%S} mode={args.mode} limit={args.limit} "
                 f"fix_entity={args.fix_entity} dry_run={args.dry_run}"]

    summary = {}
    for mode in modes:
        tp = fp = fn = tn = 0
        used = 0
        for row in rows:
            i = row['index']
            labels = row['labels']
            try:
                ref = row['ref_contents'][0]
            except Exception as e:
                msg = f"[{i + 1}] 跳过：ref_contents 为空（{e}）"
                print(msg); log_lines.append(msg)
                continue

            if mode == 'coft':
                # 与原 evaluation.py:129-131 完全一致；--fix-entity 则修正类型不匹配
                if args.fix_entity:
                    ents = id_entity.get(i, [])
                else:
                    ents = id_entity.get(str(i), [])
                    if not ents and id_entity:
                        ents = list(id_entity.values())[0]
                reference = annotate_text(ref, ents)
            else:
                reference = ref

            if args.dry_run:
                print(f"\n=== [{i + 1}] {mode} 参考文本 === 高亮: {'是' if reference != ref else '否'}")
                print(reference[:600])
                log_lines.append(f"[{i + 1}] {mode}: high-lighted={reference != ref}")
                used += 1
                continue

            prompt = build_prompt(row['prompt'], row['segmented_response'], reference, len(labels))
            print(f"\n--- 第 {i + 1} 条 [{mode}] ---")
            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                ).choices[0].message.content
            except Exception as e:
                print(f"❌ API 失败: {e}"); log_lines.append(f"[{i + 1}] {mode} API失败 {e}")
                continue

            try:
                preds = parse_preds(resp, len(labels))
            except Exception as e:
                print(f"⚠️ 解析失败: {e} | 原文: {resp[:120]}")
                log_lines.append(f"[{i + 1}] {mode} 解析失败 {resp[:200]}")
                continue

            print("🤖", preds)
            print("🎯", labels)
            log_lines.append(f"[{i + 1}] {mode} pred={preds} label={labels}")
            used += 1
            for p, g in zip(preds, labels):
                if p and g: tp += 1
                elif p and not g: fp += 1
                elif not p and g: fn += 1
                else: tn += 1
            time.sleep(0.5)

        if args.dry_run:
            print(f"\n[{mode}] 完成 {used} 条（dry-run，未调用 API）")
            continue

        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        units = tp + fp + fn + tn
        base_f1 = 2 * ((tp + fn) / units) / ((tp + fn) / units + 1) if units else 0.0
        summary[mode] = dict(TP=tp, FP=fp, FN=fn, TN=tn, P=p, R=r, F1=f1, units=units, base=base_f1)
        block = (f"\n===== {mode.upper()} | 单元 {units} (真 {tp + fn}) =====\n"
                 f"TP={tp} FP={fp} FN={fn} TN={tn}\n"
                 f"P={p:.4f} R={r:.4f} F1={f1:.4f}\n"
                 f"全判真基线 F1={base_f1:.4f}")
        print(block); log_lines.append(block)

    if summary:
        print("\n========== 汇总 ==========")
        for m, s in summary.items():
            print(f"{m:8s} P={s['P']:.4f} R={s['R']:.4f} F1={s['F1']:.4f}  (基线 {s['base']:.4f})")
        log_lines.append(json.dumps(summary, ensure_ascii=False, indent=2))

    try:
        with open('run_log.txt', 'a', encoding='utf-8') as f:
            f.write("\n".join(log_lines) + "\n")
        print("\n已追写 run_log.txt")
    except Exception as e:
        print(f"\n（日志未能写入磁盘：{e}，结果以上方终端输出为准）")


if __name__ == '__main__':
    main()
