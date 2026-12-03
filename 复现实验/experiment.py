# -*- coding: utf-8 -*-
"""COFT 扩展实验：20 条 science × 3 次重复 × 2 模式。

子命令：
    python experiment.py prep            生成 exp_science20.jsonl
    python experiment.py score           用 GPT-2 给实体打分（本地 CPU）
    python experiment.py check           不调 API，检查高亮覆盖率
    python experiment.py run             调 API 跑全部 120 次
    python experiment.py run --dry-run   只拼提示词不调用

所有产物写在脚本同目录，不修改原仓库任何文件。
"""
import argparse
import csv
import importlib.util
import json
import os
import random
import statistics
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\python\111\pythonProject3\ICML2024_COFT"
WORK = os.path.dirname(os.path.abspath(__file__))


def paths_for(n):
    """按样本数区分产物，避免 20 条和 70 条互相覆盖。"""
    return (os.path.join(WORK, f"exp_science{n}.jsonl"),
            os.path.join(WORK, f"scorered_exp{n}.json"),
            os.path.join(WORK, f"results{n}"))


SUBSET, SCORED, RESULTS = paths_for(20)
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-chat"


def load_ablation():
    """复用 run_ablation.py 里的分词/高亮/提示词/解析，保证与第一轮完全一致。"""
    path = os.path.join(ROOT, "run_ablation.py")
    spec = importlib.util.spec_from_file_location("run_ablation", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- prep

def cmd_prep(args):
    rows = read_jsonl(os.path.join(ROOT, "science.jsonl"))
    ok = [r for r in rows if r.get("ref_contents") and r["ref_contents"][0].strip()]
    subset = ok[: args.samples]
    for i, r in enumerate(subset):
        r["index"] = i          # scorer.py 用 entry['index'] 当输出 id
        r["id"] = i
    with open(SUBSET, "w", encoding="utf-8") as f:
        for r in subset:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    units = sum(len(r["labels"]) for r in subset)
    true_n = sum(sum(1 for x in r["labels"] if x) for r in subset)
    print(f"子集：{len(subset)} 条，判定单元 {units}，真 {true_n}，假 {units - true_n}")
    print(f"平均参考文本长度 {round(sum(len(r['ref_contents'][0]) for r in subset) / len(subset))}")


# ---------------------------------------------------------------- score

def cmd_score(args):
    src = open(os.path.join(ROOT, "scorer.py"), encoding="utf-8").read()
    cut = src.rfind("process_wiki_file(")      # 去掉文件末尾那行自动执行
    ns = {}
    exec(compile(src[:cut], "scorer.py", "exec"), ns)
    calc = ns["RelevanceCalculator"]("gpt2", "cpu")

    rows = read_jsonl(SUBSET)
    t0 = time.time()
    with open(SCORED, "w", encoding="utf-8") as f:
        for i, entry in enumerate(rows, 1):
            question = entry["prompt"] + " " + " ".join(entry["segmented_response"])
            answer = str(entry["ref_contents"][0])
            scores = calc.calculate_ts_isf_score(question, answer)
            f.write(json.dumps({"id": entry["index"],
                                "entity": {t: s for t, s in scores}},
                               ensure_ascii=False) + "\n")
            print(f"\r打分 {i}/{len(rows)}  已用 {time.time() - t0:.0f}s", end="", flush=True)
    print(f"\n完成，{time.time() - t0:.0f}s -> {SCORED}")


# ---------------------------------------------------------------- check

def build_entities(ab, fix_entity):
    table = {}
    for line in open(SCORED, encoding="utf-8"):
        if line.strip():
            item = json.loads(line)
            table[item["id"]] = [k for k, v in item["entity"].items() if v > 0 and len(k) > 2]
    return table


def entity_for(ab, table, i, fix_entity):
    if fix_entity:
        return table.get(i, [])
    ents = table.get(str(i), [])          # 复刻原脚本 bug：str 键查 int 表
    if not ents and table:
        ents = list(table.values())[0]
    return ents


def cmd_check(args):
    ab = load_ablation()
    table = build_entities(ab, args.fix_entity)
    rows = read_jsonl(SUBSET)
    hit = 0
    total_units = 0
    for i, r in enumerate(rows):
        ref = r["ref_contents"][0]
        ents = entity_for(ab, table, i, args.fix_entity)
        new = ab.annotate_text(ref, ents)
        changed = new != ref
        hit += changed
        total_units += len(r["labels"])
        print(f"[{i + 1:2d}] 实体 {len(ents):3d}  高亮 {'是' if changed else '否'}  "
              f"单元 {len(r['labels'])}  参考长度 {len(ref)}")
    print(f"\n高亮覆盖 {hit}/{len(rows)} 条，判定单元合计 {total_units}")
    print("提示：fix_entity=False 时覆盖会明显偏低，说明复刻成功。")


# ---------------------------------------------------------------- run

def call_llm(client, prompt, retries=3):
    for k in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return resp.choices[0].message.content
        except Exception as e:
            if k == retries - 1:
                raise
            print(f"  重试 {k + 1}: {e}")
            time.sleep(3)


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def cmd_run(args):
    ab = load_ablation()
    table = build_entities(ab, args.fix_entity)
    rows = read_jsonl(SUBSET)
    os.makedirs(RESULTS, exist_ok=True)

    client = None
    if not args.dry_run:
        from openai import OpenAI
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            sys.exit("未找到 DEEPSEEK_API_KEY，请在新开的终端里运行。")
        client = OpenAI(api_key=key, base_url=BASE_URL)

    per_record = []
    raw_path = os.path.join(RESULTS, "raw_outputs.jsonl")
    t0 = time.time()
    calls = 0

    all_false = 0
    rng = random.Random(args.seed)
    tasks = [(i, mode) for i in range(len(rows)) for mode in ("vanilla", "coft")]
    orders = {}

    for rep in range(1, args.repeats + 1):
        order = tasks[:]
        if args.shuffle:
            rng.shuffle(order)
        orders[rep] = [[i + 1, m] for i, m in order]
        for pos, (i, mode) in enumerate(order):
                r = rows[i]
                ref = r["ref_contents"][0]
                labels = r["labels"]
                if mode == "coft":
                    ents = entity_for(ab, table, i, args.fix_entity)
                    reference = ab.annotate_text(ref, ents)
                else:
                    reference = ref

                prompt = ab.build_prompt(r["prompt"], r["segmented_response"],
                                         reference, len(labels))
                if args.dry_run:
                    preds = [None] * len(labels)
                    out = "(dry-run)"
                else:
                    out = call_llm(client, prompt)
                    preds = ab.parse_preds(out, len(labels))
                    calls += 1
                    if preds and not any(preds):
                        all_false += 1

                tp = fp = fn = tn = 0
                for y, p in zip(labels, preds):
                    if p is None:
                        continue
                    if y and p:
                        tp += 1
                    elif not y and p:
                        fp += 1
                    elif y and not p:
                        fn += 1
                    else:
                        tn += 1
                P, R, F = f1(tp, fp, fn)
                per_record.append({
                    "repeat": rep, "mode": mode, "sample": i + 1,
                    "order": pos, "units": len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "P": round(P, 4), "R": round(R, 4), "F1": round(F, 4),
                    "highlighted": reference != ref,
                })
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"repeat": rep, "mode": mode, "sample": i + 1,
                                        "order": pos,
                                        "output": out, "preds": preds,
                                        "highlighted": reference != ref},
                                       ensure_ascii=False) + "\n")
                print(f"\r[{rep}/{args.repeats}] {mode} {i + 1}/{len(rows)}", end="", flush=True)
    print()

    # 写明细
    detail = os.path.join(RESULTS, "detail.csv")
    with open(detail, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(per_record[0].keys()))
        w.writeheader()
        w.writerows(per_record)

    # 汇总：先按 repeat 汇总全局，再对 repeat 求均值/标准差
    summary = {}
    for mode in ("vanilla", "coft"):
        per_rep = []
        for rep in range(1, args.repeats + 1):
            recs = [x for x in per_record if x["mode"] == mode and x["repeat"] == rep]
            tp = sum(x["tp"] for x in recs)
            fp = sum(x["fp"] for x in recs)
            fn = sum(x["fn"] for x in recs)
            tn = sum(x["tn"] for x in recs)
            P, R, F = f1(tp, fp, fn)
            per_rep.append({"repeat": rep, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                            "P": P, "R": R, "F1": F})
        fs = [x["F1"] for x in per_rep]
        summary[mode] = {
            "runs": per_rep,
            "F1_mean": statistics.mean(fs),
            "F1_std": statistics.stdev(fs) if len(fs) > 1 else 0.0,
            "P_mean": statistics.mean(x["P"] for x in per_rep),
            "R_mean": statistics.mean(x["R"] for x in per_rep),
            "units": per_rep[0]["tp"] + per_rep[0]["fp"] + per_rep[0]["fn"] + per_rep[0]["tn"],
        }

    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(RESULTS, "orders.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "shuffle": args.shuffle, "orders": orders},
                  f, ensure_ascii=False, indent=2)

    print("\n===== 汇总（F1 为 %d 次重复的均值±标准差）=====" % args.repeats)
    for mode in ("vanilla", "coft"):
        s = summary[mode]
        print(f"{mode:8s} P={s['P_mean']:.4f} R={s['R_mean']:.4f} "
              f"F1={s['F1_mean']:.4f} ± {s['F1_std']:.4f}"
              f"   (单元 {s['units']})")
    diffs = [a["F1"] - b["F1"] for a, b in zip(summary["coft"]["runs"], summary["vanilla"]["runs"])]
    print(f"差值：均值 {statistics.mean(diffs):+.4f}，范围 [{min(diffs):+.4f}, {max(diffs):+.4f}]")
    if not args.dry_run:
        print(f"总调用 {calls} 次，整条判 False {all_false} 次，"
              f"耗时 {time.time() - t0:.0f}s")
        cmd_vote(args)          # 顺带输出 B 方案（逐单元多数投票）


# ---------------------------------------------------------------- vote（B 方案）

def load_votes(raw_path, repeats):
    recs = {}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                x = json.loads(line)
                recs[(x["mode"], x["repeat"], x["sample"])] = x["preds"]
    return recs


def vote_metrics(recs, rows, repeats, mode, sample_idx):
    """对每个判定单元取 repeats 次调用的多数结果，再算 P/R/F1。"""
    tp = fp = fn = tn = 0
    for i in sample_idx:
        labels = rows[i]["labels"]
        for u in range(len(labels)):
            votes = []
            for rep in range(1, repeats + 1):
                preds = recs.get((mode, rep, i + 1))
                if preds and u < len(preds) and preds[u] is not None:
                    votes.append(preds[u])
            if not votes:
                continue
            pred = sum(1 for v in votes if v) * 2 > len(votes)
            y = labels[u]
            if y and pred:
                tp += 1
            elif not y and pred:
                fp += 1
            elif y and not pred:
                fn += 1
            else:
                tn += 1
    P, R, F = f1(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "P": round(P, 4), "R": round(R, 4), "F1": round(F, 4)}


def cmd_vote(args):
    """离线重算：不调用 API，只读已有 raw_outputs.jsonl 做多数投票。"""
    rows = read_jsonl(SUBSET)
    raw_path = os.path.join(RESULTS, "raw_outputs.jsonl")
    if not os.path.exists(raw_path):
        sys.exit(f"找不到 {raw_path}，请先 run。")
    recs = load_votes(raw_path, args.repeats)

    # 高亮标记从 detail.csv 读（run 阶段写好的 highlighted 列）
    detail = os.path.join(RESULTS, "detail.csv")
    hi_set = set()
    with open(detail, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["mode"] == "coft" and row["highlighted"] == "True":
                hi_set.add(int(row["sample"]) - 1)
    hi = sorted(hi_set)
    lo = [i for i in range(len(rows)) if i not in hi_set]

    out = {"repeats": args.repeats, "samples": len(rows), "groups": {}}
    for name, idx in (("全部", list(range(len(rows)))),
                      ("真高亮", hi), ("未高亮", lo)):
        out["groups"][name] = {m: vote_metrics(recs, rows, args.repeats, m, idx)
                               for m in ("vanilla", "coft")}
    with open(os.path.join(RESULTS, "summary_vote.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n===== B 方案：%d 次重复逐单元多数投票 =====" % args.repeats)
    print(f"{'子集':6s} {'条数':>4s} {'Vanilla F1':>12s} {'COFT F1':>10s} {'差值':>8s}")
    for name, idx in (("全部", list(range(len(rows)))), ("真高亮", hi), ("未高亮", lo)):
        a = out["groups"][name]["vanilla"]["F1"]
        b = out["groups"][name]["coft"]["F1"]
        print(f"{name:6s} {len(idx):>4d} {a:>12.4f} {b:>10.4f} {b - a:>+8.4f}")
    print("（高亮子集是方法真正生效的样本；未高亮子集两模式 prompt 完全相同，差值应为噪声）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "score", "check", "run", "vote"])
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shuffle", action="store_true", default=True)
    ap.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fix-entity", action="store_true", default=True)
    ap.add_argument("--bug-compat", dest="fix_entity", action="store_false")
    args = ap.parse_args()
    global SUBSET, SCORED, RESULTS
    SUBSET, SCORED, RESULTS = paths_for(args.samples)
    {"prep": cmd_prep, "score": cmd_score, "check": cmd_check,
     "run": cmd_run, "vote": cmd_vote}[args.cmd](args)


if __name__ == "__main__":
    main()
