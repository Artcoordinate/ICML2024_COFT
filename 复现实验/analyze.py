# -*- coding: utf-8 -*-
"""Generic analysis for a resultsNN folder: majority vote, groups, McNemar, control check.

Usage: python analyze.py --results results70 --subset exp_science70.jsonl --repeats 5
"""
import argparse
import ast
import csv
import json
import os
import re
from collections import defaultdict
from math import comb
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_preds(o, n):
    m = re.search(r"\[[^\[\]]*\]", o)
    if not m:
        return None
    try:
        v = [bool(x) for x in ast.literal_eval(m.group(0))]
    except Exception:
        return None
    return (v + [False] * n)[:n]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def prf(tp, fp, fn):
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results70")
    ap.add_argument("--subset", default="exp_science70.jsonl")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    labels = []
    for line in open(a.subset, encoding="utf-8"):
        labels.append(json.loads(line)["labels"])

    hl = {}
    for r in csv.DictReader(open(os.path.join(a.results, "detail.csv"), encoding="utf-8-sig")):
        if r["mode"] == "coft":
            hl[int(r["sample"])] = r["highlighted"] == "True"

    store = defaultdict(dict)
    allfalse = defaultdict(int)
    total = defaultdict(int)
    for line in open(os.path.join(a.results, "raw_outputs.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        s = x["sample"]
        p = parse_preds(x["output"], len(labels[s - 1]))
        store[(s, x["mode"])][x["repeat"]] = p
        total[x["mode"]] += 1
        if p and not any(p):
            allfalse[x["mode"]] += 1

    def votes(s, mode):
        vs = [store[(s, mode)][k] for k in sorted(store[(s, mode)])]
        n = len(vs)
        return [sum(v[i] for v in vs) * 2 > n for i in range(len(vs[0]))]

    def table(idx, mode):
        tp = fp = fn = tn = 0
        for s in idx:
            pred = votes(s, mode)
            for p, y in zip(pred, labels[s - 1]):
                if y and p: tp += 1
                elif not y and p: fp += 1
                elif y and not p: fn += 1
                else: tn += 1
        P, R, F = prf(tp, fp, fn)
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, P=P, R=R, F1=F)

    groups = {
        "全部": list(range(1, len(labels) + 1)),
        "真高亮": [s for s in hl if hl[s]],
        "未高亮": [s for s in hl if not hl[s]],
    }

    print(f"== {a.results}  ({len(labels)} samples, {a.repeats} repeats) ==")
    print(f"{'组':6s} {'条':>3s} {'单元':>4s}  {'Vanilla':>9s} {'COFT':>9s} {'差值':>8s}  McNemar(fix/break,p)")
    for name, idx in groups.items():
        t = {m: table(idx, m) for m in ("vanilla", "coft")}
        units = sum(t["vanilla"].values().__len__() and (t["vanilla"]["tp"] + t["vanilla"]["fp"] +
                                                         t["vanilla"]["fn"] + t["vanilla"]["tn"]) for _ in [0])
        b = c = 0
        for s in idx:
            pv, pc = votes(s, "vanilla"), votes(s, "coft")
            lab = labels[s - 1]
            for x, y, z in zip(pv, pc, lab):
                if z:
                    if not x and y: b += 1
                    elif x and not y: c += 1
            va = prf(*(sum(1 for p, q in zip(pv, lab) if p and q),
                           sum(1 for p, q in zip(pv, lab) if p and not q),
                           sum(1 for p, q in zip(pv, lab) if (not p) and q)))
            ca = prf(*(sum(1 for p, q in zip(pc, lab) if p and q),
                           sum(1 for p, q in zip(pc, lab) if p and not q),
                           sum(1 for p, q in zip(pc, lab) if (not p) and q)))
        print(f"{name:6s} {len(idx):>3d} {units:>4d}  {t['vanilla']['F1']:>9.4f} "
              f"{t['coft']['F1']:>9.4f} {t['coft']['F1'] - t['vanilla']['F1']:>+8.4f}  "
              f"{b:>3d}/{c:<3d} p={mcnemar(b, c):.3f}")

    # all-true baseline
    tot_true = sum(sum(lab) for lab in labels)
    tot = sum(len(lab) for lab in labels)
    P = tot_true / tot
    print(f"\n全判真基线: P={P:.4f} R=1 F1={2 * P / (1 + P):.4f}  (单元 {tot}, 真 {tot_true})")
    print(f"整条判 False: vanilla {allfalse['vanilla']}/{total['vanilla']}, "
          f"coft {allfalse['coft']}/{total['coft']}")
    hi_n = len([s for s in hl if hl[s]])
    print(f"高亮覆盖: {hi_n}/{len(labels)}")


if __name__ == "__main__":
    main()
