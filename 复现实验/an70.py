# -*- coding: utf-8 -*-
"""Analyze the 70-sample run: majority-vote units, McNemar, per-sample movers."""
import csv, json, re, ast
from collections import defaultdict
from math import comb

BASE = "."
labels = {}
for line in open(f"{BASE}/exp_science70.jsonl", encoding="utf-8"):
    it = json.loads(line)
    labels[it["index"] + 1] = it["labels"]

hl = {}
for r in csv.DictReader(open(f"{BASE}/results70/detail.csv", encoding="utf-8-sig")):
    hl[int(r["sample"])] = r["highlighted"] == "True"

raw = [json.loads(l) for l in open(f"{BASE}/results70/raw_outputs.jsonl", encoding="utf-8")]


def parse(o):
    m = re.search(r"\[[^\[\]]*\]", o)
    if not m:
        return None
    try:
        v = ast.literal_eval(m.group(0))
        return [bool(x) for x in v]
    except Exception:
        return None


# per (sample, mode) -> list of 3 pred vectors
store = defaultdict(lambda: defaultdict(list))
for r in raw:
    p = parse(r["output"])
    if p is None:
        continue
    store[(r["sample"], r["mode"])][r["repeat"]] = p


def majority(vs):
    n = len(vs)
    return [sum(v[i] for v in vs) * 2 >= n for i in range(len(vs[0]))]


groups = {"all": None, "hl": True, "nohl": False}
res = {}
for gname, flag in groups.items():
    for mode in ("vanilla", "coft"):
        tp = fp = fn = tn = 0
        for s, lab in labels.items():
            if flag is not None and hl[s] != flag:
                continue
            vs = [store[(s, mode)][k] for k in (1, 2, 3) if store[(s, mode)].get(k)]
            if len(vs) < 3:
                continue
            pred = (majority(vs) + [False]*len(lab))[: len(lab)]
            for p, y in zip(pred, lab):
                if p and y: tp += 1
                elif p and not y: fp += 1
                elif not p and y: fn += 1
                else: tn += 1
        P = tp / (tp + fp) if tp + fp else 0
        R = tp / (tp + fn) if tp + fn else 0
        F1 = 2 * P * R / (P + R) if P + R else 0
        res[(gname, mode)] = dict(tp=tp, fp=fp, fn=fn, tn=tn, P=P, R=R, F1=F1)
        print(f"{gname:5s} {mode:8s} TP{tp:4d} FP{fp:3d} FN{fn:3d} TN{tn:3d}  P={P:.4f} R={R:.4f} F1={F1:.4f}")

# McNemar on discordant units (majority vote), per group
print("\nMcNemar (majority vote, discordant units):")
for gname, flag in groups.items():
    b = c = 0
    for s, lab in labels.items():
        if flag is not None and hl[s] != flag:
            continue
        pv = [store[(s, "vanilla")][k] for k in (1, 2, 3)]
        pc = [store[(s, "coft")][k] for k in (1, 2, 3)]
        if len(pv) < 3 or len(pc) < 3:
            continue
        mv = (majority(pv) + [False]*len(lab))[: len(lab)]
        mc = (majority(pc) + [False]*len(lab))[: len(lab)]
        for a, bb, y in zip(mv, mc, lab):
            if y:
                if not a and bb: b += 1
                elif a and not bb: c += 1
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    print(f"  {gname:5s} coft-fix={b:3d}  coft-break={c:3d}  p={p:.3f}")

# per-sample movers
print("\nPer-sample movers (majority F1, |d|>0.05):")
for s in sorted(labels):
    f = {}
    for mode in ("vanilla", "coft"):
        vs = [store[(s, mode)][k] for k in (1, 2, 3) if store[(s, mode)].get(k)]
        lab = labels[s]
        pred = (majority(vs) + [False]*len(lab))[: len(lab)] if len(vs) == 3 else None
        if pred is None:
            continue
        tp = sum(p and y for p, y in zip(pred, lab))
        fp = sum(p and not y for p, y in zip(pred, lab))
        fn = sum((not p) and y for p, y in zip(pred, lab))
        P = tp / (tp + fp) if tp + fp else 0
        R = tp / (tp + fn) if tp + fn else 0
        f[mode] = 2 * P * R / (P + R) if P + R else 0
    d = f["coft"] - f["vanilla"]
    if abs(d) > 0.05:
        print(f"  sample {s:3d} {'HL ' if hl[s] else '-- '} v={f['vanilla']:.3f} c={f['coft']:.3f} d={d:+.3f}")
