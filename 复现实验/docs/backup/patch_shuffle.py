# -*- coding: utf-8 -*-
"""Patch experiment.py: shuffle/interleave call order + count all-False outputs."""
import io

p = "experiment.py"
s = io.open(p, encoding="utf-8").read()
orig = s

# 1) import random
s = s.replace("import os\nimport statistics", "import os\nimport random\nimport statistics", 1)

# 2) loop header -> shuffled task list
old = '''    for rep in range(1, args.repeats + 1):
        for mode in ("vanilla", "coft"):
            for i, r in enumerate(rows):
                ref = r["ref_contents"][0]'''
new = '''    all_false = 0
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
                ref = r["ref_contents"][0]'''
assert old in s
s = s.replace(old, new, 1)

# 3) count all-False outputs
s = s.replace('''                    calls += 1''',
              '''                    calls += 1
                    if preds and not any(preds):
                        all_false += 1''', 1)

# 4) record order in detail rows
s = s.replace('''                    "repeat": rep, "mode": mode, "sample": i + 1,
                    "units": len(labels)''',
              '''                    "repeat": rep, "mode": mode, "sample": i + 1,
                    "order": pos, "units": len(labels)''', 1)

# 5) record order in raw rows
s = s.replace('''                    f.write(json.dumps({"repeat": rep, "mode": mode, "sample": i + 1,''',
              '''                    f.write(json.dumps({"repeat": rep, "mode": mode, "sample": i + 1,
                                        "order": pos,''', 1)

# 6) persist orders + report all_false
s = s.replace('''    print("\\n===== 汇总（F1 为 %d 次重复的均值±标准差）=====" % args.repeats)''',
              '''    with open(os.path.join(RESULTS, "orders.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "shuffle": args.shuffle, "orders": orders},
                  f, ensure_ascii=False, indent=2)

    print("\\n===== 汇总（F1 为 %d 次重复的均值±标准差）=====" % args.repeats)''', 1)

s = s.replace('''        print(f"总调用 {calls} 次，耗时 {time.time() - t0:.0f}s")''',
              '''        print(f"总调用 {calls} 次，整条判 False {all_false} 次，"
              f"耗时 {time.time() - t0:.0f}s")''', 1)

# 7) new CLI flags
s = s.replace('''    ap.add_argument("--dry-run", action="store_true")''',
              '''    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shuffle", action="store_true", default=True)
    ap.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    ap.add_argument("--seed", type=int, default=0)''', 1)

assert s != orig
io.open(p, "w", encoding="utf-8").write(s)
print("patched ok")
