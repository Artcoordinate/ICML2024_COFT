# -*- coding: utf-8 -*-
"""Verify: for samples reported as 'not highlighted', the coft prompt equals the vanilla prompt."""
import json, sys
import importlib.util

spec = importlib.util.spec_from_file_location("exp", "experiment.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

m.SUBSET, m.SCORED, m.RESULTS = m.paths_for(70)
ab = m.load_ablation()
table = m.build_entities(ab, True)
rows = m.read_jsonl("exp_science70.jsonl")

import csv
hl = {}
for r in csv.DictReader(open("results70/detail.csv", encoding="utf-8-sig")):
    hl[int(r["sample"])] = r["highlighted"] == "True"

diff = []
for i, r in enumerate(rows):
    ref = r["ref_contents"][0]
    ents = m.entity_for(ab, table, i, True)
    new = ab.annotate_text(ref, ents)
    pv = ab.build_prompt(r["prompt"], r["segmented_response"], ref, len(r["labels"]))
    pc = ab.build_prompt(r["prompt"], r["segmented_response"], new, len(r["labels"]))
    s = i + 1
    if pv != pc:
        diff.append(s)
    if hl.get(s) and pv == pc:
        print(f"[warn] sample {s}: marked highlighted but prompt identical")
    if (not hl.get(s)) and pv != pc:
        print(f"[warn] sample {s}: marked non-highlighted but prompt differs")

print("nohl samples with identical prompt:", sum(1 for s in range(1, 71) if not hl.get(s) and s not in diff))
print("nohl total:", sum(1 for s in range(1, 71) if not hl.get(s)))
print("prompt-differing samples:", diff)
