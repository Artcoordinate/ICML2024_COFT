import json

data = []
with open('science.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        j = json.loads(line)
        data.append(j)
        if len(data) == 10:
            break

with open('mini_test.jsonl', 'w', encoding='utf-8') as f:
    for i, item in enumerate(data):
        item['index'] = i  # 强制重置为 0-9，方便对应
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
print("✅ 成功提取 10 条数据到 mini_test.jsonl")