import json
import re
import time
import os
from openai import OpenAI

# ================= 1. 环境与代理设置 =================
# 强制清除系统代理，防止 API 请求被拦截
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""
os.environ["all_proxy"] = ""

# ================= 2. 配置你的 DeepSeek API =================
API_KEY = os.getenv("DEEPSEEK_API_KEY")  # 自动读取系统环境变量
BASE_URL = "https://api.deepseek.com/v1"  # DeepSeek 接口
MODEL_NAME = "deepseek-chat"  # DeepSeek 对话模型

if not API_KEY:
    print("【警告】未读取到 DEEPSEEK_API_KEY，请检查系统环境变量！")
    exit()

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ================= 3. 文本处理工具（替代 NLTK） =================
def sent_tokenize(text):
    """正则表达式分句"""
    # 按照句号、问号、感叹号加空格进行分句
    return re.split(r'(?<=[.!?]) +', text)


def word_tokenize(text):
    """正则表达式分词"""
    return re.findall(r'\b\w+\b', text.lower())


# ================= 4. 核心高亮函数 =================
def annotate_text(text, entity_list, annotate_by='sentence'):
    if annotate_by == 'sentence':
        text_units = sent_tokenize(text)
    elif annotate_by == 'paragraph':
        text_units = text.split('\n')
    else:
        raise ValueError("annotate_solely_by 'sentence' or 'paragraph'")

    entity_presence = []
    for i, unit in enumerate(text_units):
        unit_words = word_tokenize(unit)
        # 统计该句包含了多少个关键实体
        entity_count = sum(unit_words.count(entity.lower()) for entity in entity_list)
        if entity_count > 0:
            entity_presence.append((i, entity_count))

    # 按实体数量降序排序
    entity_presence_sorted = sorted(entity_presence, key=lambda x: x[1], reverse=True)

    annotations = set()
    total_length_annotated = 0

    # 动态阈值：控制高亮的文本长度不超过总长度的 50%
    for index, count in entity_presence_sorted:
        unit = text_units[index]
        if total_length_annotated + len(unit) <= len(text) * 0.5:
            annotations.add(index)
            total_length_annotated += len(unit)
            if annotate_by == 'sentence' and len(annotations) >= len(text_units) * 0.5:
                break

    annotated_text = []
    for i, unit in enumerate(text_units):
        if i in annotations:
            annotated_text.append(f"【{unit}】")
        else:
            annotated_text.append(unit)

    if annotate_by == 'sentence':
        return ' '.join(annotated_text)
    else:
        return '\n'.join(annotated_text)


# ================= 5. API 调用函数 =================
def call_llm_api(prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # 论文要求 greedy decoding
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"❌ API 请求失败: {e}")
        time.sleep(1)
        return ""


# ================= 6. 主流程 =================
if __name__ == "__main__":
    prompts = []
    sentences = []
    labels = []
    ref_contents = []

    # 读取测试数据
    with open('mini_test.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            j = json.loads(line)
            prompts.append(j["prompt"])
            sentences.append(j["segmented_response"])
            labels.append(j["labels"])
            ref_contents.append(j["ref_contents"])

    # 读取打分后的实体权重
    with open('scorered_mini.json', 'r', encoding='utf-8') as f:
        entities = [json.loads(line) for line in f if line.strip()]

    id_entity = {}
    for item in entities:
        # 提取分数大于 0 且长度大于 2 的实体词作为高亮目标
        valid_entities = [k for k, v in item["entity"].items() if v > 0 and len(k) > 2]
        id_entity[item['id']] = valid_entities

    TP = 0
    FP = 0
    FN = 0

    for i in range(len(prompts)):
        # 获取对应的实体列表
        entity_list = id_entity.get(str(i), [])
        if not entity_list:
            entity_list = list(id_entity.values())[0] if id_entity else []

        # 生成高亮文本
        try:
            highlighted_text = annotate_text(ref_contents[i][0], entity_list)
        except Exception as e:
            print(f"高亮失败，跳过: {e}")
            continue

        # 构造 Prompt
        prompt_add = 'Please do not directly judge vague information as false.'
        human_input = "I will show you a question, a list of text segments, and a reference text. All the segments can be concatenated to form a complete answer to the question. Your task is to assess whether each text segment contains factual errors or not based on the reference text. Please do not directly judge vague information as false. \
        Please pay close attention to the content in the symbol【 】in the reference text." + prompt_add + "\
        \nPlease generate using the following format:\
        \nAnswer: List the judgment results for each segments, such as: [True, False, ...]. Please only output the list, no more details. Note that the length of the list should be " + str(
            len(labels[i])) + "\
        \nBelow are my inputs:\
        \nQuestion: " + prompts[i] + \
                      "\nSegments:\n" + str(sentences[i]) + \
                      "\nReference text: " + highlighted_text + "\n"

        print(f"\n--- 正在测试第 {i + 1} 条数据 ---")
        response = call_llm_api(human_input)
        print("🤖 API 返回:", response)
        print("🎯 真实标签:", labels[i])

        # 解析结果并计算 P/R/F1
        try:
            start_index = response.index("[")
            end_index = response.index("]") + 1
            list_string = response[start_index:end_index]
            output = eval(list_string)

            for x in range(min(len(output), len(labels[i]))):
                if output[x] and labels[i][x]:
                    TP += 1
                elif output[x] and not labels[i][x]:
                    FP += 1
                elif not output[x] and labels[i][x]:
                    FN += 1
        except Exception as e:
            print("⚠️ 解析失败，跳过。错误信息:", e)

    # 打印最终指标
    print("\n================ 最终结果 ================")
    if TP + FP > 0 and TP + FN > 0:
        precision = TP / (TP + FP)
        recall = TP / (TP + FN)
        f1_score = 2 * (precision * recall) / (precision + recall)
        print(f"✅ Precision: {precision:.4f}")
        print(f"✅ Recall: {recall:.4f}")
        print(f"✅ F1 Score: {f1_score:.4f}")
    else:
        print("❌ 数据量太少，或者模型没有返回合法格式，无法计算 P/R/F1。")