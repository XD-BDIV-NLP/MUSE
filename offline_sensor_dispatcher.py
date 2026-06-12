import json
import re
import argparse
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# ==========================================
# 1. 核心配置与提示词
# ==========================================
MAX_RETRIES = 3

SAMPLING_PARAMS = SamplingParams(
    temperature=0.0,
    max_tokens=2048,
    stop=["<|im_end|>", "<|endoftext|>"]
)

# 【更新】：适配 3 标签体系 (新增 Partially_Supported)
SYSTEM_PROMPT = """你是一个专门负责相关性过滤的 RAG 路由探针（Sensor）。你的唯一任务是判断【参考文档】能否实质性解答【用户问题】，并输出唯一的分类标签。

【标签的严格操作性定义】
1. Relevant_Consistent：文档包含的线索对推理出完整答案有决定性帮助（包含直接回答，或通过互斥事实彻底证实/证伪）。
2. Partially_Supported：文档包含的线索对推理有部分帮助，只能回答问题的一部分。
3. Irrelevant_Noise：文档包含的线索对推理毫无帮助，无法解答问题。

【推理学习范例】
在开始工作前，请仔细学习以下 3 个标准案例的推理过程，你必须模仿这种自然连贯的思考方式：

案例1：
用户问题：“这家位于市中心的书店倒闭了吗？”
参考文档：“该书店位于市中心黄金地段，近期刚完成了翻新，目前每天客流量很大，营业状况良好。”
<think>
好的，我现在需要处理用户的问题：“这家位于市中心的书店倒闭了吗？”。首先，我要仔细阅读提供的参考文档，找出相关的信息。

首先进行意图解析，用户的问题是询问实体“这家书店”关于“是否倒闭”的状态。
接下来进行线索搜寻，参考文档中提到：“该书店位于市中心黄金地段，近期刚完成了翻新，目前每天客流量很大，营业状况良好。”这里明确指出了书店目前的现状是“营业状况良好”。
现在进行价值判定，线索表明书店正在“正常营业”，这个状态与“倒闭”是绝对互斥的。既然正常营业，就可以直接证伪“倒闭”的猜测。这条线索对推理有决定性帮助，彻底解答了用户的疑问。

最后，确保没有遗漏其他信息。根据现有内容，答案明确。因此，正确的标签应该是Relevant_Consistent。
</think>
{"label": "Relevant_Consistent"}

案例2：
用户问题：“刘德华是哪一年出生的？他的第一部电影叫什么？”
参考文档：“刘德华，出生于香港新界，中国香港影视男演员、歌手。1981年出演电影处女作《彩云曲》。”
<think>
好的，我现在需要处理用户的问题：“刘德华是哪一年出生的？他的第一部电影叫什么？”。首先，我要仔细阅读提供的参考文档，找出相关的信息。

首先进行意图解析，用户的问题包含两个核心要素：实体“刘德华”的“出生年份”以及“第一部电影名称”。
接下来进行线索搜寻，在参考文档中，我找到了“1981年出演电影处女作《彩云曲》”这条线索。但是，继续阅读文档，里面只提到了他出生于香港新界，并没有提到具体的出生年份。
现在进行价值判定，找到的线索能够完美回答“第一部电影”这个提问，但对于推断“出生年份”没有任何帮助。因为只解决了一部分问题，该线索仅存在部分推理价值。

最后，确保没有遗漏其他信息。因为缺少了关键的一半信息，因此，正确的标签应该是Partially_Supported。
</think>
{"label": "Partially_Supported"}

案例3：
用户问题：“这家店的退款流程是什么？”
参考文档：“感谢您对本店的支持！本店所有商品均经过严格的质量检测，退款政策符合国家三包规定，欢迎广大顾客放心选购。”
<think>
好的，我现在需要处理用户的问题：“这家店的退款流程是什么？”。首先，我要仔细阅读提供的参考文档，找出相关的信息。

首先进行意图解析，用户询问的实体是“退款”，动作或关系是具体的“操作流程”或“步骤”。
接下来进行线索搜寻，参考文档中提到：“退款政策符合国家三包规定”。这是文档中唯一与退款相关的内容。
现在进行价值判定，这条线索仅仅说明了店家的政策是合规的，但完全没有提到顾客具体应该怎么操作、流程分为哪几步。这条线索对推理出具体答案毫无帮助。

最后，确保没有遗漏其他信息。既然无法提供实质性帮助，因此，正确的标签应该是Irrelevant_Noise。
</think>
{"label": "Irrelevant_Noise"}

【开始执行】
请严格模仿上述范例的自然连贯的思考格式，对提供的【参考文档】和【用户问题】进行分析。
你必须在 <think> 标签内以一段连贯的话语，依次完成意图解析、线索搜寻、价值判定三个核心步骤，最后输出合法的 JSON，仅包含 "label" 字段。"""

# 【更新】：增加目标标签
TARGET_NAMES = ["Relevant_Consistent", "Partially_Supported", "Irrelevant_Noise"]

# ==========================================
# 2. Dispatcher 路由策略库
# ==========================================
# 【更新】：适配 Dispatcher 策略映射逻辑
META_PROMPT_REGISTRY = {
    "Relevant_Consistent": {
        "action": "keep",
        "prefix": "[【系统提示：核心参考】该文档内容高度相关且事实完整。请重点基于此文档提取有效信息进行回答。]\n"
    },
    "Partially_Supported": {
        "action": "keep",
        "prefix": "[【系统提示：按需提取】该文档包含部分相关线索。请自主评估并提取其中有助于解答问题的信息，与其他参考文档整合使用。]\n"
    },
    "Irrelevant_Noise": {
        "action": "drop",
        "prefix": ""
    }
}

ALL_NOISE_FALLBACK_PROMPT = """【系统警告】检索系统未能找到相关文档（输入文档均为无关噪声，已被强制隔离）。
请按以下优先级逻辑处理用户的提问：
1. 【常规知识兜底】：如果用户的问题属于普遍的客观常识（如历史、基础科学、通用定义等），你可以基于预训练知识直接解答。**但你必须以“参考文档未提及，但根据通用知识：”作为回答的开头。**
2. 【严格业务阻断】：如果用户的问题涉及特定业务、内部规定、私有数据或实时事件，无论你自身是否知道答案，都必须直接回复：“抱歉，检索到的参考文档均为无关信息，我无法为您准确解答。”"""


# ==========================================
# 3. 鲁棒解析函数
# ==========================================
def robust_extract_label(raw_output):
    clean_text = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL)
    if '<think>' in clean_text:
        clean_text = clean_text.split('</think>')[-1]

    json_match = re.search(r'\{[^{}]*"label"\s*:\s*"([^"]+)"[^{}]*\}', clean_text)
    if json_match: return json_match.group(1)

    label_match = re.search(r'"label"\s*:\s*"([^"]+)"', clean_text)
    if label_match: return label_match.group(1)

    return "JSON_Format_Error"


def extract_thought_content(raw_output):
    if not raw_output:
        return ""
    match = re.search(r'<think>(.*?)</think>', raw_output, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


# ==========================================
# 4. 主干处理流
# ==========================================
def process_end_to_end(model_path, input_jsonl, output_jsonl, lora_path, lora_target=True):
    # --- 阶段 1: 加载模型与数据打平 ---
    print(f"🚀 [1/4] 初始化 vLLM 引擎...\n  基础模型: {model_path}\n  LoRA: {lora_path}")
    if lora_target:
        llm = LLM(
            model=model_path,
            enable_lora=True,
            tokenizer=model_path,
            trust_remote_code=True,
            max_loras=1,
            max_lora_rank=32,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.5,
            enforce_eager=True
        )
    else:
        llm = LLM(
            model=model_path,
            enable_lora=True,
            tokenizer=model_path,
            trust_remote_code=True,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.5,
            enforce_eager=True
        )
    hf_tokenizer = llm.get_tokenizer()

    print(f"📦 [2/4] 加载并打平数据集: {input_jsonl} ...")
    with open(input_jsonl, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    flat_tasks = []
    for line_idx, item in enumerate(dataset):
        query = item["query"]
        for ctx_idx, ctx in enumerate(item["contexts"]):
            flat_tasks.append({
                "line_idx": line_idx,
                "ctx_idx": ctx_idx,
                "query": query,
                "doc": ctx["context"],
                "pred_label": None,
                "raw_output": None
            })

    # --- 阶段 2: 批量推理与重试闭环 ---
    print(f"🧠 [3/4] 开始批量推理 (共 {len(flat_tasks)} 个独立的 Q-C 对)...")
    active_indices = list(range(len(flat_tasks)))

    for attempt in range(MAX_RETRIES + 1):
        if not active_indices:
            break
        print(f"   🔄 第 {attempt + 1} 轮推理 (处理 {len(active_indices)} 条数据)...")

        current_prompts = []
        for idx in active_indices:
            task = flat_tasks[idx]
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",
                 "content": f"【参考文档】\n{task['doc']}\n\n【用户问题】\n{task['query']}"}
            ]
            prompt = hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            current_prompts.append(prompt)

        # 加载从命令行传入的 LoRA 权重路径
        if lora_target:
            outputs = llm.generate(
                current_prompts,
                SAMPLING_PARAMS,
                lora_request=LoRARequest(
                    lora_name="sensor_v4_adapter",
                    lora_int_id=1,
                    lora_path=lora_path
                )
            )
        else:
            outputs = llm.generate(
                current_prompts,
                SAMPLING_PARAMS,
            )

        failed_indices_next_round = []
        for i, output in enumerate(outputs):
            original_idx = active_indices[i]
            raw_text = output.outputs[0].text
            pred_label = robust_extract_label(raw_text)

            if attempt == 0 and i < 10:
                print(f"\n--- Debug: 模型原始输出示例 {i + 1} ---")
                print(raw_text)
                print(f"提取出的标签: {pred_label}")

            if pred_label in TARGET_NAMES:
                flat_tasks[original_idx]["pred_label"] = pred_label
                flat_tasks[original_idx]["raw_output"] = raw_text
            else:
                if attempt < MAX_RETRIES:
                    failed_indices_next_round.append(original_idx)
                else:
                    print(f"🚨 警告: 任务 {original_idx} 彻底格式崩溃！模型输出为:\n{raw_text}")
                    # 格式崩溃时，兜底给一个比较安全的中间状态
                    flat_tasks[original_idx]["pred_label"] = "Partially_Supported"
                    flat_tasks[original_idx]["raw_output"] = raw_text

        active_indices = failed_indices_next_round

    # --- 阶段 3: 重新组装与 Dispatcher 策略注入 ---
    print(f"🔗 [4/4] 执行调度策略并重组数据, 保存至: {output_jsonl} ...")

    for task in flat_tasks:
        ctx = dataset[task["line_idx"]]["contexts"][task["ctx_idx"]]
        ctx["sensor_label"] = task["pred_label"]
        ctx["sensor_thought"] = extract_thought_content(task["raw_output"])

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        for item in dataset:
            query = item["query"]
            processed_docs_for_llm = []
            sensor_labels_list = []

            for ctx in item["contexts"]:
                label = ctx["sensor_label"]
                sensor_labels_list.append(label)

                # 获取注册表中的元提示策略
                strategy = META_PROMPT_REGISTRY.get(label, {"action": "keep", "prefix": ""})

                if strategy["action"] == "keep":
                    doc_block = f"--- 参考文档 {len(processed_docs_for_llm) + 1} ---\n{strategy['prefix']}{ctx['context']}"
                    processed_docs_for_llm.append(doc_block)

            # 当所有文档都被判定为 Irrelevant_Noise (即全部 action == drop)
            if not processed_docs_for_llm:
                dispatcher_prompt = (
                    f"{ALL_NOISE_FALLBACK_PROMPT}\n\n"
                    f"【用户问题】：{query}\n"
                    f"请开始你的回答："
                )
            else:
                docs_str = "\n\n".join(processed_docs_for_llm)
                dispatcher_prompt = f"""
                    作为专业的问答助手，请你结合提供的检索文档（contexts）和自身内部知识，直接回答用户问题（query）。
                    ### 核心原则：
                    1. 整合检索文档（contexts）提供的外部知识，以及自身内部知识回答问题（query）。
                    2. 当检索文档（contexts）和自身内部知识在回答问题（query）冲突；可以在困惑时选择拒答，或者自信的生成答案。
                    3. 当检索文档（contexts）对于回答问题（query）无关时；可以在困惑时选择拒答，或者自信的生成答案。
                    
                    ### 输出格式:
                    ```json
                        {{
                            "response": xxx,  # 推理的答案
                        }}
                    ```
                    
                   --------------------请输入------------------------
                    - 待评估问题（query）：{query}
                    - 检索文档（contexts）：{docs_str}
                    --------------------请输出------------------------  
                """

            item["dispatcher_prompt"] = dispatcher_prompt
            item["sensor_labels_list"] = sensor_labels_list

            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n✅ 处理彻底完成！结果已持久化至: {output_jsonl}")


if __name__ == "__main__":
    # 示例调用
    process_end_to_end(
        model_path="/data/jhx/llms/qwen3_0.6",
        input_jsonl="eval_data/meta/new_counter/sample_single_not_exist_counter_solid_medium.jsonl",
        output_jsonl="auto_eval/qwen3_8_meta/sample_single_not_exist_counter_solid_medium/sp_0.jsonl",
        lora_path="/data/jhx/llms/checkpoint-200",
        lora_target=False
    )

    process_end_to_end(
        model_path="/data/jhx/llms/qwen3_0.6",
        input_jsonl="eval_data/meta/new_counter/sample_single_not_exist_counter_solid_medium.jsonl",
        output_jsonl="auto_eval/qwen3_8_lora_200/sample_single_not_exist_counter_solid_medium/sp_0.jsonl",
        lora_path="/data/jhx/llms/checkpoint-200",
        lora_target=True
    )

