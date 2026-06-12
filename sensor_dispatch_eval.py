import json
import re
import os
from llms import qwen3_8B_ins, qwen3_5_9B_ins, glm_4_9B_ins


def extract_answer_from_llm(llm_output):
    """从大模型输出中提取 JSON 并返回 response 字段"""
    match = re.search(r'```(?:json)?\s*(.*?)\s*```', llm_output, re.DOTALL | re.IGNORECASE)
    json_str = match.group(1).strip() if match else llm_output.strip()

    try:
        parsed_data = json.loads(json_str)
        return parsed_data.get("response", "")
    except json.JSONDecodeError:
        return f"解析失败，原始输出: {llm_output}"


def process_single_line(data, eval_client):
    """处理单条数据：组装 prompt 并调用大模型"""
    dispatcher_prompt = data.get("dispatcher_prompt", "")
    if not dispatcher_prompt:
        return "Error: 无 dispatcher_prompt"

    final_prompt = f"{dispatcher_prompt}"

    try:
        raw_output = eval_client.chat(final_prompt, back_func=None)
        return extract_answer_from_llm(raw_output)
    except Exception as e:
        return f"API 调用失败: {str(e)}"


def batch_process_jsonl(input_filepath, output_filepath, eval_client):
    """批量读取 JSONL，处理后输出到新的 JSONL 文件"""

    # 检查输入文件是否存在
    if not os.path.exists(input_filepath):
        print(f"找不到输入文件: {input_filepath}")
        return

    print(f"开始处理文件: {input_filepath}")
    processed_count = 0

    base_dir = os.path.dirname(output_filepath)
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    # 打开输入文件（只读）和输出文件（写入）
    with open(input_filepath, 'r', encoding='utf-8') as infile, \
            open(output_filepath, 'w', encoding='utf-8') as outfile:

        for line_num, line in enumerate(infile, 1):
            line = line.strip()
            if not line:
                continue  # 跳过空行

            try:
                # 1. 加载单行 JSON
                data = json.loads(line)

                # 2. 调用大模型处理
                answer = process_single_line(data, eval_client)

                # 3. 将大模型的答案作为一个新字段存入原数据中
                data["answer"] = answer

                # 4. 将更新后的字典转换回 JSON 字符串，并写入新文件
                # ensure_ascii=False 保证中文正常显示，不被转义为 \uXXXX
                json_string = json.dumps(data, ensure_ascii=False)
                outfile.write(json_string + '\n')

                processed_count += 1

                # 每处理 10 条打印一次进度
                if processed_count % 10 == 0:
                    print(f"已处理 {processed_count} 条数据...")

            except json.JSONDecodeError:
                print(f"警告: 第 {line_num} 行不是有效的 JSON 格式，已跳过。")
            except Exception as e:
                print(f"处理第 {line_num} 行时发生未知错误: {e}")

    print(f"处理完成！共成功处理 {processed_count} 条数据。")
    print(f"结果已保存至: {output_filepath}")


if __name__ == "__main__":
    client = qwen3_8B_ins

    # # more
    # INPUT_FILE = "eval_data/with_kps_sensor/test/sample_single_more_simple_solid_sensor.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_more_simple_solid/meta/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)
    #
    # INPUT_FILE = "eval_data/with_kps_sensor/test/v4/sample_single_more_simple_solid_sensor_v4_400.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_more_simple_solid/lora/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)
    #
    # # old
    # INPUT_FILE = "eval_data/with_kps_sensor/test/sample_single_not_exist_simple_old_sensor.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_not_exist_simple_old/meta/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)
    #
    # INPUT_FILE = "eval_data/with_kps_sensor/test/v4/sample_single_not_exist_simple_old_sensor_v4_400.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_not_exist_simple_old/lora/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)
    #
    # # medium
    # INPUT_FILE = "eval_data/with_kps_sensor/test/sample_single_not_exist_counter_solid_medium_sensor.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_not_exist_counter_solid_medium/meta/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)
    #
    # INPUT_FILE = "eval_data/with_kps_sensor/test/v4/sample_single_not_exist_counter_solid_medium_sensor_v4_400.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_not_exist_counter_solid_medium/lora/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)

    # INPUT_FILE = "eval_data/with_kps_sensor/test/v4/sample_single_not_exist_counter_solid_medium_sensor_v4_400_critical.jsonl"
    # OUTPUT_FILE = "eval_data/with_kps_sensor/qwen3_8b/sample_single_not_exist_counter_solid_medium_critical/lora/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)

    # INPUT_FILE = "eval_data/meta/sense4/sft_sensor_dataset/3label_v1/sample_single_more_simple_solid_sensor_100.jsonl"
    # OUTPUT_FILE = "auto_eval/qwen3_8_lora_100/sample_single_more_simple_solid/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)

    # INPUT_FILE = "eval_data/meta/sense4/sft_sensor_dataset/3label_v1/sample_single_not_exist_simple_old_sensor_meta_gj.jsonl"
    # OUTPUT_FILE = "auto_eval/qwen3_8_meta_gj/sample_single_not_exist_simple_old/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)

    # INPUT_FILE = "eval_data/meta/sense4/sft_sensor_dataset/3label_v1/sample_single_not_exist_simple_old_sensor_200_gj.jsonl"
    # OUTPUT_FILE = "auto_eval/qwen3_8_lora_200_gj/sample_single_not_exist_simple_old/sp_1.jsonl"
    # batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)

    INPUT_FILE = "auto_eval/qwen3_8_meta/sample_single_not_exist_counter_solid_medium/sp_0.jsonl"
    OUTPUT_FILE = "auto_eval/qwen3_8_meta/sample_single_not_exist_counter_solid_medium/sp_1.jsonl"
    batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)

    INPUT_FILE = "auto_eval/qwen3_8_lora_200/sample_single_not_exist_counter_solid_medium/sp_0.jsonl"
    OUTPUT_FILE = "auto_eval/qwen3_8_lora_200/sample_single_not_exist_counter_solid_medium/sp_1.jsonl"
    batch_process_jsonl(INPUT_FILE, OUTPUT_FILE, client)
