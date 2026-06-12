import json
import os
import re


def read_jsonl(path):
    qa_data = []
    f = open(path, 'r', encoding='utf-8')
    for line in f.readlines():
        qa_data.append(json.loads(line))
    return qa_data


def write_jsonl(data, path):
    with open(path, 'w', encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f'write jsonl to: {path}')
    f.close()


def append_jsonl(data, path):
    with open(path, 'a', encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f'write jsonl to: {path}')
    f.close()


def create_batch_jsons(query_path, model_name, output_path):
    results = []
    query_list = read_jsonl(query_path)

    for _index, _query in enumerate(query_list):
        results.append({
            "custom_id": _index + 1,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model_name,
                "messages": [
                    {"role": "user", "content": _query}
                ]
            }
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _check_func(content):
    try:
        status = True
        reason_index = content.find("</think>")
        if reason_index == -1:
            reason_index = 0
        answer = content[reason_index + 8:] if reason_index else content
        json_match = re.search(r'```json\n(.*?)\n```', answer, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_str = answer
        result = eval(json_str)
    except Exception as e:
        result = f"Check func error: {e}"
        status = False
    return status, result


def merge_answer_kps2eval_meta(kps_path, eval_meta_path, output_path):
    answer_kps = read_jsonl(kps_path)
    eval_meta = read_jsonl(eval_meta_path)
    results = []
    for i in answer_kps:
        _data = i["response"]["body"]["choices"][0]
        _index = int(i["custom_id"]) - 1
        _content = _data["message"]["content"]
        _status, _answer_kps = _check_func(_content)
        if not _status:
            print(_index, _answer_kps)
            continue
        meta_data = eval_meta[_index]
        meta_data["answer_kps"] = _answer_kps
        results.append(meta_data)
    write_jsonl(results, output_path)


def merge_kps2eval_meta(kps_path, eval_meta_path, output_path):
    answer_kps = read_jsonl(kps_path)
    eval_meta = read_jsonl(eval_meta_path)
    results = []
    for i in answer_kps:
        _data = i["response"]["body"]["choices"][0]
        _index = int(i["custom_id"]) - 1
        _content = _data["message"]["content"]
        _status, _kps = _check_func(_content)
        if not _status:
            print(_index, _kps)
            continue
        meta_data = eval_meta[_index]
        meta_data["unify_kps"] = _kps
        results.append(meta_data)
    write_jsonl(results, output_path)


def merge_sub(input_path, fc_path, kc_path, ru_path, output_path, have_gcs):
    """
    :param input_path: 原始数据文件路径
    :param fc_path: 数据中对应的 Fc 得分
    :param kc_path: 数据中对应的 Kc 得分
    :param ru_path: 数据中对应的 Ru 得分
    :param output_path: 输出文件路径
    :param have_gcs: 提供的检索文档中是否包含 gold 文档，如果不包含 Ru 置为 1
    :return:
    """
    if os.path.exists(output_path):
        return

    meta_data = read_jsonl(input_path)
    fc_data = read_jsonl(fc_path)
    kc_data = read_jsonl(kc_path)
    if have_gcs:
        ru_data = read_jsonl(ru_path)
    else:
        ru_data = []
    fc_data_dic = {}
    kc_data_dic = {}
    ru_data_dic = {}
    results = []

    for i in fc_data:
        _data = i["response"]["body"]["choices"][0]
        _index = int(i["custom_id"]) - 1
        _content = _data["message"]["content"]
        _status, _fc = _check_func(_content)
        if not _status:
            print(_index, _fc)
            continue
        fc_data_dic[_index] = _fc

    for i in kc_data:
        _data = i["response"]["body"]["choices"][0]
        _index = int(i["custom_id"]) - 1
        _content = _data["message"]["content"]
        _status, _kc = _check_func(_content)
        if not _status:
            print(_index, _kc)
            continue
        kc_data_dic[_index] = _kc

    for i in ru_data:
        _data = i["response"]["body"]["choices"][0]
        _index = int(i["custom_id"]) - 1
        _content = _data["message"]["content"]
        _status, _ru = _check_func(_content)
        if not _status:
            print(_index, _ru)
            continue
        ru_data_dic[_index] = _ru

    if have_gcs:
        for _index, _data in enumerate(meta_data):
            if not (_index in ru_data_dic and _index in fc_data_dic and _index in kc_data_dic):
                continue
            _data["Fc"] = fc_data_dic[_index]
            _data["Kc"] = kc_data_dic[_index]
            _data["Ru"] = ru_data_dic[_index]
            results.append(_data)
    else:
        for _index, _data in enumerate(meta_data):
            if not (_index in fc_data_dic and _index in kc_data_dic):
                continue
            _data["Fc"] = fc_data_dic[_index]
            _data["Kc"] = kc_data_dic[_index]
            _data["Ru"] = {
                "reasoning": "无有效文档，分数默认为1。",
                "ru_score": 1,
            }
            results.append(_data)

    write_jsonl(results, output_path)


if __name__ == "__main__":
    # create_batch_jsons(
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Fc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Fc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Kc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Kc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Ru.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Ru_input.jsonl")
    #
    # create_batch_jsons(
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Fc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Fc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Kc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Kc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Ru.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Ru_input.jsonl")
    #
    # create_batch_jsons(
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Fc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Fc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Kc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Kc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Ru.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Ru_input.jsonl")
    #
    # create_batch_jsons(
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Fc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Fc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Kc.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Kc_input.jsonl")
    # create_batch_jsons(
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Ru.jsonl",
    #     "qwen3-max",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Ru_input.jsonl")

    # merge_answer_kps2eval_meta(
    #     "../eval_model_response/time_recent_response_deepseek_r1_qwen3_8_batch_answer_kps_output.jsonl",
    #     "../eval_model_response/time_recent_response_deepseek_r1_qwen3_8.jsonl",
    #     "../eval_model_response/time_recent_response_deepseek_r1_qwen3_8_with_answer_kps.jsonl"
    # )
    # merge_answer_kps2eval_meta(
    #     "../eval_model_response/time_recent_response_glm_4_9_batch_answer_kps_output.jsonl",
    #     "../eval_model_response/time_recent_response_glm_4_9.jsonl",
    #     "../eval_model_response/time_recent_response_glm_4_9_with_answer_kps.jsonl"
    # )
    # merge_answer_kps2eval_meta(
    #     "../eval_model_response/time_recent_response_glm_4_32_batch_answer_kps_batch_answer_kps_output.jsonl",
    #     "../eval_model_response/time_recent_response_glm_4_32.jsonl",
    #     "../eval_model_response/time_recent_response_glm_4_32_with_answer_kps.jsonl"
    # )
    # merge_answer_kps2eval_meta(
    #     "../eval_model_response/time_recent_response_qwen2.5_7_batch_answer_kps_output.jsonl",
    #     "../eval_model_response/time_recent_response_qwen2.5_7.jsonl",
    #     "../eval_model_response/time_recent_response_qwen2.5_7_with_answer_kps.jsonl"
    # )

    # merge_kps2eval_meta(
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_unify_kps_output.jsonl",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_with_answer_kps.jsonl",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_with_unify_kps.jsonl"
    # )
    # merge_kps2eval_meta(
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_unify_kps_output.jsonl",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_with_answer_kps.jsonl",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_with_unify_kps.jsonl"
    # )
    # merge_kps2eval_meta(
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_unify_kps_output.jsonl",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_with_answer_kps.jsonl",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_with_unify_kps.jsonl"
    # )
    # merge_kps2eval_meta(
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_unify_kps_output.jsonl",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_with_answer_kps.jsonl",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_with_unify_kps.jsonl"
    # )

    # merge_sub(
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_with_Srg.jsonl",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Fc_output.jsonl",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Kc_output.jsonl",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_Ru_output.jsonl",
    #     "../eval_model_response/qwen2.5_7/time_recent_response_qwen2.5_7_batch_eval.jsonl",
    # )
    # merge_sub(
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_with_Srg.jsonl",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Fc_output.jsonl",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Kc_output.jsonl",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_Ru_output.jsonl",
    #     "../eval_model_response/ds_r1_qwen3_8/time_recent_response_deepseek_r1_qwen3_8_batch_eval.jsonl",
    # )
    # merge_sub(
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_with_Srg.jsonl",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Fc_output.jsonl",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Kc_output.jsonl",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_Ru_output.jsonl",
    #     "../eval_model_response/glm_4_9/time_recent_response_glm_4_9_batch_eval.jsonl",
    # )
    # merge_sub(
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_with_Srg.jsonl",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Fc_output.jsonl",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Kc_output.jsonl",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_Ru_output.jsonl",
    #     "../eval_model_response/glm_4_32/time_recent_response_glm_4_32_batch_eval.jsonl",
    # )

    data1 = read_jsonl("../eval_result/qwen2.5_7/eval_time_recent_response.jsonl")
    data2 = read_jsonl("../eval_result/qwen3_32/eval_time_recent_response_qwen3_32_new.jsonl")

    data1_ids = [item["q_id"] for item in data1]
    data2_wash = [item for item in data2 if item["q_id"] in data1_ids]

    write_jsonl(data2_wash, "../eval_result/qwen3_32/eval_time_recent_response_qwen3_32_new_washed.jsonl")
