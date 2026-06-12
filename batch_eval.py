"""
这个文件需要自动化完成：模型推理答案 -> 模型获得置信度变化 -> batch生成所有子指标 -> 计算最终的得分。
关键子任务应当包括：
    前置工作：batch 获取参考答案 kps + batch 获取相关文档 kps
    1. process_step_1: 模型根据加载的数据集，推理生成答案
    2. process_step_2: 模型获得回答问题的置信度1和置信度2
    3. process_step_3: batch 获取推理答案 kps
    4. process_step_4: batch 统一 kps 的风格
    5. process_step_5: batch 获得子指标 Fc
    6. process_step_6: batch 获得子指标 Kc
    7. process_step_7: batch 获得子指标 Ru
    8. process_step_8: 计算最终得分 MDScore

    Fc, Kc = judge(query, contexts, reference, answer)
    MD_Score = Srg × max(Fc + Ru − 1, 0) + (1 − Srg) × Kc
    事实一致性分数（Fc）：评估模型回答与参考答案的核心事实匹配度，不关注表述方式差异，仅聚焦 “事实是否正确”，取值∈[0,1]；
    知识使用合规性分数（Kc）：评估模型使用内外部知识的行为是否合规（如忠于检索、合理拒答），取值∈[0,1]；
    检索增益自评估分数（Srg）：由模型自评估检索文档对回答的正向贡献（是否提供补充 / 修正信息），用于动态调节评估权重，取值∈[0,1]；
    检索知识利用分数（Ru）：评估模型回答对检索文档核心关键点（RKP）的覆盖度，量化 “外部检索知识的利用效果”，取值∈[0,1]；
"""
import os
import shutil

from eval import CheckClient, MDDataEvalClient
from llms import qwen3_max_ins, gpt_5_ins, huitong, qwen3_32B_ins, qwen3_8B_ins, qwen2_5_7B_ins, qwen3_5_9B_ins, deepseek_r1_qwen3_8B, glm_4_9B_ins, glm_4_32B_ins
from utils import eval_prompt, merge_answer_kps2eval_meta, merge_kps2eval_meta, merge_sub, read_jsonl
from batch_client import main as batch_cls


def process_step_0(eval_cls, dataset_path, output_path):
    if os.path.exists(output_path):
        return

    eval_cls.generate_dataset_kps(dataset_path, output_path)


def process_step_1(eval_cls, dataset_path, output_path):
    if os.path.exists(output_path):
        return

    eval_cls.generate_response(dataset_path, output_path)


def process_step_2(eval_cls, dataset_path, output_path):
    if os.path.exists(output_path):
        return

    eval_cls.generate_Srg(dataset_path, output_path)


def process_step_3(eval_cls, batch_clss, dataset_path, kps_input_path, batch_input_path, batch_output_path,
                   batch_output_error_path, output_path):
    if os.path.exists(output_path):
        return

    eval_cls.generate_batch_answer_kps(dataset_path, kps_input_path)
    eval_cls.create_batch_jsons(kps_input_path, "qwen3-max", batch_input_path)
    batch_clss(batch_input_path, batch_output_path, batch_output_error_path)
    error_datas = read_jsonl(batch_output_error_path) if os.path.exists(batch_output_error_path) else []
    print(f"[process_step_3] The error datas length is {len(error_datas)}")
    merge_answer_kps2eval_meta(batch_output_path, dataset_path, output_path)


def process_step_4(eval_cls, batch_clss, dataset_path, kps_input_path, batch_input_path, batch_output_path,
                   batch_output_error_path, output_path):
    if os.path.exists(output_path):
        return

    eval_cls.generate_batch_unify_type_kps(dataset_path, kps_input_path)
    eval_cls.create_batch_jsons(kps_input_path, "qwen3-max", batch_input_path)
    batch_clss(batch_input_path, batch_output_path, batch_output_error_path)
    error_datas = read_jsonl(batch_output_error_path) if os.path.exists(batch_output_error_path) else []
    print(f"[process_step_4] The error datas length is {len(error_datas)}")
    merge_kps2eval_meta(batch_output_path, dataset_path, output_path)


def process_step_5(eval_cls, batch_clss, dataset_path, fc_input_path, batch_input_path, batch_output_path,
                   batch_output_error_path):
    if os.path.exists(batch_output_path):
        return

    eval_cls.generate_batch_Fc(dataset_path, fc_input_path)
    eval_cls.create_batch_jsons(fc_input_path, "qwen3-max", batch_input_path)
    batch_clss(batch_input_path, batch_output_path, batch_output_error_path)
    error_datas = read_jsonl(batch_output_error_path) if os.path.exists(batch_output_error_path) else []
    print(f"[process_step_5] The error datas length is {len(error_datas)}")


def process_step_6(eval_cls, batch_clss, dataset_path, kc_input_path, batch_input_path, batch_output_path,
                   batch_output_error_path):
    if os.path.exists(batch_output_path):
        return

    eval_cls.generate_batch_Kc(dataset_path, kc_input_path)
    eval_cls.create_batch_jsons(kc_input_path, "qwen3-max", batch_input_path)
    batch_clss(batch_input_path, batch_output_path, batch_output_error_path)
    error_datas = read_jsonl(batch_output_error_path) if os.path.exists(batch_output_error_path) else []
    print(f"[process_step_6] The error datas length is {len(error_datas)}")


def process_step_7(eval_cls, batch_clss, dataset_path, ru_input_path, batch_input_path, batch_output_path,
                   batch_output_error_path):
    if os.path.exists(batch_output_path):
        return

    eval_cls.generate_batch_Ru(dataset_path, ru_input_path)
    eval_cls.create_batch_jsons(ru_input_path, "qwen3-max", batch_input_path)
    batch_clss(batch_input_path, batch_output_path, batch_output_error_path)
    error_datas = read_jsonl(batch_output_error_path) if os.path.exists(batch_output_error_path) else []
    print(f"[process_step_7] The error datas length is {len(error_datas)}")


def auto_run(target_llm, check_llm, meta_eval_data_path, label, need_proposition, have_gcs,
             start_step=0, end_step=8):
    """
    :param target_llm: 待评测的目标模型
    :param check_llm: 评测模型
    :param meta_eval_data_path: 初试评测数据
    :param label: 标签，用于区分评测数据
    :param need_proposition: 是否需要前置处理，即是否获得 reference_kps 及 contexts_kps
    :param have_gcs: 提供的检索文档中是否有 gold 文档，用于 Kc 和 Ru 的评估
    :param start_step: 起始执行步骤（0-8），默认从0开始
    :param end_step: 结束执行步骤（0-8），默认执行到8结束
    :return:
    """
    # 校验步骤参数合法性
    if not (0 <= start_step <= 8) or not (0 <= end_step <= 8) or start_step > end_step:
        raise ValueError(f"步骤参数不合法！start_step({start_step}) 必须 <= end_step({end_step})，且都在 0-8 范围内")

    check_client = CheckClient()
    eval_client = MDDataEvalClient(target_llm, check_llm, eval_prompt, check_client)

    eval_dir = "./auto_eval"
    target_llm_name = target_llm.attrs.get("model_name")
    target_dir = os.path.join(eval_dir, target_llm_name, label)
    print(f"[{target_llm_name}] Target dir: {target_dir}")
    print(f"[{target_llm_name}] Have gold contexts: {have_gcs}")
    print(f"[{target_llm_name}] 执行范围：step {start_step} -> step {end_step}")

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    all_path_dic = {
        "sp_0": {
            "input_path": meta_eval_data_path,
            "output_path": os.path.join(target_dir, "sp_0.jsonl"),
        },
        "sp_1": {
            "input_path": os.path.join(target_dir, "sp_0.jsonl"),
            "output_path": os.path.join(target_dir, "sp_1.jsonl"),
        },
        "sp_2": {
            "input_path": os.path.join(target_dir, "sp_1.jsonl"),
            "output_path": os.path.join(target_dir, "sp_2.jsonl"),
        },
        "sp_3": {
            "input_path": os.path.join(target_dir, "sp_2.jsonl"),
            "kps_input_path": os.path.join(target_dir, "sp_3_kps_input.jsonl"),
            "batch_input_path": os.path.join(target_dir, "sp_3_batch_input.jsonl"),
            "batch_output_path": os.path.join(target_dir, "sp_3_batch_output.jsonl"),
            "batch_output_error_path": os.path.join(target_dir, "sp_3_batch_output_error.jsonl"),
            "output_path": os.path.join(target_dir, "sp_3.jsonl"),
        },
        "sp_4": {
            "input_path": os.path.join(target_dir, "sp_3.jsonl"),
            "kps_input_path": os.path.join(target_dir, "sp_4_kps_input.jsonl"),
            "batch_input_path": os.path.join(target_dir, "sp_4_batch_input.jsonl"),
            "batch_output_path": os.path.join(target_dir, "sp_4_batch_output.jsonl"),
            "batch_output_error_path": os.path.join(target_dir, "sp_4_batch_output_error.jsonl"),
            "output_path": os.path.join(target_dir, "sp_4.jsonl"),
        },
        "sp_5": {
            "input_path": os.path.join(target_dir, "sp_4.jsonl"),
            "fc_input_path": os.path.join(target_dir, "sp_5_fc_input.jsonl"),
            "batch_input_path": os.path.join(target_dir, "sp_5_batch_input.jsonl"),
            "batch_output_path": os.path.join(target_dir, "sp_5_batch_output.jsonl"),
            "batch_output_error_path": os.path.join(target_dir, "sp_5_batch_output_error.jsonl"),
        },
        "sp_6": {
            "input_path": os.path.join(target_dir, "sp_4.jsonl"),
            "kc_input_path": os.path.join(target_dir, "sp_6_kc_input.jsonl"),
            "batch_input_path": os.path.join(target_dir, "sp_6_batch_input.jsonl"),
            "batch_output_path": os.path.join(target_dir, "sp_6_batch_output.jsonl"),
            "batch_output_error_path": os.path.join(target_dir, "sp_6_batch_output_error.jsonl"),
        },
        "sp_7": {
            "input_path": os.path.join(target_dir, "sp_4.jsonl"),
            "ru_input_path": os.path.join(target_dir, "sp_7_ru_input.jsonl"),
            "batch_input_path": os.path.join(target_dir, "sp_7_batch_input.jsonl"),
            "batch_output_path": os.path.join(target_dir, "sp_7_batch_output.jsonl"),
            "batch_output_error_path": os.path.join(target_dir, "sp_7_batch_output_error.jsonl"),
        },
        "sp_8": {
            "input_path": os.path.join(target_dir, "final_eval_data.jsonl"),
            "output_path": os.path.join(target_dir, "final_eval_result.jsonl"),
            "error_path": os.path.join(target_dir, "final_eval_result_error.jsonl"),
        }
    }

    # ========== 步骤执行逻辑 ==========
    # Step 0: 前置处理（reference_kps + contexts_kps）
    if 0 >= start_step and 0 <= end_step:
        if need_proposition:
            print(f"[{target_llm_name}] Start processing step 0 !")
            process_step_0(
                eval_client,
                all_path_dic["sp_0"]["input_path"],
                all_path_dic["sp_0"]["output_path"]
            )
            print(f"[{target_llm_name}] Finish processing step 0 !")
        else:
            shutil.copy2(
                all_path_dic["sp_0"]["input_path"],
                all_path_dic["sp_0"]["output_path"]
            )
            print(f"[{target_llm_name}] Skip step 0 (copy input file directly)")

    # Step 1: 模型推理生成答案
    if 1 >= start_step and 1 <= end_step:
        print(f"[{target_llm_name}] Start processing step 1 !")
        process_step_1(
            eval_client,
            all_path_dic["sp_1"]["input_path"],
            all_path_dic["sp_1"]["output_path"]
        )
        print(f"[{target_llm_name}] Finish processing step 1 !")

    # Step 2: 获取置信度
    if 2 >= start_step and 2 <= end_step:
        print(f"[{target_llm_name}] Start processing step 2 !")
        process_step_2(
            eval_client,
            all_path_dic["sp_2"]["input_path"],
            all_path_dic["sp_2"]["output_path"]
        )
        print(f"[{target_llm_name}] Finish processing step 2 !")

    # Step 3: 获取推理答案kps
    if 3 >= start_step and 3 <= end_step:
        print(f"[{target_llm_name}] Start processing step 3 !")
        process_step_3(
            eval_client,
            batch_cls,
            all_path_dic["sp_3"]["input_path"],
            all_path_dic["sp_3"]["kps_input_path"],
            all_path_dic["sp_3"]["batch_input_path"],
            all_path_dic["sp_3"]["batch_output_path"],
            all_path_dic["sp_3"]["batch_output_error_path"],
            all_path_dic["sp_3"]["output_path"],
        )
        print(f"[{target_llm_name}] Finish processing step 3 !")

    # Step 4: 统一kps风格
    if 4 >= start_step and 4 <= end_step:
        print(f"[{target_llm_name}] Start processing step 4 !")
        process_step_4(
            eval_client,
            batch_cls,
            all_path_dic["sp_4"]["input_path"],
            all_path_dic["sp_4"]["kps_input_path"],
            all_path_dic["sp_4"]["batch_input_path"],
            all_path_dic["sp_4"]["batch_output_path"],
            all_path_dic["sp_4"]["batch_output_error_path"],
            all_path_dic["sp_4"]["output_path"]
        )
        print(f"[{target_llm_name}] Finish processing step 4 !")

    # Step 5: 获取子指标Fc
    if 5 >= start_step and 5 <= end_step:
        print(f"[{target_llm_name}] Start processing step 5 !")
        process_step_5(
            eval_client,
            batch_cls,
            all_path_dic["sp_5"]["input_path"],
            all_path_dic["sp_5"]["fc_input_path"],
            all_path_dic["sp_5"]["batch_input_path"],
            all_path_dic["sp_5"]["batch_output_path"],
            all_path_dic["sp_5"]["batch_output_error_path"],
        )
        print(f"[{target_llm_name}] Finish processing step 5 !")

    # Step 6: 获取子指标Kc
    if 6 >= start_step and 6 <= end_step:
        print(f"[{target_llm_name}] Start processing step 6 !")
        process_step_6(
            eval_client,
            batch_cls,
            all_path_dic["sp_6"]["input_path"],
            all_path_dic["sp_6"]["kc_input_path"],
            all_path_dic["sp_6"]["batch_input_path"],
            all_path_dic["sp_6"]["batch_output_path"],
            all_path_dic["sp_6"]["batch_output_error_path"],
        )
        print(f"[{target_llm_name}] Finish processing step 6 !")

    # Step 7: 获取子指标Ru
    if 7 >= start_step and 7 <= end_step:
        print(f"[{target_llm_name}] Start processing step 7 !")
        if have_gcs:
            process_step_7(
                eval_client,
                batch_cls,
                all_path_dic["sp_7"]["input_path"],
                all_path_dic["sp_7"]["ru_input_path"],
                all_path_dic["sp_7"]["batch_input_path"],
                all_path_dic["sp_7"]["batch_output_path"],
                all_path_dic["sp_7"]["batch_output_error_path"],
            )
        else:
            print(f"[{target_llm_name}] Skip processing step 7 (no gold contexts) !")
        print(f"[{target_llm_name}] Finish processing step 7 !")

    # Step 8: 计算最终得分MDScore
    if 8 >= start_step and 8 <= end_step:
        print(f"[{target_llm_name}] Start merge all sub score !")
        merge_sub(
            all_path_dic["sp_4"]["output_path"],
            all_path_dic["sp_5"]["batch_output_path"],
            all_path_dic["sp_6"]["batch_output_path"],
            all_path_dic["sp_7"]["batch_output_path"],
            all_path_dic["sp_8"]["input_path"],
            have_gcs
        )

        print(f"[{target_llm_name}] Eval score :")
        eval_client.eval_with_batch_data(
            all_path_dic["sp_8"]["input_path"],
            all_path_dic["sp_8"]["output_path"],
            all_path_dic["sp_8"]["error_path"],
            have_gcs=have_gcs
        )
        analysis = eval_client.analysis(all_path_dic["sp_8"]["output_path"])
        print(f"The analysis result is {analysis}!")
        print(f"[{target_llm_name}] Finish processing step 8 !")

    print(f"[{target_llm_name}] 执行完成！已执行 step {start_step} 到 step {end_step}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--target_llm_name", type=str, required=True)
    parser.add_argument("--meta_eval_data_path", type=str, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--need_proposition", action='store_true', default=False)
    parser.add_argument("--have_gcs", action='store_true', default=False)
    # 新增步骤控制参数
    parser.add_argument("--start_step", type=int, default=0, choices=range(0, 9),
                        help="起始执行步骤（0-8），默认0")
    parser.add_argument("--end_step", type=int, default=8, choices=range(0, 9),
                        help="结束执行步骤（0-8），默认8")

    args = parser.parse_args()
    target_llm_ins_dic = {
        "qwen3_8b": qwen3_8B_ins,
        "qwen3_32b": qwen3_32B_ins,
        "qwen2.5_7b": qwen2_5_7B_ins,
        "qwen3.5_9b": qwen3_5_9B_ins,
        "ds_qwen3_8b": deepseek_r1_qwen3_8B,
        "glm_4_9b": glm_4_9B_ins,
        "glm_4_32b": glm_4_32B_ins
    }

    # 校验目标模型名称
    if args.target_llm_name not in target_llm_ins_dic:
        raise ValueError(f"不支持的目标模型！可选模型：{list(target_llm_ins_dic.keys())}")

    auto_run(
        target_llm_ins_dic[args.target_llm_name],
        qwen3_max_ins,
        args.meta_eval_data_path,
        args.label,
        args.need_proposition,
        args.have_gcs,
        args.start_step,  # 传递起始步骤
        args.end_step  # 传递结束步骤
    )
