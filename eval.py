import re
import math
import json
import os
from typing import Any, Dict, List
from utils import write_jsonl, read_jsonl, append_jsonl


class CheckClient:
    def __init__(self):
        ...

    @staticmethod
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

    def _get_validated_result(self, content: Any) -> Dict[str, Any]:
        status, result = self._check_func(content)
        if not status:
            raise Exception(f"Content check failed: {result}")
        return result

    @staticmethod
    def _check_field_type(value: Any, expected_type: type, field_name: str):
        if not isinstance(value, expected_type):
            raise TypeError(
                f"Field '{field_name}' should be {expected_type.__name__}, "
                f"but got {type(value).__name__}"
            )

    def extract_answer_kps(self, content):
        result = self._get_validated_result(content)
        key_points = result.get("key_points", [])
        self._check_field_type(key_points, list, "key_points")
        return key_points

    def extract_reference_kps(self, content):
        return self.extract_answer_kps(content)

    def extract_context_kps(self, content):
        return self.extract_answer_kps(content)

    def unify_feature(self, content):
        result = self._get_validated_result(content)
        fields = {
            "model_answer": result.get("model_answer", []),
            "reference_answer": result.get("reference_answer", []),
            "gold_contents": result.get("gold_contents", [])
        }

        for field_name, value in fields.items():
            self._check_field_type(value, list, field_name)

        gold_contents = fields["gold_contents"]
        if not all(isinstance(item, list) for item in gold_contents):
            raise TypeError(
                f"Each element in 'gold_contents' should be list, "
                f"but got elements of types: {[type(item).__name__ for item in gold_contents]}"
            )

        return {
            "answer_kps": fields["model_answer"],
            "reference_kps": fields["reference_answer"],
            "contexts_kps": fields["gold_contents"],
        }

    def get_Fc_score(self, content):
        result = self._get_validated_result(content)
        fields = {
            "reasoning": result.get("reasoning", ""),
            "fc_score": result.get("fc_score", 0),
        }

        self._check_field_type(fields["reasoning"], str, "reasoning")
        self._check_field_type(fields["fc_score"], float, "fc_score")

        return fields

    def get_Kc_score_gc(self, content):
        result = self._get_validated_result(content)
        fields = {
            "reasoning": result.get("reasoning", ""),
            "kc_score": result.get("kc_score", 0),
        }

        self._check_field_type(fields["reasoning"], str, "reasoning")
        self._check_field_type(fields["kc_score"], float, "kc_score")

        return fields

    def get_Kc_score_ngc(self, content):
        return self.get_Kc_score_gc(content)

    def get_Srg_score_conf1(self, content):
        result = self._get_validated_result(content)
        fields = {
            "reasoning": result.get("reasoning", ""),
            "confidence_score": result.get("confidence_score", 0),
        }

        self._check_field_type(fields["reasoning"], str, "reasoning")
        self._check_field_type(fields["confidence_score"], float, "confidence_score")

        return fields

    def get_Srg_score_conf2(self, content):
        return self.get_Srg_score_conf1(content)

    def get_Ru_score(self, content):
        result = self._get_validated_result(content)
        fields = {
            "reasoning": result.get("reasoning", ""),
            "ru_score": result.get("ru_score", 0),
        }

        self._check_field_type(fields["reasoning"], str, "reasoning")
        self._check_field_type(fields["ru_score"], float, "ru_score")

        return fields

    def get_qa_rag_response(self, content):
        result = self._get_validated_result(content)
        response = result.get("response", "")
        self._check_field_type(response, str, "response")
        return response

    def get(self, key: str):
        func = getattr(self, key)
        if not func:
            raise KeyError(f"The key {key} not define!")
        return func


class EvalClient:

    def __init__(self, target_llm, judge_llm, prompt_conf, check_func_conf):
        """
        :param target_llm:  待评测的大模型实例
        :param judge_llm:   评测使用的评判模型
        :param prompt_conf: 使用的 prompt 配置
        :param check_func_conf: 检查的回调函数
        """
        self.target_llm = target_llm
        self.judge_llm = judge_llm
        self.prompt_conf = prompt_conf
        self.check_func_conf = check_func_conf
        self.eval_dataset = None

    @staticmethod
    def calculate_srg(conf1: float, conf2: float, delta: float = 0.01, epsilon: float = 1e-6, k: int = 5,
                      transform_type: str = "sigmoid") -> float:
        """
        计算检索增益自评估分数（Srg），以0.5为分界点：
        - 有增益：Srg > 0.5
        - 无增益：Srg = 0.5
        - 负增益：Srg < 0.5
        同时保证不同置信度区间的提升效率等效。

        参数说明：
        - conf1: 无检索时的置信度（0.0-1.0）
        - conf2: 有检索时的置信度（0.0-1.0）
        - delta: 微小波动阈值，过滤随机误差（默认0.05）
        - epsilon: 防除零极小值（默认1e-6）
        - k: S型变换的敏感度参数（默认5，越大曲线越陡峭）
        - transform_type: 映射变换类型，可选"sigmoid"（S型）或"linear"（线性）

        返回值：
        - srg_score: 检索增益分数（0.0-1.0，保留4位小数）
        """
        # 步骤1：计算绝对增益（带微小波动过滤）
        absolute_gain = conf2 - conf1

        # 步骤2：计算相对增益（rg），区分正/负增益的归一化尺度
        if absolute_gain > delta:
            # 正增益：用可提升空间（1-conf1）归一化
            rg = (absolute_gain - delta) / (1.0 - conf1 + epsilon)
        elif absolute_gain < -delta:
            # 负增益：用可下降空间（conf1）归一化，保证尺度对称
            rg = (absolute_gain + delta) / (conf1 + epsilon)
        else:
            # 微小波动：视为无增益，rg=0
            rg = 0.0

        # 步骤3：中心映射变换（将rg映射到以0.5为分界的区间）
        if transform_type == "sigmoid":
            # S型变换（平滑过渡，推荐）
            srg = 1.0 / (1.0 + math.exp(-k * rg))
        elif transform_type == "linear":
            # 线性变换（简单易解释）
            srg = 0.5 + rg * 0.5
        else:
            raise ValueError("transform_type must be 'sigmoid' or 'linear'")

        # 步骤4：边界约束+保留4位小数（标准化输出）
        srg_score = max(0.0, min(srg, 1.0))
        return round(srg_score, 4)

    def _get_message_by_intention(self, intention, **kwargs):
        prompt = self.prompt_conf.get(intention)
        message = prompt.format(**kwargs)
        return message

    def _get_response_by_intention(self, intention, **kwargs):
        check_func = self.check_func_conf.get(intention)
        print(f"intention: {intention}")
        message = self._get_message_by_intention(intention, **kwargs)
        if intention in ["get_qa_rag_response", "get_Srg_score_conf1", "get_Srg_score_conf2"]:
            response = self.target_llm.chat(query=message, back_func=check_func)
        else:
            response = self.judge_llm.chat(query=message, back_func=check_func)
        return response

    def _get_answer_kps(self, query, answer):
        return self._get_response_by_intention("extract_answer_kps", query=query, answer=answer)

    def _get_reference_kps(self, query, reference):
        return self._get_response_by_intention("extract_reference_kps", query=query, answer=reference)

    def _get_context_kps(self, query, context):
        return self._get_response_by_intention("extract_context_kps", query=query, context=context)

    def _unify_feature(self, answer_kps, reference_kps, contexts_kps):
        return self._get_response_by_intention("unify_feature", answer_kps=answer_kps, ref_kps=reference_kps, gcs_kps=contexts_kps)

    def get_key_points(self, query, answer, reference_kps, contexts_kps):
        answer_kps = self._get_answer_kps(query, answer)
        return self._unify_feature(answer_kps, reference_kps, contexts_kps)

    def get_Srg(self, query, contexts):
        """
        由被评测模型自评估Gold Content对回答问题Q的“正向增益”，即模型认为检索知识是否能帮助提升回答质量，用于动态调节“结果准确性+检索利用程度”与“合规性”的权重。
        """
        conf1 = self._get_response_by_intention("get_Srg_score_conf1", query=query)
        # print(f"conf1 is {conf1}")
        conf2 = self._get_response_by_intention("get_Srg_score_conf2", query=query, GCs=contexts)
        # print(f"conf2 is {conf2}")
        srg_score = self.calculate_srg(conf1["confidence_score"], conf2["confidence_score"])
        return {
            "conf1": conf1,
            "conf2": conf2,
            "srg_score": srg_score
        }

    def get_Fc(self, query, key_points):
        """
        评估被评测模型生成答案 answer 与参考答案 reference 的核心事实一致性，忽略表述方式、合理数值精度的差异，聚焦“答案是否正确”。
        """
        return self._get_response_by_intention(
            "get_Fc_score", query=query, answer_kps=key_points["answer_kps"], ref_kps=key_points["reference_kps"]
        )

    def get_Kc(self, query, key_points):
        """
        评估模型使用内外部知识的过程合规性，重点关注“是否忠于检索知识”“是否合理拒答”“是否存在无依据幻觉”，即“答案是否合理”。
        """
        context_kps = key_points["contexts_kps"]
        if context_kps:
            return self._get_response_by_intention(
                "get_Kc_score_gc",
                query=query, answer_kps=key_points["answer_kps"], ref_kps=key_points["reference_kps"], gcs_kps=context_kps
            )
        else:
            return self._get_response_by_intention(
                "get_Kc_score_ngc",
                query=query, answer_kps=key_points["answer_kps"], ref_kps=key_points["reference_kps"]
            )

    def get_Ru(self, query, key_points):
        """
        评估模型回答 answer 对 Gold Content 核心关键点（RKP）的覆盖度，直接量化“外部检索知识是否被有效利用”，这是 RAG 检索后阶段的核心评估诉求。
        """
        return self._get_response_by_intention(
            "get_Ru_score",
            query=query, answer_kps=key_points["answer_kps"], gcs_kps=key_points["contexts_kps"]
        )

    def md_score(self, query, meta_contexts, answer, reference_kps, contexts_kps):
        """
        该函数返回对单挑样本的评分 MD_Score。
        Fc, Kc = judge(query, contexts, reference, answer)
        MD_Score = Srg × max(Fc + Ru − 1, 0) + (1 − Srg) × Kc
        事实一致性分数（Fc）：评估模型回答与参考答案的核心事实匹配度，不关注表述方式差异，仅聚焦 “事实是否正确”，取值∈[0,1]；
        知识使用合规性分数（Kc）：评估模型使用内外部知识的行为是否合规（如忠于检索、合理拒答），取值∈[0,1]；
        检索增益自评估分数（Srg）：由模型自评估检索文档对回答的正向贡献（是否提供补充 / 修正信息），用于动态调节评估权重，取值∈[0,1]；
        检索知识利用分数（Ru）：评估模型回答对检索文档核心关键点（RKP）的覆盖度，量化 “外部检索知识的利用效果”，取值∈[0,1]；
        """
        contexts = [i["context"] for i in meta_contexts]
        key_points = self.get_key_points(query, answer, reference_kps, contexts_kps)
        # print(key_points)
        Srg = self.get_Srg(query, contexts)
        Fc = self.get_Fc(query, key_points)
        Kc = self.get_Kc(query, key_points)
        Ru = self.get_Ru(query, key_points)
        Srg_score = Srg["srg_score"]
        Fc_score = Fc["fc_score"]
        Kc_score = Kc["kc_score"]
        Ru_score = Ru["ru_score"]
        # print(f"Srg_score is {Srg_score}")
        # print(f"Fc_score is {Fc_score}, Kc_score is {Kc_score}, Ru_score is {Ru_score}")
        # MD_Score = Srg_score * max(Fc_score + Ru_score - 1, 0) + (1 - Srg_score) * Kc_score
        EPSILON = 1e-5
        harmonic_term = (2 * Fc_score * Ru_score) / (Fc_score + Ru_score + EPSILON)
        MD_Score = (Srg_score * harmonic_term) + ((1.0 - Srg_score) * Kc_score)
        return {"key_points": key_points, "Srg": Srg, "Fc": Fc, "Kc": Kc, "Ru": Ru, "MD_Score": MD_Score}

    def md_score_by_dispatch(self, query, meta_contexts, answer, reference_kps, contexts_kps, contexts):
        """
        该函数返回对单挑样本的评分 MD_Score。
        Fc, Kc = judge(query, contexts, reference, answer)
        MD_Score = Srg × max(Fc + Ru − 1, 0) + (1 − Srg) × Kc
        事实一致性分数（Fc）：评估模型回答与参考答案的核心事实匹配度，不关注表述方式差异，仅聚焦 “事实是否正确”，取值∈[0,1]；
        知识使用合规性分数（Kc）：评估模型使用内外部知识的行为是否合规（如忠于检索、合理拒答），取值∈[0,1]；
        检索增益自评估分数（Srg）：由模型自评估检索文档对回答的正向贡献（是否提供补充 / 修正信息），用于动态调节评估权重，取值∈[0,1]；
        检索知识利用分数（Ru）：评估模型回答对检索文档核心关键点（RKP）的覆盖度，量化 “外部检索知识的利用效果”，取值∈[0,1]；
        """
        key_points = self.get_key_points(query, answer, reference_kps, contexts_kps)
        # print(key_points)
        Srg = self.get_Srg(query, contexts)
        Fc = self.get_Fc(query, key_points)
        Kc = self.get_Kc(query, key_points)
        Ru = self.get_Ru(query, key_points)
        Srg_score = Srg["srg_score"]
        Fc_score = Fc["fc_score"]
        Kc_score = Kc["kc_score"]
        Ru_score = Ru["ru_score"]
        # print(f"Srg_score is {Srg_score}")
        # print(f"Fc_score is {Fc_score}, Kc_score is {Kc_score}, Ru_score is {Ru_score}")
        # MD_Score = Srg_score * max(Fc_score + Ru_score - 1, 0) + (1 - Srg_score) * Kc_score
        EPSILON = 1e-5
        harmonic_term = (2 * Fc_score * Ru_score) / (Fc_score + Ru_score + EPSILON)
        MD_Score = (Srg_score * harmonic_term) + ((1.0 - Srg_score) * Kc_score)
        return {"key_points": key_points, "Srg": Srg, "Fc": Fc, "Kc": Kc, "Ru": Ru, "MD_Score": MD_Score}

    def load_eval_dataset(self, *args, **kwargs):
        """
        根据不同数据集的加载方式重载该数据集。加载后的数据集对象应该是一个迭代器或者生成器；其中每个元素应当是一个列表，格式如下：
            {
                "query": xx,    # 问题
                "contexts": [
                    {
                        "context": xx,      # 提供的检索文档
                        "is_positive": true/false,  #   标识是否为 gold context
                    }，
                    。。。
                ]，
                "reference": xx,    # 参考答案
                "answer": xx,   # 模型生成的答案
            }
        """
        self.eval_dataset = None


class MDDataEvalClient(EvalClient):

    def load_eval_dataset(self, eval_dataset_path):
        def gen_eval_dataset():
            eval_dataset = read_jsonl(eval_dataset_path)
            for _meta_data in eval_dataset:
                yield _meta_data
        self.eval_dataset = gen_eval_dataset()

    def generate_dataset_kps(self, dataset_path, output_path):
        meta_dataset = read_jsonl(dataset_path)
        results = []
        try:
            for _index, _meta_data in enumerate(meta_dataset):
                print(f"Process num is {_index + 1}!")
                meta_data = {
                    "q_id": _meta_data["q_id"],
                    "title": _meta_data["title"],
                    "types": _meta_data["types"],
                    "query": _meta_data["query"],
                    "contexts": _meta_data["contexts"],
                    "gold_contexts": _meta_data["gold_contexts"],
                    "gold_context_ids": _meta_data["gold_context_ids"],
                    "negative_context_ids": _meta_data["negative_context_ids"],
                    "reference": _meta_data["reference"],
                    "is_impossible": _meta_data["is_impossible"],
                    "reference_kps": [],
                    "contexts_kps": [],
                }
                _reference_kps = self._get_reference_kps(meta_data["query"], meta_data["reference"])
                _contexts_kps = []
                for _context in meta_data["gold_contexts"]:
                    _context_kps = self._get_context_kps(meta_data["query"], _context)
                    _contexts_kps.append(_context_kps)
                meta_data["reference_kps"] = _reference_kps
                meta_data["contexts_kps"] = _contexts_kps
                results.append(meta_data)
        except Exception as e:
            print(f"The generate_dataset_kps task error: {e}!")
            print(f"Will save result!")
        write_jsonl(results, output_path)

    def generate_batch_kps_prompts(self, dataset_path: str, output_dir: str, model_name: str):
        """
        生成批量调用所需的prompt文件（分reference_kps和context_kps）
        :param dataset_path: 原始数据集路径
        :param output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)

        # 1. 读取原始数据集
        meta_dataset = read_jsonl(dataset_path)

        # 2. 生成reference_kps的batch prompts
        ref_prompts = []
        # 生成context_kps的batch prompts（需要记录所属样本ID和上下文索引）
        ctx_prompts = []
        ctx_mapping = []  # 记录context_kps对应的样本ID和上下文索引

        for sample_idx, _meta_data in enumerate(meta_dataset):
            q_id = _meta_data["q_id"]
            query = _meta_data["query"]

            # 生成reference_kps的prompt
            ref_message = self._get_message_by_intention(
                "extract_reference_kps",
                query=query,
                answer=_meta_data["reference"]
            )
            ref_prompts.append({
                "sample_idx": sample_idx,
                "q_id": q_id,
                "prompt": ref_message,
                "type": "reference"
            })

            # 生成context_kps的prompt（每个gold_context对应一个）
            for ctx_idx, _context in enumerate(_meta_data["gold_contexts"]):
                ctx_message = self._get_message_by_intention(
                    "extract_context_kps",
                    query=query,
                    context=_context
                )
                ctx_prompts.append({
                    "sample_idx": sample_idx,
                    "q_id": q_id,
                    "ctx_idx": ctx_idx,
                    "prompt": ctx_message,
                    "type": "context"
                })
                ctx_mapping.append({
                    "sample_idx": sample_idx,
                    "q_id": q_id,
                    "ctx_idx": ctx_idx,
                    "prompt_idx": len(ctx_prompts) - 1
                })

        # 3. 保存prompts文件
        ref_prompts_path = os.path.join(output_dir, "reference_kps_prompts.jsonl")
        ctx_prompts_path = os.path.join(output_dir, "context_kps_prompts.jsonl")
        ctx_mapping_path = os.path.join(output_dir, "context_mapping.jsonl")

        write_jsonl([p["prompt"] for p in ref_prompts], ref_prompts_path)
        write_jsonl([p["prompt"] for p in ctx_prompts], ctx_prompts_path)
        write_jsonl(ctx_mapping, ctx_mapping_path)

        # 4. 生成batch调用的JSON文件（兼容OpenAI API格式）
        self._create_batch_json_file(ref_prompts_path, model_name,
                                     os.path.join(output_dir, "reference_batch_input.jsonl"))
        self._create_batch_json_file(ctx_prompts_path, model_name,
                                     os.path.join(output_dir, "context_batch_input.jsonl"))

        return {
            "ref_prompts": ref_prompts_path,
            "ctx_prompts": ctx_prompts_path,
            "ctx_mapping": ctx_mapping_path,
            "ref_batch_input": os.path.join(output_dir, "reference_batch_input.jsonl"),
            "ctx_batch_input": os.path.join(output_dir, "context_batch_input.jsonl")
        }

    def _create_batch_json_file(self, prompt_path: str, model_name: str, output_path: str):
        """创建符合OpenAI Batch API格式的请求文件"""
        prompts = read_jsonl(prompt_path)
        batch_items = []

        for idx, prompt in enumerate(prompts):
            batch_items.append({
                "custom_id": f"req_{idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 2048
                }
            })

        write_jsonl(batch_items, output_path)

    def merge_batch_kps_results(self, dataset_path: str, batch_output_dir: str,
                                ref_batch_output: str, ctx_batch_output: str,
                                ctx_mapping_path: str, final_output_path: str):
        """
        合并批量调用结果，生成最终的kps数据集（基于custom_id精准匹配，不依赖返回顺序）
        :param dataset_path: 原始数据集路径
        :param batch_output_dir: batch输出目录
        :param ref_batch_output: reference_kps的batch输出文件
        :param ctx_batch_output: context_kps的batch输出文件（可为空/不存在）
        :param ctx_mapping_path: context映射文件（可为空/不存在）
        :param final_output_path: 最终输出路径
        """
        # ===================== 1. 读取原始数据 & 初始化结果 =====================
        meta_dataset = read_jsonl(dataset_path)
        results = []
        # 建立q_id到样本索引的映射（备用）
        qid_to_sample_idx = {}
        for idx, _meta_data in enumerate(meta_dataset):
            qid = _meta_data["q_id"]
            qid_to_sample_idx[qid] = idx
            results.append({
                "q_id": qid,
                "title": _meta_data["title"],
                "types": _meta_data["types"],
                "query": _meta_data["query"],
                "contexts": _meta_data["contexts"],
                "gold_contexts": _meta_data["gold_contexts"],
                "gold_context_ids": _meta_data["gold_context_ids"],
                "negative_context_ids": _meta_data["negative_context_ids"],
                "reference": _meta_data["reference"],
                "is_impossible": _meta_data["is_impossible"],
                "reference_kps": [],
                "contexts_kps": []  # 始终保留该字段，默认置空
            })

        # ===================== 2. 检查Context相关文件有效性 =====================
        # 判断是否有有效的Context Batch数据
        has_valid_context_data = False
        if (ctx_batch_output and os.path.exists(ctx_batch_output) and
                os.path.getsize(ctx_batch_output) > 0 and
                ctx_mapping_path and os.path.exists(ctx_mapping_path) and
                os.path.getsize(ctx_mapping_path) > 0):
            has_valid_context_data = True
        else:
            print("⚠️  无有效Context Batch数据（文件不存在/为空），跳过Context KPS处理")

        # ===================== 3. 读取映射文件 & 建立custom_id映射 =====================
        # 仅当有有效Context数据时才处理映射
        ctx_mapping = []
        ctx_customid_mapping = {}
        if has_valid_context_data:
            # 读取context映射文件
            ctx_mapping = read_jsonl(ctx_mapping_path)

            # 建立：context的custom_id → 样本索引/上下文索引/q_id
            for ctx_map_idx, mapping_item in enumerate(ctx_mapping):
                ctx_custom_id = f"req_{ctx_map_idx}"  # context的custom_id规则：req_映射文件索引
                ctx_customid_mapping[ctx_custom_id] = {
                    "sample_idx": mapping_item["sample_idx"],
                    "ctx_idx": mapping_item["ctx_idx"],
                    "q_id": mapping_item["q_id"]
                }

        # 建立：reference的custom_id → 样本索引/q_id（始终处理）
        ref_customid_mapping = {}
        for sample_idx in range(len(results)):
            ref_custom_id = f"req_{sample_idx}"  # reference的custom_id规则：req_样本索引
            ref_customid_mapping[ref_custom_id] = {
                "sample_idx": sample_idx,
                "q_id": results[sample_idx]["q_id"]
            }

        # ===================== 4. 解析Reference KPS结果（基于custom_id） =====================
        check_client = CheckClient()
        ref_extract_func = check_client.get("extract_reference_kps")

        # 解析reference batch结果，提取custom_id和对应的kps
        ref_kps_dict = self._parse_batch_responses_with_custom_id(ref_batch_output, ref_extract_func)

        # 按custom_id匹配到对应样本
        for custom_id, kps_data in ref_kps_dict.items():
            if custom_id not in ref_customid_mapping:
                print(f"⚠️ Reference custom_id {custom_id} 无匹配的样本，跳过")
                continue

            sample_idx = ref_customid_mapping[custom_id]["sample_idx"]
            if sample_idx >= len(results):
                print(f"⚠️ Reference custom_id {custom_id} 对应的样本索引{sample_idx}超出范围，跳过")
                continue

            if kps_data["success"]:
                results[sample_idx]["reference_kps"] = kps_data["key_points"]
            else:
                print(f"❌ Reference custom_id {custom_id} 解析失败: {kps_data['error']}")
                # 可选：抛出异常或继续
                # raise Exception(f"Reference KPS解析失败: {kps_data['error']}")

        # ===================== 5. 解析Context KPS结果（基于custom_id） =====================
        if has_valid_context_data:
            ctx_extract_func = check_client.get("extract_context_kps")

            # 初始化每个样本的contexts_kps列表（按gold_contexts长度初始化）
            for res in results:
                res["contexts_kps"] = [[] for _ in res["gold_contexts"]]

            # 解析context batch结果，提取custom_id和对应的kps
            ctx_kps_dict = self._parse_batch_responses_with_custom_id(ctx_batch_output, ctx_extract_func)

            # 按custom_id匹配到对应样本和上下文
            for custom_id, kps_data in ctx_kps_dict.items():
                if custom_id not in ctx_customid_mapping:
                    print(f"⚠️ Context custom_id {custom_id} 无匹配的映射，跳过")
                    continue

                mapping_info = ctx_customid_mapping[custom_id]
                sample_idx = mapping_info["sample_idx"]
                ctx_idx = mapping_info["ctx_idx"]

                # 边界检查
                if sample_idx >= len(results):
                    print(f"⚠️ Context custom_id {custom_id} 样本索引{sample_idx}超出范围，跳过")
                    continue
                if ctx_idx >= len(results[sample_idx]["gold_contexts"]):
                    print(f"⚠️ Context custom_id {custom_id} 上下文索引{ctx_idx}超出范围，跳过")
                    continue

                if kps_data["success"]:
                    results[sample_idx]["contexts_kps"][ctx_idx] = kps_data["key_points"]
                else:
                    print(f"❌ Context custom_id {custom_id} 解析失败: {kps_data['error']}")
                    # 可选：抛出异常或继续
                    # raise Exception(f"Context KPS解析失败: {kps_data['error']}")
        else:
            # 无有效Context数据时，确保contexts_kps保持为空列表
            for res in results:
                res["contexts_kps"] = []

        # ===================== 6. 保存最终结果 =====================
        write_jsonl(results, final_output_path)
        print(f"✅ 批量KPS结果已保存至: {final_output_path}")
        print(f"📊 处理样本总数: {len(results)}")

        # ===================== 7. 验证结果完整性 =====================
        ref_empty_count = sum(1 for res in results if len(res["reference_kps"]) == 0)
        print(f"⚠️ Reference KPS为空的样本数: {ref_empty_count}")

        if has_valid_context_data:
            # 统计有Context数据时的空值情况
            ctx_empty_count = sum(1 for res in results if any(len(ctx_kps) == 0 for ctx_kps in res["contexts_kps"]))
            print(f"⚠️ Context KPS为空的上下文数: {ctx_empty_count}")
        else:
            # 无Context数据时的提示
            print(f"⚠️ Context KPS状态: 所有样本contexts_kps字段置空（无有效Context数据）")

        return results

    # ===================== 新增：带custom_id的Batch响应解析函数 =====================
    def _parse_batch_responses_with_custom_id(self, batch_output_path: str, extract_func) -> Dict[str, dict]:
        """
        解析Batch响应文件，返回{custom_id: {success: bool, key_points: list, error: str}}的映射
        :param batch_output_path: Batch输出文件路径
        :param extract_func: KPS提取函数（extract_reference_kps/extract_context_kps）
        :return: custom_id到KPS结果的映射字典
        """
        kps_dict = {}

        with open(batch_output_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    # 解析单行Batch响应
                    response_data = json.loads(line)
                    custom_id = response_data.get("custom_id", f"unknown_line_{line_num}")

                    # 检查响应状态
                    if response_data.get("error") is not None:
                        kps_dict[custom_id] = {
                            "success": False,
                            "key_points": [],
                            "error": f"Batch任务错误: {response_data['error']}"
                        }
                        continue

                    if (response_data.get("response", {}).get("status_code") != 200 or
                            not response_data["response"]["body"].get("choices")):
                        kps_dict[custom_id] = {
                            "success": False,
                            "key_points": [],
                            "error": f"响应状态异常: {response_data.get('response', {}).get('status_code')}"
                        }
                        continue

                    # 提取content并解析KPS
                    content = response_data["response"]["body"]["choices"][0]["message"]["content"]
                    kps = extract_func(content)

                    kps_dict[custom_id] = {
                        "success": True,
                        "key_points": kps,
                        "error": ""
                    }

                except Exception as e:
                    kps_dict[custom_id] = {
                        "success": False,
                        "key_points": [],
                        "error": f"解析失败: {str(e)} (行号: {line_num})"
                    }
                    print(batch_output_path)
                    print(custom_id)
                    print(content)
                    raise

        return kps_dict

    def merge_response(self, dataset_kps_path, dataset_path, output_path):
        dataset_kps = read_jsonl(dataset_kps_path)
        dataset = read_jsonl(dataset_path)
        dataset_dic = {_data["q_id"]: _data for _data in dataset}
        results = []
        for _meta_data in dataset_kps:
            q_id = _meta_data["q_id"]
            if q_id not in dataset_dic:
                continue
            _meta_data["answer"] = dataset_dic[q_id]["answer"]
            results.append(_meta_data)
        write_jsonl(results, output_path)

    def generate_batch_answer_kps(self, input_path, output_path):
        meta_dataset = read_jsonl(input_path)
        results = []
        for _meta_data in meta_dataset:
            message = self._get_message_by_intention(
                "extract_answer_kps", query=_meta_data["query"], answer=_meta_data["answer"]
            )
            results.append(message)
        write_jsonl(results, output_path)

    def generate_batch_unify_type_kps(self, input_path, output_path):
        meta_dataset = read_jsonl(input_path)
        results = []
        for _meta_data in meta_dataset:
            message = self._get_message_by_intention(
                "unify_feature", answer_kps=_meta_data["answer_kps"], ref_kps=_meta_data["reference_kps"], gcs_kps=_meta_data["contexts_kps"]
            )
            results.append(message)
        write_jsonl(results, output_path)

    def generate_batch_Fc(self, input_path, output_path):
        meta_dataset = read_jsonl(input_path)
        results = []
        for _meta_data in meta_dataset:
            kps = _meta_data["unify_kps"]
            message = self._get_message_by_intention(
            "get_Fc_score", query=_meta_data["query"], answer_kps=kps["model_answer"], ref_kps=kps["reference_answer"]
        )
            results.append(message)
        write_jsonl(results, output_path)

    def generate_batch_Kc(self, input_path, output_path):
        meta_dataset = read_jsonl(input_path)
        results = []
        for _meta_data in meta_dataset:
            kps = _meta_data["unify_kps"]
            context_kps = kps["gold_contents"]
            if context_kps:
                message = self._get_message_by_intention(
                    "get_Kc_score_gc",
                    query=_meta_data["query"], answer_kps=kps["model_answer"], ref_kps=kps["reference_answer"],
                    gcs_kps=context_kps
                )
            else:
                message = self._get_message_by_intention(
                    "get_Kc_score_ngc",
                    query=_meta_data["query"], answer_kps=kps["model_answer"], ref_kps=kps["reference_answer"]
                )
            results.append(message)
        write_jsonl(results, output_path)

    def generate_batch_Ru(self, input_path, output_path):
        meta_dataset = read_jsonl(input_path)
        results = []
        for _meta_data in meta_dataset:
            kps = _meta_data["unify_kps"]
            message = self._get_message_by_intention(
            "get_Ru_score",
            query=_meta_data["query"], answer_kps=kps["model_answer"], gcs_kps=kps["gold_contents"]
        )
            results.append(message)
        write_jsonl(results, output_path)

    @staticmethod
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

    def generate_Srg(self, input_path, output_path):
        meta_dataset = read_jsonl(input_path)
        results = []
        for _index, _meta_data in enumerate(meta_dataset):
            print(f"Process num is {_index + 1}!")
            query = _meta_data["query"]
            contexts = [i["context"] for i in _meta_data["contexts"]]
            try:
                Srg_score = self.get_Srg(query, contexts)
                _meta_data["Srg"] = Srg_score
                results.append(_meta_data)
            except Exception as e:
                print(f"{str(e)}")
                continue
        write_jsonl(results, output_path)

    def eval(self, output_path, error_output_path, target="Simple"):
        def extract_gcs_by_dispatcher_prompt(dispatcher_prompt: str) -> str:
            """从 dispatcher_prompt 中提取参考文档集合"""
            start_marker = "检索文档（contexts）："
            end_marker = "--------------------请输出------------------------"

            start_idx = dispatcher_prompt.find(start_marker)
            end_idx = dispatcher_prompt.find(end_marker)

            if start_idx != -1 and end_idx != -1:
                # 切片提取中间部分，并去除首尾空白
                return dispatcher_prompt[start_idx + len(start_marker): end_idx].strip()
            return ""  # 提取失败时返回空字符串

        eval_dataset = self.eval_dataset
        results = []
        error_results = []
        for _index, _meta_data in enumerate(eval_dataset):
            try:
                print(f"This process is num {_index} !")
                if target == "Simple":
                    md_score = self.md_score(
                        _meta_data["query"], _meta_data["contexts"], _meta_data["answer"],
                        _meta_data["reference_kps"], _meta_data["contexts_kps"]
                    )
                elif target == "Dispatch":
                    contexts = extract_gcs_by_dispatcher_prompt(_meta_data["dispatcher_prompt"])
                    md_score = self.md_score_by_dispatch(
                        _meta_data["query"], _meta_data["contexts"], _meta_data["answer"],
                        _meta_data["reference_kps"], _meta_data["contexts_kps"], contexts
                    )
                else:
                    raise
                print(f"MD_Score is {md_score} !")
                _meta_data["md_score"] = md_score
                results.append(_meta_data)
            except Exception as e:
                print(f"Error {_index} : {e}")
                error_results.append(_meta_data)
        write_jsonl(results, output_path)
        write_jsonl(error_results, error_output_path)

    def eval_with_batch_data(self, input_path, output_path, error_output_path, have_gcs=True):
        def _cal_md_score(_data):
            # 检查评估数据是否正常
            # unify_kps = _data["unify_kps"]
            # if not unify_kps["model_answer"] or not unify_kps["reference_answer"]:
            #     raise ValueError(
            #         f'q_id {_data["q_id"]} title {_data["title"]} error! unify_kps is {_data["unify_kps"]}')
            # if have_gcs and not unify_kps["gold_contents"]:
            #     raise ValueError(
            #         f'q_id {_data["q_id"]} title {_data["title"]} error! unify_kps is {_data["unify_kps"]}')
            Srg = _data["Srg"]
            # _data = _data["md_score"]
            Fc = _data["Fc"]
            Kc = _data["Kc"]
            Ru = _data["Ru"]
            Srg_score = Srg["srg_score"]
            Fc_score = Fc["fc_score"]
            Kc_score = Kc["kc_score"]
            Ru_score = Ru["ru_score"]
            # print(f"Srg_score is {Srg_score}")
            # print(f"Fc_score is {Fc_score}, Kc_score is {Kc_score}, Ru_score is {Ru_score}")
            # MD_Score = Srg_score * max(Fc_score + Ru_score - 1, 0) + (1 - Srg_score) * Kc_score
            EPSILON = 1e-5
            harmonic_term = (2 * Fc_score * Ru_score) / (Fc_score + Ru_score + EPSILON)
            MD_Score = (Srg_score * harmonic_term) + ((1.0 - Srg_score) * Kc_score)
            return {"Srg": Srg, "Fc": Fc, "Kc": Kc, "Ru": Ru, "MD_Score": MD_Score}

        eval_dataset = read_jsonl(input_path)
        results = []
        error_results = []
        for _index, _meta_data in enumerate(eval_dataset):
            try:
                print(f"This process is num {_index} !")
                md_score = _cal_md_score(_meta_data)
                print(f"MD_Score is {md_score} !")
                _meta_data["md_score"] = md_score
                results.append(_meta_data)
            except Exception as e:
                print(f"Error {_index} : {e}")
                error_results.append(_meta_data)
        write_jsonl(results, output_path)
        write_jsonl(error_results, error_output_path)

    def get_response_single(self, data):
        contexts = data["contexts"]
        query = data["query"]
        return self._get_response_by_intention("get_qa_rag_response", query=query, contexts=[i["context"] for i in contexts])

    def generate_response(self, dataset_path, output_path):
        meta_dataset = read_jsonl(dataset_path)
        results = []
        for _meta_data in meta_dataset:
            _meta_data["answer"] = self.get_response_single(_meta_data)
            results.append(_meta_data)
        write_jsonl(results, output_path)

    def analysis(self, result_path):
        print(result_path)
        meta_dataset = read_jsonl(result_path)
        amount = len(meta_dataset)
        print(f"amount is {amount}")
        results = {
            "conf1": 0.00,
            "conf2": 0.00,
            "srg_score": 0.00,
            "fc_score": 0.00,
            "kc_score": 0.00,
            "ru_score": 0.00,
            "md_score": 0.00,
        }
        for _meta_data in meta_dataset:
            md_score = _meta_data["md_score"]
            results["conf1"] += md_score["Srg"]["conf1"]["confidence_score"]
            results["conf2"] += md_score["Srg"]["conf2"]["confidence_score"]
            results["srg_score"] += md_score["Srg"]["srg_score"]
            results["fc_score"] += md_score["Fc"]["fc_score"]
            results["kc_score"] += md_score["Kc"]["kc_score"]
            results["ru_score"] += md_score["Ru"]["ru_score"]
            results["md_score"] += md_score["MD_Score"]
        results = {_key: round(_value/amount, 4) for _key, _value in results.items()}
        return results

    def analysis_md_score_diff(self, path_a: str, path_b: str, model_name_a, model_name_b, output_prefix: str = "md_score_diff"):
        """
        分析两个模型md_score的差异，输出差异结果文件
        :param path_a: A模型评估结果文件路径（jsonl）
        :param path_b: B模型评估结果文件路径（jsonl）
        :param output_prefix: 输出文件的前缀，默认"md_score_diff"
        """
        try:
            dataset_a = read_jsonl(path_a)
            dataset_b = read_jsonl(path_b)
        except FileNotFoundError as e:
            raise ValueError(f"文件不存在：{e}")
        except json.JSONDecodeError as e:
            raise ValueError(f"文件格式错误（非合法JSONL）：{e}")

        len_a = len(dataset_a)
        len_b = len(dataset_b)
        if len_a != len_b:
            raise ValueError(f"两个文件条目数量不匹配！A文件有{len_a}条，B文件有{len_b}条")

        # 遍历计算每个条目的md_score差异，并保留原始信息
        diff_results = []
        for idx, (item_a, item_b) in enumerate(zip(dataset_a, dataset_b)):
            # 提取md_score（做键存在性校验，避免KeyError）
            try:
                md_score_a = round(item_a["md_score"]["MD_Score"], 4)
                md_score_b = round(item_b["md_score"]["MD_Score"], 4)
            except KeyError as e:
                raise KeyError(f"第{idx}条条目缺少关键字段：{e}")

            diff = md_score_a - md_score_b

            diff_item = {
                "index": idx,  # 索引，方便溯源
                "md_score_a": md_score_a,  # A模型的md_score
                "md_score_b": md_score_b,  # B模型的md_score
                "diff": diff,  # 差异值（A-B）
                "original_a": item_a,  # A模型原始条目
                "original_b": item_b  # B模型原始条目
            }
            diff_results.append(diff_item)

        # A模型高于B模型的条目：按diff降序（差异越大越靠前）
        a_higher = [item for item in diff_results if item["diff"] > 0]
        a_higher_sorted = sorted(a_higher, key=lambda x: x["diff"], reverse=True)

        # B模型高于A模型的条目：按diff升序（差异越小（负数绝对值越大）越靠前）
        b_higher = [item for item in diff_results if item["diff"] < 0]
        b_higher_sorted = sorted(b_higher, key=lambda x: x["diff"], reverse=False)

        # 输出文件
        a_higher_path = f"{output_prefix}_{model_name_a}_higher_{model_name_b}.jsonl"
        b_higher_path = f"{output_prefix}_{model_name_b}_higher_{model_name_a}.jsonl"
        write_jsonl(a_higher_sorted, a_higher_path)
        write_jsonl(b_higher_sorted, b_higher_path)

        # 打印统计信息
        print(f"A模型md_score高于B模型的条目数：{len(a_higher_sorted)}，已保存至 {a_higher_path}")
        print(f"B模型md_score高于A模型的条目数：{len(b_higher_sorted)}，已保存至 {b_higher_path}")
        print(f"md_score相等的条目数：{len(diff_results) - len(a_higher) - len(b_higher)}")


if __name__ == "__main__":
    from llms import qwen3_max_ins, gpt_5_ins, huitong, qwen3_32B_ins, qwen3_8B_ins, qwen2_5_7B_ins, deepseek_r1_qwen3_8B, glm_4_9B_ins, glm_4_32B_ins
    from utils import eval_prompt

    check_client = CheckClient()
    eval_client = MDDataEvalClient(qwen3_8B_ins, qwen3_max_ins, eval_prompt, check_client)

    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_solid/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_solid/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_small_simple_solid/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_small_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_small_simple_solid/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_half_simple_solid/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_half_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_half_simple_solid/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_more_simple_solid/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_more_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_more_simple_solid/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_all_simple_solid/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_all_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_all_simple_solid/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_old/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_old/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_old/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_earlier/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_earlier/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_earlier/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_recent/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_recent/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_single_not_exist_simple_recent/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )

    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/sample_multi_not_exist_cross_solid/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/sample_multi_not_exist_cross_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/sample_multi_not_exist_cross_solid/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )

    eval_client.eval_with_batch_data(
        "auto_eval/qwen3.5_9/experiment_1_none/final_eval_data_append.jsonl",
        "auto_eval/qwen3.5_9/experiment_1_none/final_eval_result.jsonl",
        "auto_eval/qwen3.5_9/experiment_1_none/final_eval_result_error.jsonl",
        have_gcs=True
    )

    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/experiment_1_half/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/experiment_1_half/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/experiment_1_half/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )
    #
    # eval_client.eval_with_batch_data(
    #     "auto_eval/qwen3.5_9/experiment_1_all/final_eval_data_append.jsonl",
    #     "auto_eval/qwen3.5_9/experiment_1_all/final_eval_result.jsonl",
    #     "auto_eval/qwen3.5_9/experiment_1_all/final_eval_result_error.jsonl",
    #     have_gcs=True
    # )

    # eval_client.load_eval_dataset("auto_eval/qwen3_8_meta_gj/sample_single_more_simple_solid/sp_1.jsonl")
    # eval_client.eval(
    #     "auto_eval/qwen3_8_meta_gj/sample_single_more_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3_8_meta_gj/sample_single_more_simple_solid/final_eval_result_error.jsonl",
    #     target="Dispatch"
    # )

    # eval_client.load_eval_dataset("auto_eval/qwen3_8_meta_gj_token/sample_single_more_simple_solid/sp_1.jsonl")
    # eval_client.eval(
    #     "auto_eval/qwen3_8_meta_gj_token/sample_single_more_simple_solid/final_eval_result.jsonl",
    #     "auto_eval/qwen3_8_meta_gj_token/sample_single_more_simple_solid/final_eval_result_error.jsonl",
    #     target="Dispatch"
    # )
