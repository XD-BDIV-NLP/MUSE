import json
import requests
from transformers import AutoTokenizer


class VllmClientGJ:
    def __init__(self, conf):
        """
        初始化 VllmClient

        :param conf: 配置字典，需要包含以下键值：
            - "url": vLLM 服务地址 (如 "http://localhost:8000/v1/chat/completions")
            - "model_name": 模型名称
            - "model_path_or_name": 用于本地加载 Tokenizer 的本地路径或 HuggingFace 模型名
            - "api_key": (可选) API 密钥
            - "retry": (可选) 失败重试次数，默认 10
        """
        self.attrs = conf

        # 【核心新增】在本地加载与服务端一致的 Tokenizer
        # 注意：这一步非常轻量，只会加载词表(tokenizer.json等)，不会加载庞大的模型权重。
        model_path = "qwen3_8"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            print(f"[Info] Tokenizer loaded successfully from {model_path}")
        except Exception as e:
            raise RuntimeError(f"加载 Tokenizer 失败，请检查路径是否正确: {e}")

    def chat(self, query, prefill_content="\n根据", back_func=None):
        """
        思维轨迹引导：强行注入 <think> 特殊 Token 和引导词，让模型顺着给定思路往下推理
        """
        # 1. 拼接正常的对话模板并转化为普通 Token IDs
        raw_prompt = f"<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = self.tokenizer(raw_prompt, add_special_tokens=False).input_ids

        # 2. 【关键修改】获取特殊控制符 <think> (开始思考) 的真实 ID
        think_start_token = "<think>"
        if think_start_token in self.tokenizer.get_vocab():
            think_start_id = [self.tokenizer.get_vocab()[think_start_token]]
        else:
            think_start_id = self.tokenizer(think_start_token, add_special_tokens=False).input_ids

        # 3. 将后续引导词 (如 "\n根据") 转化为普通 Token IDs
        guide_ids = self.tokenizer(prefill_content, add_special_tokens=False).input_ids

        # 4. 拼接最终的神经元输入序列 (List[int])
        # 现在的序列构成：[用户提问] + [真正的 <think> 激活信号] + ["\n根据"]
        final_token_ids = prompt_ids + think_start_id + guide_ids

        json_data = {
            "model": self.attrs["model_name"],
            "prompt": final_token_ids,  # 直接传递 List[int]
            "temperature": 0.0,
            "do_sample": False,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 2,
            "max_tokens": 8192,
            # 注意：这里千万不要把 </think> 放进 stop 里，我们要让它自然结束思考并输出最终答案
            "stop": ["<|im_end|>", "<|endoftext|>"]
        }

        api_url = self.attrs.get("url").replace("/chat/completions", "/completions")

        retry = self.attrs.get("retry", 10)
        while retry > 0:
            content = ""
            try:
                headers = {"Content-Type": "application/json"}
                api_key = self.attrs.get("api_key")
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                response = requests.post(url=api_url, json=json_data, headers=headers)

                if response.status_code != 200:
                    print(f"[Error] API 请求失败: HTTP {response.status_code} - {response.text}")
                    retry -= 1
                    continue

                response_data = response.json()
                content = response_data['choices'][0].get('text', '')

                # 【善后处理】把你强塞的 <think> 和引导词拼回去，保证返回的是一个完整、合法的 CoT 结构
                full_content = "<think>" + prefill_content + content

                result = back_func(full_content) if back_func else full_content
                return result

            except Exception as e:
                print(f"[Exception] 请求发生异常: {e}")
            finally:
                retry -= 1

        return ""
