"""
Communicate with xdechat, You can`t directly use any of the interfaces in this file.
"""
import json
import requests


class VllmClient:

    def __init__(self, conf):
        self.attrs = conf

    def chat(self, query, back_func):
        message = [
            {
                "role": "user",
                "content": query
            }
        ]
        json_data = {
            "model": self.attrs["model_name"],
            "messages": message,
            # 1. 核心：temperature=0 保证确定性
            "temperature": 0.0,
            # 2. 禁用采样（进一步确保贪心解码）
            "do_sample": False,
            # 3. 重复惩罚：抑制重复生成（评测必备）
            "repetition_penalty": 1.1,
            # 4. 禁止n元重复（可选，增强抗重复）
            "no_repeat_ngram_size": 2,
            # 5. 保留原有的最大生成长度
            "max_tokens": 32768,
            # 6. 可选：束搜索（如果需要更优结果，非必须）
            # "num_beams": 5,
            # "early_stopping": True
        }

        retry = self.attrs.get("retry", 10)
        while retry > 0:
            content = ""
            try:
                api_key = self.attrs.get("api_key")
                if not api_key:
                    response = requests.post(url=self.attrs.get("url"), json=json_data)
                else:
                    headers = {
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json"
                    }
                    response = requests.post(url=self.attrs.get("url"), json=json_data, headers=headers)
                content = response.json()['choices'][0]['message'].get('content', '')
                result = back_func(content) if back_func else content
                return result
            except TypeError as e:
                print(f"[TypeError] The llm response is not need type! {e}")
            except Exception as e:
                print(f"[Exception] {e}")
                print(f"[Exception] {content}")
            finally:
                retry -= 1

