from llms.vllm_client import VllmClient
from llms.vllm_client_gj import VllmClientGJ
from utils import llm_conf


huitong = VllmClient(llm_conf.get("huitong"))
qwen2_5_7B_ins = VllmClient(llm_conf.get("qwen2.5_7B"))
glm_4_9B_ins = VllmClient(llm_conf.get("glm_4_9B"))
glm_4_32B_ins = VllmClient(llm_conf.get("glm_4_32B"))
qwen3_8B_ins = VllmClient(llm_conf.get("qwen3_8B"))
qwen3_8B_ins_gj = VllmClientGJ(llm_conf.get("qwen3_8B"))
deepseek_r1_qwen3_8B = VllmClient(llm_conf.get("deepseek_r1_qwen3_8B"))
qwen3_32B_ins = VllmClient(llm_conf.get("qwen3_32B"))
qwen3_5_9B_ins = VllmClient(llm_conf.get("qwen3.5_9B"))
qwen3_max_ins = VllmClient(llm_conf.get("qwen3_max"))
gpt_5_ins = VllmClient(llm_conf.get("gpt_5"))
