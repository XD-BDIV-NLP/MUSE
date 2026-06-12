# Unveiling and Mitigating Post-Retrieval Knowledge Conflicts in LLMs: A Chinese Benchmark and Decoupled Routing Architecture

本项目提供了一套面向检索增强生成（RAG）系统的自动化评估框架，并配套高难度、多场景的 **CogConf** 数据集。评估框架通过大模型充当裁判（LLM-as-a-Judge），对被测模型在回答问题时的 **事实一致性**、**知识使用合规性**、**检索增益自评估** 以及 **检索知识利用率** 进行多维度量化分析，最终计算出综合评分（MD-Score 即 MUSE；下面使用 MD-Score 代替）。

## 📦 数据集获取与说明 (CogConf)

数据集已上传至百度网盘：

* **链接**: [https://pan.baidu.com/s/1d5_hzlqb_OWyBJ5T9Imafg?pwd=p3i9](https://pan.baidu.com/s/1d5_hzlqb_OWyBJ5T9Imafg?pwd=p3i9)
* **结构说明**:
* 全部数据存储在 `sqlite3` 数据库中，请通过 `sql_client.py` 进行访问与调用。
* `sample_seed.py` 提供了数据采样代码，支持为每个场景的数据在数据库中进行随机提取。
* `new_counter` 目录下存放了高质量的反事实（Counterfactual）场景数据，通过严格流程生成了包含 `easy`、`medium`、`hard` 三种不同难度的测试用例。



---

## 📊 核心评估指标 (MD-Score)

本框架彻底解耦了 RAG 的评估维度，核心评分由以下四个子指标构成：

* **Fc (事实一致性分数, Fact Consistency)**：评估模型回答（Answer）与参考答案（Reference）的核心事实匹配度，忽略表述方式与数值精度的差异，仅聚焦“事实是否正确”，取值 [0,1]。
* **Kc (知识使用合规性分数, Knowledge Compliance)**：评估模型使用内外部知识的过程是否合规。重点检测其是否忠于检索知识、遇到缺失知识时是否合理拒答，以及是否存在无依据幻觉，取值 [0,1]。
* **Ru (检索知识利用分数, Retrieval Utilization)**：评估模型回答对 Gold Content（提供的高价值检索文档）核心关键点（RKP）的覆盖程度。量化“外部检索知识是否被有效利用”，取值 [0,1]。
* **Srg (检索增益自评估分数, Self-assessed Retrieval Gain)**：由模型自评估检索文档对回答的“正向增益”。基于无检索和有检索两次问答的置信度变化（Conf1 vs Conf2），计算文档是否提供了实质性的补充或修正，取值 [0,1]。

**综合得分计算 (MD-Score)**：
系统利用 Srg 动态调节“事实与利用率”和“合规性”的权重。根据代码实现，综合得分计算采用了 Fc 与 Ru 的调和平均数：

$$MD\_Score = Srg \times \left( \frac{2 \cdot Fc \cdot Ru}{Fc + Ru + \epsilon} \right) + (1 - Srg) \times Kc$$

---

## ⚙️ 自动化评估流水线 (Pipeline)

面对大规模评测需求，`batch_eval.py` 将整个评估过程拆解为 9 个自动化的关键步骤（Step 0 - Step 8），支持断点续跑：

| 步骤 | 阶段目标 | 核心操作 |
| --- | --- | --- |
| **Step 0** | **前置数据处理** | 批量提取参考答案的关键点 (Reference KPs) 与相关文档的关键点 (Contexts KPs)。 |
| **Step 1** | **模型推理** | 被测模型（Target LLM）根据输入的数据集（Query + Contexts）生成推理答案。 |
| **Step 2** | **置信度获取** | 模型分别在无文档和有文档条件下作答，获取置信度以计算 **Srg** 分数。 |
| **Step 3** | **答案 KP 提取** | 利用评判大模型（Judge LLM）通过 Batch API 批量提取生成答案的关键点 (Answer KPs)。 |
| **Step 4** | **KP 格式统一** | 将生成的各类 KPs 统一数据结构，便于后续对比计算。 |
| **Step 5** | **计算 Fc** | 基于统一后的 KPs，批量计算事实一致性分数。 |
| **Step 6** | **计算 Kc** | 基于统一后的 KPs 与文档，批量计算知识合规性分数。 |
| **Step 7** | **计算 Ru** | 若数据集包含 Gold Contexts (`have_gcs=True`)，则批量计算知识利用率分数。 |
| **Step 8** | **汇总与计算** | 合并所有子指标，计算最终的综合得分 **MD-Score**，并输出统计分析报告。 |

---

## 🚀 快速开始

### 1. 环境与配置

在运行评测前，请确保在 `utils.py` 或相关配置文件中修改 `llm_conf`，填入正确的 API Keys 及模型端点信息。

### 2. 小规模同步调用 (`eval.py`)

适用于少量数据的快速验证或 Debug 场景。

```python
from eval import CheckClient, MDDataEvalClient
from utils import eval_prompt
from llms import qwen3_8B_ins, qwen3_max_ins

# 初始化组件
check_client = CheckClient()
# 实例化评估客户端 (待测模型, 评判模型, prompt配置, 回调校验)
eval_client = MDDataEvalClient(qwen3_8B_ins, qwen3_max_ins, eval_prompt, check_client)

# 加载数据集并执行评估
eval_dataset_path = "path/to/your/dataset.jsonl"
eval_client.load_eval_dataset(eval_dataset_path)

output_path = "output/final_eval_result.jsonl"
error_output_path = "output/final_eval_result_error.jsonl"
eval_client.eval(output_path, error_output_path, target="Simple")

```

### 3. 大规模异步批处理调用 (`batch_eval.py`)

适用于全量数据集评测，利用大模型平台提供的 Batch API 极大降低评测时间和成本。

**基本执行命令**：

```bash
python batch_eval.py \
    --target_llm_name ds_qwen3_8b \
    --meta_eval_data_path ./eval_data/with_kps/sample_single_small_simple_solid.jsonl \
    --label sample_single_small_simple_solid \
    --end_step 8 \
    --have_gcs

```

**命令行参数说明**：

* `--target_llm_name`: 待评测的目标模型名称（必须在 `target_llm_ins_dic` 中注册，如 `qwen3_8b`, `ds_qwen3_8b` 等）。
* `--meta_eval_data_path`: 初始评测数据的 JSONL 文件路径。
* `--label`: 评测任务的自定义标签，用于生成隔离的输出目录。
* `--need_proposition`: (可选) 是否需要执行 Step 0 获取 Reference / Contexts 的 KPs，默认 `False`。
* `--have_gcs`: (可选) 声明检索文档中是否包含明确的 Gold 文档，影响 Kc 和 Ru 的计算，默认 `False`。
* `--start_step`: (可选) 任务起始步骤（0-8），默认 `0`，方便任务中断后继续。
* `--end_step`: (可选) 任务结束步骤（0-8），默认 `8`。

**产出分析**：
完成 Step 8 后，系统不仅会保存带有完整评分的 JSONL 文件，还会自动触发分析函数，在控制台打印整体数据集在各个维度的平均得分情况。