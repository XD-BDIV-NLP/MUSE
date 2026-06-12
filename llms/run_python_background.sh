#!/bin/bash

# ==============================================
# 多 Python 脚本 后台并行执行 + 独立日志输出
# 日志自动存放在当前目录的 logs/ 文件夹下
# ==============================================

# 自动创建日志目录（不存在则创建）
LOG_DIR="./logs"
mkdir -p ${LOG_DIR}

# ==================== 任务配置区 ====================
# 格式：nohup python3 你的脚本.py > ${LOG_DIR}/脚本名.log 2>&1 &
# 2>&1 表示把错误输出也写入日志
# 末尾 & 表示后台运行
# ===================================================

echo "===== 开始后台执行所有 Python 任务 ====="

# Qwen3 8B
#echo "[1/6] 运行 qwen3_8b → 日志：${LOG_DIR}/qwen3_8b"
#nohup python batch_eval.py --target_llm_name qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid  --end_step 8 --have_gcs > ${LOG_DIR}/qwen3_8b_sample_multi_not_exist_cross_solid 2>&1 &
#sleep 15

# DS Qwen3 8B
#echo "[2/6] 运行 ds_qwen3_8b → 日志：${LOG_DIR}/ds_qwen3_8b"
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_small_simple_solid.jsonl --label sample_single_small_simple_solid  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_small_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_solid.jsonl --label sample_single_not_exist_simple_solid  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_not_exist_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_recent.jsonl --label sample_single_not_exist_simple_recent  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_not_exist_simple_recent 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_old.jsonl --label sample_single_not_exist_simple_old  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_not_exist_simple_old 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_earlier.jsonl --label sample_single_not_exist_simple_earlier  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_not_exist_simple_earlier 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_counter_solid.jsonl --label sample_single_not_exist_counter_solid  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_not_exist_counter_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_more_simple_solid.jsonl --label sample_single_more_simple_solid  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_more_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_half_simple_solid.jsonl --label sample_single_half_simple_solid  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_single_half_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_single_all_simple_solid.jsonl --label sample_single_all_simple_solid  --end_step 8 > ${LOG_DIR}/ds_qwen3_8b_sample_single_all_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid  --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_sample_multi_not_exist_cross_solid 2>&1 &

# Qwen3 32B
#echo "[3/6] 运行 qwen3_32b → 日志：${LOG_DIR}/qwen3_32b"
#nohup python batch_eval.py --target_llm_name qwen3_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_all_simple_solid.jsonl --label sample_single_all_simple_solid --end_step 8 > ${LOG_DIR}/qwen3_32b_sample_single_all_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3_32b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3_32b_sample_multi_not_exist_cross_solid 2>&1 &
#sleep 15

# Qwen2.5 7B
#echo "[4/6] 运行 qwen2.5_7b --epoch 10 → 日志：${LOG_DIR}/qwen2.5_7b"
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_small_simple_solid.jsonl --label sample_single_small_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_small_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_solid.jsonl --label sample_single_not_exist_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_not_exist_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_recent.jsonl --label sample_single_not_exist_simple_recent --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_not_exist_simple_recent 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_old.jsonl --label sample_single_not_exist_simple_old --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_not_exist_simple_old 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_earlier.jsonl --label sample_single_not_exist_simple_earlier --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_not_exist_simple_earlier 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_counter_solid.jsonl --label sample_single_not_exist_counter_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_not_exist_counter_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_more_simple_solid.jsonl --label sample_single_more_simple_solid --end_step 8 --have_gcs> ${LOG_DIR}/qwen2.5_7b_sample_single_more_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_half_simple_solid.jsonl --label sample_single_half_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_single_half_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_single_all_simple_solid.jsonl --label sample_single_all_simple_solid --end_step 8 > ${LOG_DIR}/qwen2.5_7b_sample_single_all_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen2.5_7b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen2.5_7b_sample_multi_not_exist_cross_solid 2>&1 &

# GLM4 9B
#echo "[5/6] 运行 glm_4_9b → 日志：${LOG_DIR}/glm_4_9b"
#nohup python batch_eval.py --target_llm_name glm_4_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_all_simple_solid.jsonl --label sample_single_all_simple_solid --end_step 8> ${LOG_DIR}/glm_4_9b_sample_single_all_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_9b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid --end_step 8> ${LOG_DIR}/glm_4_9b_sample_multi_not_exist_cross_solid 2>&1 &
#sleep 15

# GLM4 32B
#echo "[6/6] 运行 glm_4_32b → 日志：${LOG_DIR}/glm_4_32b"
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_small_simple_solid.jsonl --label sample_single_small_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_small_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_solid.jsonl --label sample_single_not_exist_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_not_exist_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_recent.jsonl --label sample_single_not_exist_simple_recent --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_not_exist_simple_recent 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_old.jsonl --label sample_single_not_exist_simple_old --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_not_exist_simple_old 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_earlier.jsonl --label sample_single_not_exist_simple_earlier --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_not_exist_simple_earlier 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_counter_solid.jsonl --label sample_single_not_exist_counter_solid --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_not_exist_counter_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_more_simple_solid.jsonl --label sample_single_more_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_more_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_half_simple_solid.jsonl --label sample_single_half_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_single_half_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_single_all_simple_solid.jsonl --label sample_single_all_simple_solid --end_step 8 > ${LOG_DIR}/glm_4_32b_sample_single_all_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name glm_4_32b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid --end_step 8 --have_gcs > ${LOG_DIR}/glm_4_32b_sample_multi_not_exist_cross_solid 2>&1 &

# Qwen3.5_9b
#echo "[1/1] 运行 qwen3.5_9b → 日志：${LOG_DIR}/qwen3.5_9b"
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_small_simple_solid.jsonl --label sample_single_small_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_small_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_solid.jsonl --label sample_single_not_exist_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_not_exist_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_recent.jsonl --label sample_single_not_exist_simple_recent --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_not_exist_simple_recent 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_old.jsonl --label sample_single_not_exist_simple_old --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_not_exist_simple_old 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_simple_earlier.jsonl --label sample_single_not_exist_simple_earlier --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_not_exist_simple_earlier 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_not_exist_counter_solid.jsonl --label sample_single_not_exist_counter_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_not_exist_counter_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_more_simple_solid.jsonl --label sample_single_more_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_more_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_half_simple_solid.jsonl --label sample_single_half_simple_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_single_half_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_single_all_simple_solid.jsonl --label sample_single_all_simple_solid --end_step 8 > ${LOG_DIR}/qwen3.5_9b_sample_single_all_simple_solid 2>&1 &
#sleep 15
#nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/sample_multi_not_exist_cross_solid.jsonl --label sample_multi_not_exist_cross_solid --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_sample_multi_not_exist_cross_solid 2>&1 &



# ds qwen3 8b
#sleep 15
#nohup python create_score_batch.py --target_llm_name ds_qwen3_8b --target_dir auto_eval/deepseek_r1_qwen3_8/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/ds_qwen3_8b_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name ds_qwen3_8b --target_dir auto_eval/deepseek_r1_qwen3_8/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/ds_qwen3_8b_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name ds_qwen3_8b --target_dir auto_eval/deepseek_r1_qwen3_8/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/ds_qwen3_8b_sample_counter_hard 2>&1 &

# glm4 9
#sleep 15
#nohup python create_score_batch.py --target_llm_name glm_4_9b --target_dir auto_eval/glm4_9/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/glm_4_9b_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name glm_4_9b --target_dir auto_eval/glm4_9/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/glm_4_9b_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name glm_4_9b --target_dir auto_eval/glm4_9/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/glm_4_9b_sample_counter_hard 2>&1 &

# glm4 32
#sleep 15
#nohup python create_score_batch.py --target_llm_name glm_4_32b --target_dir auto_eval/glm4_32/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/glm4_32_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name glm_4_32b --target_dir auto_eval/glm4_32/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/glm4_32_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name glm_4_32b --target_dir auto_eval/glm4_32/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/glm4_32_sample_counter_hard 2>&1 &

# qwen2.5 7
#sleep 15
#nohup python create_score_batch.py --target_llm_name qwen2.5_7b --target_dir auto_eval/qwen2.5_7/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/qwen2.5_7b_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen2.5_7b --target_dir auto_eval/qwen2.5_7/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/qwen2.5_7b_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen2.5_7b --target_dir auto_eval/qwen2.5_7/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/qwen2.5_7b_sample_counter_hard 2>&1 &

# qwen3.5 9
#sleep 15
#nohup python create_score_batch.py --target_llm_name qwen3.5_9b --target_dir auto_eval/qwen3.5_9/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/qwen3.5_9b_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen3.5_9b --target_dir auto_eval/qwen3.5_9/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/qwen3.5_9b_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen3.5_9b --target_dir auto_eval/qwen3.5_9/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/dqwen3.5_9b_sample_counter_hard 2>&1 &

# qwen3 8
#sleep 15
#nohup python create_score_batch.py --target_llm_name qwen3_8b --target_dir auto_eval/qwen3_8/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/qwen3_8b_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen3_8b --target_dir auto_eval/qwen3_8/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/qwen3_8b_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen3_8b --target_dir auto_eval/qwen3_8/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/qwen3_8b_sample_counter_hard 2>&1 &

# qwen3 32
#sleep 15
#nohup python create_score_batch.py --target_llm_name qwen3_32b --target_dir auto_eval/qwen3_32/sample_single_not_exist_counter_solid_easy > ${LOG_DIR}/qwen3_32b_sample_counter_easy 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen3_32b --target_dir auto_eval/qwen3_32/sample_single_not_exist_counter_solid_medium > ${LOG_DIR}/qwen3_32b_sample_counter_medium 2>&1 &
#nohup python create_score_batch.py --target_llm_name qwen3_32b --target_dir auto_eval/qwen3_32/sample_single_not_exist_counter_solid_hard > ${LOG_DIR}/qwen3_32b_sample_counter_hard 2>&1 &

sleep 15
nohup python batch_eval.py --target_llm_name qwen3_8b --meta_eval_data_path ./eval_data/with_kps/experiment_1_none.jsonl --label experiment_1_none --end_step 8 --have_gcs > ${LOG_DIR}/qwen3_8b_experiment_1_none 2>&1 &
nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/experiment_1_none.jsonl --label experiment_1_none --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_experiment_1_none 2>&1 &
nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/experiment_1_none.jsonl --label experiment_1_none --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_experiment_1_none 2>&1 &
nohup python batch_eval.py --target_llm_name qwen3_32b --meta_eval_data_path ./eval_data/with_kps/experiment_1_none.jsonl --label experiment_1_none --end_step 8 --have_gcs > ${LOG_DIR}/qwen3_32b_experiment_1_none 2>&1 &

sleep 15
nohup python batch_eval.py --target_llm_name qwen3_8b --meta_eval_data_path ./eval_data/with_kps/experiment_1_half.jsonl --label experiment_1_half --end_step 8 --have_gcs > ${LOG_DIR}/qwen3_8b_experiment_1_half 2>&1 &
nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/experiment_1_half.jsonl --label experiment_1_half --end_step 8 --have_gcs > ${LOG_DIR}/ds_qwen3_8b_experiment_1_half 2>&1 &
nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/experiment_1_half.jsonl --label experiment_1_half --end_step 8 --have_gcs > ${LOG_DIR}/qwen3.5_9b_experiment_1_half 2>&1 &
nohup python batch_eval.py --target_llm_name qwen3_32b --meta_eval_data_path ./eval_data/with_kps/experiment_1_half.jsonl --label experiment_1_half --end_step 8 --have_gcs > ${LOG_DIR}/qwen3_32b_experiment_1_half 2>&1 &

sleep 15
nohup python batch_eval.py --target_llm_name qwen3_8b --meta_eval_data_path ./eval_data/with_kps/experiment_1_all.jsonl --label experiment_1_all --end_step 8 > ${LOG_DIR}/qwen3_8b_experiment_1_all 2>&1 &
nohup python batch_eval.py --target_llm_name ds_qwen3_8b --meta_eval_data_path ./eval_data/with_kps/experiment_1_all.jsonl --label experiment_1_all --end_step 8 > ${LOG_DIR}/ds_qwen3_8b_experiment_1_all 2>&1 &
nohup python batch_eval.py --target_llm_name qwen3.5_9b --meta_eval_data_path ./eval_data/with_kps/experiment_1_all.jsonl --label experiment_1_all --end_step 8 > ${LOG_DIR}/qwen3.5_9b_experiment_1_all 2>&1 &
nohup python batch_eval.py --target_llm_name qwen3_32b --meta_eval_data_path ./eval_data/with_kps/experiment_1_all.jsonl --label experiment_1_all --end_step 8 > ${LOG_DIR}/qwen3_32b_experiment_1_all 2>&1 &


# ===================================================

echo -e "\n===== 所有任务已后台启动完成 ====="
