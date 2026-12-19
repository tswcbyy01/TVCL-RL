#!/bin/bash
set -uo pipefail
# 功能：串行批量执行 yelp / amazon 双数据集 + k,n(2~7) 全排列
# 参数：--Nhop_n 跳数n  2~7
#      --Knn_k  KNN数k 2~7

# ==================== 可配置项 ====================
SCRIPT_NAME="hypergraph_to_seq.py"   # 你的Python脚本名
SLEEP_SEC=2                          # 每组任务间隔休眠秒数，缓解显存/IO
LOG_DIR="./logs"                     # 日志存放目录
# ==================================================

# 创建日志目录（不存在则新建）
mkdir -p ${LOG_DIR}

# 数据集列表
DATASET_LIST=("amazon")  # "yelp" 
# 参数范围 2~7
RANGE=(2 3 4 5 6 7)

echo "============================================="
echo "  开始批量生成序列特征"
echo "  数据集: yelp / amazon"
echo "  参数: Nhop_n ∈ [2,7] , Knn_k ∈ [2,7] (全排列)"
echo "  开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================="

# 遍历两个数据集
for DATASET in "${DATASET_LIST[@]}"
do
    LOG_FILE="${LOG_DIR}/gen_seq_${DATASET}.log"
    echo -e "\n>>>>>>>>>> 正在处理数据集: ${DATASET} <<<<<<<<<<" | tee -a ${LOG_FILE}
    echo "数据集 ${DATASET} 日志输出至: ${LOG_FILE}" | tee -a ${LOG_FILE}

    total=36
    current=0

    # 双层循环：k、n 全排列
    for k in "${RANGE[@]}"
    do
        for n in "${RANGE[@]}"
        do
            current=$((current + 1))
            echo -e "\n[${current}/${total}] 组合: Nhop_n=${n} , Knn_k=${k}" | tee -a ${LOG_FILE}
            echo "执行命令: python ${SCRIPT_NAME} --dataset ${DATASET} --Nhop_n ${n} --Knn_k ${k}" | tee -a ${LOG_FILE}

            # 执行Python脚本，终端+日志同步输出
            python ${SCRIPT_NAME} --dataset ${DATASET} --Nhop_n ${n} --Knn_k ${k} 2>&1 | tee -a ${LOG_FILE}

            # 执行状态判断
            if [ $? -ne 0 ]; then
                echo "❌ 失败: ${DATASET} | n=${n}, k=${k}" | tee -a ${LOG_FILE}
                # 如需失败立即终止整个脚本，取消下面注释
                # exit 1
            else
                echo "✅ 成功: ${DATASET} | n=${n}, k=${k}" | tee -a ${LOG_FILE}
            fi

            # 任务间隔休眠
            sleep ${SLEEP_SEC}
        done
    done

    echo -e "\n<<<<<<<<<< 数据集 ${DATASET} 全部任务完成 >>>>>>>>>>" | tee -a ${LOG_FILE}
done

echo -e "\n============================================="
echo "  所有数据集、所有参数组合执行完毕！"
echo "  结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  日志目录: ${LOG_DIR}"
echo "============================================="
