#!/bin/bash
set -euo pipefail

# 数据集
DATASET="yelp"  # amazon
# 循环范围：Nhop_n / Knn_k 从 2 到 7
START=1
END=7

echo "===== 开始批量生成超边，数据集: ${DATASET} ====="
echo "参数范围: Nhop_n / Knn_k = ${START} ~ ${END}"
echo "--------------------------------------------"

# 循环执行
for (( k=START; k<=END; k++ ))
do
    echo -e "\n>>> 正在执行: Nhop_n=$k , Knn_k=$k"
    python data_preparation.py --dataset ${DATASET} --Nhop_n $k --Knn_k $k
    
    # 检查上一条命令是否执行成功
    if [ $? -ne 0 ]; then
        echo "❌ 执行失败: Nhop_n=$k , Knn_k=$k"
        exit 1
    fi
    echo "✅ 执行完成: Nhop_n=$k , Knn_k=$k"
    sleep 1
done

echo -e "\n===== 全部任务执行完毕 ====="