import os
import random
import torch
import numpy as np

# ===================== 设备与随机种子 =====================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SEED = 206

def set_seed(seed=SEED):
    """全局固定随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ===================== 数据集配置 =====================
DATASET = "yelp"
SEQ_DIR = "./data/sequential_data"
TOPO_CACHE_DIR = "./data/topo_cache"
OUTPUT_DIR = "./runs"
BASE_DIR = "~/.dgl"

# 超图构建参数
BEST_K = 4
BEST_N = 3

# 网格搜索范围
K_RANGE = [2, 3, 4, 5, 6, 7]
N_RANGE = [2, 3, 4, 5, 6, 7]

# ===================== 模型配置 =====================
HIDDEN_DIM = 64           # 对比特征空间维度
NUM_HEADS = 4
NUM_TRANSFORMER_LAYERS = 1
MAX_SEQ_LEN = 14

# ===================== 损失权重 =====================
CL_LOSS_WEIGHT_START = 0.5  # 对比损失初始权重
CL_LOSS_WEIGHT_END = 0.1    # 对比损失最终权重
CLS_LOSS_WEIGHT = 1.0       # 分类损失权重

# ===================== RL 温度调度 =====================
# 0：fixed τ；1：线性退火；2：余弦退火；3：DQN 控温；4：自适应温度。
TAU_MODEL = 3
TAU_MIN = 0.05
TAU_MAX = 0.7
TAU_BINS = [0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.55, 0.7]
WEIGHT_MODES = [
    (1/3, 1/3, 1/3),   # 模式0: 均衡分配
    (0.5, 0.25, 0.25), # 模式1: 普通图-超图主导
    (0.25, 0.5, 0.25), # 模式2: 普通图-拓扑主导
    (0.25, 0.25, 0.5), # 模式3: 超图-拓扑主导
]
RL_UPDATE_EVERY = 20         # 每N轮更新一次RL

# DQN 配置
DQN_REPLAY_CAPACITY = 1000
DQN_BATCH_SIZE = 32
DQN_LEARNING_RATE = 1e-4
DQN_TARGET_UPDATE_FREQ = 20
DQN_GAMMA = 0.9
DQN_EPSILON_START = 0.8
DQN_EPSILON_MIN = 0.05
DQN_EPSILON_DECAY = 0.95
DQN_REWARD_SCALE = 10.0

TAU_INIT = 0.5          # 初始温度（退火策略用）
TAU_END = 0.07           # 最终温度（退火策略用）
# 批次自适应温度参数
ADAPTIVE_TAU_ALPHA = 4.0 # 温度衰减系数
ADAPTIVE_TAU_MIN = 0.05  # 温度下限
ADAPTIVE_TAU_MAX = 1.0   # 温度上限

# ===================== 训练配置 =====================
TOTAL_EPOCHS = 1000
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
ETA_MIN = 5e-4              # 余弦退火最低学习率

# ===================== 对比学习配置 =====================
NUM_NEG_SAMPLES = 256       # 每个样本采样负样本数
HARD_RATIO = 0.3            # 难负样本比例

# ===================== 数据划分 =====================
TRAIN_SIZE = 0.4  # 0.1
VAL_SIZE = 0.2    # 0.3
