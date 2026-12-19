import torch
import torch.nn.functional as F
import numpy as np


def info_nce_loss(view1, view2, tau, num_neg_samples=256):
    """
    view1, view2: [N, hidden_dim] 同一节点的两个视角特征
    tau: 温度系数
    num_neg_samples: 每个样本采样的负样本数量
    """
    view1 = F.normalize(view1, dim=-1)
    view2 = F.normalize(view2, dim=-1)
    N = view1.shape[0]

    # 正样本相似度
    pos_sim = torch.sum(view1 * view2, dim=-1, keepdim=True) / tau  # [N, 1]

    # 随机采样负样本
    neg_idx = torch.randint(0, N, (N, num_neg_samples), device=view1.device)
    neg_view2 = view2[neg_idx]  # [N, num_neg_samples, hidden_dim]
    neg_sim = torch.bmm(neg_view2, view1.unsqueeze(-1)).squeeze(-1) / tau  # [N, num_neg_samples]

    # 拼接正负样本，计算交叉熵
    logits = torch.cat([pos_sim, neg_sim], dim=1)  # [N, 1+num_neg_samples]
    labels = torch.zeros(N, device=view1.device).long()

    loss = F.cross_entropy(logits, labels)
    return loss


def info_nce_loss_hard(view1, view2, tau, num_neg_samples=256, hard_ratio=0.3):
    """
    hard_ratio: 难负样本占总负样本的比例
    """
    view1 = F.normalize(view1, dim=-1)
    view2 = F.normalize(view2, dim=-1)
    N = view1.shape[0]

    pos_sim = torch.sum(view1 * view2, dim=-1, keepdim=True) / tau

    num_hard = int(num_neg_samples * hard_ratio)
    num_rand = num_neg_samples - num_hard

    # 1. 随机负样本
    rand_idx = torch.randint(0, N, (N, num_rand), device=view1.device)

    # 2. 难负样本：相似度最高的top-k（排除自身）
    with torch.no_grad():
        sim_all = torch.matmul(view1, view2.T)
        sim_all.fill_diagonal_(-float("inf"))
        _, hard_idx = torch.topk(sim_all, k=num_hard, dim=1)

    # 合并负样本索引
    neg_idx = torch.cat([rand_idx, hard_idx], dim=1)

    neg_view2 = view2[neg_idx]
    neg_sim = torch.bmm(neg_view2, view1.unsqueeze(-1)).squeeze(-1) / tau

    logits = torch.cat([pos_sim, neg_sim], dim=1)
    labels = torch.zeros(N, device=view1.device).long()
    return F.cross_entropy(logits, labels)


def get_cl_weight(epoch, total_epochs, start=0.5, end=0.1):
    """
    对比损失权重余弦衰减
    训练前期高，侧重表征学习；训练后期低，侧重分类微调
    """
    progress = epoch / total_epochs
    return end + 0.5 * (start - end) * (1 + np.cos(progress * np.pi))


def compute_pos_neg_sim(z1: torch.Tensor, z2: torch.Tensor):
    """
    计算两个视图特征的正负样本平均余弦相似度
    :param z1: 视图1特征 [N, D]
    :param z2: 视图2特征 [N, D]
    :return: avg_pos_sim（正样本平均相似度）, avg_neg_sim（负样本平均相似度）
    """
    # L2归一化
    z1_norm = F.normalize(z1, p=2, dim=1)
    z2_norm = F.normalize(z2, p=2, dim=1)
    
    # 计算全量相似度矩阵 [N, N]
    sim_matrix = torch.mm(z1_norm, z2_norm.t())
    
    # 正样本：对角线元素（同一节点的两个视图）
    pos_sim = torch.diag(sim_matrix)
    avg_pos_sim = pos_sim.mean().item()
    
    # 负样本：非对角线元素
    N = sim_matrix.shape[0]
    mask = ~torch.eye(N, dtype=torch.bool, device=sim_matrix.device)
    neg_sim = sim_matrix[mask]
    avg_neg_sim = neg_sim.mean().item()
    
    return avg_pos_sim, avg_neg_sim

