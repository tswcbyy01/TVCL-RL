import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score
import networkx as nx
from sklearn.preprocessing import StandardScaler
import dgl

import data_preparation
from config import (
    DEVICE,
    K_RANGE,
    N_RANGE,
    SEQ_DIR,
    DATASET,
    TRAIN_SIZE,
    VAL_SIZE,
    SEED,
    BASE_DIR,
    TOPO_CACHE_DIR,
)
from models.heads import SimpleClassifier


def load_global_data():
    """加载所有k,n组合共用的标签、划分掩码，仅执行一次"""
    args = {
        "dataset": DATASET,
        "base_dir": BASE_DIR,
        "train_size": TRAIN_SIZE,
        "val_size": VAL_SIZE,
        "seed": SEED,
        "norm_feat": False,
        "force_reload": False,
        "add_self_loop": False,
    }
    data, g = data_preparation.prepare_data(args)

    labels = data.labels.squeeze().long().to(DEVICE)
    train_mask = data.train_mask.to(device=DEVICE, dtype=torch.bool)
    val_mask = data.val_mask.to(device=DEVICE, dtype=torch.bool)
    test_mask = data.test_mask.to(device=DEVICE, dtype=torch.bool)

    return labels, train_mask, val_mask, test_mask, g


def extract_edge_index(g):
    """从DGL异构图中提取普通图edge_index（合并所有关系类型）"""
    all_u = []
    all_v = []
    for etype in g.etypes:
        u, v = g.edges(etype=etype)
        all_u.append(u)
        all_v.append(v)
    u_all = torch.cat(all_u)
    v_all = torch.cat(all_v)
    edge_index = torch.stack([u_all, v_all], dim=0).long()
    return edge_index


def get_best_f1_threshold(labels, probs):
    """搜索最优分类阈值，最大化验证集正类 F1（不是宏平均 F1）。"""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(labels, probs)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    # precision_recall_curve 比 thresholds 多返回一个端点；该端点没有对应阈值。
    best_idx = min(int(np.argmax(f1_scores)), len(thresholds) - 1)
    best_thres = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    return best_f1, best_thres


def save_split_indices(output_dir, train_mask, val_mask, test_mask):
    """保存节点索引而非仅保存随机种子，便于跨方法复用完全相同的划分。"""
    os.makedirs(output_dir, exist_ok=True)
    split_path = os.path.join(output_dir, "split_indices.npz")
    np.savez_compressed(
        split_path,
        train_idx=np.flatnonzero(train_mask.detach().cpu().numpy()),
        val_idx=np.flatnonzero(val_mask.detach().cpu().numpy()),
        test_idx=np.flatnonzero(test_mask.detach().cpu().numpy()),
        dataset=DATASET,
        seed=SEED,
        train_size=TRAIN_SIZE,
        val_size=VAL_SIZE,
    )
    return split_path


def evaluate_kn(k, n, labels, train_mask, val_mask):
    """评估k(knn)和n(hop)组合的验证集AUC，用于网格搜索"""
    TRAIN_EPOCH = 1000
    MODEL_LR = 1e-4
    EVAL_REPEAT = 5

    pt_path = f"{SEQ_DIR}/seq_features_{DATASET}_one_Plus_{n}_hop_{k}_knn.pt"
    if not os.path.exists(pt_path):
        print(f"文件不存在: {pt_path}，跳过该组合")
        return 0.5

    seq_feats = torch.load(pt_path).to(DEVICE)
    seq_flat = seq_feats.flatten(1)
    input_dim = seq_flat.shape[-1]

    x_train, y_train = seq_flat[train_mask], labels[train_mask]
    x_val, y_val = seq_flat[val_mask], labels[val_mask]

    weight = (1 - labels[train_mask]).sum().item() / labels[train_mask].sum().item()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, weight]).float().to(DEVICE))

    auc_sum = 0
    for _ in range(EVAL_REPEAT):
        model = SimpleClassifier(input_dim).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=MODEL_LR)
        best_auc = 0.5
        patience = 0

        for epoch in range(TRAIN_EPOCH):
            model.train()
            logits = model(x_train)
            loss = loss_fn(logits, y_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                val_proba = torch.softmax(val_logits, dim=1)[:, 1].cpu().numpy()
                val_auc = roc_auc_score(y_val.cpu().numpy(), val_proba)

            if val_auc > best_auc:
                best_auc = val_auc
                patience = 0
            else:
                patience += 1
                if patience >= 3:
                    break

        auc_sum += best_auc

    avg_auc = auc_sum / EVAL_REPEAT
    print(f"评估完成 (k={k}, n={n}) | 验证集AUC: {avg_auc:.4f}")
    return avg_auc


def grid_search_best_kn(labels, train_mask, val_mask):
    """网格搜索最优k、n组合"""
    all_result = {}
    best_auc = 0.5
    best_kn = (2, 2)

    print("=" * 50)
    print("阶段1：网格搜索最优k、n组合")
    print("=" * 50)

    for k in tqdm(K_RANGE):
        for n in N_RANGE:
            auc = evaluate_kn(k, n, labels, train_mask, val_mask)
            all_result[(k, n)] = auc
            if auc > best_auc:
                best_auc = auc
                best_kn = (k, n)

    print(f"最优组合: k={best_kn[0]}, n={best_kn[1]} | 基线AUC: {best_auc:.4f}")
    return best_kn, all_result


def build_topological_features(g, labels, train_mask, feature, use_betweenness=False):
    """
    构建拓扑视图特征，支持本地缓存，避免重复计算
    :param g: DGL图对象（支持同构图/异构图）
    :param labels: 节点标签张量 [N]
    :param train_mask: 训练集掩码张量 [N]，仅用训练集标签计算相关特征，避免泄漏
    :param feature: 原始节点特征张量 [N, D]，用于计算特征相似度
    :param use_betweenness: 是否计算介数中心性
    :return: topo_features: 归一化后的拓扑特征张量 [N, F]
    """
    # 标签派生特征依赖数据集、随机划分和可选中心性设置，不能共用固定缓存。
    cache_name = (
        f"{DATASET}_seed{SEED}_train{TRAIN_SIZE:g}_val{VAL_SIZE:g}"
        f"_betweenness{int(use_betweenness)}.pt"
    )
    cache_path = os.path.join(TOPO_CACHE_DIR, cache_name)
    if os.path.exists(cache_path):
        print(f"[拓扑特征] 检测到匹配当前数据集和划分的缓存: {cache_path}")
        topo_features = torch.load(cache_path, map_location="cpu")
        if topo_features.ndim != 2 or topo_features.shape[0] != g.num_nodes():
            raise ValueError(f"拓扑缓存形状与当前图不匹配，请删除后重算: {cache_path}")
        print(f"[拓扑特征] 加载完成，特征维度: {topo_features.shape[1]}")
        return topo_features

    print("[拓扑特征] 未找到匹配当前数据集和划分的缓存，开始重新构建...")

    num_nodes = g.num_nodes()
    # 转为无向networkx图，用于拓扑计算
    multi_nx_g = dgl.to_networkx(g.cpu()).to_undirected()
    nx_g = nx.Graph(multi_nx_g)
    feat_list = []

    # ==============================================
    # 第一部分：局部结构特征
    # ==============================================
    print("[拓扑特征] 计算局部结构特征...")
    degrees = np.array([nx_g.degree(i) for i in range(num_nodes)])

    # 1.1 度中心性（节点总连接数）
    feat_list.append(degrees.reshape(-1, 1))

    # 1.2 局部聚类系数（节点邻居之间的连接紧密程度）
    clustering = np.array(list(nx.clustering(nx_g).values()))
    feat_list.append(clustering.reshape(-1, 1))

    # 1.3 k-core核数（节点所属的最大k核，反映社区核心程度）
    core_number = np.array(list(nx.core_number(nx_g).values()))
    feat_list.append(core_number.reshape(-1, 1))

    # 1.4 邻居度的均值、方差（反映节点周边的稠密程度）
    neighbor_degree_mean = np.zeros(num_nodes)
    neighbor_degree_std = np.zeros(num_nodes)
    for i in range(num_nodes):
        neighbors = list(nx_g.neighbors(i))
        if len(neighbors) == 0:
            continue
        neigh_deg = degrees[neighbors]
        neighbor_degree_mean[i] = neigh_deg.mean()
        neighbor_degree_std[i] = neigh_deg.std()
    feat_list.append(neighbor_degree_mean.reshape(-1, 1))
    feat_list.append(neighbor_degree_std.reshape(-1, 1))

    # ==============================================
    # 第二部分：全局地位特征
    # ==============================================
    print("[拓扑特征] 计算全局地位特征...")

    # 2.1 PageRank得分（节点的全局影响力）
    pagerank = np.array(list(nx.pagerank(nx_g, alpha=0.85, max_iter=100).values()))
    feat_list.append(pagerank.reshape(-1, 1))

    # 2.2 HITS算法：枢纽度(hub) + 权威度(authority)
    hits_hub, hits_auth = nx.hits(nx_g, max_iter=100, tol=1e-6)
    hits_hub = np.array(list(hits_hub.values()))
    hits_auth = np.array(list(hits_auth.values()))
    feat_list.append(hits_hub.reshape(-1, 1))
    feat_list.append(hits_auth.reshape(-1, 1))

    # 2.3 介数中心性（可选，节点作为最短路径桥梁的次数，反映全局枢纽性）
    if use_betweenness:
        print("[拓扑特征] 计算近似介数中心性（较慢）...")
        # k=100 采样节点近似计算，大幅降低复杂度
        betweenness = np.array(list(nx.betweenness_centrality(nx_g, k=100, seed=42).values()))
        feat_list.append(betweenness.reshape(-1, 1))

    # ==============================================
    # 第三部分：异质性专属特征
    # ==============================================
    print("[拓扑特征] 计算异质性专属特征...")
    train_mask_np = train_mask.cpu().numpy().astype(bool)
    labels_np = labels.cpu().numpy()
    feature_np = feature.cpu().numpy()

    # 3.1 训练集邻居欺诈比例 + 邻居标签熵
    train_fraud_ratio = np.zeros(num_nodes)
    train_label_entropy = np.zeros(num_nodes)
    default_ratio = labels_np[train_mask_np].mean() 

    for i in range(num_nodes):
        neighbors = list(nx_g.neighbors(i))
        train_neighbors = [n for n in neighbors if n != i and train_mask_np[n]]
        if len(train_neighbors) == 0:
            train_fraud_ratio[i] = default_ratio
            train_label_entropy[i] = 0.5
        else:
            fraud_count = np.sum(labels_np[train_neighbors] == 1)
            fraud_ratio = fraud_count / len(train_neighbors)
            train_fraud_ratio[i] = fraud_ratio
            # 计算标签熵：熵越高说明邻居越混杂，异质性越强
            if fraud_ratio == 0 or fraud_ratio == 1:
                train_label_entropy[i] = 0
            else:
                train_label_entropy[i] = -fraud_ratio * np.log(fraud_ratio) - (1 - fraud_ratio) * np.log(1 - fraud_ratio)
    feat_list.append(train_fraud_ratio.reshape(-1, 1))
    feat_list.append(train_label_entropy.reshape(-1, 1))

    # 3.2 邻居特征相似度的均值、方差
    feat_norm = feature_np / (np.linalg.norm(feature_np, axis=1, keepdims=True) + 1e-8)
    sim_mean = np.zeros(num_nodes)
    sim_std = np.zeros(num_nodes)
    for i in range(num_nodes):
        neighbors = list(nx_g.neighbors(i))
        if len(neighbors) == 0:
            continue
        sims = feat_norm[i] @ feat_norm[neighbors].T  # 余弦相似度
        sim_mean[i] = np.mean(sims)
        sim_std[i] = np.std(sims)
    feat_list.append(sim_mean.reshape(-1, 1))
    feat_list.append(sim_std.reshape(-1, 1))

    # 3.3 多关系度分布熵
    if hasattr(g, "etypes") and len(g.etypes) > 1:
        rel_degrees = []
        for etype in g.etypes:
            src, _ = g.edges(etype=etype)
            deg = np.bincount(src.cpu().numpy(), minlength=num_nodes)
            rel_degrees.append(deg)
        rel_degrees = np.stack(rel_degrees, axis=1)  # [N, R]
        # 计算熵值：熵越低说明关系越集中，越高说明分布越均匀
        rel_deg_sum = rel_degrees.sum(axis=1, keepdims=True) + 1e-8
        rel_prob = rel_degrees / rel_deg_sum
        entropy = -np.sum(rel_prob * np.log(rel_prob + 1e-8), axis=1, keepdims=True)
        feat_list.append(entropy)

    # ==============================================
    # 特征拼接与归一化
    # ==============================================
    all_feat = np.concatenate(feat_list, axis=1)
    scaler = StandardScaler()
    scaler.fit(all_feat[train_mask_np])  # 仅用训练集拟合均值方差
    all_feat_norm = scaler.transform(all_feat)

    topo_features = torch.FloatTensor(all_feat_norm)

    # ====================== 缓存保存逻辑 ======================
    # 自动创建缓存目录
    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    torch.save(topo_features, cache_path)
    print(f"[拓扑特征] 构建完成，总维度: {topo_features.shape[1]}，已保存到: {cache_path}")
    # =================================================================

    return topo_features
