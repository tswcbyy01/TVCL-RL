import json
import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score, roc_auc_score, precision_score
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.graph_encoders import GCNTransformerEncoder, TopoEncoder  # 可切换: GCNEncoder, FAGCNEncoder等
from models.hyper_encoders import TransformerEncoder
from models.heads import ProjectionHead, ClassifierHead
from losses import info_nce_loss, info_nce_loss_hard, get_cl_weight, compute_pos_neg_sim
from RLHCL_DQN import DQNTemperatureAgent
from data_utils import (
    load_global_data,
    extract_edge_index,
    get_best_f1_threshold,
    build_topological_features,
    save_split_indices,
)
from config import (
    DEVICE,
    HIDDEN_DIM,
    NUM_HEADS,
    NUM_TRANSFORMER_LAYERS,
    MAX_SEQ_LEN,
    TOTAL_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    ETA_MIN,
    CLS_LOSS_WEIGHT,
    CL_LOSS_WEIGHT_START,
    CL_LOSS_WEIGHT_END,
    TAU_MODEL,
    TAU_BINS,
    TAU_INIT,
    TAU_END,
    ADAPTIVE_TAU_ALPHA,
    ADAPTIVE_TAU_MAX,
    ADAPTIVE_TAU_MIN,
    RL_UPDATE_EVERY,
    DQN_REPLAY_CAPACITY,
    DQN_BATCH_SIZE,
    DQN_LEARNING_RATE,
    DQN_TARGET_UPDATE_FREQ,
    DQN_GAMMA,
    DQN_EPSILON_START,
    DQN_EPSILON_MIN,
    DQN_EPSILON_DECAY,
    DQN_REWARD_SCALE,
    SEQ_DIR,
    DATASET,
    SEED,
    TRAIN_SIZE,
    VAL_SIZE,
    OUTPUT_DIR,
    BEST_K,
    BEST_N,
    NUM_NEG_SAMPLES,
    HARD_RATIO,
    set_seed,
)


def main():
    set_seed(SEED)

    # ========== 加载数据 ==========
    labels, train_mask, val_mask, test_mask, g = load_global_data()
    train_mask = train_mask.bool()
    val_mask = val_mask.bool()
    test_mask = test_mask.bool()
    feature = g.ndata["feature"]
    graph_edge_index = extract_edge_index(g)

    run_name = f"{DATASET}_seed{SEED}_train{TRAIN_SIZE:g}_val{VAL_SIZE:g}"
    run_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    split_path = save_split_indices(run_dir, train_mask, val_mask, test_mask)
    print(f"数据划分索引已保存: {split_path}")

    # 加载超图序列特征（使用上传版本的固定 k,n；不自动执行网格搜索）
    best_k, best_n = BEST_K, BEST_N
    seq_feats_path = f"{SEQ_DIR}/seq_features_{DATASET}_one_Plus_{best_n}_hop_{best_k}_knn.pt"
    hyper_seq_feats = torch.load(seq_feats_path, map_location=DEVICE).to(DEVICE)
    topo_feature = build_topological_features(g, labels, train_mask, feature).to(DEVICE)

    # ========== 初始化模型 ==========
    graph_input_dim = feature.shape[1]
    seq_input_dim = hyper_seq_feats.shape[-1]

    graph_encoder = GCNTransformerEncoder(
        in_dim=graph_input_dim, hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS, num_transformer_layers=NUM_TRANSFORMER_LAYERS
    ).to(DEVICE)
    topo_encoder = TopoEncoder(input_dim=topo_feature.shape[1], hidden_dim=HIDDEN_DIM).to(DEVICE)
    hyper_encoder = TransformerEncoder(seq_input_dim, HIDDEN_DIM, num_heads=NUM_HEADS, num_layers=2, max_seq_len=MAX_SEQ_LEN).to(DEVICE)

    graph_proj = ProjectionHead(HIDDEN_DIM, HIDDEN_DIM).to(DEVICE)
    hyper_proj = ProjectionHead(HIDDEN_DIM, HIDDEN_DIM).to(DEVICE)
    topo_proj = ProjectionHead(HIDDEN_DIM, HIDDEN_DIM).to(DEVICE)
    classifier = ClassifierHead(HIDDEN_DIM).to(DEVICE)

    # ========== 优化器与调度器 ==========
    params = (
        list(graph_encoder.parameters())
        + list(hyper_encoder.parameters())
        + list(graph_proj.parameters())
        + list(hyper_proj.parameters())
        + list(classifier.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=ETA_MIN)
    scaler = GradScaler()

    # ========== RL智能体 ==========
    rl_agent = DQNTemperatureAgent(
        replay_capacity=DQN_REPLAY_CAPACITY,
        batch_size=DQN_BATCH_SIZE,
        learning_rate=DQN_LEARNING_RATE,
        target_update_freq=DQN_TARGET_UPDATE_FREQ,
        gamma=DQN_GAMMA,
        epsilon=DQN_EPSILON_START,
        epsilon_min=DQN_EPSILON_MIN,
        epsilon_decay=DQN_EPSILON_DECAY,
        reward_scale=DQN_REWARD_SCALE,
        tau_bins=TAU_BINS,
    )
    current_tau = rl_agent.TAU_BINS[rl_agent.current_tau_idx]
    last_state = None
    last_action = None

    # ========== 分类损失权重 ==========
    train_labels = labels[train_mask]
    cnt0 = (train_labels == 0).sum().item()
    cnt1 = (train_labels == 1).sum().item()
    cls_weight = torch.tensor([1.0, cnt0 / cnt1], device=DEVICE)

    run_config = {
        "dataset": DATASET,
        "seed": SEED,
        "train_size": TRAIN_SIZE,
        "val_size": VAL_SIZE,
        "test_size": 1.0 - TRAIN_SIZE - VAL_SIZE,
        "hidden_dim": HIDDEN_DIM,
        "num_heads": NUM_HEADS,
        "graph_transformer_layers": NUM_TRANSFORMER_LAYERS,
        "hyper_transformer_layers": 2,
        "best_k": best_k,
        "best_n": best_n,
        "total_epochs": TOTAL_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "cl_loss_weight_start": CL_LOSS_WEIGHT_START,
        "cl_loss_weight_end": CL_LOSS_WEIGHT_END,
        "num_neg_samples": NUM_NEG_SAMPLES,
        "hard_ratio": HARD_RATIO,
        "tau_model": TAU_MODEL,
        "rl_update_every": RL_UPDATE_EVERY,
        "dqn": {
            "replay_capacity": DQN_REPLAY_CAPACITY,
            "batch_size": DQN_BATCH_SIZE,
            "learning_rate": DQN_LEARNING_RATE,
            "target_update_freq_in_gradient_updates": DQN_TARGET_UPDATE_FREQ,
            "gamma": DQN_GAMMA,
            "epsilon_start": DQN_EPSILON_START,
            "epsilon_min": DQN_EPSILON_MIN,
            "epsilon_decay": DQN_EPSILON_DECAY,
            "reward_scale": DQN_REWARD_SCALE,
            "tau_bins": list(TAU_BINS),
            "initial_tau": current_tau,
        },
        "decision_threshold_rule": "best validation positive-class F1 threshold",
        "early_stopping": False,
    }
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    # ========== 训练主循环 ==========
    print("\n" + "=" * 50)
    print("阶段2：三视图对比学习与温度调度训练开始")
    print("=" * 50)

    best_val_auc = 0.5
    best_thres = 0.5
    loss_window = []
    auc_window = []
    dqn_history = []

    # 判断温度系数τ的模式
    if TAU_MODEL == 0 :
        current_tau = 0.1 # 0.2

    for epoch in range(1, TOTAL_EPOCHS + 1):
        if TAU_MODEL == 0:
            # 固定温度
            current_tau = 0.1
        elif TAU_MODEL == 1:
            # 线性退火：温度从TAU_INIT线性下降到TAU_END
            current_tau = TAU_INIT - (TAU_INIT - TAU_END) * (epoch / TOTAL_EPOCHS)
        elif TAU_MODEL == 2:
            # 余弦退火：温度按余弦曲线平滑下降
            current_tau = TAU_END + 0.5 * (TAU_INIT - TAU_END) * (1 + np.cos(np.pi * epoch / TOTAL_EPOCHS))
        # ===== 训练 =====
        graph_encoder.train()
        hyper_encoder.train()
        topo_encoder.train()
        graph_proj.train()
        hyper_proj.train()
        topo_proj.train()
        classifier.train()
        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            graph_feat = graph_encoder(feature, graph_edge_index)
            hyper_feat = hyper_encoder(hyper_seq_feats)
            topo_feat = topo_encoder(topo_feature) # 拓扑视图表示

            graph_cl_feat = graph_proj(graph_feat)
            hyper_cl_feat = hyper_proj(hyper_feat)
            topo_cl_feat = topo_proj(topo_feat)
            logits = classifier(graph_feat, hyper_feat, topo_feat)

            train_graph_cl = graph_cl_feat[train_mask]
            train_hyper_cl = hyper_cl_feat[train_mask]
            train_topo_cl = topo_cl_feat[train_mask]
            train_logits = logits[train_mask]
            train_labels_batch = labels[train_mask]

            # 批次自适应温度更新
            if TAU_MODEL == 4:
                avg_pos_sim, avg_neg_sim = compute_pos_neg_sim(train_graph_cl, train_hyper_cl)
                delta = avg_pos_sim - avg_neg_sim  # 正负样本相似度差，越大表示区分越好
                # 指数衰减：区分度越低（delta越小），温度越高；区分度越高，温度越低
                current_tau = ADAPTIVE_TAU_MAX * np.exp(-ADAPTIVE_TAU_ALPHA * delta)
                # 裁剪到合理范围，防止温度溢出
                current_tau = max(ADAPTIVE_TAU_MIN, min(ADAPTIVE_TAU_MAX, current_tau))

            # 对比损失：前期随机负采样，后期难负样本
            if epoch < 100:
                # 普通图&超图
                cl_loss_gh_f = info_nce_loss(train_graph_cl, train_hyper_cl, current_tau, NUM_NEG_SAMPLES)
                cl_loss_gh_b = info_nce_loss(train_hyper_cl, train_graph_cl, current_tau, NUM_NEG_SAMPLES)
                # 普通图&topo图
                cl_loss_gt_f = info_nce_loss(train_graph_cl, train_topo_cl, current_tau, NUM_NEG_SAMPLES)
                cl_loss_gt_b = info_nce_loss(train_topo_cl, train_graph_cl, current_tau, NUM_NEG_SAMPLES)
                # topo图&超图
                cl_loss_tg_f = info_nce_loss(train_topo_cl, train_hyper_cl, current_tau, NUM_NEG_SAMPLES)
                cl_loss_tg_b = info_nce_loss(train_hyper_cl, train_topo_cl, current_tau, NUM_NEG_SAMPLES)
            else:
                # 普通图&超图
                cl_loss_gh_f = info_nce_loss_hard(
                    train_graph_cl, train_hyper_cl, current_tau, NUM_NEG_SAMPLES, HARD_RATIO
                )
                cl_loss_gh_b = info_nce_loss_hard(
                    train_hyper_cl, train_graph_cl, current_tau, NUM_NEG_SAMPLES, HARD_RATIO
                )
                # 普通图&topo图
                cl_loss_gt_f = info_nce_loss_hard(
                    train_graph_cl, train_topo_cl, current_tau, NUM_NEG_SAMPLES, HARD_RATIO
                )
                cl_loss_gt_b = info_nce_loss_hard(
                    train_topo_cl, train_graph_cl, current_tau, NUM_NEG_SAMPLES, HARD_RATIO
                )
                # topo图&超图
                cl_loss_tg_f = info_nce_loss_hard(
                    train_topo_cl, train_hyper_cl, current_tau, NUM_NEG_SAMPLES, HARD_RATIO
                )
                cl_loss_tg_b = info_nce_loss_hard(
                    train_hyper_cl, train_topo_cl, current_tau, NUM_NEG_SAMPLES, HARD_RATIO
                )

            cl_loss = (1/6) * (cl_loss_gh_f + cl_loss_gt_f + cl_loss_tg_f + cl_loss_gh_b + cl_loss_gt_b + cl_loss_tg_b)

            # 分类损失
            cls_loss = F.cross_entropy(train_logits, train_labels_batch, weight=cls_weight.to(train_logits.dtype))

            # 总损失
            cl_weight = get_cl_weight(epoch, TOTAL_EPOCHS, CL_LOSS_WEIGHT_START, CL_LOSS_WEIGHT_END)
            total_loss = CLS_LOSS_WEIGHT * cls_loss + cl_weight * cl_loss

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        lr_scheduler.step()
        optimizer.zero_grad()

        # ===== 验证 =====
        graph_encoder.eval()
        hyper_encoder.eval()
        topo_encoder.eval()
        graph_proj.eval()
        hyper_proj.eval()
        topo_proj.eval()
        classifier.eval()
        with torch.no_grad():
            graph_feat = graph_encoder(feature, graph_edge_index)
            hyper_feat = hyper_encoder(hyper_seq_feats)
            logits = classifier(graph_feat, hyper_feat, topo_feat)
            proba = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            val_labels_np = labels[val_mask].cpu().numpy()
            val_probs = proba[val_mask.cpu()]
            _, thres = get_best_f1_threshold(val_labels_np, val_probs)
            val_auc = roc_auc_score(val_labels_np, proba[val_mask.cpu().numpy()])

        del graph_feat, hyper_feat, logits
        torch.cuda.empty_cache()

        # ===== 记录滑动窗口 =====
        loss_window.append(total_loss.item())
        auc_window.append(val_auc)
        if len(loss_window) > RL_UPDATE_EVERY:
            loss_window.pop(0)
            auc_window.pop(0)

        # ===== RL温度更新 =====
        if TAU_MODEL == 3 and epoch % RL_UPDATE_EVERY == 0:
            epoch_progress = epoch / TOTAL_EPOCHS
            avg_loss = float(np.mean(loss_window))
            if rl_agent.last_loss is None:
                loss_change = 0.0
            else:
                loss_change = (avg_loss - rl_agent.last_loss) / (abs(rl_agent.last_loss) + 1e-8)
            avg_auc = float(np.mean(auc_window))
            auc_gain = avg_auc - rl_agent.last_auc
            reward = auc_gain * rl_agent.reward_scale

            # 三维状态：训练进度、总损失变化和验证 AUC 增益
            curr_state = rl_agent.get_state(epoch_progress, loss_change, auc_gain)
            if last_state is not None:
                done = float(epoch == TOTAL_EPOCHS)
                rl_agent.store_transition(last_state, last_action, reward, curr_state, done=done)
                rl_agent.update()

            action = rl_agent.select_action(curr_state)
            current_tau = rl_agent.update_tau(action)

            dqn_history.append(
                {
                    "epoch": epoch,
                    "loss_window_mean": avg_loss,
                    "val_auc_window_mean": avg_auc,
                    "loss_change": loss_change,
                    "auc_gain": auc_gain,
                    "reward": reward,
                    "action": action,
                    "tau": current_tau,
                    "epsilon": rl_agent.epsilon,
                    "q_update_step": rl_agent.update_step,
                }
            )

            last_state = curr_state
            last_action = action
            rl_agent.last_loss = avg_loss
            rl_agent.last_auc = avg_auc

            print(
                f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | Val AUC: {val_auc:.4f} | "
                f"τ: {current_tau:.3f} | 阈值: {thres:.3f} | 奖励: {reward:.4f}"
            )
        else:
            # 非RL模式下，每个epoch打印温度
            print(
                f"Epoch {epoch:3d} | Loss: {total_loss.item():.4f} | Val AUC: {val_auc:.4f} | "
                f"τ: {current_tau:.3f} | 阈值: {thres:.3f}"
            )

        # ===== 保存最优模型 =====
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_thres = thres
            torch.save(
                {
                    "graph_encoder": graph_encoder.state_dict(),
                    "hyper_encoder": hyper_encoder.state_dict(),
                    "topo_encoder": topo_encoder.state_dict(),
                    "graph_proj": graph_proj.state_dict(),
                    "hyper_proj": hyper_proj.state_dict(),
                    "topo_proj": topo_proj.state_dict(),
                    "classifier": classifier.state_dict(),
                },
                os.path.join(run_dir, "best_model.pt"),
            )

    # ========== 测试集评估 ==========
    print("\n" + "=" * 50)
    print(f"训练完成，最优验证AUC: {best_val_auc:.4f}")
    print("=" * 50)

    if dqn_history:
        history_path = os.path.join(run_dir, "dqn_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(dqn_history, f, ensure_ascii=False, indent=2)
        torch.save(
            {
                "q_net": rl_agent.q_net.state_dict(),
                "target_q_net": rl_agent.target_q_net.state_dict(),
                "q_optimizer": rl_agent.optimizer.state_dict(),
                "epsilon": rl_agent.epsilon,
                "update_step": rl_agent.update_step,
                "current_tau_idx": rl_agent.current_tau_idx,
            },
            os.path.join(run_dir, "final_dqn_agent.pt"),
        )
        print(f"DQN 决策轨迹和最终智能体已保存: {run_dir}")

    checkpoint = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=DEVICE)
    graph_encoder.load_state_dict(checkpoint["graph_encoder"])
    hyper_encoder.load_state_dict(checkpoint["hyper_encoder"])
    topo_encoder.load_state_dict(checkpoint["topo_encoder"])
    classifier.load_state_dict(checkpoint["classifier"])

    graph_encoder.eval()
    hyper_encoder.eval()
    topo_encoder.eval()
    graph_proj.eval()
    hyper_proj.eval()
    topo_proj.eval()
    classifier.eval()
    with torch.no_grad():
        test_graph_feat = graph_encoder(feature, graph_edge_index)
        test_hyper_feat = hyper_encoder(hyper_seq_feats)
        test_topo_feat = topo_encoder(topo_feature)
        test_logits = classifier(test_graph_feat, test_hyper_feat, test_topo_feat)
        test_proba = torch.softmax(test_logits, dim=1)[:, 1].cpu().numpy()
        y_pred = (test_proba >= best_thres).astype(np.int32)

        test_true = labels[test_mask].cpu().numpy()
        test_pred_masked = y_pred[test_mask.cpu()]
        test_proba_masked = test_proba[test_mask.cpu()]

        test_recall = recall_score(test_true, test_pred_masked)
        test_pre = precision_score(test_true, test_pred_masked, zero_division=1)
        test_mf1 = f1_score(test_true, test_pred_masked, average="macro")
        test_auc = roc_auc_score(test_true, test_proba_masked)

    print("测试集: REC {:.2f} PRE {:.2f} MF1 {:.2f} AUC {:.2f}".format(test_recall * 100, test_pre * 100, test_mf1 * 100, test_auc * 100))
    metrics = {
        "best_val_auc": float(best_val_auc),
        "decision_threshold": float(best_thres),
        "test_recall": float(test_recall),
        "test_precision": float(test_pre),
        "test_macro_f1": float(test_mf1),
        "test_roc_auc": float(test_auc),
    }
    with open(os.path.join(run_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"本次运行的配置、划分、检查点和指标已保存到: {run_dir}")


if __name__ == "__main__":
    main()
