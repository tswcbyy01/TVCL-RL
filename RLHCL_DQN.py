import random
import torch
import torch.nn as nn
import numpy as np

    
# ===================== Q值拟合网络 =====================
class QNetwork(nn.Module):
    """小型MLP网络，输入连续状态，输出3个动作的Q值"""
    def __init__(self, state_dim=3, hidden_dim=64, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        return self.net(state)

# ===================== 经验回放池 =====================
class ReplayBuffer:
    """存储历史交互样本，复用数据提升样本效率"""
    def __init__(self, capacity=500):
        self.buffer = []
        self.capacity = capacity

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        if len(self.buffer) > self.capacity:
            self.buffer.pop(0)

    def sample(self, batch_size=32):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        s = torch.FloatTensor(np.array(s))
        a = torch.LongTensor(np.array(a)).unsqueeze(1)
        r = torch.FloatTensor(np.array(r)).unsqueeze(1)
        s_next = torch.FloatTensor(np.array(s_next))
        done = torch.FloatTensor(np.array(done)).unsqueeze(1)
        return s, a, r, s_next, done

    def __len__(self):
        return len(self.buffer)


# ===================== DQN智能体主体 =====================
class DQNTemperatureAgent:
    def __init__(
        self,
        replay_capacity=500,
        batch_size=32,
        learning_rate=1e-4,
        target_update_freq=5,
        gamma=0.9,
        epsilon=0.8,
        epsilon_min=0.05,
        epsilon_decay=0.95,
        reward_scale=10.0,
        tau_bins=None,
    ):
        """构建仅控制温度的三动作DQN"""
        if batch_size <= 0 or replay_capacity <= 0 or target_update_freq <= 0:
            raise ValueError("replay_capacity、batch_size 和 target_update_freq 必须为正整数")
        self.state_dim = 3       # [epoch_progress, loss_change, auc_gain]
        self.action_dim = 3      # 0:降温度  1:保持  2:升温度
        self.reward_scale = float(reward_scale)

        # 核心网络
        self.q_net = QNetwork(self.state_dim, hidden_dim=64, action_dim=self.action_dim)
        self.target_q_net = QNetwork(self.state_dim, hidden_dim=64, action_dim=self.action_dim)
        self.target_q_net.load_state_dict(self.q_net.state_dict())  # 初始参数同步
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)

        # 经验回放配置
        self.replay_buffer = ReplayBuffer(capacity=replay_capacity)
        self.batch_size = batch_size
        self.update_step = 0
        self.target_update_freq = target_update_freq

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # 温度档位由训练配置统一传入。
        self.TAU_BINS = list(tau_bins) if tau_bins is not None else [
            0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.55, 0.7
        ]
        if len(self.TAU_BINS) <= 4:
            raise ValueError("tau_bins 至少需要5个档位，以使用索引4的初始温度0.2")
        self.current_tau_idx = 4

        # 首次更新前由训练循环初始化损失基线
        self.last_auc = 0.5
        self.last_loss = None

    def get_state(self, epoch_progress, loss_change, auc_gain):
        """构造连续状态向量，无需digitize人工分箱"""
        return np.array([epoch_progress, loss_change, auc_gain], dtype=np.float32)

    def select_action(self, state):
        """ε-greedy选择动作，逻辑与原Q-learning完全一致"""
        if np.random.random() < self.epsilon:
            # 探索：随机选动作
            return np.random.randint(0, self.action_dim)
        else:
            # 利用：选Q值最大的动作
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_values = self.q_net(state_tensor)
            return torch.argmax(q_values, dim=1).item()

    def store_transition(self, state, action, reward, next_state, done=0.0):
        """存入一条交互样本(s,a,r,s')到回放池"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self):
        """更新Q网络，样本不足时自动跳过"""
        if len(self.replay_buffer) < self.batch_size:
            return None

        # 1. 从回放池采样批次
        s, a, r, s_next, done = self.replay_buffer.sample(self.batch_size)

        # 2. 计算目标Q值（目标网络，截断梯度）
        with torch.no_grad():
            next_q_max = self.target_q_net(s_next).max(dim=1, keepdim=True)[0]
            target_q = r + self.gamma * next_q_max * (1 - done)

        # 3. 计算当前Q值与MSE损失
        current_q = self.q_net(s).gather(1, a)
        loss = nn.MSELoss()(current_q, target_q)

        # 4. 反向传播更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 5. 定期同步目标网络
        self.update_step += 1
        if self.update_step % self.target_update_freq == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())

        # 6. 衰减探索率
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

        return loss.item()

    def update_tau(self, action):
        """根据动作更新温度档位"""
        if action == 0:
            self.current_tau_idx = max(self.current_tau_idx - 1, 0)
        elif action == 2:
            self.current_tau_idx = min(self.current_tau_idx + 1, len(self.TAU_BINS) - 1)
        # action=1 保持不变
        return self.TAU_BINS[self.current_tau_idx]
    
