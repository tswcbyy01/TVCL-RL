import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# ========== 基线：纯GCN ==========
class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim * 2)
        self.conv2 = GCNConv(hidden_dim * 2, hidden_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)
        return x


# ========== GCN + Transformer（度特征增强）==========
class GCNTransformerEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_heads=4, num_transformer_layers=1):
        super().__init__()
        self.conv1 = GCNConv(in_dim + 1, hidden_dim * 2)
        self.conv2 = GCNConv(hidden_dim * 2, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

    def forward(self, x, edge_index):
        row, _ = edge_index
        deg = torch.bincount(row, minlength=x.shape[0]).float().unsqueeze(-1)
        deg = deg / deg.max()
        x = torch.cat([x, deg], dim=-1)

        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index)

        x = x.unsqueeze(0)
        x = self.transformer(x)
        x = x.squeeze(0)
        return x


# 定义拓扑视图编码器（2层MLP，映射到与其他视图一致的隐藏维度）
class TopoEncoder(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim)
        )
    def forward(self, x):
        return self.mlp(x)
    