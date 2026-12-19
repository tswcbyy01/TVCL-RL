import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    """超图序列Transformer编码器，带可学习位置编码"""
    def __init__(self, seq_input_dim, hidden_dim, num_heads=4, num_layers=2, max_seq_len=14):
        super().__init__()
        self.input_proj = nn.Linear(seq_input_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(max_seq_len, 1, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2, dropout=0.1, batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.transformer.gradient_checkpointing = True
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, seq_feats):
        # seq_feats: [节点数N, 序列长度L, 特征维度]
        x = self.input_proj(seq_feats)  # [N, L, hidden_dim]
        x = x.transpose(0, 1)  # [L, N, hidden_dim]

        seq_len = x.shape[0]
        x = x + self.pos_embedding[:seq_len, :, :]

        x = self.transformer(x)
        x = x.transpose(0, 1)  # [N, L, hidden_dim]
        x = self.pool(x.transpose(1, 2)).squeeze(-1)  # [N, hidden_dim]
        return x
