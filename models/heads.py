import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    """对比学习投影头，映射到统一对比空间"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class ClassifierHead(nn.Module):
    """双视角特征融合分类头"""
    def __init__(self, feat_dim, num_classes=2):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(feat_dim * 3, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, num_classes))

    def forward(self, graph_feat, hyper_feat, topo_feat): # 
        fusion_feat = torch.cat([graph_feat, hyper_feat, topo_feat], dim=-1) #
        return self.classifier(fusion_feat)


class SimpleClassifier(nn.Module):
    """轻量分类器, 用于RL搜索阶段快速评估k,n组合"""
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)
