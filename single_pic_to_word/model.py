"""
古文字识别模型: ConvNeXt/ResNet 主干 + Neck + ArcFace 分类头。

设计要点
--------
1. 主干用 timm 包装，可一行切换 (convnext_tiny / resnet50 / efficientnet 等)。
2. Neck 把主干特征压到 EMBED_DIM 维，L2 归一化后作为"字形指纹"。
3. ArcFace 头在归一化嵌入和归一化类别原型之间算余弦相似度，
   训练时给正确类别的角度加 margin，得到比 softmax 更具判别性的嵌入。
4. forward 同时返回 logits 和 embedding：
   - logits 用于闭集分类损失
   - embedding 用于开集匹配 (与 gallery 的参考嵌入算余弦相似度)
"""

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcMarginProduct(nn.Module):
    """ArcFace 头 (Deng et al., CVPR 2019)。"""

    def __init__(self, in_features: int, out_features: int,
                 s: float = 30.0, m: float = 0.50, easy_margin: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None):
        # 归一化 → 余弦相似度
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))

        if labels is None:
            # 推理: 直接返回缩放后的余弦相似度
            return cosine * self.s

        sine = torch.sqrt(torch.clamp(1.0 - cosine.pow(2), min=0.0))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            # 保证单调: 角度过大时退化为 cosine - mm
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.out_features).to(cosine.dtype)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


class GlyphNet(nn.Module):
    """古文字识别模型。"""

    def __init__(self, num_classes: int,
                 backbone: str = "convnext_tiny",
                 pretrained: bool = True,
                 in_chans: int = 3,
                 embed_dim: int = 512,
                 dropout: float = 0.2,
                 arcface_s: float = 30.0,
                 arcface_m: float = 0.50,
                 easy_margin: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=0,           # 去掉分类头
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features

        self.neck = nn.Sequential(
            nn.BatchNorm1d(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )

        self.head = ArcMarginProduct(
            embed_dim, num_classes,
            s=arcface_s, m=arcface_m, easy_margin=easy_margin,
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """提取 L2 归一化嵌入向量，开集匹配时用。"""
        feats = self.backbone(x)
        emb = self.neck(feats)
        return F.normalize(emb, dim=1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None):
        feats = self.backbone(x)
        emb = self.neck(feats)
        logits = self.head(emb, labels)
        emb_norm = F.normalize(emb, dim=1)
        return logits, emb_norm


def build_model(num_classes: int, cfg) -> GlyphNet:
    """根据 Config 构建模型。"""
    return GlyphNet(
        num_classes=num_classes,
        backbone=cfg.BACKBONE,
        pretrained=cfg.PRETRAINED,
        in_chans=cfg.IN_CHANS,
        embed_dim=cfg.EMBED_DIM,
        dropout=cfg.DROPOUT,
        arcface_s=cfg.ARCFACE_S,
        arcface_m=cfg.ARCFACE_M,
        easy_margin=cfg.EASY_MARGIN,
    )


def split_param_groups(model: GlyphNet, base_lr: float, backbone_lr_scale: float,
                       weight_decay: float):
    """主干用小 lr 微调，neck + arcface head 用大 lr 从头学。"""
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.neck.parameters()) + list(model.head.parameters())

    return [
        {"params": backbone_params, "lr": base_lr * backbone_lr_scale,
         "weight_decay": weight_decay},
        {"params": head_params, "lr": base_lr,
         "weight_decay": weight_decay},
    ]
