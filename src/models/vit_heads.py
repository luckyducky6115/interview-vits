from __future__ import annotations
import timm
import torch
import torch.nn as nn

class ViTBackbone(nn.Module):
    def __init__(self, backbone: str = "vit_base_patch16_224", pretrained: bool = True, drop_path_rate: float = 0.1):
        super().__init__()
        self.model = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate
        )
        self.feat_dim = self.model.num_features

    def forward(self, x):
        return self.model(x)

class ExpressionHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
    def forward(self, feats):
        return self.fc(feats)

class AttentionHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, regress_yaw_pitch: bool = False):
        super().__init__()
        self.cls = nn.Linear(in_dim, num_classes)
        self.regress = regress_yaw_pitch
        if regress_yaw_pitch:
            self.reg = nn.Linear(in_dim, 2)
    def forward(self, feats):
        out = {"attn_logits": self.cls(feats)}
        if self.regress:
            out["yaw_pitch"] = self.reg(feats)
        return out

class MultiTaskModel(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        expr_classes: int,
        attn_classes: int,
        pretrained: bool = True,
        drop_path_rate: float = 0.1,
        regress_yaw_pitch: bool = True
    ):
        super().__init__()
        self.backbone = ViTBackbone(backbone_name, pretrained, drop_path_rate)
        in_dim = self.backbone.feat_dim
        self.expr_head = ExpressionHead(in_dim, expr_classes)
        self.attn_head = AttentionHead(in_dim, attn_classes, regress_yaw_pitch)

    def forward(self, x):
        feats = self.backbone(x)
        expr_logits = self.expr_head(feats)
        attn_out = self.attn_head(feats)
        return {"expr_logits": expr_logits, **attn_out}
