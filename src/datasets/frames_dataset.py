from __future__ import annotations
import os
from typing import Any, Dict, Optional
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class FramesDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        split: str,
        img_root: str = ".",
        img_size: int = 224,
        label_maps: Optional[Dict[str, Dict[str, int]]] = None,
        use_expr: bool = True,
        use_attn: bool = False,
        use_yaw_pitch: bool = False,
        augment: bool = True
    ) -> None:
        super().__init__()
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.img_root = img_root
        self.use_expr = use_expr
        self.use_attn = use_attn
        self.use_yaw_pitch = use_yaw_pitch
        self.label_maps = label_maps or {}

        aug = [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
        ]
        if augment and split == "train":
            aug = [
                transforms.Resize((img_size, img_size)),
                transforms.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
            ]
        self.tf = transforms.Compose(aug)

    def __len__(self) -> int:
        return len(self.df)

    def _read_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.img_root, img_path)
        img = self._read_image(img_path)
        img = self.tf(img)

        out: Dict[str, Any] = {"image": img}
        if "subject_id" in row:
            out["subject_id"] = str(row["subject_id"])

        if self.use_expr and "expr_label" in row:
            expr = row["expr_label"]
            if isinstance(expr, str) and "expr_label" in self.label_maps:
                expr = self.label_maps["expr_label"].get(expr, -1)
            out["expr_label"] = int(expr)

        if self.use_attn and "attn_label" in row:
            attn = row["attn_label"]
            if isinstance(attn, str) and "attn_label" in self.label_maps:
                attn = self.label_maps["attn_label"].get(attn, -1)
            out["attn_label"] = int(attn)

        if self.use_yaw_pitch and "yaw" in row and "pitch" in row:
            yaw = float(row["yaw"]) if not pd.isna(row["yaw"]) else 0.0
            pitch = float(row["pitch"]) if not pd.isna(row["pitch"]) else 0.0
            out["yaw_pitch"] = np.array([yaw, pitch], dtype=np.float32)

        return out
