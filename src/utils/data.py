from __future__ import annotations
import torch
from torch.utils.data.sampler import WeightedRandomSampler
import pandas as pd
import numpy as np
from typing import List, Optional

def make_class_weights_from_csv(
    csv_path: str,
    label_column: str,
    class_names_in_order: Optional[List[str]] = None,
    split: str = "train"
) -> torch.Tensor:
    df = pd.read_csv(csv_path)
    df = df[df["split"] == split]
    if class_names_in_order is not None:
        counts = [(df[label_column] == name).sum() for name in class_names_in_order]
    else:
        vc = df[label_column].value_counts().sort_index()
        counts = vc.values.tolist()
    class_counts = np.asarray(counts, dtype=np.float32)
    weights = 1.0 / np.maximum(class_counts, 1.0)
    weights = weights * (len(class_counts) / weights.sum())
    return torch.tensor(weights, dtype=torch.float32)

def make_sampler_from_labels(labels: torch.Tensor, num_classes: int) -> WeightedRandomSampler:
    class_count = torch.bincount(labels, minlength=num_classes).float()
    class_weight = 1.0 / torch.clamp(class_count, min=1.0)
    sample_weights = class_weight[labels]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(labels), replacement=True)
