from __future__ import annotations
import os, argparse, yaml, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from src.datasets.frames_dataset import FramesDataset
from src.models.vit_heads import ViTBackbone, ExpressionHead
from src.utils.metrics import macro_f1
from src.utils.data import make_class_weights_from_csv

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to dataset CSV")
    p.add_argument("--img_root", default=".", help="Root to prepend to image_path if relative")
    p.add_argument("--config", required=True, help="YAML config")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg.get("seed", 42))

    expr_classes = cfg["labels"]["expr_classes"]
    expr_map = {name: i for i, name in enumerate(expr_classes)}

    train_ds = FramesDataset(args.csv, "train", img_root=args.img_root, img_size=cfg["img_size"],
                             label_maps={"expr_label": expr_map}, use_expr=True, use_attn=False, augment=True)
    val_ds   = FramesDataset(args.csv, "val",   img_root=args.img_root, img_size=cfg["img_size"],
                             label_maps={"expr_label": expr_map}, use_expr=True, use_attn=False, augment=False)

    class_weights = make_class_weights_from_csv(args.csv, "expr_label", class_names_in_order=expr_classes, split="train").to(args.device)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=True)

    backbone = ViTBackbone(cfg["model"]["backbone"], cfg["model"]["pretrained"], cfg["model"]["drop_path_rate"])
    head = ExpressionHead(backbone.feat_dim, len(expr_classes))

    class Net(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        def forward(self, x):
            feats = self.backbone(x)
            return self.head(feats)

    net = Net(backbone, head).to(args.device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = create_optimizer_v2(net, opt="adamw", lr=cfg["opt"]["lr"], weight_decay=cfg["opt"]["weight_decay"])
    scheduler, _ = create_scheduler_v2(optimizer, num_epochs=cfg["max_epochs"])

    os.makedirs(cfg["output_dir"], exist_ok=True)
    best_f1, best_path = -1.0, None

    for epoch in range(cfg["max_epochs"]):
        net.train()
        for batch in train_loader:
            x = batch["image"].to(args.device)
            y = batch["expr_label"].to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step(epoch)

        net.eval()
        ys, ps = [], []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(args.device)
                y = batch["expr_label"].cpu().numpy().tolist()
                logits = net(x).cpu()
                pred = torch.argmax(logits, dim=1).numpy().tolist()
                ys.extend(y); ps.extend(pred)
        f1 = macro_f1(ys, ps)
        print(f"Epoch {epoch+1}/{cfg['max_epochs']} - val macro-F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_path = os.path.join(cfg["output_dir"], "best_expr.pt")
            torch.save(net.state_dict(), best_path)
            print(f"  Saved: {best_path}")

    print(f"Best macro-F1: {best_f1:.4f} at {best_path}")

if __name__ == "__main__":
    main()
