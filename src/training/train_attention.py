from __future__ import annotations
import os, argparse, yaml, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from src.datasets.frames_dataset import FramesDataset
from src.models.vit_heads import ViTBackbone, AttentionHead
from src.utils.metrics import macro_f1

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--img_root", default=".")
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    set_seed(cfg.get("seed", 42))

    attn_classes = cfg["labels"]["attn_classes"]
    attn_map = {name: i for i, name in enumerate(attn_classes)}

    train_ds = FramesDataset(args.csv, "train", img_root=args.img_root, img_size=cfg["img_size"],
                             label_maps={"attn_label": attn_map}, use_expr=False, use_attn=True,
                             use_yaw_pitch=True, augment=True)
    val_ds   = FramesDataset(args.csv, "val",   img_root=args.img_root, img_size=cfg["img_size"],
                             label_maps={"attn_label": attn_map}, use_expr=False, use_attn=True,
                             use_yaw_pitch=True, augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=True)

    backbone = ViTBackbone(cfg["model"]["backbone"], cfg["model"]["pretrained"], cfg["model"]["drop_path_rate"])
    head = AttentionHead(backbone.feat_dim, len(attn_classes), regress_yaw_pitch=True)

    class Net(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        def forward(self, x):
            feats = self.backbone(x)
            return self.head(feats)

    net = Net(backbone, head).to(args.device)

    ce = nn.CrossEntropyLoss()
    l1 = nn.SmoothL1Loss()
    yaw_pitch_w = cfg["loss"].get("yaw_pitch_weight", 0.2)

    optimizer = create_optimizer_v2(net, opt="adamw", lr=cfg["opt"]["lr"], weight_decay=cfg["opt"]["weight_decay"])
    scheduler, _ = create_scheduler_v2(optimizer, num_epochs=cfg["max_epochs"])

    os.makedirs(cfg["output_dir"], exist_ok=True)
    best_f1, best_path = -1.0, None

    for epoch in range(cfg["max_epochs"]):
        net.train()
        for batch in train_loader:
            x = batch["image"].to(args.device)
            y_cls = batch["attn_label"].to(args.device)
            y_reg = batch.get("yaw_pitch", None)
            optimizer.zero_grad(set_to_none=True)
            out = net(x)
            loss = ce(out["attn_logits"], y_cls)
            if y_reg is not None:
                y_reg = torch.tensor(y_reg).to(args.device)
                loss = loss + yaw_pitch_w * l1(out["yaw_pitch"], y_reg)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step(epoch)

        net.eval()
        ys, ps = [], []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(args.device)
                y = batch["attn_label"].cpu().numpy().tolist()
                out = net(x)
                pred = torch.argmax(out["attn_logits"].cpu(), dim=1).numpy().tolist()
                ys.extend(y); ps.extend(pred)
        f1 = macro_f1(ys, ps)
        print(f"Epoch {epoch+1}/{cfg['max_epochs']} - val macro-F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_path = os.path.join(cfg["output_dir"], "best_attn.pt")
            torch.save(net.state_dict(), best_path)
            print(f"  Saved: {best_path}")

    print(f"Best macro-F1: {best_f1:.4f} at {best_path}")

if __name__ == "__main__":
    main()
