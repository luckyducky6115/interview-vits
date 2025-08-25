from __future__ import annotations
import os, argparse, yaml, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from src.datasets.frames_dataset import FramesDataset
from src.models.vit_heads import MultiTaskModel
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

    expr_map = {name: i for i, name in enumerate(cfg["labels"]["expr_classes"])}
    attn_map = {name: i for i, name in enumerate(cfg["labels"]["attn_classes"])}

    train_ds = FramesDataset(args.csv, "train", img_root=args.img_root, img_size=cfg["img_size"],
                             label_maps={"expr_label": expr_map, "attn_label": attn_map},
                             use_expr=True, use_attn=True, use_yaw_pitch=True, augment=True)
    val_ds   = FramesDataset(args.csv, "val",   img_root=args.img_root, img_size=cfg["img_size"],
                             label_maps={"expr_label": expr_map, "attn_label": attn_map},
                             use_expr=True, use_attn=True, use_yaw_pitch=True, augment=False)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=True)

    net = MultiTaskModel(
        backbone_name=cfg["model"]["backbone"],
        expr_classes=len(expr_map),
        attn_classes=len(attn_map),
        pretrained=cfg["model"]["pretrained"],
        drop_path_rate=cfg["model"]["drop_path_rate"],
        regress_yaw_pitch=True
    ).to(args.device)

    ce = nn.CrossEntropyLoss()
    l1 = nn.SmoothL1Loss()
    attn_cls_w = cfg["loss"].get("attn_cls_weight", 1.0)
    yaw_pitch_w = cfg["loss"].get("yaw_pitch_weight", 0.2)

    optimizer = create_optimizer_v2(net, opt="adamw", lr=cfg["opt"]["lr"], weight_decay=cfg["opt"]["weight_decay"])
    scheduler, _ = create_scheduler_v2(optimizer, num_epochs=cfg["max_epochs"])

    os.makedirs(cfg["output_dir"], exist_ok=True)
    best_combo, best_path = -1.0, None

    for epoch in range(cfg["max_epochs"]):
        net.train()
        for batch in train_loader:
            x = batch["image"].to(args.device)
            y_expr = batch["expr_label"].to(args.device)
            y_attn = batch["attn_label"].to(args.device)
            y_reg = batch.get("yaw_pitch", None)

            optimizer.zero_grad(set_to_none=True)
            out = net(x)
            loss = ce(out["expr_logits"], y_expr) + attn_cls_w * ce(out["attn_logits"], y_attn)
            if y_reg is not None:
                y_reg = torch.tensor(y_reg).to(args.device)
                loss = loss + yaw_pitch_w * l1(out["yaw_pitch"], y_reg)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step(epoch)

        ys_e, ps_e, ys_a, ps_a = [], [], [], []
        net.eval()
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(args.device)
                y_expr = batch["expr_label"].cpu().numpy().tolist()
                y_attn = batch["attn_label"].cpu().numpy().tolist()
                out = net(x)
                pe = torch.argmax(out["expr_logits"].cpu(), dim=1).numpy().tolist()
                pa = torch.argmax(out["attn_logits"].cpu(), dim=1).numpy().tolist()
                ys_e.extend(y_expr); ps_e.extend(pe)
                ys_a.extend(y_attn); ps_a.extend(pa)
        f1e = macro_f1(ys_e, ps_e)
        f1a = macro_f1(ys_a, ps_a)
        combo = 0.5 * (f1e + f1a)
        print(f"Epoch {epoch+1}/{cfg['max_epochs']} - val F1 expr: {f1e:.4f} | attn: {f1a:.4f} | combo: {combo:.4f}")
        if combo > best_combo:
            best_combo = combo
            best_path = os.path.join(cfg["output_dir"], "best_multitask.pt")
            torch.save(net.state_dict(), best_path)
            print(f"  Saved: {best_path}")

    print(f"Best combo: {best_combo:.4f} at {best_path}")

if __name__ == "__main__":
    main()
