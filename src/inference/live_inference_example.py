from __future__ import annotations
import os, glob, time, argparse
import torch
import cv2
from src.models.vit_heads import MultiTaskModel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_glob", required=True, help="e.g., data/images/**/*.jpg")
    ap.add_argument("--weights", required=True, help="path to a multitask .pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = MultiTaskModel("vit_base_patch16_224", expr_classes=4, attn_classes=5, pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=args.device))
    model.to(args.device).eval()

    for img_path in sorted(glob.glob(args.images_glob, recursive=True))[:200]:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        ten = torch.from_numpy(img).permute(2,0,1).float()/255.0
        ten = (ten - 0.5)/0.5
        ten = ten.unsqueeze(0).to(args.device)

        with torch.no_grad():
            out = model(ten)
            expr = torch.argmax(out["expr_logits"], dim=1).item()
            attn = torch.argmax(out["attn_logits"], dim=1).item()
        print(f"{os.path.basename(img_path)} -> expr:{expr} attn:{attn}")
        time.sleep(0.2)

if __name__ == "__main__":
    main()
