from __future__ import annotations
import os, argparse, glob
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--subject_id", default="subject_001")
    args = ap.parse_args()

    rows = []
    for img in glob.glob(os.path.join(args.images_dir, "**", "*.jpg"), recursive=True):
        rows.append({
            "image_path": os.path.relpath(img),
            "subject_id": args.subject_id,
            "split": args.split,
            "expr_label": "",
            "attn_label": "",
            "yaw": "",
            "pitch": ""
        })
    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote template CSV with {len(df)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()
