from __future__ import annotations
import argparse, pandas as pd

YAW_LEFT = -15.0
YAW_RIGHT = 15.0
PITCH_DOWN = -12.0

def to_bucket(yaw: float, pitch: float) -> str:
    if pitch < PITCH_DOWN:
        return "down"
    if yaw <= YAW_LEFT:
        return "left"
    if yaw >= YAW_RIGHT:
        return "right"
    return "onscreen"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "yaw" not in df.columns or "pitch" not in df.columns:
        raise ValueError("CSV must contain yaw and pitch columns")
    labels = []
    for _, row in df.iterrows():
        yaw = float(row["yaw"]) if row["yaw"] == row["yaw"] else 0.0
        pitch = float(row["pitch"]) if row["pitch"] == row["pitch"] else 0.0
        labels.append(to_bucket(yaw, pitch))
    if "attn_label" not in df.columns or args.overwrite:
        df["attn_label"] = labels
    else:
        df.loc[df["attn_label"].isna() | (df["attn_label"]==""), "attn_label"] = labels
    df.to_csv(args.csv, index=False)
    print("Updated attention labels based on yaw/pitch.")

if __name__ == "__main__":
    main()
