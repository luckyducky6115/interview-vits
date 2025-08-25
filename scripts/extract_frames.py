from __future__ import annotations
import os, argparse, glob
import cv2

def extract(video_path: str, out_dir: str, fps: float = 2.0):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Cannot open {video_path}")
        return 0
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    interval = int(max(in_fps / fps, 1))
    i, saved = 0, 0
    base = os.path.splitext(os.path.basename(video_path))[0]
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % interval == 0:
            out_path = os.path.join(out_dir, f"{base}_{i:06d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
        i += 1
    cap.release()
    return saved

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    args = ap.parse_args()

    videos = glob.glob(os.path.join(args.input_dir, "**", "*.mp4"), recursive=True) +              glob.glob(os.path.join(args.input_dir, "**", "*.mov"), recursive=True) +              glob.glob(os.path.join(args.input_dir, "**", "*.mkv"), recursive=True)
    total = 0
    for v in videos:
        rel = os.path.relpath(v, args.input_dir)
        out_dir = os.path.join(args.output_dir, os.path.dirname(rel))
        os.makedirs(out_dir, exist_ok=True)
        saved = extract(v, out_dir, args.fps)
        print(f"{v} -> {saved} frames")
        total += saved
    print(f"Total frames: {total}")

if __name__ == "__main__":
    main()
