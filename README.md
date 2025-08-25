# interview-vits-scaffold

Vision Transformer (ViT) scaffold for **facial expression** and **attention/gaze** mini-projects that you can later combine into a multitask model for a Zoom-style mock interview bot.

## Features
- Clean **dataset CSV** format with person-disjoint splits.
- Ready-to-train **expression**, **attention**, and **multitask** scripts.
- **timm** ViT backbone, AdamW + cosine scheduler, class-balanced sampling.
- Macro-F1, confusion matrix, and simple temperature calibration utilities.
- Frame extraction helper and yaw/pitch → attention bucketizer.

---

## Quickstart

```bash
conda create -n interview-vits python=3.10 -y
conda activate interview-vits
pip install -r requirements.txt

python scripts/extract_frames.py --input_dir videos/ --output_dir data/images --fps 2
python scripts/make_csv_template.py --images_dir data/images --out_csv data/dataset.csv
python scripts/yawpitch_to_attn.py --csv data/dataset.csv --overwrite

python src/training/train_expressions.py --csv data/dataset.csv --img_root . --config configs/expr_base.yaml
python src/training/train_attention.py   --csv data/dataset.csv --img_root . --config configs/attn_base.yaml
python src/training/train_multitask.py   --csv data/dataset.csv --img_root . --config configs/multitask.yaml
```

### CSV Format
Required: `image_path, subject_id, split`. Optional: `expr_label, attn_label, yaw, pitch`.

---
