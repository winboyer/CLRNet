"""Visualize 5 training and 5 validation samples with lane labels overlaid."""
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

DATA_ROOT = Path("./data/tusimple")
OUT_DIR = Path("./work_dirs/clr/r18_tusimple/vis_labels")
OUT_DIR.mkdir(parents=True, exist_ok=True)

H, W = 720, 1280
LANE_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0)]


def load_records(json_path: Path) -> list:
    records = []
    with json_path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def draw_lanes(img: np.ndarray, lanes: list, h_samples: list) -> np.ndarray:
    out = img.copy()
    for li, lane_xs in enumerate(lanes):
        color = LANE_COLORS[li % len(LANE_COLORS)]
        pts = [(x, y) for x, y in zip(lane_xs, h_samples) if x >= 0]
        if len(pts) < 2:
            continue
        for j, (x, y) in enumerate(pts):
            cv2.circle(out, (x, y), 4, color, -1)
            cv2.circle(out, (x, y), 5, (255, 255, 255), 1)
            if j > 0:
                cv2.line(out, pts[j - 1], pts[j], color, 2)
    return out


def visualize_records(records: list, split_name: str, n: int = 5):
    indices = random.sample(range(len(records)), min(n, len(records)))
    for idx in indices:
        rec = records[idx]
        img_path = DATA_ROOT / rec["raw_file"]
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Missing image: {img_path}")
            continue
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        lanes = rec["lanes"]
        h_samples = rec["h_samples"]
        overlaid = draw_lanes(img, lanes, h_samples)

        fname = Path(rec["raw_file"]).name
        out_fp = OUT_DIR / f"{split_name}_{idx:03d}_{fname}"
        cv2.imwrite(str(out_fp), overlaid)
        print(f"[OK] {out_fp}")

        # Also draw seg_label if it exists
        seg_path = str(rec["raw_file"]).replace("clips", "seg_label")[:-3] + "png"
        seg_full = DATA_ROOT / seg_path
        if seg_full.exists():
            seg = cv2.imread(str(seg_full), cv2.IMREAD_UNCHANGED)
            if seg is not None:
                # seg saved as 3-channel with same value per pixel; take one channel
                if seg.ndim == 3:
                    seg = seg[:, :, 0]
                # Colorize the seg mask for visualization
                seg_overlay = np.zeros_like(img)
                lane_colors_bgr = [(255, 0, 0), (0, 0, 255), (0, 255, 0)]
                for ci, c in enumerate(lane_colors_bgr):
                    seg_overlay[seg == ci + 1] = c
                blended = cv2.addWeighted(img, 0.5, seg_overlay, 0.5, 0)
                seg_fp = OUT_DIR / f"{split_name}_{idx:03d}_{Path(rec['raw_file']).stem}_seg.jpg"
                cv2.imwrite(str(seg_fp), blended)
                print(f"[OK] {seg_fp}")


def main():
    random.seed(42)

    # Train: label_data_0313.json + label_data_0601.json
    train_records = []
    for fname in ["label_data_0313.json", "label_data_0601.json"]:
        fp = DATA_ROOT / fname
        if fp.exists():
            train_records.extend(load_records(fp))
    print(f"Loaded {len(train_records)} train records")

    # Val: test_label.json
    val_records = load_records(DATA_ROOT / "test_label.json")
    print(f"Loaded {len(val_records)} val records")

    print("\n=== Training samples ===")
    visualize_records(train_records, "train")

    print("\n=== Validation samples ===")
    visualize_records(val_records, "val")

    print(f"\n[DONE] All visualizations saved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
