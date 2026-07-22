#!/usr/bin/env python3
"""Draw Ground Truth lane annotations on TuSimple validation images."""

import os, sys, cv2, json, numpy as np

TEST_JSON = 'data/tusimple/test_label.json'
IMG_ROOT = 'data/tusimple'
OUTPUT_DIR = 'gt_labels'
NUM_VIS = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = [
    (0, 255, 0),      # green
    (0, 255, 255),    # yellow
    (0, 165, 255),    # orange
    (255, 0, 255),    # magenta
    (255, 255, 0),    # cyan
    (255, 165, 0),    # blue-orange
    (128, 255, 0),    # lime
    (180, 50, 180),   # purple
]

VIS_W, VIS_H = 800, 320
ORI_W, ORI_H = 1280, 720

# Load test data
with open(TEST_JSON, 'r') as f:
    test_data = [json.loads(l) for l in f.readlines()]
print(f'Total test images: {len(test_data)}')

# Select diverse images (skip tunnel frames to get scene variety)
# TuSimple test has 83 sequential frames - pick every 10th for diversity
selected = []
for i in range(0, len(test_data), 10):
    item = test_data[i]
    img_path = os.path.join(IMG_ROOT, item['raw_file'])
    if os.path.exists(img_path):
        gt_n = sum(1 for l in item['lanes'] if any(x >= 0 for x in l))
        selected.append((item, gt_n))
        if len(selected) >= NUM_VIS:
            break

print(f'\nDrawing GT labels on {len(selected)} diverse validation images:')
for i, (item, gt_n) in enumerate(selected):
    print(f'  {i+1}. GT={gt_n} lanes  {item["raw_file"]}')

# Draw each image
for i, (item, gt_n) in enumerate(selected):
    img_path = os.path.join(IMG_ROOT, item['raw_file'])
    img = cv2.imread(img_path)
    if img is None:
        continue

    vis = cv2.resize(img, (VIS_W, VIS_H))

    # Draw GT lanes (solid colored lines)
    for lidx, lane in enumerate(item['lanes']):
        color = COLORS[lidx % len(COLORS)]
        pts = []
        for x, y in zip(lane, item['h_samples']):
            if x < 0:
                continue
            px = int(x * VIS_W / ORI_W)
            py = int(y * VIS_H / ORI_H)
            pts.append((px, py))
        if len(pts) >= 2:
            # Draw thick solid line
            for j in range(len(pts) - 1):
                cv2.line(vis, pts[j], pts[j+1], color, 4, cv2.LINE_AA)
            # Draw keypoints as small circles
            for j, pt in enumerate(pts):
                if j % 5 == 0:  # every 5th point
                    cv2.circle(vis, pt, 3, color, -1)

    # Title bar
    cv2.rectangle(vis, (0, 0), (VIS_W, 30), (20, 20, 40), -1)
    fname = os.path.basename(item['raw_file'])
    cv2.putText(vis, f'GT Labels: {gt_n} lanes  |  {fname}',
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    out_path = os.path.join(OUTPUT_DIR, f'gt_{i+1:02d}.png')
    cv2.imwrite(out_path, vis)

# Summary grid 2x4
print('Creating summary grid...')
grid_rows, grid_cols = 2, 4
grid = np.zeros((VIS_H * grid_rows, VIS_W * grid_cols, 3), dtype=np.uint8)

for i, (item, gt_n) in enumerate(selected):
    img_path = os.path.join(IMG_ROOT, item['raw_file'])
    img = cv2.imread(img_path)
    vis = cv2.resize(img, (VIS_W, VIS_H))
    for lidx, lane in enumerate(item['lanes']):
        color = COLORS[lidx % len(COLORS)]
        pts = []
        for x, y in zip(lane, item['h_samples']):
            if x < 0: continue
            pts.append((int(x * VIS_W / ORI_W), int(y * VIS_H / ORI_H)))
        if len(pts) >= 2:
            for j in range(len(pts) - 1):
                cv2.line(vis, pts[j], pts[j+1], color, 4, cv2.LINE_AA)

    row, col = i // grid_cols, i % grid_cols
    grid[row*VIS_H:(row+1)*VIS_H, col*VIS_W:(col+1)*VIS_W] = vis

# Add title overlay
cv2.rectangle(grid, (0, 0), (VIS_W * grid_cols, 36), (20, 20, 40), -1)
cv2.putText(grid, 'TuSimple Validation Set  |  Ground Truth Lane Annotations  |  8 Diverse Scenes',
            (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

grid_path = os.path.join(OUTPUT_DIR, 'gt_labels_summary.png')
cv2.imwrite(grid_path, grid)
print(f'Saved: {grid_path}')
print('Done!')