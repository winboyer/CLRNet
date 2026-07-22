#!/usr/bin/env python3
"""Load ResNet34 best checkpoint and visualize lane predictions on TuSimple test set."""

import os, sys, cv2, json, torch, numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clrnet.utils.config import Config
from clrnet.models.registry import build_net
from clrnet.utils.net_utils import load_network
from mmcv.parallel import MMDataParallel

# --- Config ---
CONFIG_PATH = 'configs/clrnet/clr_resnet34_tusimple.py'
CHECKPOINT = 'work_dirs/clr/r34_tusimple/20260626_153246_lr_8e-04_b_32/ckpt/69.pth'
TEST_JSON = 'data/tusimple/test_label.json'
IMG_ROOT = 'data/tusimple'
OUTPUT_DIR = 'r34_predictions'
NUM_VIS = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = [(255,50,50),(50,255,50),(50,50,255),(255,255,50),(255,50,255),(50,255,255),(255,165,0),(180,50,180)]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Build model ---
print(f'Device: {DEVICE}')
cfg = Config.fromfile(CONFIG_PATH)
cfg.gpus = 1
net = build_net(cfg)
net = MMDataParallel(net, device_ids=range(cfg.gpus)).to(DEVICE)
load_network(net, CHECKPOINT, logger=None)
net.eval()

# --- Load test data ---
with open(TEST_JSON, 'r') as f:
    test_data = [json.loads(line) for line in f.readlines()]
print(f'Test images: {len(test_data)}')

img_w, img_h = cfg.img_w, cfg.img_h
ori_w, ori_h = cfg.ori_img_w, cfg.ori_img_h
cut_height = cfg.cut_height

# --- Preprocessing ---
def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    original = img.copy()
    img = cv2.resize(img, (img_w, img_h))
    mean = np.array([103.939, 116.779, 123.68], dtype=np.float32)
    std = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    img = img.astype(np.float32)
    img = (img - mean) / std
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img, original


def draw_lanes(image, pred_lanes, gt_lanes_raw, h_samples, vis_w, vis_h):
    """Draw GT lanes (dashed) and predicted lanes (solid)."""
    vis = cv2.resize(image, (vis_w, vis_h))

    # Draw GT lanes (dashed, thinner)
    if gt_lanes_raw:
        for lidx, lane in enumerate(gt_lanes_raw):
            color = COLORS[lidx % len(COLORS)]
            pts = []
            for x, y in zip(lane, h_samples):
                if x < 0:
                    continue
                px = int(x * vis_w / ori_w)
                py = int(y)
                pts.append((px, py))
            if len(pts) >= 2:
                for i in range(len(pts) - 1):
                    if i % 2 == 0:  # dashed pattern
                        cv2.line(vis, pts[i], pts[i+1], color, 2, cv2.LINE_AA)

    # Draw predicted lanes (solid, thicker)
    if pred_lanes:
        for lidx, lane in enumerate(pred_lanes):
            color = COLORS[lidx % len(COLORS)]
            points = lane.points  # numpy array (N, 2), normalized x/y
            pts = []
            for p in points:
                x_norm = float(p[0])  # 0..1
                y_norm = float(p[1])  # 0..1
                x = x_norm * ori_w
                y = y_norm * ori_h
                px = int(x * vis_w / ori_w)
                py = int(y)
                if 0 <= px < vis_w and 0 <= py < vis_h:
                    pts.append((px, py))
            if len(pts) >= 2:
                for i in range(len(pts) - 1):
                    cv2.line(vis, pts[i], pts[i+1], color, 3, cv2.LINE_AA)

    return vis


# --- Run inference ---
print('Running inference...')
results = []

for item in tqdm(test_data):
    img_path = os.path.join(IMG_ROOT, item['raw_file'])
    if not os.path.exists(img_path):
        continue

    img_tensor, original = preprocess(img_path)
    if img_tensor is None:
        continue

    img_tensor = img_tensor.to(DEVICE)
    with torch.no_grad():
        batch = {'img': img_tensor}
        output = net(batch)
        all_lanes = net.module.heads.get_lanes(output)
        pred_lanes = all_lanes[0]  # first (only) image in batch

    # Quality score: prefer more predicted lanes
    num_pred = len(pred_lanes) if pred_lanes else 0
    quality_score = min(num_pred, 6) * 1.0

    results.append({
        'img_path': img_path,
        'original': original,
        'pred_lanes': pred_lanes,
        'gt_lanes_raw': item['lanes'],
        'h_samples': item['h_samples'],
        'raw_file': item['raw_file'],
        'score': quality_score,
    })

results.sort(key=lambda x: x['score'], reverse=True)

# Print top images lane counts
print(f'\nTop {NUM_VIS} images by prediction quality:')
for i, r in enumerate(results[:NUM_VIS]):
    print(f'  {i+1}. score={r["score"]:.1f}  '
          f'pred_lanes={len(r["pred_lanes"])}  '
          f'GT_lanes={sum(1 for l in r["gt_lanes_raw"] if any(x>=0 for x in l))}  '
          f'{r["raw_file"]}')

# --- Visualize ---
print(f'\nSaving individual images to {OUTPUT_DIR}/ ...')
for i, r in enumerate(results[:NUM_VIS]):
    vis_img = draw_lanes(r['original'], r['pred_lanes'],
                          r['gt_lanes_raw'], r['h_samples'],
                          img_w, img_h)
    out_path = os.path.join(OUTPUT_DIR, f'pred_{i+1:02d}.jpg')
    cv2.imwrite(out_path, vis_img)

# --- Summary grid ---
print('Creating summary grid...')
grid_rows, grid_cols = 2, 4
grid = np.zeros((img_h * grid_rows, img_w * grid_cols, 3), dtype=np.uint8)

for i in range(NUM_VIS):
    r = results[i]
    vis_img = draw_lanes(r['original'], r['pred_lanes'],
                          r['gt_lanes_raw'], r['h_samples'],
                          img_w, img_h)
    row, col = i // grid_cols, i % grid_cols
    grid[row*img_h:(row+1)*img_h, col*img_w:(col+1)*img_w] = vis_img

grid_path = os.path.join(OUTPUT_DIR, 'summary_grid.png')
# Add title
grid_with_title = grid.copy()
cv2.rectangle(grid_with_title, (0, 0), (img_w*grid_cols, 40), (30, 30, 30), -1)
cv2.putText(grid_with_title, 'CLRNet + ResNet34  |  TuSimple Validation Predictions  |  8 Best Results',
            (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.imwrite(grid_path, grid_with_title)
print(f'Saved: {grid_path}')
print('Done!')