#!/usr/bin/env python3
"""
Auto-annotate tunnel trajectory images using CLRNet ResNet34 transfer model.
Outputs LabelStudio-compatible JSON with 2 lane lines (max 30 points each).
Max 300 images per folder, evenly sampled.
"""

import os
import sys
import json
import math
import uuid
from pathlib import Path
from datetime import datetime, timezone

import cv2
import torch
import numpy as np

# Add CLRNet to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clrnet.utils.config import Config
from clrnet.models.registry import build_net
from clrnet.utils.net_utils import load_network
from mmcv.parallel import MMDataParallel


# ============== CONFIGURATION ==============
CONFIG_PATH = 'configs/clrnet/clr_resnet34_tusimple_transfer60_finetune.py'
CHECKPOINT = 'work_dirs/clr/r34_tusimple_transfer60_finetune/20260703_142344_lr_1e-04_b_32/ckpt/39.pth'

DATA_ROOT = Path('/home/jinyfeng/datas/suidao/trajectory_video_data')
OUTPUT_ROOT = DATA_ROOT  # Save JSONs alongside data

FOLDERS = [
    'enter_tunnel_head_01_1',
    'enter_tunnel_head_02_1',
    'enter_tunnel_rear_01_1',
    'enter_tunnel_rear_02_1',
    'exit_tunnel_head_01_1',
    'exit_tunnel_head_02_1',
    'exit_tunnel_head_03_1',
    'exit_tunnel_rear_03_1',
    'exit_tunnel_rear_04_1',
]

MAX_IMAGES_PER_FOLDER = 300
MAX_POINTS_PER_LANE = 30
NUM_LANES = 2  # Only annotate 2 track lines

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# LabelStudio label names
VECTOR_LABELS = ["轨道线"]


def build_model(cfg_path: str, checkpoint: str):
    """Load CLRNet model from config and checkpoint."""
    print(f'Loading config: {cfg_path}')
    cfg = Config.fromfile(cfg_path)
    cfg.gpus = 1

    print(f'Building model on {DEVICE}...')
    net = build_net(cfg)
    net = MMDataParallel(net, device_ids=range(cfg.gpus)).to(DEVICE)

    print(f'Loading checkpoint: {checkpoint}')
    load_network(net, checkpoint, logger=None)
    net.eval()

    return net, cfg


def preprocess_image(img: np.ndarray, cfg) -> torch.Tensor:
    """Preprocess image for CLRNet inference."""
    img = cv2.resize(img, (cfg.img_w, cfg.img_h))
    mean = np.array(cfg.img_norm['mean'], dtype=np.float32)
    std = np.array(cfg.img_norm['std'], dtype=np.float32)
    img = img.astype(np.float32)
    img = (img - mean) / std
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img


def select_best_lanes(lanes, num_lanes: int = NUM_LANES):
    """
    Select the best 2 lanes from predictions.
    Strategy:
    1. Sort by confidence (descending)
    2. Prioritize lanes that span left and right of center
    """
    if not lanes:
        return []

    # Score each lane: confidence * length_penalty
    scored = []
    for lane in lanes:
        points = lane.points
        conf = lane.metadata.get('conf', 0.5)
        # Bonus for longer lanes
        y_span = points[:, 1].max() - points[:, 1].min()
        score = float(conf) * (0.5 + 0.5 * min(y_span / 0.8, 1.0))
        scored.append((score, lane))

    scored.sort(key=lambda x: x[0], reverse=True)

    if len(scored) <= num_lanes:
        return [lane for _, lane in scored]

    # Try to pick lanes that are well-separated (left + right of center)
    selected = []
    # First, pick the highest scoring lane
    selected.append(scored[0][1])

    # For the second, prefer a lane on the opposite side of center
    first_mean_x = float(scored[0][1].points[:, 0].mean())
    center = 0.5

    best_second = None
    best_second_score = -1
    for score, lane in scored[1:]:
        lane_mean_x = float(lane.points[:, 0].mean())
        # Reward being on the opposite side of center from first lane
        side_bonus = 1.0
        if (first_mean_x < center and lane_mean_x > center) or \
           (first_mean_x > center and lane_mean_x < center):
            side_bonus = 2.0
        combined = score * side_bonus
        if combined > best_second_score:
            best_second_score = combined
            best_second = lane

    if best_second is not None:
        selected.append(best_second)

    return selected[:num_lanes]


def lane_to_sampled_points(lane, orig_w: int, orig_h: int, max_points: int = MAX_POINTS_PER_LANE):
    """
    Convert Lane object to list of (x_percent, y_percent) vertices.
    Coordinates are in LabelStudio percentage format (0-100).
    """
    points = lane.points  # numpy (N, 2), normalized x (0..1), normalized y (0..1)

    if len(points) <= 1:
        return []

    # Sort by y (ascending, top to bottom in image coordinates)
    sort_idx = np.argsort(points[:, 1])
    points = points[sort_idx]

    # Subsample to max_points, preserving endpoints
    n = len(points)
    if n <= max_points:
        sampled = points
    else:
        # Keep first and last, evenly sample the rest
        indices = np.linspace(0, n - 1, max_points, dtype=int)
        sampled = points[indices]

    # Convert normalized (0..1) to percentage (0..100)
    vertices = []
    for i, (xn, yn) in enumerate(sampled):
        v = {
            "x": round(float(xn) * 100.0, 10),
            "y": round(float(yn) * 100.0, 10),
            "id": str(uuid.uuid4())[:22].replace('-', '') + str(uuid.uuid4())[:6],
            "isBezier": False,
        }
        if i > 0:
            v["prevPointId"] = vertices[i - 1]["id"]
        vertices.append(v)

    return vertices


def build_labelstudio_task(
    frame_name: str,
    frame_idx: int,
    orig_w: int,
    orig_h: int,
    selected_lanes,
) -> dict:
    """Build a single LabelStudio task entry with annotations."""
    results = []
    for lane in selected_lanes:
        vertices = lane_to_sampled_points(lane, orig_w, orig_h)
        if len(vertices) < 2:
            continue
        results.append({
            "original_width": orig_w,
            "original_height": orig_h,
            "image_rotation": 0,
            "value": {
                "vertices": vertices,
                "closed": False,
                "vectorlabels": VECTOR_LABELS,
            },
            "id": str(uuid.uuid4())[:10],
            "from_name": "lane",
            "to_name": "image",
            "type": "vectorlabels",
            "origin": "manual",
        })

    now = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')

    task = {
        "id": frame_idx + 1,
        "annotations": [
            {
                "id": frame_idx + 1,
                "completed_by": 1,
                "result": results,
                "was_cancelled": False,
                "ground_truth": False,
                "created_at": now,
                "updated_at": now,
                "draft_created_at": now,
                "lead_time": 0.0,
                "prediction": {},
                "result_count": len(results),
                "unique_id": str(uuid.uuid4()),
                "import_id": None,
                "last_action": None,
                "bulk_created": False,
                "task": frame_idx + 1,
                "project": 3,
                "updated_by": 1,
                "parent_prediction": None,
                "parent_annotation": None,
                "last_created_by": None,
            }
        ],
        "file_upload": f"auto-{frame_name}",
        "drafts": [],
        "predictions": [],
        "data": {
            "image": f"/data/upload/3/auto-{frame_name}"
        },
        "meta": {},
        "created_at": now,
        "updated_at": now,
        "allow_skip": True,
        "inner_id": frame_idx + 1,
        "total_annotations": 1,
        "cancelled_annotations": 0,
        "total_predictions": 0,
        "comment_count": 0,
        "unresolved_comment_count": 0,
        "last_comment_updated_at": None,
        "project": 3,
        "updated_by": 1,
        "comment_authors": [],
    }
    return task


def sample_indices(total_frames: int, max_frames: int) -> list:
    """Evenly sample indices from 0..total_frames-1, max max_frames."""
    if total_frames <= max_frames:
        return list(range(total_frames))
    step = (total_frames - 1) / (max_frames - 1)
    return [int(round(i * step)) for i in range(max_frames)]


def process_folder(net, cfg, folder_name: str) -> str:
    """Process one folder: run inference, generate LabelStudio JSON."""
    folder_path = DATA_ROOT / folder_name
    if not folder_path.is_dir():
        print(f'  [SKIP] {folder_name} - not a directory')
        return None

    # Collect and sort images
    images = sorted(folder_path.glob('*.jpg'))
    if not images:
        print(f'  [SKIP] {folder_name} - no jpg images')
        return None

    total = len(images)
    indices = sample_indices(total, MAX_IMAGES_PER_FOLDER)
    print(f'  Total images: {total}, sampling {len(indices)} frames')

    # Get original dimensions from first image
    first_img = cv2.imread(str(images[0]))
    orig_h, orig_w = first_img.shape[:2]

    tasks = []
    for new_idx, orig_idx in enumerate(indices):
        img_path = images[orig_idx]

        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Preprocess and infer
        img_tensor = preprocess_image(img, cfg).to(DEVICE)
        with torch.no_grad():
            batch = {'img': img_tensor}
            output = net(batch)
            all_lanes = net.module.heads.get_lanes(output)
            pred_lanes = all_lanes[0]  # first image in batch

        # Select best 2 lanes
        selected = select_best_lanes(pred_lanes, NUM_LANES)

        # Build LabelStudio task
        task = build_labelstudio_task(
            img_path.name, new_idx, orig_w, orig_h, selected
        )
        tasks.append(task)

        if (new_idx + 1) % 50 == 0:
            print(f'    Progress: {new_idx + 1}/{len(indices)}')

    # Write output JSON
    output_name = f'project-clrnet-r34-{folder_name}_num{len(tasks)}.json'
    output_path = OUTPUT_ROOT / output_name

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tasks, f, ensure_ascii=False, indent=4)

    print(f'  [DONE] Saved {len(tasks)} tasks to {output_path}')
    return str(output_path)


def main():
    print('=' * 60)
    print('CLRNet ResNet34 Auto-Annotation')
    print(f'Model: {CHECKPOINT}')
    print(f'Device: {DEVICE}')
    print(f'Max images/folder: {MAX_IMAGES_PER_FOLDER}')
    print(f'Max points/lane: {MAX_POINTS_PER_LANE}')
    print(f'Num lanes: {NUM_LANES}')
    print('=' * 60)

    # Build model
    net, cfg = build_model(CONFIG_PATH, CHECKPOINT)

    print(f'\nProcessing {len(FOLDERS)} folders...\n')

    for folder_name in FOLDERS:
        print(f'[{folder_name}]')
        process_folder(net, cfg, folder_name)
        print()

    print('=' * 60)
    print('All folders processed!')
    print('=' * 60)


if __name__ == '__main__':
    main()
