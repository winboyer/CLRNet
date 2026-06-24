import json
from pathlib import Path

import cv2
import numpy as np

JSON_PATH = Path('/Users/jinyfeng/Downloads/project-4-at-2026-05-26-02-23-e8c03f33.json')
IMAGE_ROOT = Path('/Users/jinyfeng/Downloads/trajectory_video_data/exit_tunnel_head_01_1')
OUTPUT_ROOT = Path('/Users/jinyfeng/Projects/CLRNet/test_datas/output_project4_draw')
OUTPUT_VIDEO = OUTPUT_ROOT / 'project4_drawn_10fps.mp4'
FPS = 10
TOP_CROP_RATIO = 0.0
SKIP_LAST_FRAMES = 0

COLORS = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
]


def _to_pixel(v: float, size: int) -> int:
    if 0.0 <= v <= 1.0:
        return int(round(v * size))
    if 0.0 <= v <= 100.0:
        return int(round(v / 100.0 * size))
    return int(round(v))


def _extract_frame_name(file_upload: str) -> str:
    # Required by dataset: filename is the part after '-' in file_upload.
    name = Path(file_upload).name
    if '-' in name:
        maybe = name.split('-')[-1]
        if maybe:
            return maybe
    return name


def _interpolate_lane_arrays(
    lanes: list[list[tuple[int, int]]],
    img_h: int,
    img_w: int,
    h_samples: list[int],
) -> list[list[int]]:
    lane_arrays: list[list[int]] = []
    for lane in lanes:
        if len(lane) < 2:
            lane_arrays.append([-2] * len(h_samples))
            continue

        pts = sorted(lane, key=lambda p: p[1])
        ys = np.array([p[1] for p in pts], dtype=np.float32)
        xs = np.array([p[0] for p in pts], dtype=np.float32)

        uniq_y, uniq_idx = np.unique(ys, return_index=True)
        uniq_x = xs[uniq_idx]

        if len(uniq_y) < 2:
            lane_arrays.append([-2] * len(h_samples))
            continue

        y_min = float(np.min(uniq_y))
        y_max = float(np.max(uniq_y))
        one_lane: list[int] = []
        for y in h_samples:
            if y < y_min or y > y_max:
                one_lane.append(-2)
                continue
            x = int(round(float(np.interp(y, uniq_y, uniq_x))))
            if 0 <= x < img_w:
                one_lane.append(x)
            else:
                one_lane.append(-2)
        lane_arrays.append(one_lane)

    return lane_arrays


def draw_lane_points(image: np.ndarray, lanes: list[list[int]], h_samples: list[int]) -> np.ndarray:
    image_h, image_w = image.shape[:2]
    out = image.copy()

    for y in h_samples:
        if y < 0 or y >= image_h:
            continue
        y_int = int(y)
        cv2.line(out, (0, y_int), (image_w - 1, y_int), (80, 80, 80), 1)
        cv2.putText(
            out,
            str(y_int),
            (5, max(12, y_int - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for lane_idx, lane in enumerate(lanes):
        color = COLORS[lane_idx % len(COLORS)]
        valid_points: list[tuple[int, int]] = []

        for x, y in zip(lane, h_samples):
            if x < 0 or y < 0:
                continue
            point = (int(x), int(y))
            valid_points.append(point)
            cv2.circle(out, point, 3, color, -1)

        if len(valid_points) >= 2:
            pts = np.array(valid_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2)

    return out


def draw_lane_mask(
    image: np.ndarray,
    lanes: list[list[int]],
    h_samples: list[int],
    expand_ratio: float = 1.0,
) -> np.ndarray:
    out = image.copy()
    if len(lanes) < 2:
        return out

    # Use the leftmost and rightmost lanes to build a filled rail corridor mask.
    valid_lane_indices = []
    for i, lane in enumerate(lanes):
        valid_pts = [(x, y) for x, y in zip(lane, h_samples) if x >= 0 and y >= 0]
        if len(valid_pts) >= 2:
            valid_lane_indices.append(i)

    if len(valid_lane_indices) < 2:
        return out

    lane_x_at_bottom = []
    for i in valid_lane_indices:
        valid_pts = [(x, y) for x, y in zip(lanes[i], h_samples) if x >= 0 and y >= 0]
        bottom_pt = max(valid_pts, key=lambda p: p[1])
        lane_x_at_bottom.append((i, bottom_pt[0]))

    lane_x_at_bottom.sort(key=lambda t: t[1])
    left_lane = lanes[lane_x_at_bottom[0][0]]
    right_lane = lanes[lane_x_at_bottom[-1][0]]

    corridor_rows: list[tuple[int, int, int]] = []
    for lx, rx, y in zip(left_lane, right_lane, h_samples):
        if y < 0:
            continue
        if lx < 0 or rx < 0:
            continue
        if lx > rx:
            lx, rx = rx, lx
        gap = rx - lx
        expand = int(round(gap * expand_ratio))
        x0 = max(0, int(lx) - expand)
        x1 = min(out.shape[1] - 1, int(rx) + expand)
        corridor_rows.append((int(y), x0, x1))

    if len(corridor_rows) < 2:
        return out

    bottom_y, bottom_x0, bottom_x1 = corridor_rows[-1]
    extension_bottom_y = out.shape[0] - 1
    if extension_bottom_y > bottom_y:
        corridor_rows.append((extension_bottom_y, bottom_x0, bottom_x1))

    left_pts = [(x0, y) for y, x0, _ in corridor_rows]
    right_pts = [(x1, y) for y, _, x1 in corridor_rows]

    mask = np.zeros(out.shape[:2], dtype=np.uint8)
    poly = np.array(left_pts + list(reversed(right_pts)), dtype=np.int32)
    cv2.fillPoly(mask, [poly], 255)

    red_layer = np.zeros_like(out)
    # BGR format: deep red, with less green and blue to make it darker/richer.
    red_layer[:, :] = (110, 110, 255)  
    alpha = 0.30
    out[mask > 0] = cv2.addWeighted(out, 1.0 - alpha, red_layer, alpha, 0)[mask > 0]
    return out


def load_tasks(json_path: Path) -> list[dict]:
    with json_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f'Expected a list in JSON, got: {type(data).__name__}')
    return data


def process_to_video(
    json_path: Path,
    image_root: Path,
    output_root: Path,
    output_video: Path,
    fps: int = 10,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    drawn_dir = output_root / 'drawn_frames'
    drawn_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(json_path)
    
    # 按 ID 升序处理，避免逆序输出。
    print(f'Total tasks/IDs loaded: {len(tasks)}')
    tasks.sort(key=lambda t: t.get('id', 0), reverse=False)
    if SKIP_LAST_FRAMES > 0 and len(tasks) > SKIP_LAST_FRAMES:
        tasks = tasks[:-SKIP_LAST_FRAMES]
    print(f'Tasks used for video after skipping last {SKIP_LAST_FRAMES}: {len(tasks)}')

    drawn_frames: list[np.ndarray] = []
    frame_size = None
    saved_count = 0
    missing_count = 0
    crop_top = None

    for idx, task in enumerate(tasks, start=1):
        file_upload = str(task.get('file_upload') or '')
        if not file_upload:
            continue

        frame_name = _extract_frame_name(file_upload)
        image_path = image_root / frame_name
        if not image_path.exists():
            print(f'Missing image: {image_path}')
            missing_count += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f'Failed to read image: {image_path}')
            missing_count += 1
            continue

        img_h, img_w = image.shape[:2]

        annotations = task.get('annotations') or []
        results = []
        if annotations:
            results = annotations[0].get('result') or []

        raw_lanes: list[list[tuple[int, int]]] = []
        for res in results:
            value = res.get('value') or {}
            vertices = value.get('vertices') or []
            if not vertices:
                continue

            orig_w = int(res.get('original_width', img_w) or img_w)
            orig_h = int(res.get('original_height', img_h) or img_h)
            lane: list[tuple[int, int]] = []
            for p in vertices:
                x = _to_pixel(float(p['x']), orig_w)
                y = _to_pixel(float(p['y']), orig_h)

                # Rescale to current frame size if needed.
                if orig_w != img_w or orig_h != img_h:
                    x = int(round(x * img_w / float(orig_w)))
                    y = int(round(y * img_h / float(orig_h)))

                lane.append((x, y))

            if lane:
                raw_lanes.append(lane)

        if not raw_lanes:
            print(f'No lane annotations for task {idx}: {frame_name}')
            continue

        h_samples = list(range(0, img_h, 10))
        lane_arrays = _interpolate_lane_arrays(raw_lanes, img_h, img_w, h_samples)
        masked = draw_lane_mask(image, lane_arrays, h_samples, expand_ratio=1.0)
        drawn = draw_lane_points(masked, lane_arrays, h_samples)

        if crop_top is None:
            crop_top = max(0, int(round(img_h * TOP_CROP_RATIO)))
        if crop_top > 0:
            drawn = drawn[crop_top:, :, :]

        out_img = drawn_dir / frame_name
        cv2.imwrite(str(out_img), drawn)
        drawn_frames.append(drawn)
        frame_size = (drawn.shape[1], drawn.shape[0])
        saved_count += 1

        if idx % 20 == 0:
            print(f'Processed {idx}/{len(tasks)} tasks...')

    if drawn_frames and frame_size is not None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_video), fourcc, float(fps), frame_size)
        if not writer.isOpened():
            raise RuntimeError(f'Cannot open video writer: {output_video}')

        # The frames are already drawn in descending task-id order based on the earlier sort.
        for frame in drawn_frames:
            writer.write(frame)
        writer.release()

    print(f'Done. Saved {saved_count} drawn frames to: {drawn_dir}')
    print(f'Done. Saved video ({fps} FPS) to: {output_video}')
    if missing_count:
        print(f'Skipped {missing_count} missing/unreadable images.')


if __name__ == '__main__':
    process_to_video(JSON_PATH, IMAGE_ROOT, OUTPUT_ROOT, OUTPUT_VIDEO, fps=FPS)
