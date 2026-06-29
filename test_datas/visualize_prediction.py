"""
CLRNet 模型预测结果可视化

将预处理后的 TuSimple 格式标签数据作为"模型预测结果"绘制在图像上。
使用三次样条拟合生成平滑曲线连接 h_samples 离散采样点。
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# ---------- 预处理参数 ----------
H, W = 720, 1280
H_SAMPLES = list(range(0, 720, 10))  # 72 h_samples
CUT_HEIGHT = 80                      # 模型输入裁切线

COLORS = [
    (0, 0, 255),      # 红
    (0, 255, 0),      # 绿
    (255, 0, 0),      # 蓝
    (0, 255, 255),    # 黄
    (255, 0, 255),    # 紫
    (255, 255, 0),    # 青
]


def _to_pixel(v: float, size: int) -> int:
    if 0.0 <= v <= 1.0:
        return int(round(v * size))
    if 0.0 <= v <= 100.0:
        return int(round(v / 100.0 * size))
    return int(round(v))


def _extract_frame_name(file_upload: str) -> str:
    if not file_upload:
        raise ValueError("Empty file_upload in task")
    if "-" in file_upload:
        return file_upload.split("-", 1)[1]
    return file_upload


def _lane_to_tusimple_xs(
    points_dst: List[Tuple[int, int]],
    h_samples: List[int],
    width: int,
) -> List[int]:
    if len(points_dst) < 2:
        return [-2 for _ in h_samples]

    points_dst = sorted(points_dst, key=lambda p: p[1])
    ys = np.array([p[1] for p in points_dst], dtype=np.float32)
    xs = np.array([p[0] for p in points_dst], dtype=np.float32)

    uniq_y, uniq_idx = np.unique(ys, return_index=True)
    uniq_x = xs[uniq_idx]
    if uniq_y.shape[0] < 2:
        return [-2 for _ in h_samples]

    y_min = float(np.min(uniq_y))
    y_max = float(np.max(uniq_y))
    out = []
    for y in h_samples:
        if y < y_min or y > y_max:
            out.append(-2)
            continue
        x = int(round(float(np.interp(y, uniq_y, uniq_x))))
        out.append(x if 0 <= x < width else -2)
    return out


def process_labelstudio_task(
    task: Dict, img_h: int, img_w: int,
) -> List[List[int]]:
    """预处理 Label Studio 标注 → TuSimple 格式"""
    anns = task.get("annotations", [])
    if not anns:
        return []

    results = anns[0].get("result", [])
    lanes: List[List[int]] = []

    for res in results:
        value = res.get("value", {})
        vertices = value.get("vertices", [])
        if len(vertices) < 2:
            continue

        src_w = int(res.get("original_width", 0) or 0)
        src_h = int(res.get("original_height", 0) or 0)
        if src_w <= 0 or src_h <= 0:
            continue

        sx = W / float(src_w)
        sy = H / float(src_h)
        points_dst = []
        for p in vertices:
            x_src = _to_pixel(float(p["x"]), src_w)
            y_src = _to_pixel(float(p["y"]), src_h)
            points_dst.append((int(round(x_src * sx)), int(round(y_src * sy))))

        lane_xs = _lane_to_tusimple_xs(points_dst, H_SAMPLES, W)
        lanes.append(lane_xs)

    return lanes


# ---------- 平滑曲线 ----------


def _dense_interp_curve(
    xs: np.ndarray,
    ys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在 y 方向高密度线性插值（1px 间距），保证曲线经过所有采样点。
    车道线接近垂直方向，y 作自变量，x 作因变量插值正确且平滑。
    """
    if len(xs) < 2:
        return np.array([]), np.array([])

    sort_idx = np.argsort(ys)
    xs_sorted = xs[sort_idx].astype(np.float64)
    ys_sorted = ys[sort_idx].astype(np.float64)

    y_min, y_max = ys_sorted[0], ys_sorted[-1]
    dense_ys = np.arange(int(np.floor(y_min)), int(np.ceil(y_max)) + 1, dtype=np.float64)
    dense_xs = np.interp(dense_ys, ys_sorted, xs_sorted)

    dense_xs = np.clip(dense_xs, 0, W - 1)
    return dense_xs, dense_ys


def draw_prediction(
    image: np.ndarray,
    lanes: List[List[int]],
    h_samples: List[int],
) -> np.ndarray:
    """绘制预测结果：平滑样条曲线 + 离散采样圆点 + cut_height 线"""
    out = image.copy()

    for lane_idx, lane in enumerate(lanes):
        color = COLORS[lane_idx % len(COLORS)]

        # 提取有效 (x, y) 点
        xs_vals, ys_vals = [], []
        for x, y in zip(lane, h_samples):
            if x >= 0:
                xs_vals.append(x)
                ys_vals.append(y)

        if len(xs_vals) < 2:
            continue

        xs_arr = np.array(xs_vals, dtype=np.float64)
        ys_arr = np.array(ys_vals, dtype=np.float64)

        # 平滑曲线（样条插值，经过每个点）
        sx, sy = _dense_interp_curve(xs_arr, ys_arr)
        if len(sx) >= 2:
            pts = np.column_stack([sx, sy]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=3)

        # 离散采样点
        for x, y in zip(xs_vals, ys_vals):
            cv2.circle(out, (int(x), int(y)), 4, color, -1)
            cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    # cut_height 红线
    cv2.line(out, (0, CUT_HEIGHT), (W, CUT_HEIGHT), (0, 0, 255), 2)
    cv2.putText(out, f"cut_height={CUT_HEIGHT}", (6, CUT_HEIGHT - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    return out


# ---------- 主流程 ----------


def main():
    parser = argparse.ArgumentParser(description="可视化 CLRNet 模型预测结果")
    parser.add_argument(
        "--json-path",
        type=Path,
        default=Path(
            "/Users/jinyfeng/Downloads/trajectory_video_data/"
            "project-4-exit_tunnel_head_01_1_num101.json"
        ),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("/Users/jinyfeng/Downloads/trajectory_video_data/exit_tunnel_head_01_1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/jinyfeng/Projects/CLRNet/test_datas/output_prediction_sim"),
    )
    parser.add_argument("--num-samples", type=int, default=5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    tasks.sort(key=lambda t: t.get("id", 0))

    print(f"Tasks: {len(tasks)}, h_samples: {H_SAMPLES[0]}~{H_SAMPLES[-1]} (step=10), cut_height={CUT_HEIGHT}\n")

    processed = 0
    for task in tasks:
        if processed >= args.num_samples:
            break

        file_upload = str(task.get("file_upload", ""))
        if not file_upload:
            continue
        frame_name = _extract_frame_name(file_upload)
        image_path = args.image_root / frame_name
        if not image_path.exists():
            continue

        img = cv2.imread(str(image_path))
        if img is None:
            continue

        resized = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        gt_lanes = process_labelstudio_task(task, H, W)
        if not gt_lanes:
            continue

        result = draw_prediction(resized, gt_lanes, H_SAMPLES)
        out_path = args.output_dir / f"{Path(frame_name).stem}_prediction.jpg"
        cv2.imwrite(str(out_path), result)

        valid_counts = [sum(1 for x in lane if x >= 0) for lane in gt_lanes]
        print(f"  [{processed + 1}] {frame_name}  lanes={len(gt_lanes)}  valid_pts={valid_counts}")
        processed += 1

    print(f"\nDone -> {args.output_dir}")


if __name__ == "__main__":
    main()