"""
多合一可视化：Label Studio 原始标注 vs 预处理后 TuSimple 格式 vs 模型预测模拟效果

三栏对比图（左→右）：
1. 原始图像（2304×1296）上绘制 Label Studio 原始多边形标注（顶点+连线）
2. 预处理后 resize(1280×720) 图像上的 TuSimple 格式 ground truth（平滑曲线+离散采样点+cut_height线）
3. 将 ground truth 作为"模型预测结果"，展示在图像上的效果（平滑曲线+离散采样点+cut_height线）

也支持单独生成预测量测结果的图片（--mode prediction）
"""
import argparse
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# ---------- 预处理参数 ----------
H, W = 720, 1280
H_SAMPLES = list(range(0, 720, 10))  # 72 个 h_samples
CUT_HEIGHT = 80                       # 模型输入裁切线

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
) -> Tuple[List[List[Tuple[int, int]]], List[List[int]]]:
    """
    预处理 Label Studio 标注。
    Returns:
        raw_lanes: 原始图像坐标的顶点 [(x, y), ...]
        gt_lanes:  TuSimple 格式的 xs 列表 [-2 | x]
    """
    anns = task.get("annotations", [])
    if not anns:
        return [], []

    results = anns[0].get("result", [])
    raw_lanes: List[List[Tuple[int, int]]] = []
    gt_lanes: List[List[int]] = []

    for res in results:
        value = res.get("value", {})
        vertices = value.get("vertices", [])
        if len(vertices) < 2:
            continue

        src_w = int(res.get("original_width", 0) or 0)
        src_h = int(res.get("original_height", 0) or 0)
        if src_w <= 0 or src_h <= 0:
            continue

        # ---- Step 1: 原始顶点 ----
        lane_raw: List[Tuple[int, int]] = []
        for p in vertices:
            x_src = _to_pixel(float(p["x"]), src_w)
            y_src = _to_pixel(float(p["y"]), src_h)
            if src_w != img_w or src_h != img_h:
                x_src = int(round(x_src * img_w / float(src_w)))
                y_src = int(round(y_src * img_h / float(src_h)))
            else:
                x_src = int(round(x_src))
                y_src = int(round(y_src))
            lane_raw.append((x_src, y_src))
        raw_lanes.append(lane_raw)

        # ---- Step 2: 缩放到 1280x720 并插值为 TuSimple 格式 ----
        sx = W / float(src_w)
        sy = H / float(src_h)
        points_dst = []
        for p in vertices:
            x_src = _to_pixel(float(p["x"]), src_w)
            y_src = _to_pixel(float(p["y"]), src_h)
            points_dst.append((int(round(x_src * sx)), int(round(y_src * sy))))

        lane_xs = _lane_to_tusimple_xs(points_dst, H_SAMPLES, W)
        gt_lanes.append(lane_xs)

    return raw_lanes, gt_lanes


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


# ---------- 绘图函数 ----------


def draw_labelstudio_raw(
    image: np.ndarray,
    raw_lanes: List[List[Tuple[int, int]]],
) -> np.ndarray:
    """在原始图像上绘制 Label Studio 原始顶点和连线"""
    out = image.copy()
    for lane_idx, lane in enumerate(raw_lanes):
        color = COLORS[lane_idx % len(COLORS)]

        # 顶点圆
        for x, y in lane:
            cv2.circle(out, (x, y), 5, color, -1)
            cv2.circle(out, (x, y), 7, (255, 255, 255), 1)

        # 连线
        if len(lane) >= 2:
            for i in range(len(lane) - 1):
                cv2.line(out, lane[i], lane[i + 1], color, 3)

    return out


def draw_tusimple(
    image: np.ndarray,
    lanes: List[List[int]],
    h_samples: List[int],
    draw_cut: bool = True,
) -> np.ndarray:
    """绘制 TuSimple 格式车道线：平滑曲线 + 离散采样点 + 可选 cut_height 线"""
    out = image.copy()

    for lane_idx, lane in enumerate(lanes):
        color = COLORS[lane_idx % len(COLORS)]
        xs_vals, ys_vals = [], []
        for x, y in zip(lane, h_samples):
            if x >= 0:
                xs_vals.append(x)
                ys_vals.append(y)

        if len(xs_vals) < 2:
            continue

        xs_arr = np.array(xs_vals, dtype=np.float64)
        ys_arr = np.array(ys_vals, dtype=np.float64)

        # 平滑曲线（高密度插值，经过每个 GT 点）
        sx, sy = _dense_interp_curve(xs_arr, ys_arr)
        if len(sx) >= 2:
            pts = np.column_stack([sx, sy]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=3)

        # 离散采样点
        for x, y in zip(xs_vals, ys_vals):
            cv2.circle(out, (int(x), int(y)), 4, color, -1)
            cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    # cut_height 参考线
    if draw_cut:
        cv2.line(out, (0, CUT_HEIGHT), (W, CUT_HEIGHT), (0, 0, 255), 2)
        cv2.putText(out, f"cut_height={CUT_HEIGHT}", (6, CUT_HEIGHT - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

    return out


def _make_title(text: str, width: int, bg: Tuple[int, int, int] = (40, 40, 40)) -> np.ndarray:
    bar = np.zeros((30, width, 3), dtype=np.uint8)
    bar[:] = bg
    cv2.putText(bar, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def _pad_h(img: np.ndarray, h: int) -> np.ndarray:
    if img.shape[0] < h:
        pad = np.zeros((h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
        return np.vstack([img, pad])
    return img


def make_three_panel(
    raw_img: np.ndarray,
    gt_img: np.ndarray,
    pred_img: np.ndarray,
    frame_name: str,
) -> np.ndarray:
    """拼接三栏对比图：原始标注 | GT | 预测，统一到 GT 图像宽度"""
    w_target = gt_img.shape[1]

    def _resize_to_width(img: np.ndarray, tw: int) -> np.ndarray:
        if img.shape[1] != tw:
            th = int(round(img.shape[0] * tw / img.shape[1]))
            return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        return img

    raw_resized = _resize_to_width(raw_img, w_target)

    h_max = max(raw_resized.shape[0], gt_img.shape[0], pred_img.shape[0])
    panels = [
        _pad_h(raw_resized, h_max),
        _pad_h(gt_img, h_max),
        _pad_h(pred_img, h_max),
    ]
    w = w_target

    titles = [
        "1. LabelStudio Raw Vertices (original -> 1280w)",
        "2. TuSimple Ground Truth (1280x720, smooth curve)",
        f"3. Model Prediction View  [{frame_name}]",
    ]
    title_colors = [(80, 40, 40), (0, 80, 0), (40, 0, 80)]

    top = np.hstack([_make_title(titles[i], w, title_colors[i]) for i in range(3)])
    body = np.hstack(panels)
    result = np.vstack([top, body])

    for x in [w, w * 2]:
        cv2.line(result, (x, 0), (x, result.shape[0]), (255, 255, 255), 1)

    return result


# ---------- 主流程 ----------


def main():
    parser = argparse.ArgumentParser(
        description="多合一可视化：Label Studio 标注 → TuSimple 格式 → 预测效果"
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=Path(
            "/Users/jinyfeng/Downloads/trajectory_video_data/"
            "project-4-exit_tunnel_head_01_1_num101.json"
        ),
        help="Label Studio JSON 文件路径",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("/Users/jinyfeng/Downloads/trajectory_video_data/exit_tunnel_head_01_1"),
        help="原始图片目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/jinyfeng/Projects/CLRNet/test_datas/output_preprocess_compare"),
        help="输出目录",
    )
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument(
        "--mode",
        choices=["compare", "prediction"],
        default="compare",
        help="compare: 三栏对比 | prediction: 仅预测效果图",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    tasks.sort(key=lambda t: t.get("id", 0))

    H_CUT = CUT_HEIGHT
    print(f"Tasks: {len(tasks)} | h_samples: {H_SAMPLES[0]}~{H_SAMPLES[-1]} (step=10, {len(H_SAMPLES)} pts)")
    print(f"cut_height: {H_CUT} | mode: {args.mode}\n")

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

        # 读取原始图像
        original_img = cv2.imread(str(image_path))
        if original_img is None:
            continue
        org_h, org_w = original_img.shape[:2]

        # 预处理
        raw_lanes, gt_lanes = process_labelstudio_task(task, org_h, org_w)
        if not gt_lanes:
            print(f"  [SKIP] No lanes: {frame_name}")
            continue

        # Resize 到 1280x720 供右两栏绘图
        resized = cv2.resize(original_img, (W, H), interpolation=cv2.INTER_AREA)

        if args.mode == "compare":
            # 左：原始图像 + 原始锚点
            raw_drawn = draw_labelstudio_raw(original_img, raw_lanes)

            # 中：resize 图像 + GT
            gt_drawn = draw_tusimple(resized, gt_lanes, H_SAMPLES, draw_cut=False)

            # 右：resize 图像 + 预测（即GT）效果
            pred_drawn = draw_tusimple(resized, gt_lanes, H_SAMPLES, draw_cut=True)

            result = make_three_panel(raw_drawn, gt_drawn, pred_drawn, frame_name)
            out_name = f"{Path(frame_name).stem}_compare.jpg"
        else:
            # prediction 模式：仅预测效果图
            result = draw_tusimple(resized, gt_lanes, H_SAMPLES, draw_cut=True)
            out_name = f"{Path(frame_name).stem}_prediction.jpg"

        out_path = args.output_dir / out_name
        cv2.imwrite(str(out_path), result)

        valid = [sum(1 for x in lane if x >= 0) for lane in gt_lanes]
        print(f"  [{processed + 1}] {frame_name}  lanes={len(gt_lanes)}  valid_pts={valid}")
        processed += 1

    print(f"\nDone -> {args.output_dir}")


if __name__ == "__main__":
    main()