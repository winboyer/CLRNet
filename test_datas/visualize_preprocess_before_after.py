"""
可视化：Label Studio 标注数据在预处理之前 vs 预处理之后的对比

预处理流程（参考 prepare_trajectory_tusimple_from_labelstudio.py）：
  预处理前：原始图像（2304×1296）+ Label Studio 原始多边形顶点
  预处理后：
    1. 图像 Resize 到 1280×720
    2. 提取所有车道线顶点并缩放到 1280×720
    3. 基于 PAIR_REF_Y=710 处的 x 坐标选择自车道对（ego lane pair）
    4. 对选中车道对插值到 TuSimple h_samples (80~710, step=10)
    5. 生成 TuSimple 格式的 xs 列表

输出：左右两栏对比图
  左栏：预处理前 - 原始图像 + Label Studio 原始标注（所有车道线）
  右栏：预处理后 - Resize 图像 + 选中的车道对 + TuSimple 插值曲线
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------- 预处理参数（与 prepare_trajectory_tusimple_from_labelstudio.py 一致）----------
H, W = 720, 1280
H_SAMPLES = list(range(80, 720, 10))  # 64 个 h_samples
CENTER_X = W / 2.0
PAIR_REF_Y = H_SAMPLES[-1]  # 710

# 颜色方案
COLOR_RAW = (0, 255, 0)        # 绿色 - 原始所有车道线
COLOR_SELECTED = (0, 0, 255)   # 红色 - 选中的车道对
COLOR_TUSIMPLE = (255, 0, 0)   # 蓝色 - TuSimple 插值曲线
COLOR_CENTER = (255, 255, 0)   # 青色 - 图像中轴线
COLOR_REF_Y = (0, 255, 255)    # 黄色 - 参考 y 线

# TuSimple 车道线颜色
LANE_COLORS = [
    (0, 0, 255),    # 红色 - 左车道线
    (0, 255, 255),  # 黄色 - 右车道线
    (255, 0, 0),    # 蓝色（备用）
    (0, 255, 0),    # 绿色（备用）
]


# ========== 预处理逻辑（完全复用 prepare_trajectory_tusimple_from_labelstudio.py）==========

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


def _lane_bottom_x(lane: List[Tuple[int, int]]) -> float:
    if not lane:
        return 1e9
    return float(max(lane, key=lambda t: t[1])[0])


def _lane_x_at_ref_y(lane: List[Tuple[int, int]], ref_y: int = PAIR_REF_Y) -> float:
    """Estimate lane x at a unified reference y for stable lane-pair ranking."""
    if len(lane) < 2:
        return _lane_bottom_x(lane)

    lane_sorted = sorted(lane, key=lambda p: p[1])
    ys = np.array([p[1] for p in lane_sorted], dtype=np.float32)
    xs = np.array([p[0] for p in lane_sorted], dtype=np.float32)

    uniq_y, uniq_idx = np.unique(ys, return_index=True)
    uniq_x = xs[uniq_idx]
    if uniq_y.shape[0] < 2:
        return _lane_bottom_x(lane)

    y_min = float(uniq_y[0])
    y_max = float(uniq_y[-1])
    if ref_y <= y_min:
        return float(uniq_x[0])
    if ref_y >= y_max:
        return float(uniq_x[-1])
    return float(np.interp(float(ref_y), uniq_y, uniq_x))


def _select_current_lane_pair(lanes: List[List[Tuple[int, int]]]) -> List[List[Tuple[int, int]]]:
    if len(lanes) < 2:
        raise ValueError("Need at least 2 lanes to build a current-lane pair")

    lane_infos = [
        {
            "lane": lane,
            "x_ref": _lane_x_at_ref_y(lane),
        }
        for lane in lanes
        if lane
    ]
    if len(lane_infos) < 2:
        raise ValueError("Need at least 2 non-empty lanes to build a current-lane pair")

    ordered = sorted(lane_infos, key=lambda item: item["x_ref"])
    left_candidates = [item for item in ordered if item["x_ref"] <= CENTER_X]
    right_candidates = [item for item in ordered if item["x_ref"] >= CENTER_X]

    if left_candidates and right_candidates:
        left_lane = left_candidates[-1]
        right_lane = right_candidates[0]
        if left_lane["lane"] is not right_lane["lane"]:
            return [left_lane["lane"], right_lane["lane"]]

    closest = sorted(ordered, key=lambda item: abs(item["x_ref"] - CENTER_X))
    pair = sorted(closest[:2], key=lambda item: item["x_ref"])
    return [pair[0]["lane"], pair[1]["lane"]]


def _extract_scaled_lanes(task: Dict) -> List[List[Tuple[int, int]]]:
    """从 Label Studio 标注中提取所有车道线，缩放到 1280x720"""
    anns = task.get("annotations", [])
    if not anns:
        return []

    results = anns[0].get("result", [])
    all_points_dst: List[List[Tuple[int, int]]] = []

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

        points_dst: List[Tuple[int, int]] = []
        for p in vertices:
            x_src = _to_pixel(float(p["x"]), src_w)
            y_src = _to_pixel(float(p["y"]), src_h)
            x_dst = int(round(x_src * sx))
            y_dst = int(round(y_src * sy))
            points_dst.append((x_dst, y_dst))

        if len(points_dst) >= 2:
            all_points_dst.append(points_dst)

    return all_points_dst


def _extract_raw_lanes(task: Dict, img_w: int, img_h: int) -> List[List[Tuple[int, int]]]:
    """从 Label Studio 标注中提取原始图像坐标的车道线顶点"""
    anns = task.get("annotations", [])
    if not anns:
        return []

    results = anns[0].get("result", [])
    raw_lanes: List[List[Tuple[int, int]]] = []

    for res in results:
        value = res.get("value", {})
        vertices = value.get("vertices", [])
        if len(vertices) < 2:
            continue

        src_w = int(res.get("original_width", 0) or 0)
        src_h = int(res.get("original_height", 0) or 0)
        if src_w <= 0 or src_h <= 0:
            continue

        lane_raw: List[Tuple[int, int]] = []
        for p in vertices:
            x_src = _to_pixel(float(p["x"]), src_w)
            y_src = _to_pixel(float(p["y"]), src_h)
            # 缩放到实际图像尺寸
            if src_w != img_w or src_h != img_h:
                x_src = int(round(x_src * img_w / float(src_w)))
                y_src = int(round(y_src * img_h / float(src_h)))
            else:
                x_src = int(round(x_src))
                y_src = int(round(y_src))
            lane_raw.append((x_src, y_src))

        if len(lane_raw) >= 2:
            raw_lanes.append(lane_raw)

    return raw_lanes


# ========== 预处理完整流程 ==========

def preprocess_task(task: Dict):
    """对单个 Label Studio task 执行完整预处理，返回所有中间结果"""
    all_scaled = _extract_scaled_lanes(task)  # 缩放后的所有车道线
    if len(all_scaled) < 2:
        return None

    selected = _select_current_lane_pair(all_scaled)  # 选中的车道对
    tusimple_xs = [_lane_to_tusimple_xs(pts, H_SAMPLES, W) for pts in selected]

    return {
        "all_scaled": all_scaled,
        "selected": selected,
        "tusimple_xs": tusimple_xs,
    }


# ========== 绘图函数 ==========

def _dense_interp_curve(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """高密度插值曲线，用于平滑绘制"""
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


def draw_before_preprocess(
    original_img: np.ndarray,
    raw_lanes: List[List[Tuple[int, int]]],
    all_scaled_lanes: List[List[Tuple[int, int]]],
    selected_lanes: List[List[Tuple[int, int]]],
    frame_name: str,
) -> np.ndarray:
    """
    绘制预处理前图像：
    - 原始分辨率图像
    - 所有 Label Studio 原始顶点和连线
    - 在原始图像上也标注选中的车道对（红色高亮）
    """
    out = original_img.copy()
    h, w = out.shape[:2]

    # 找到哪些 raw_lane 对应 selected_lane（建立映射关系）
    # 通过顶点数量匹配
    selected_map = {}
    for sl in selected_lanes:
        for ri, rl in enumerate(raw_lanes):
            if len(rl) == len(sl):
                # 进一步验证位置比例
                selected_map[ri] = True
                break

    # 绘制所有车道线
    for lane_idx, lane in enumerate(raw_lanes):
        is_selected = lane_idx in selected_map
        color = COLOR_SELECTED if is_selected else COLOR_RAW
        thickness = 3 if is_selected else 2

        # 顶点
        for x, y in lane:
            cv2.circle(out, (x, y), 6 if is_selected else 4, color, -1)
            if is_selected:
                cv2.circle(out, (x, y), 8, (255, 255, 255), 2)

        # 连线
        if len(lane) >= 2:
            for i in range(len(lane) - 1):
                cv2.line(out, lane[i], lane[i + 1], color, thickness)

    # 图例
    legend_y = h - 100
    cv2.rectangle(out, (10, legend_y), (400, legend_y + 90), (0, 0, 0), -1)
    cv2.putText(out, "All lanes (green)", (20, legend_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_RAW, 1, cv2.LINE_AA)
    cv2.putText(out, "Selected ego lane pair (red)", (20, legend_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_SELECTED, 1, cv2.LINE_AA)
    cv2.putText(out, f"Original: {w}x{h}", (20, legend_y + 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    return out


def draw_after_preprocess(
    resized_img: np.ndarray,
    all_scaled_lanes: List[List[Tuple[int, int]]],
    selected_lanes: List[List[Tuple[int, int]]],
    tusimple_xs: List[List[int]],
    frame_name: str,
) -> np.ndarray:
    """
    绘制预处理后图像：
    - 1280x720 图像
    - 所有缩放后的车道线（绿色半透明）
    - 选中的车道对（红色顶点连线）
    - TuSimple 插值曲线（平滑曲线 + 采样点）
    - CENTER_X 中轴线 + PAIR_REF_Y 参考线
    """
    out = resized_img.copy()

    # 绘制所有缩放车道线（绿色半透明底图）
    for lane in all_scaled_lanes:
        is_selected = any(
            id(selected) == id(lane) for selected in selected_lanes
        )
        if is_selected:
            continue  # 选中车道线后面用红色绘制
        for i, (x, y) in enumerate(lane):
            cv2.circle(out, (x, y), 3, COLOR_RAW, -1)
            if i > 0:
                cv2.line(out, lane[i - 1], lane[i], COLOR_RAW, 1)

    # 绘制选中的车道对（红色顶点 + 红色虚线连线）
    for lane in selected_lanes:
        for i, (x, y) in enumerate(lane):
            cv2.circle(out, (x, y), 6, COLOR_SELECTED, -1)
            cv2.circle(out, (x, y), 7, (255, 255, 255), 1)
            if i > 0:
                cv2.line(out, lane[i - 1], lane[i], COLOR_SELECTED, 2)

    # 绘制 TuSimple 格式车道线（平滑曲线 + 采样点）
    for li, lane_xs in enumerate(tusimple_xs):
        color = LANE_COLORS[li % len(LANE_COLORS)]

        xs_vals = [x for x in lane_xs if x >= 0]
        ys_vals = [y for x, y in zip(lane_xs, H_SAMPLES) if x >= 0]

        if len(xs_vals) < 2:
            continue

        # 平滑曲线
        xs_arr = np.array(xs_vals, dtype=np.float64)
        ys_arr = np.array(ys_vals, dtype=np.float64)
        dense_xs, dense_ys = _dense_interp_curve(xs_arr, ys_arr)
        if len(dense_xs) >= 2:
            pts = np.column_stack([dense_xs, dense_ys]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=3)

        # 离散采样点（h_samples 点位）
        for x, y in zip(xs_vals, ys_vals):
            cv2.circle(out, (int(x), int(y)), 4, color, -1)
            cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    # 参考线
    cv2.line(out, (int(CENTER_X), 0), (int(CENTER_X), H - 1), COLOR_CENTER, 1)
    cv2.line(out, (0, PAIR_REF_Y), (W - 1, PAIR_REF_Y), COLOR_REF_Y, 1)

    # 标注
    cv2.putText(out, f"CENTER_X={CENTER_X:.0f}", (int(CENTER_X) + 6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_CENTER, 1, cv2.LINE_AA)
    cv2.putText(out, f"REF_Y={PAIR_REF_Y}", (6, PAIR_REF_Y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_REF_Y, 1, cv2.LINE_AA)

    # 图例
    legend_y = H - 110
    cv2.rectangle(out, (10, legend_y), (440, legend_y + 100), (0, 0, 0), -1)
    cv2.putText(out, "Selected vertices (red) -> TuSimple curve (colored)",
                (20, legend_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(out, f"h_samples: {H_SAMPLES[0]}~{H_SAMPLES[-1]} step=10 ({len(H_SAMPLES)} pts)",
                (20, legend_y + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    # 显示有效采样点数量
    valid_counts = [sum(1 for x in lane_xs if x >= 0) for lane_xs in tusimple_xs]
    cv2.putText(out, f"Valid pts: {valid_counts}",
                (20, legend_y + 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(out, f"After: {W}x{H}",
                (20, legend_y + 94),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    return out


def draw_tusimple_only(
    resized_img: np.ndarray,
    tusimple_xs: List[List[int]],
    frame_name: str,
) -> np.ndarray:
    """
    绘制仅 TuSimple 格式的车道线（最终训练数据的样子），不显示中间过程
    """
    out = resized_img.copy()

    for li, lane_xs in enumerate(tusimple_xs):
        color = LANE_COLORS[li % len(LANE_COLORS)]

        xs_vals = [x for x in lane_xs if x >= 0]
        ys_vals = [y for x, y in zip(lane_xs, H_SAMPLES) if x >= 0]

        if len(xs_vals) < 2:
            continue

        xs_arr = np.array(xs_vals, dtype=np.float64)
        ys_arr = np.array(ys_vals, dtype=np.float64)
        dense_xs, dense_ys = _dense_interp_curve(xs_arr, ys_arr)
        if len(dense_xs) >= 2:
            pts = np.column_stack([dense_xs, dense_ys]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=3)

        for x, y in zip(xs_vals, ys_vals):
            cv2.circle(out, (int(x), int(y)), 4, color, -1)
            cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    return out


def _make_title_bar(text: str, width: int, bg_color: Tuple[int, int, int] = (30, 30, 30)) -> np.ndarray:
    bar = np.zeros((36, width, 3), dtype=np.uint8)
    bar[:] = bg_color
    cv2.putText(bar, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def _pad_height(img: np.ndarray, target_h: int) -> np.ndarray:
    if img.shape[0] < target_h:
        pad = np.zeros((target_h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
        return np.vstack([img, pad])
    return img


def make_comparison_panel(
    before_img: np.ndarray,
    after_img: np.ndarray,
    frame_name: str,
) -> np.ndarray:
    """
    拼接左右两栏对比图：预处理前 | 预处理后
    统一到 after_img 的宽度
    """
    w_target = after_img.shape[1]

    # 缩放 before 到相同宽度
    if before_img.shape[1] != w_target:
        th = int(round(before_img.shape[0] * w_target / before_img.shape[1]))
        before_resized = cv2.resize(before_img, (w_target, th), interpolation=cv2.INTER_AREA)
    else:
        before_resized = before_img

    h_max = max(before_resized.shape[0], after_img.shape[0])
    panels = [
        _pad_height(before_resized, h_max),
        _pad_height(after_img, h_max),
    ]

    titles = [
        f"BEFORE Preprocessing (Original + LabelStudio annotations)",
        f"AFTER Preprocessing (1280x720 + TuSimple format lanes)  [{frame_name}]",
    ]
    title_colors = [(60, 30, 30), (30, 60, 30)]

    top = np.hstack([_make_title_bar(titles[i], w_target, title_colors[i]) for i in range(2)])
    body = np.hstack(panels)
    result = np.vstack([top, body])

    # 分隔线
    cv2.line(result, (w_target, 0), (w_target, result.shape[0]), (255, 255, 255), 1)

    return result


# ========== 主流程 ==========

def main():
    parser = argparse.ArgumentParser(
        description="可视化 Label Studio 标注数据在预处理前 vs 预处理后的对比"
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
        default=Path("/Users/jinyfeng/Projects/CLRNet/test_datas/output_preprocess_before_after"),
        help="输出目录",
    )
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=["compare", "after_only"],
        default="compare",
        help="compare: 左右对比 | after_only: 仅输出预处理后图像",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    tasks.sort(key=lambda t: t.get("id", 0))

    print(f"Tasks: {len(tasks)}")
    print(f"h_samples: {H_SAMPLES[0]}~{H_SAMPLES[-1]} (step=10, {len(H_SAMPLES)} pts)")
    print(f"Mode: {args.mode}\n")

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
            print(f"  [SKIP] Image not found: {image_path}")
            continue

        # 读取原始图像
        original_img = cv2.imread(str(image_path))
        if original_img is None:
            continue
        org_h, org_w = original_img.shape[:2]

        # 预处理
        preproc = preprocess_task(task)
        if preproc is None:
            print(f"  [SKIP] No lanes: {frame_name}")
            continue

        all_scaled = preproc["all_scaled"]
        selected = preproc["selected"]
        tusimple_xs = preproc["tusimple_xs"]

        # 提取原始坐标的车道线
        raw_lanes = _extract_raw_lanes(task, org_w, org_h)

        # Resize 图像用于预处理后绘制
        resized = cv2.resize(original_img, (W, H), interpolation=cv2.INTER_AREA)

        if args.mode == "compare":
            # 左：预处理前
            before_drawn = draw_before_preprocess(
                original_img, raw_lanes, all_scaled, selected, frame_name
            )
            # 右：预处理后
            after_drawn = draw_after_preprocess(
                resized, all_scaled, selected, tusimple_xs, frame_name
            )
            result = make_comparison_panel(before_drawn, after_drawn, frame_name)
            out_name = f"{Path(frame_name).stem}_compare.jpg"
        else:
            # 仅预处理后
            result = draw_after_preprocess(
                resized, all_scaled, selected, tusimple_xs, frame_name
            )
            out_name = f"{Path(frame_name).stem}_after.jpg"

        out_path = args.output_dir / out_name
        cv2.imwrite(str(out_path), result)

        valid_counts = [sum(1 for x in lane_xs if x >= 0) for lane_xs in tusimple_xs]
        print(f"  [{processed + 1}] {frame_name}  "
              f"all_lanes={len(all_scaled)}  selected={len(selected)}  "
              f"valid_pts={valid_counts}")
        processed += 1

    print(f"\nDone -> {args.output_dir}")


if __name__ == "__main__":
    main()