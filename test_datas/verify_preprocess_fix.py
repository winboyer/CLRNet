"""
预处理修正校验脚本

逐帧验证 prepare_trajectory_tusimple_from_labelstudio.py 中的每一步预处理，
对比"旧逻辑（有偏差）"和"新逻辑（参考 visualize_prediction.py 修正后）"。

使用方式：
    cd /Users/jinyfeng/Projects/CLRNet
    python test_datas/verify_preprocess_fix.py
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------- 常量（与 prepare_trajectory_tusimple_from_labelstudio.py 一致）----------
H, W = 720, 1280
H_SAMPLES = list(range(160, 720, 10))  # 56 h_samples（匹配 CLRNet tusimple.py）
CENTER_X = W / 2.0

COLORS = [
    (0, 0, 255),      # 红
    (0, 255, 0),      # 绿
    (255, 0, 0),      # 蓝
    (0, 255, 255),    # 黄
    (255, 0, 255),    # 紫
    (255, 255, 0),    # 青
]

# =============================================================================
# 公共工具函数
# =============================================================================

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


def _dense_interp_curve(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """1px 间距高密度插值绘制平滑曲线"""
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


# =============================================================================
# 原始顶点提取（从 Label Studio 标注 → 1280x720 坐标）
# =============================================================================

def extract_original_lanes(task: Dict) -> Tuple[List[List[Tuple[int, int]]], List[str]]:
    """
    提取每条车道线的原始顶点（缩放到 1280x720 坐标系），不做插值。
    
    Returns:
        original_lanes: 每条车道线的连续顶点列表 [(x, y), ...]
        lane_labels:    每条车道线的 labelstudio 标签名
    """
    anns = task.get("annotations", [])
    if not anns:
        return [], []

    results = anns[0].get("result", [])
    original_lanes: List[List[Tuple[int, int]]] = []
    lane_labels: List[str] = []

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

        original_lanes.append(points_dst)
        lane_labels.append(value.get("labelstudio_keypoints_labels", ["unknown"])[0])

    return original_lanes, lane_labels


# =============================================================================
# 旧预处理逻辑（有偏差，直接复刻 prepare_trajectory_tusimple_from_labelstudio.py）
# =============================================================================

def _lane_bottom_x(lane: List[Tuple[int, int]]) -> float:
    if not lane:
        return 1e9
    return float(max(lane, key=lambda t: t[1])[0])


def _select_current_lane_pair_old(lanes: List[List[Tuple[int, int]]]) -> List[List[Tuple[int, int]]]:
    if len(lanes) < 2:
        raise ValueError("Need at least 2 lanes to build a current-lane pair")
    ordered = sorted(lanes, key=_lane_bottom_x)
    left_candidates = [lane for lane in ordered if _lane_bottom_x(lane) <= CENTER_X]
    right_candidates = [lane for lane in ordered if _lane_bottom_x(lane) >= CENTER_X]
    if left_candidates and right_candidates:
        left_lane = max(left_candidates, key=_lane_bottom_x)
        right_lane = min(right_candidates, key=_lane_bottom_x)
        if left_lane is not right_lane:
            return [left_lane, right_lane]
    closest = sorted(ordered, key=lambda lane: abs(_lane_bottom_x(lane) - CENTER_X))
    return sorted(closest[:2], key=_lane_bottom_x)


def old_preprocess(task: Dict) -> Optional[Tuple[List[List[int]], List[List[Tuple[int, int]]]]]:
    """
    旧预处理逻辑：双重插值 + 离散点选车道对。
    
    Returns:
        lane_pairs: 选中车道对的 TuSimple xs 列表
        selected_pts: 选中车道对的连续顶点
    """
    anns = task.get("annotations", [])
    if not anns:
        return None

    results = anns[0].get("result", [])
    lanes = []
    all_points_dst = []  # 保存原始顶点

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

        all_points_dst.append(points_dst)
        # 第一次插值（信息丢失！）
        lanes.append(_lane_to_tusimple_xs(points_dst, H_SAMPLES, W))

    if not lanes:
        return None

    # 从离散点重建
    lane_points: List[List[Tuple[int, int]]] = []
    for lane_xs in lanes:
        pts = [(x, y) for x, y in zip(lane_xs, H_SAMPLES) if x >= 0]
        if len(pts) > 1:
            lane_points.append(pts)

    # 基于离散点选车道对
    selected_points = _select_current_lane_pair_old(lane_points)
    # 第二次插值（再次信息丢失！）
    lane_pairs = [_lane_to_tusimple_xs(pts, H_SAMPLES, W) for pts in selected_points]

    return lane_pairs, selected_points


# =============================================================================
# 新预处理逻辑（参考 visualize_prediction.py 修正）
# =============================================================================

def _select_current_lane_pair_new(lanes: List[List[Tuple[int, int]]]) -> List[List[Tuple[int, int]]]:
    """
    基于原始连续顶点坐标选车道对（不经过离散化）。
    选择自车车道左右最近的两条车道线。
    """
    if len(lanes) < 2:
        raise ValueError("Need at least 2 lanes to build a current-lane pair")

    ordered = sorted(lanes, key=_lane_bottom_x)
    left_candidates = [lane for lane in ordered if _lane_bottom_x(lane) <= CENTER_X]
    right_candidates = [lane for lane in ordered if _lane_bottom_x(lane) >= CENTER_X]

    if left_candidates and right_candidates:
        left_lane = max(left_candidates, key=_lane_bottom_x)
        right_lane = min(right_candidates, key=_lane_bottom_x)
        if left_lane is not right_lane:
            return [left_lane, right_lane]

    closest = sorted(ordered, key=lambda lane: abs(_lane_bottom_x(lane) - CENTER_X))
    return sorted(closest[:2], key=_lane_bottom_x)


def new_preprocess(task: Dict) -> Optional[Tuple[List[List[int]], List[List[Tuple[int, int]]]]]:
    """
    新预处理逻辑（参考 visualize_prediction.py 的 process_labelstudio_task）：
    1. 提取所有车道线的原始连续顶点
    2. 基于原始顶点选车道对
    3. 仅对选中车道对做一次插值
    
    Returns:
        lane_pairs: 选中车道对的 TuSimple xs 列表
        selected_points: 选中车道对的连续顶点
    """
    anns = task.get("annotations", [])
    if not anns:
        return None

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
        points_dst = []
        for p in vertices:
            x_src = _to_pixel(float(p["x"]), src_w)
            y_src = _to_pixel(float(p["y"]), src_h)
            points_dst.append((int(round(x_src * sx)), int(round(y_src * sy))))

        all_points_dst.append(points_dst)

    if len(all_points_dst) < 2:
        return None

    # 基于原始连续顶点选车道对（无离散化精度损失）
    selected_points = _select_current_lane_pair_new(all_points_dst)
    # 仅一次插值
    lane_pairs = [_lane_to_tusimple_xs(pts, H_SAMPLES, W) for pts in selected_points]

    return lane_pairs, selected_points


# =============================================================================
# 绘图工具
# =============================================================================

def draw_lanes_on_image(
    image: np.ndarray,
    lanes: List[List[int]],
    h_samples: List[int],
    title: str,
    line_color_override: Optional[List[Tuple[int, int, int]]] = None,
    draw_points: bool = True,
    cut_height: int = 160,
) -> np.ndarray:
    """在图像上绘制车道线的平滑曲线和采样点"""
    out = image.copy()

    for lane_idx, lane in enumerate(lanes):
        if line_color_override:
            color = line_color_override[lane_idx % len(line_color_override)]
        else:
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
        sx, sy = _dense_interp_curve(xs_arr, ys_arr)
        if len(sx) >= 2:
            pts = np.column_stack([sx, sy]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=3)

        if draw_points:
            for x, y in zip(xs_vals, ys_vals):
                cv2.circle(out, (int(x), int(y)), 4, color, -1)
                cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    # cut_height 参考线
    cv2.line(out, (0, cut_height), (W, cut_height), (0, 255, 255), 2)
    cv2.putText(out, f"cut_height={cut_height}", (6, cut_height - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # 标题
    cv2.rectangle(out, (0, 0), (W, 35), (0, 0, 0), -1)
    cv2.putText(out, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def draw_vertices_on_image(
    image: np.ndarray,
    all_vertices: List[List[Tuple[int, int]]],
    selected_indices: Optional[set] = None,
    title: str = "",
) -> np.ndarray:
    """绘制所有车道线的原始顶点"""
    out = image.copy()

    for lane_idx, lane in enumerate(all_vertices):
        is_selected = selected_indices and lane_idx in selected_indices
        color = (0, 255, 0) if not is_selected else (0, 0, 255)  # 绿=未选, 红=选中

        for x, y in lane:
            cv2.circle(out, (x, y), 5, color, -1)
            cv2.circle(out, (x, y), 6, (255, 255, 255), 1)

        if len(lane) >= 2:
            for i in range(len(lane) - 1):
                cv2.line(out, lane[i], lane[i + 1], color, 2)

    cv2.rectangle(out, (0, 0), (W, 35), (0, 0, 0), -1)
    cv2.putText(out, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_comparison_panel(
    old_img: np.ndarray,
    new_img: np.ndarray,
    all_vertices_img: np.ndarray,
    frame_name: str,
) -> np.ndarray:
    """拼接三栏对比图"""
    h = max(old_img.shape[0], new_img.shape[0], all_vertices_img.shape[0])

    def pad(img: np.ndarray, target_h: int) -> np.ndarray:
        if img.shape[0] < target_h:
            pad = np.zeros((target_h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
            return np.vstack([img, pad])
        return img

    panels = [pad(old_img, h), pad(new_img, h), pad(all_vertices_img, h)]

    # 添加列标题
    def title_bar(text: str, bg: Tuple[int, int, int]) -> np.ndarray:
        bar = np.zeros((30, W, 3), dtype=np.uint8)
        bar[:] = bg
        cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return bar

    titles = [
        "1. OLD: Double-interp (BUGGY)",
        "2. NEW: Single-interp (FIXED)",
        f"3. ALL Lane Vertices  [{frame_name}]",
    ]
    title_colors = [(0, 0, 100), (0, 80, 0), (60, 30, 0)]

    top = np.hstack([title_bar(titles[i], title_colors[i]) for i in range(3)])
    body = np.hstack(panels)
    result = np.vstack([top, body])

    for x in [W, W * 2]:
        cv2.line(result, (x, 0), (x, result.shape[0]), (200, 200, 200), 1)

    return result


def draw_diff_highlight(
    old_lanes: List[List[int]],
    new_lanes: List[List[int]],
    image: np.ndarray,
) -> np.ndarray:
    """高亮显示新旧预处理的差异"""
    out = image.copy()

    for lane_idx in range(min(len(old_lanes), len(new_lanes))):
        old_xs = old_lanes[lane_idx]
        new_xs = new_lanes[lane_idx]

        for y_idx, (ox, nx) in enumerate(zip(old_xs, new_xs)):
            y = H_SAMPLES[y_idx]
            if ox < 0 and nx < 0:
                continue
            if ox != nx:
                # 差异点用白色大圆标记
                cv2.circle(out, (ox if ox >= 0 else 0, y), 8, (255, 255, 255), 2)
                cv2.circle(out, (nx if nx >= 0 else 0, y), 8, (255, 255, 255), 2)
            if ox >= 0:
                cv2.circle(out, (ox, y), 3, (0, 0, 255), -1)  # 旧=红
            if nx >= 0:
                cv2.circle(out, (nx, y), 3, (0, 255, 0), -1)  # 新=绿

    # 图例
    cv2.putText(out, "RED=OLD  GREEN=NEW", (W - 250, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return out


# =============================================================================
# 主验证流程
# =============================================================================

def main():
    # 配置路径
    json_path = Path(
        "/Users/jinyfeng/Downloads/trajectory_video_data/"
        "project-4-exit_tunnel_head_01_1_num101.json"
    )
    image_root = Path("/Users/jinyfeng/Downloads/trajectory_video_data/exit_tunnel_head_01_1")
    output_dir = Path("/Users/jinyfeng/Projects/CLRNet/test_datas/output_preprocess_verify")
    output_dir.mkdir(parents=True, exist_ok=True)

    with json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    tasks.sort(key=lambda t: t.get("id", 0))

    print(f"Total tasks: {len(tasks)}")
    print(f"H_SAMPLES: {H_SAMPLES[0]}~{H_SAMPLES[-1]} ({len(H_SAMPLES)} pts)")
    print(f"CENTER_X: {CENTER_X}, CUT_HEIGHT: 160\n")

    num_samples = 5
    processed = 0
    diff_frames = 0

    for task in tasks:
        if processed >= num_samples:
            break

        file_upload = str(task.get("file_upload", ""))
        if not file_upload:
            continue
        frame_name = _extract_frame_name(file_upload)
        image_path = image_root / frame_name
        if not image_path.exists():
            print(f"  [SKIP] Missing: {frame_name}")
            continue

        img = cv2.imread(str(image_path))
        if img is None:
            continue

        img_resized = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

        # ---- Step 1: 提取所有原始顶点 ----
        all_vertices, lane_labels = extract_original_lanes(task)
        print(f"\n{'='*60}")
        print(f"  [{processed + 1}] {frame_name}")
        print(f"  All lanes: {len(all_vertices)}  labels: {lane_labels}")

        # ---- Step 2: 旧逻辑预处理 ----
        old_result = old_preprocess(task)
        if old_result is None:
            continue
        old_lane_pairs, old_selected_pts = old_result

        # ---- Step 3: 新逻辑预处理 ----
        new_result = new_preprocess(task)
        if new_result is None:
            continue
        new_lane_pairs, new_selected_pts = new_result

        # ---- Step 4: 对比差异 ----
        has_diff = False
        for li in range(min(len(old_lane_pairs), len(new_lane_pairs))):
            diff_count = sum(1 for o, n in zip(old_lane_pairs[li], new_lane_pairs[li]) if o != n)
            if diff_count > 0:
                has_diff = True
                print(f"  Lane {li}: {diff_count} points differ (OLD vs NEW)")

        if not has_diff:
            print(f"  [OK] No diff on this frame")
        else:
            diff_frames += 1

        # ---- Step 5: 生成对比可视化图 ----
        # 5a: 旧逻辑绘制
        old_drawn = draw_lanes_on_image(img_resized, old_lane_pairs, H_SAMPLES, "OLD: Double-Interpolation")
        
        # 5b: 新逻辑绘制
        new_drawn = draw_lanes_on_image(img_resized, new_lane_pairs, H_SAMPLES, "NEW: Single-Interpolation (visualize_prediction ref)")

        # 5c: 所有原始顶点
        # 找出新逻辑选中的车道线在原列表中的索引
        new_selected_set = set()
        for sel_pts in new_selected_pts:
            for vi, v_pts in enumerate(all_vertices):
                if sel_pts == v_pts:
                    new_selected_set.add(vi)
                    break
        vert_drawn = draw_vertices_on_image(
            img_resized, all_vertices, selected_indices=new_selected_set,
            title=f"Vertices ({len(all_vertices)} lanes) RED=selected GREEN=unselected"
        )

        # 拼接三栏
        comparison = make_comparison_panel(old_drawn, new_drawn, vert_drawn, frame_name)
        out_path = output_dir / f"{Path(frame_name).stem}_step_compare.jpg"
        cv2.imwrite(str(out_path), comparison)

        # 5d: 如果有差异，额外输出一张差异高亮图
        if has_diff:
            diff_img = draw_diff_highlight(old_lane_pairs, new_lane_pairs, img_resized)
            diff_path = output_dir / f"{Path(frame_name).stem}_step_diff.jpg"
            cv2.imwrite(str(diff_path), diff_img)
            print(f"  [DIFF] saved: {diff_path.name}")

        # ---- Step 6: 打印数值对比 ----
        print(f"  Old valid: {[sum(1 for x in lane if x >= 0) for lane in old_lane_pairs]}")
        print(f"  New valid: {[sum(1 for x in lane if x >= 0) for lane in new_lane_pairs]}")

        print(f"  saved: {out_path.name}")
        processed += 1

    print(f"\n{'='*60}")
    print(f"Summary: {diff_frames}/{processed} frames have diffs between OLD and NEW preprocessing")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()