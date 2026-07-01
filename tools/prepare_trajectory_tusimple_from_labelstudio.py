import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


H, W = 720, 1280
H_SAMPLES = list(range(80, 720, 10))
SEG_WIDTH = 30
CENTER_X = W / 2.0
PAIR_REF_Y = H_SAMPLES[-1]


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


def _task_to_tusimple_record(task: Dict, target_folder: str) -> Optional[Dict]:
    """预处理 Label Studio 标注 → TuSimple 格式记录。

    修正说明（参考 visualize_prediction.py 的 process_labelstudio_task）：
    1. 先提取所有车道线的原始连续顶点（1280x720 坐标）
    2. 基于原始顶点选车道对（避免离散化精度损失）
    3. 仅对选中车道对做一次插值（避免双重插值累积误差）
    """
    file_upload = task.get("file_upload", "")
    frame_name = _extract_frame_name(file_upload)

    all_points_dst = _extract_scaled_lanes(task)

    if len(all_points_dst) < 2:
        return None

    # 基于原始连续顶点选车道对（无离散化精度损失）
    selected_points = _select_current_lane_pair(all_points_dst)
    # 仅一次插值（避免双重插值累积误差）
    lane_pairs = [_lane_to_tusimple_xs(pts, H_SAMPLES, W) for pts in selected_points]

    return {
        "raw_file": f"clips/{target_folder}/{frame_name}",
        "h_samples": H_SAMPLES,
        "lanes": lane_pairs,
    }


def _dense_interp_curve(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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


def _draw_polyline_lanes(
    image: np.ndarray,
    lanes_pts: List[List[Tuple[int, int]]],
    selected_lanes: Optional[List[List[Tuple[int, int]]]] = None,
    title: str = "",
) -> np.ndarray:
    out = image.copy()
    selected_ids = {id(l) for l in selected_lanes} if selected_lanes else set()

    for lane in lanes_pts:
        is_selected = id(lane) in selected_ids
        color = (0, 0, 255) if is_selected else (0, 255, 0)
        for i, (x, y) in enumerate(lane):
            cv2.circle(out, (x, y), 4, color, -1)
            if i > 0:
                cv2.line(out, lane[i - 1], lane[i], color, 2)

    cv2.line(out, (int(CENTER_X), 0), (int(CENTER_X), H - 1), (255, 255, 0), 1)
    cv2.line(out, (0, PAIR_REF_Y), (W - 1, PAIR_REF_Y), (0, 255, 255), 1)
    if title:
        cv2.rectangle(out, (0, 0), (W, 30), (0, 0, 0), -1)
        cv2.putText(out, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _draw_tusimple_lanes(
    image: np.ndarray,
    lanes_xs: List[List[int]],
    h_samples: List[int],
    title: str = "",
) -> np.ndarray:
    out = image.copy()
    colors = [(255, 0, 0), (0, 255, 255), (0, 0, 255), (0, 255, 0)]

    for li, lane in enumerate(lanes_xs):
        color = colors[li % len(colors)]
        xs = [x for x in lane if x >= 0]
        ys = [y for x, y in zip(lane, h_samples) if x >= 0]
        if len(xs) < 2:
            continue

        xs_arr = np.array(xs, dtype=np.float64)
        ys_arr = np.array(ys, dtype=np.float64)
        dense_xs, dense_ys = _dense_interp_curve(xs_arr, ys_arr)
        if len(dense_xs) >= 2:
            pts = np.column_stack([dense_xs, dense_ys]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=3)

        for x, y in zip(xs, ys):
            cv2.circle(out, (int(x), int(y)), 4, color, -1)
            cv2.circle(out, (int(x), int(y)), 5, (255, 255, 255), 1)

    cv2.line(out, (int(CENTER_X), 0), (int(CENTER_X), H - 1), (255, 255, 0), 1)
    cv2.line(out, (0, PAIR_REF_Y), (W - 1, PAIR_REF_Y), (0, 255, 255), 1)
    if title:
        cv2.rectangle(out, (0, 0), (W, 30), (0, 0, 0), -1)
        cv2.putText(out, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _save_preprocess_verify_images(
    tasks: List[Dict],
    source_root: Path,
    source_folder: str,
    output_dir: Path,
    num_samples: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    kept = 0

    for task in tasks:
        if kept >= num_samples:
            break

        file_upload = task.get("file_upload", "")
        if not file_upload:
            continue
        frame_name = _extract_frame_name(file_upload)
        src_img = source_root / source_folder / frame_name
        if not src_img.exists():
            continue

        img = cv2.imread(str(src_img))
        if img is None:
            continue
        resized = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

        all_lanes = _extract_scaled_lanes(task)
        if len(all_lanes) < 2:
            continue
        selected = _select_current_lane_pair(all_lanes)
        lane_pairs = [_lane_to_tusimple_xs(pts, H_SAMPLES, W) for pts in selected]

        step1 = _draw_polyline_lanes(
            resized,
            all_lanes,
            selected_lanes=None,
            title="Step1: Extract all scaled vertices",
        )
        step2 = _draw_polyline_lanes(
            resized,
            all_lanes,
            selected_lanes=selected,
            title="Step2: Select ego lane pair (common ref-y ranking)",
        )
        step3 = _draw_tusimple_lanes(
            resized,
            lane_pairs,
            H_SAMPLES,
            title="Step3: Single interpolation to TuSimple lanes",
        )

        panel = np.hstack([step1, step2, step3])
        out_fp = output_dir / f"{Path(frame_name).stem}_preprocess_steps.jpg"
        cv2.imwrite(str(out_fp), panel)
        kept += 1

    print(f"[OK] Preprocess verification images: {kept} saved to {output_dir}")


def _build_seg_and_list(dataset_root: Path, split_name: str, records: List[Dict]) -> None:
    """构建 seg_label 分割图和列表文件。

    注意：record["lanes"] 已由 _task_to_tusimple_record 完成车道对选择，
    此处直接使用，不再重复调用 _select_current_lane_pair（避免从离散点二次选择丢失精度）。
    """
    seg_root = dataset_root / "seg_label"
    list_root = seg_root / "list"
    list_root.mkdir(parents=True, exist_ok=True)

    list_fp = list_root / f"{split_name}_gt.txt"
    with list_fp.open("w", encoding="utf-8") as list_f:
        for label in records:
            # 从已选择的车道对中提取有效离散点，直接用于绘制分割图
            lanes_pts: List[List[Tuple[int, int]]] = []
            for lane_xs in label["lanes"]:
                lane_pts = [(x, y) for x, y in zip(lane_xs, label["h_samples"]) if x >= 0]
                if len(lane_pts) > 1:
                    lanes_pts.append(lane_pts)

            img_path = label["raw_file"]
            seg_img = np.zeros((H, W, 3), dtype=np.uint8)
            lane_flags = []
            for i, coords in enumerate(lanes_pts):
                if len(coords) < 4:
                    lane_flags.append("0")
                    continue
                for j in range(len(coords) - 1):
                    cv2.line(seg_img, coords[j], coords[j + 1], (i + 1, i + 1, i + 1), SEG_WIDTH // 2)
                lane_flags.append("1")

            parts = img_path.split("/")
            # clips/<folder>/<img>
            seg_dir = seg_root / parts[1]
            seg_dir.mkdir(parents=True, exist_ok=True)
            seg_name = parts[2].rsplit(".", 1)[0] + ".png"
            seg_abs = seg_dir / seg_name
            cv2.imwrite(str(seg_abs), seg_img)

            seg_rel = f"/seg_label/{parts[1]}/{seg_name}"
            img_rel = img_path if img_path.startswith("/") else f"/{img_path}"
            row = " ".join([img_rel, seg_rel, *lane_flags]) + "\n"
            list_f.write(row)


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _copy_images(
    source_root: Path,
    source_folder: str,
    target_root: Path,
    target_folder: str,
    frame_names: Set[str],
) -> None:
    src_dir = source_root / source_folder
    dst_dir = target_root / "clips" / target_folder
    if not src_dir.exists():
        raise FileNotFoundError(f"Source folder not found: {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in sorted(frame_names):
        src = src_dir / fn
        dst = dst_dir / fn
        if not src.exists():
            print(f"[WARN] Missing source image: {src}")
            continue
        if not dst.exists():
            shutil.copy2(src, dst)


def _collect_records(json_path: Path, target_folder: str) -> List[Dict]:
    with json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)

    records = []
    for task in tasks:
        rec = _task_to_tusimple_record(task, target_folder)
        if rec is not None:
            records.append(rec)

    records.sort(key=lambda x: Path(x["raw_file"]).name)
    return records


def _load_tasks(json_path: Path) -> List[Dict]:
    with json_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    tasks.sort(key=lambda t: t.get("id", 0))
    return tasks


def _mirror_dataset(src_root: Path, mirror_root: Path) -> None:
    mirror_root.mkdir(parents=True, exist_ok=True)
    for name in [
        "label_data_0313.json",
        "label_data_0601.json",
        "label_data_0531.json",
        "test_label.json",
        "seg_label",
        "clips",
    ]:
        src = src_root / name
        dst = mirror_root / name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        os.symlink(src, dst)


def prepare_dataset(args: argparse.Namespace) -> None:
    source_root = Path(args.source_root).resolve()
    out_root = Path(args.output_root).resolve()

    proj3_tasks = _load_tasks(Path(args.project3_json))
    proj4_tasks = _load_tasks(Path(args.project4_json))

    proj3_records = [
        rec
        for rec in (_task_to_tusimple_record(task, args.project3_target_folder) for task in proj3_tasks)
        if rec is not None
    ]
    proj4_records = [
        rec
        for rec in (_task_to_tusimple_record(task, args.project4_target_folder) for task in proj4_tasks)
        if rec is not None
    ]

    proj3_records.sort(key=lambda x: Path(x["raw_file"]).name)
    proj4_records.sort(key=lambda x: Path(x["raw_file"]).name)

    # Split strategy:
    # - train: all project3 + first N project4
    # - val/test: tail project4
    val_count = min(args.val_count, len(proj4_records))
    split_idx = len(proj4_records) - val_count
    proj4_train = proj4_records[:split_idx]
    proj4_val = proj4_records[split_idx:]

    train_records = proj3_records + proj4_train
    val_records = proj4_val
    test_records = proj4_val

    # Write TuSimple JSONL files expected by CLRNet TuSimple loader.
    out_root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_root / "label_data_0313.json", proj3_records)
    _write_jsonl(out_root / "label_data_0601.json", proj4_train)
    _write_jsonl(out_root / "label_data_0531.json", val_records)
    _write_jsonl(out_root / "test_label.json", test_records)

    # Copy only referenced images into clips folders.
    proj3_frames = {Path(r["raw_file"]).name for r in proj3_records}
    proj4_frames = {Path(r["raw_file"]).name for r in proj4_records}
    _copy_images(source_root, args.project3_source_folder, out_root, args.project3_target_folder, proj3_frames)
    _copy_images(source_root, args.project4_source_folder, out_root, args.project4_target_folder, proj4_frames)

    # Build segmentation labels and list files for train_val and test.
    seg_root = out_root / "seg_label"
    seg_root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(seg_root / "train_val.json", train_records)
    _write_jsonl(seg_root / "test.json", test_records)
    _build_seg_and_list(out_root, "train_val", train_records)
    _build_seg_and_list(out_root, "test", test_records)

    print("[OK] Dataset prepared:")
    print(f"  output root: {out_root}")
    print(f"  project3 records: {len(proj3_records)}")
    print(f"  project4 records: {len(proj4_records)}")
    print(f"  train records: {len(train_records)}")
    print(f"  val records: {len(val_records)}")
    print(f"  test records: {len(test_records)}")

    if args.mirror_tusimple:
        mirror_root = Path(args.mirror_tusimple).resolve()
        _mirror_dataset(out_root, mirror_root)
        print(f"[OK] Mirrored via symlink to: {mirror_root}")

    if args.verify_num_samples > 0:
        verify_root = Path(args.verify_output_dir).resolve()
        _save_preprocess_verify_images(
            proj3_tasks,
            source_root,
            args.project3_source_folder,
            verify_root / "project3",
            args.verify_num_samples,
        )
        _save_preprocess_verify_images(
            proj4_tasks,
            source_root,
            args.project4_source_folder,
            verify_root / "project4",
            args.verify_num_samples,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert Label Studio lane JSONs to CLRNet TuSimple-style dataset"
    )
    parser.add_argument(
        "--source-root",
        default="/Users/jinyfeng/Downloads/trajectory_video_data",
        help="Root directory of source frames and Label Studio JSON files",
    )
    parser.add_argument(
        "--output-root",
        default="./data/trajectory_tusimple",
        help="Output dataset root compatible with clr_resnet18_trajectory_tusimple.py",
    )

    parser.add_argument(
        "--project3-json",
        default="/Users/jinyfeng/Downloads/trajectory_video_data/project-3-exit_tunnel_rear_04_1_num100.json",
    )
    parser.add_argument(
        "--project3-source-folder",
        default="exit_tunnel_rear_04_1",
        help="Source image folder under source-root for project3",
    )
    parser.add_argument(
        "--project3-target-folder",
        default="tunnel_rear_04_1",
        help="Target folder name under clips/ for project3",
    )

    parser.add_argument(
        "--project4-json",
        default="/Users/jinyfeng/Downloads/trajectory_video_data/project-4-exit_tunnel_head_01_1_num101.json",
    )
    parser.add_argument(
        "--project4-source-folder",
        default="exit_tunnel_head_01_1",
        help="Source image folder under source-root for project4",
    )
    parser.add_argument(
        "--project4-target-folder",
        default="exit_tunnel_head_01_1",
        help="Target folder name under clips/ for project4",
    )

    parser.add_argument(
        "--val-count",
        type=int,
        default=20,
        help="Number of tail samples from project4 used for val/test",
    )
    parser.add_argument(
        "--mirror-tusimple",
        default="./data/tusimple",
        help="Optional mirror root for clr_mvitv2_tusimple.py; symlinked if set",
    )
    parser.add_argument(
        "--verify-num-samples",
        type=int,
        default=0,
        help="If >0, save step-by-step preprocessing verification images per project",
    )
    parser.add_argument(
        "--verify-output-dir",
        default="./test_datas/output_preprocess_verify_steps",
        help="Output directory for step-by-step preprocessing verification images",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    prepare_dataset(args)


if __name__ == "__main__":
    main()
