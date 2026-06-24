import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


H, W = 720, 1280
H_SAMPLES = list(range(160, 720, 10))
SEG_WIDTH = 30
CENTER_X = W / 2.0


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


def _select_current_lane_pair(lanes: List[List[Tuple[int, int]]]) -> List[List[Tuple[int, int]]]:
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


def _task_to_tusimple_record(task: Dict, target_folder: str) -> Optional[Dict]:
    file_upload = task.get("file_upload", "")
    frame_name = _extract_frame_name(file_upload)

    anns = task.get("annotations", [])
    if not anns:
        return None

    results = anns[0].get("result", [])
    lanes = []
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
            x_dst = int(round(x_src * sx))
            y_dst = int(round(y_src * sy))
            points_dst.append((x_dst, y_dst))

        lanes.append(_lane_to_tusimple_xs(points_dst, H_SAMPLES, W))

    if not lanes:
        return None

    lane_points: List[List[Tuple[int, int]]] = []
    for lane_xs in lanes:
        pts = [(x, y) for x, y in zip(lane_xs, H_SAMPLES) if x >= 0]
        if len(pts) > 1:
            lane_points.append(pts)

    selected_points = _select_current_lane_pair(lane_points)
    lane_pairs = [_lane_to_tusimple_xs(pts, H_SAMPLES, W) for pts in selected_points]

    return {
        "raw_file": f"clips/{target_folder}/{frame_name}",
        "h_samples": H_SAMPLES,
        "lanes": lane_pairs,
    }


def _build_seg_and_list(dataset_root: Path, split_name: str, records: List[Dict]) -> None:
    seg_root = dataset_root / "seg_label"
    list_root = seg_root / "list"
    list_root.mkdir(parents=True, exist_ok=True)

    list_fp = list_root / f"{split_name}_gt.txt"
    with list_fp.open("w", encoding="utf-8") as list_f:
        for label in records:
            lanes = []
            lane_candidates = []
            for lane_xs in label["lanes"]:
                lane_pts = [(x, y) for x, y in zip(lane_xs, label["h_samples"]) if x >= 0]
                if len(lane_pts) > 1:
                    lane_candidates.append(lane_pts)

            lanes = _select_current_lane_pair(lane_candidates)

            img_path = label["raw_file"]
            seg_img = np.zeros((H, W, 3), dtype=np.uint8)
            lane_flags = []
            for i, coords in enumerate(lanes):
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

    proj3_records = _collect_records(Path(args.project3_json), args.project3_target_folder)
    proj4_records = _collect_records(Path(args.project4_json), args.project4_target_folder)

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
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    prepare_dataset(args)


if __name__ == "__main__":
    main()
