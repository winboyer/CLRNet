from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def collect_images(source_dir: Path) -> list[Path]:
	exts = {".jpg", ".jpeg", ".png", ".bmp"}
	images = [p for p in source_dir.iterdir() if p.suffix.lower() in exts]
	images.sort()
	return images


def _pick_peak(row: np.ndarray, lo: int, hi: int, expected_x: float) -> int:
	lo = max(lo, 0)
	hi = min(hi, len(row) - 1)
	if hi - lo < 8:
		return -1

	window = row[lo:hi + 1]
	if window.size == 0:
		return -1

	thr = max(30.0, float(np.percentile(window, 84)))
	cands = np.where(window >= thr)[0]
	if cands.size == 0:
		return -1

	xs = cands + lo
	dists = np.abs(xs.astype(np.float32) - expected_x)
	best_idx = int(np.argmin(dists))
	return int(xs[best_idx])


def _track_lane_points(
	response: np.ndarray,
	y_samples: list[int],
	init_x: float,
	x_min: int,
	x_max: int,
	left_side: bool,
) -> tuple[list[int], list[int]]:
	points_x: list[int] = []
	points_y: list[int] = []
	expected_x = float(init_x)

	for y in sorted(y_samples, reverse=True):
		if y < 0 or y >= response.shape[0]:
			continue

		y0 = max(0, y - 2)
		y1 = min(response.shape[0], y + 3)
		row = response[y0:y1].mean(axis=0)

		if left_side:
			lo = max(x_min, int(expected_x) - 130)
			hi = min(x_max, int(expected_x) + 80)
		else:
			lo = max(x_min, int(expected_x) - 80)
			hi = min(x_max, int(expected_x) + 130)

		x = _pick_peak(row, lo, hi, expected_x)
		if x >= 0:
			points_x.append(x)
			points_y.append(y)
			expected_x = 0.70 * expected_x + 0.30 * x

	return points_x, points_y


def _poly_lane(points_x: list[int], points_y: list[int], y_samples: list[int], width: int) -> list[int]:
	if len(points_x) < 6:
		return [-2 for _ in y_samples]

	x_arr = np.asarray(points_x, dtype=np.float32)
	y_arr = np.asarray(points_y, dtype=np.float32)
	deg = 2 if len(points_x) >= 10 else 1
	coefs = np.polyfit(y_arr, x_arr, deg=deg)
	poly = np.poly1d(coefs)

	result: list[int] = []
	for y in y_samples:
		x = int(round(float(poly(y))))
		if 0 <= x < width:
			result.append(x)
		else:
			result.append(-2)
	return result


def detect_rails(
	frame_bgr: np.ndarray,
	y_samples: list[int],
	prev_lanes: tuple[list[int] | None, list[int] | None],
) -> tuple[list[int], list[int]]:
	h, w = frame_bgr.shape[:2]
	gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
	gray = cv2.GaussianBlur(gray, (5, 5), 0)

	sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
	grad = np.abs(sobel_x)
	edges = cv2.Canny(gray, 45, 135).astype(np.float32)
	response = grad * 0.7 + edges * 180.0

	roi_top = int(h * 0.22)
	response[:roi_top, :] = 0

	left_init = int(w * 0.42)
	right_init = int(w * 0.58)
	prev_left, prev_right = prev_lanes
	if prev_left is not None:
		prev_left_valid = [x for x in prev_left if x >= 0]
		if prev_left_valid:
			left_init = int(np.median(prev_left_valid[-8:]))
	if prev_right is not None:
		prev_right_valid = [x for x in prev_right if x >= 0]
		if prev_right_valid:
			right_init = int(np.median(prev_right_valid[-8:]))

	left_xs, left_ys = _track_lane_points(
		response=response,
		y_samples=y_samples,
		init_x=left_init,
		x_min=int(w * 0.18),
		x_max=int(w * 0.58),
		left_side=True,
	)
	right_xs, right_ys = _track_lane_points(
		response=response,
		y_samples=y_samples,
		init_x=right_init,
		x_min=int(w * 0.42),
		x_max=int(w * 0.82),
		left_side=False,
	)

	left_lane = _poly_lane(left_xs, left_ys, y_samples, w)
	right_lane = _poly_lane(right_xs, right_ys, y_samples, w)

	if all(x < 0 for x in left_lane) and prev_left is not None:
		left_lane = prev_left
	if all(x < 0 for x in right_lane) and prev_right is not None:
		right_lane = prev_right

	return left_lane, right_lane


def draw_lane_preview(image: np.ndarray, lanes: list[list[int]], y_samples: list[int]) -> np.ndarray:
	out = image.copy()
	colors = [(0, 255, 0), (0, 200, 255), (255, 80, 80), (255, 255, 0)]
	for lane_idx, lane in enumerate(lanes):
		pts = []
		for x, y in zip(lane, y_samples):
			if x >= 0:
				pts.append((x, y))
		if len(pts) < 2:
			continue
		color = colors[lane_idx % len(colors)]
		for i in range(len(pts) - 1):
			cv2.line(out, pts[i], pts[i + 1], color, 2)
	return out


def split_records(records: list[dict], train_ratio: float, val_ratio: float) -> tuple[list[dict], list[dict], list[dict]]:
	total = len(records)
	train_count = int(total * train_ratio)
	val_count = int(total * val_ratio)
	if train_count <= 0:
		train_count = max(1, total - 2)
	if val_count <= 0:
		val_count = 1 if total >= 3 else 0

	train_count = min(train_count, total)
	val_count = min(val_count, max(0, total - train_count))
	test_count = total - train_count - val_count
	if test_count <= 0 and total >= 3:
		test_count = 1
		if train_count > val_count and train_count > 1:
			train_count -= 1
		elif val_count > 1:
			val_count -= 1

	train_set = records[:train_count]
	val_set = records[train_count:train_count + val_count]
	test_set = records[train_count + val_count:]
	return train_set, val_set, test_set


def write_json_lines(path: Path, records: list[dict]) -> None:
	with path.open("w", encoding="utf-8") as f:
		for record in records:
			f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_dataset(
	source_dir: Path,
	output_root: Path,
	resize_width: int,
	resize_height: int,
	train_ratio: float,
	val_ratio: float,
	preview_every: int,
) -> None:
	images = collect_images(source_dir)
	if not images:
		raise FileNotFoundError(f"No images found in {source_dir}")

	clip_name = source_dir.name
	clip_dir = output_root / "clips" / "0313-1" / clip_name
	preview_dir = output_root / "annotation_preview"
	clip_dir.mkdir(parents=True, exist_ok=True)
	preview_dir.mkdir(parents=True, exist_ok=True)

	y_samples = list(range(160, resize_height, 10))
	records: list[dict] = []

	prev_left_lane = None
	prev_right_lane = None

	for idx, src_path in enumerate(images):
		img = cv2.imread(str(src_path))
		if img is None:
			continue

		resized = cv2.resize(img, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
		left_lane, right_lane = detect_rails(
			resized,
			y_samples,
			(prev_left_lane, prev_right_lane),
		)
		prev_left_lane = left_lane
		prev_right_lane = right_lane
		lanes = [left_lane, right_lane]

		dst_name = src_path.stem + ".jpg"
		dst_path = clip_dir / dst_name
		cv2.imwrite(str(dst_path), resized)

		raw_file = f"clips/0313-1/{clip_name}/{dst_name}"
		records.append(
			{
				"raw_file": raw_file,
				"h_samples": y_samples,
				"lanes": lanes,
			}
		)

		if preview_every > 0 and (idx % preview_every == 0):
			preview = draw_lane_preview(resized, lanes, y_samples)
			cv2.imwrite(str(preview_dir / f"{src_path.stem}_preview.jpg"), preview)

	train_set, val_set, test_set = split_records(records, train_ratio, val_ratio)

	write_json_lines(output_root / "label_data_0313.json", train_set)
	write_json_lines(output_root / "label_data_0601.json", val_set)
	write_json_lines(output_root / "label_data_0531.json", test_set)
	write_json_lines(output_root / "test_label.json", test_set)

	print("Annotation completed")
	print(f"Source images: {len(images)}")
	print(f"Annotated records: {len(records)}")
	print(f"Train/Val/Test: {len(train_set)}/{len(val_set)}/{len(test_set)}")
	print(f"Output root: {output_root}")
	print(f"Preview dir: {preview_dir}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Auto annotate rail lines to TuSimple format")
	parser.add_argument(
		"--source-dir",
		type=Path,
		default=Path("/Users/jinyfeng/Downloads/trajectory_video_data/enter_tunnel_head_01_1"),
		help="Directory containing source images",
	)
	parser.add_argument(
		"--output-root",
		type=Path,
		default=Path("/Users/jinyfeng/Projects/CLRNet/data/trajectory_tusimple"),
		help="Output dataset root in TuSimple layout",
	)
	parser.add_argument("--resize-width", type=int, default=1280)
	parser.add_argument("--resize-height", type=int, default=720)
	parser.add_argument("--train-ratio", type=float, default=0.7)
	parser.add_argument("--val-ratio", type=float, default=0.15)
	parser.add_argument(
		"--preview-every",
		type=int,
		default=20,
		help="Save one preview image every N frames; <=0 disables preview",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	build_dataset(
		source_dir=args.source_dir,
		output_root=args.output_root,
		resize_width=args.resize_width,
		resize_height=args.resize_height,
		train_ratio=args.train_ratio,
		val_ratio=args.val_ratio,
		preview_every=args.preview_every,
	)
