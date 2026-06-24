import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _to_pixel(v: float, size: int) -> int:
	if 0.0 <= v <= 1.0:
		return int(round(v * size))
	if 0.0 <= v <= 100.0:
		return int(round(v / 100.0 * size))
	return int(round(v))


def _extract_lanes_from_label_studio(
	json_path: Path,
	task_index: int | None = None,
) -> tuple[list[list[tuple[int, int]]], int, int]:
	with json_path.open("r", encoding="utf-8") as f:
		data = json.load(f)

	if task_index is not None:
		if task_index < 1 or task_index > len(data):
			raise ValueError(f"task_index={task_index} out of range, total tasks={len(data)}")
		tasks = [data[task_index - 1]]
	else:
		tasks = data

	lanes: list[list[tuple[int, int]]] = []
	img_w = 0
	img_h = 0

	for task in tasks:
		for ann in task.get("annotations", []):
			for res in ann.get("result", []):
				value = res.get("value", {})
				vertices = value.get("vertices", [])
				if not vertices:
					continue

				w = int(res.get("original_width", 0) or 0)
				h = int(res.get("original_height", 0) or 0)
				if w > 0 and h > 0:
					img_w = w
					img_h = h

				lane_pts: list[tuple[int, int]] = []
				for p in vertices:
					x = _to_pixel(float(p["x"]), img_w)
					y = _to_pixel(float(p["y"]), img_h)
					lane_pts.append((x, y))
				if lane_pts:
					lanes.append(lane_pts)

	if not lanes:
		raise ValueError(f"No lane vertices found in {json_path}")
	if img_w <= 0 or img_h <= 0:
		raise ValueError("Missing original_width/original_height in JSON")

	return lanes, img_w, img_h


def _draw_lanes(image: np.ndarray, lanes: list[list[tuple[int, int]]], point_radius: int = 4, line_width: int = 2) -> np.ndarray:
	out = image.copy()
	colors = [(0, 255, 0), (0, 200, 255), (255, 120, 0), (200, 0, 255)]
	for idx, lane in enumerate(lanes):
		color = colors[idx % len(colors)]
		for p in lane:
			cv2.circle(out, p, point_radius, color, -1)
		if len(lane) >= 2:
			for i in range(len(lane) - 1):
				cv2.line(out, lane[i], lane[i + 1], color, line_width)
	return out


def step1_draw_raw_lanes(
	json_path: Path,
	image_path: Path,
	output_path: Path,
	task_index: int | None = None,
) -> tuple[list[list[tuple[int, int]]], int, int]:
	lanes, json_w, json_h = _extract_lanes_from_label_studio(json_path, task_index=task_index)
	image = cv2.imread(str(image_path))
	if image is None:
		raise FileNotFoundError(f"Cannot read image: {image_path}")

	img_h, img_w = image.shape[:2]
	if (img_w, img_h) != (json_w, json_h):
		sx = img_w / float(json_w)
		sy = img_h / float(json_h)
		scaled: list[list[tuple[int, int]]] = []
		for lane in lanes:
			scaled.append([(int(round(x * sx)), int(round(y * sy))) for x, y in lane])
		lanes = scaled

	raw_draw = _draw_lanes(image, lanes, point_radius=5, line_width=3)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(output_path), raw_draw)
	return lanes, img_w, img_h


def _lane_bottom_x(lane: list[tuple[int, int]]) -> float:
	if not lane:
		return 1e9
	p = max(lane, key=lambda t: t[1])
	return float(p[0])


def _preprocess_to_clrnet(
	lanes: list[list[tuple[int, int]]],
	src_w: int,
	src_h: int,
	dst_w: int = 1280,
	dst_h: int = 720,
	h_samples: list[int] | None = None,
) -> tuple[list[list[int]], list[int], list[list[tuple[int, int]]]]:
	if h_samples is None:
		h_samples = [int(v) for v in np.linspace(0, dst_h - 1, 82)]

	scaled_lanes: list[list[tuple[int, int]]] = []
	sx = dst_w / float(src_w)
	sy = dst_h / float(src_h)
	for lane in lanes:
		pts = [(int(round(x * sx)), int(round(y * sy))) for x, y in lane]
		pts = sorted(pts, key=lambda t: t[1])
		scaled_lanes.append(pts)

	# Keep two main rails by bottom x position.
	scaled_lanes = sorted(scaled_lanes, key=_lane_bottom_x)
	if len(scaled_lanes) >= 2:
		main_lanes = [scaled_lanes[0], scaled_lanes[-1]]
	else:
		raise ValueError("Need at least 2 lanes to build rail corridor")

	lane_arrays: list[list[int]] = []
	for lane in main_lanes:
		ys = np.array([p[1] for p in lane], dtype=np.float32)
		xs = np.array([p[0] for p in lane], dtype=np.float32)

		# Remove duplicate y for stable interpolation.
		uniq_y, uniq_indices = np.unique(ys, return_index=True)
		uniq_x = xs[uniq_indices]

		x_on_samples: list[int] = []
		y_min = float(np.min(uniq_y))
		y_max = float(np.max(uniq_y))
		for y in h_samples:
			if y < y_min or y > y_max:
				x_on_samples.append(-2)
				continue
			x = float(np.interp(y, uniq_y, uniq_x))
			xi = int(round(x))
			if 0 <= xi < dst_w:
				x_on_samples.append(xi)
			else:
				x_on_samples.append(-2)
		lane_arrays.append(x_on_samples)

	return lane_arrays, h_samples, main_lanes


def _draw_clrnet_lanes(
	image: np.ndarray,
	lane_arrays: list[list[int]],
	h_samples: list[int],
	raw_lanes: list[list[tuple[int, int]]] | None = None,
) -> np.ndarray:
	out = image.copy()

	# Draw all original annotation points first (to guarantee no point is visually dropped in step2).
	if raw_lanes is not None:
		raw_colors = [(255, 0, 255), (0, 255, 0), (0, 128, 255), (255, 255, 0)]
		for idx, lane in enumerate(raw_lanes):
			color = raw_colors[idx % len(raw_colors)]
			for p in lane:
				cv2.circle(out, p, 4, color, -1)
			for i in range(len(lane) - 1):
				cv2.line(out, lane[i], lane[i + 1], color, 2)

	# Draw CLRNet sampling points/lines on top.
	colors = [(255, 0, 0), (0, 255, 255)]
	for idx, lane in enumerate(lane_arrays):
		color = colors[idx % len(colors)]
		pts = [(x, y) for x, y in zip(lane, h_samples) if x >= 0]
		for p in pts:
			cv2.circle(out, p, 2, color, -1)
		for i in range(len(pts) - 1):
			cv2.line(out, pts[i], pts[i + 1], color, 2)
	return out


def step2_preprocess_clrnet(
	image_path: Path,
	lanes: list[list[tuple[int, int]]],
	src_w: int,
	src_h: int,
	output_path: Path,
	clrnet_json_path: Path,
	dst_w: int = 1280,
	dst_h: int = 720,
) -> tuple[list[list[int]], list[int], np.ndarray]:
	image = cv2.imread(str(image_path))
	if image is None:
		raise FileNotFoundError(f"Cannot read image: {image_path}")

	# Compute CLRNet format (1280x720 space) for JSON output.
	lane_arrays, h_samples, main_lanes = _preprocess_to_clrnet(lanes, src_w, src_h, dst_w=dst_w, dst_h=dst_h)

	# Scale CLRNet sampling coordinates back to original image space for visualization.
	scale_x = src_w / float(dst_w)
	scale_y = src_h / float(dst_h)

	orig_lane_arrays: list[list[int]] = []
	for lane in lane_arrays:
		orig_xs = [int(round(x * scale_x)) if x >= 0 else -2 for x in lane]
		orig_lane_arrays.append(orig_xs)

	orig_h_samples = [int(round(y * scale_y)) for y in h_samples]

	# Draw CLRNet lanes (interpolated) on the original full-resolution image.
	drawn = image.copy()
	colors = [(255, 0, 0), (0, 255, 255)]
	for idx, lane in enumerate(orig_lane_arrays):
		color = colors[idx % len(colors)]
		pts = [(x, y) for x, y in zip(lane, orig_h_samples) if x >= 0]
		for p in pts:
			cv2.circle(drawn, p, 5, color, -1)
		for i in range(len(pts) - 1):
			cv2.line(drawn, pts[i], pts[i + 1], color, 5)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(output_path), drawn)

	all_sample_points = sum(sum(1 for x in lane if x >= 0) for lane in lane_arrays)
	print(f"[Step2] CLRNet sampled points drawn on original image: {all_sample_points}")
	print(f"[Step2] Main rails used for CLRNet: {len(main_lanes)}")

	clrnet_record = {
		"raw_file": image_path.name,
		"h_samples": h_samples,
		"lanes": lane_arrays,
	}
	clrnet_json_path.parent.mkdir(parents=True, exist_ok=True)
	with clrnet_json_path.open("w", encoding="utf-8") as f:
		f.write(json.dumps(clrnet_record, ensure_ascii=False, indent=2))

	# Return resized image for step3 (mask operates in CLRNet space).
	resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
	return lane_arrays, h_samples, resized, orig_lane_arrays, orig_h_samples


def step2_lane_mask(
	step2_image_path: Path,
	orig_lane_arrays: list[list[int]],
	orig_h_samples: list[int],
	orig_w: int,
	orig_h: int,
	output_path: Path,
	expand_ratio: float = 0.5,
) -> None:
	"""Overlay a light-colored track-width mask (expanded by expand_ratio) on the step2 image."""
	image = cv2.imread(str(step2_image_path))
	if image is None:
		raise FileNotFoundError(f"Cannot read step2 image: {step2_image_path}")

	if len(orig_lane_arrays) < 2:
		raise ValueError("Need two lanes for track-width mask")

	left = orig_lane_arrays[0]
	right = orig_lane_arrays[1]
	mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

	# Build polygon: left boundary top→bottom, right boundary bottom→top.
	left_pts: list[tuple[int, int]] = []
	right_pts: list[tuple[int, int]] = []
	for y, lx, rx in zip(orig_h_samples, left, right):
		if not (0 <= y < orig_h):
			continue
		if lx < 0 or rx < 0:
			continue
		if lx > rx:
			lx, rx = rx, lx
		gap = rx - lx
		expand = int(round(gap * expand_ratio))
		x0 = max(0, lx - expand)
		x1 = min(orig_w - 1, rx + expand)
		left_pts.append((x0, y))
		right_pts.append((x1, y))

	if len(left_pts) >= 2:
		poly = np.array(left_pts + list(reversed(right_pts)), dtype=np.int32)
		cv2.fillPoly(mask, [poly], 255)

	# Light semi-transparent red overlay.
	overlay = image.copy()
	light = np.zeros_like(overlay)
	light[:, :] = (120, 120, 200)  # darker red in BGR
	alpha = 0.45
	overlay[mask > 0] = cv2.addWeighted(overlay, 1.0 - alpha, light, alpha, 0)[mask > 0]

	output_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(output_path), overlay)
	print(f"[Step2-Mask] Saved lane-width mask overlay: {output_path}")


def step2_json_mask(
	clrnet_json_path: Path,
	image_path: Path,
	src_w: int,
	src_h: int,
	output_path: Path,
	dst_w: int = 1280,
	dst_h: int = 720,
	expand_ratio: float = 1.0,
) -> None:
	"""Draw mask based on CLRNet JSON (1280x720 space), scaled to original image."""
	image = cv2.imread(str(image_path))
	if image is None:
		raise FileNotFoundError(f"Cannot read image: {image_path}")

	with clrnet_json_path.open("r", encoding="utf-8") as f:
		clrnet_data = json.load(f)

	lane_arrays = clrnet_data.get("lanes", [])
	h_samples = clrnet_data.get("h_samples", [])

	if len(lane_arrays) < 2:
		raise ValueError("Need two lanes for mask")

	# Scale from 1280x720 to original image space.
	scale_x = src_w / float(dst_w)
	scale_y = src_h / float(dst_h)

	orig_lane_arrays = []
	for lane in lane_arrays:
		orig_xs = [int(round(x * scale_x)) if x >= 0 else -2 for x in lane]
		orig_lane_arrays.append(orig_xs)

	orig_h_samples = [int(round(y * scale_y)) for y in h_samples]

	# Build polygon mask with 1x expansion.
	left = orig_lane_arrays[0]
	right = orig_lane_arrays[1]
	mask = np.zeros((src_h, src_w), dtype=np.uint8)

	left_pts: list[tuple[int, int]] = []
	right_pts: list[tuple[int, int]] = []
	for y, lx, rx in zip(orig_h_samples, left, right):
		if not (0 <= y < src_h):
			continue
		if lx < 0 or rx < 0:
			continue
		if lx > rx:
			lx, rx = rx, lx
		gap = rx - lx
		expand = int(round(gap * expand_ratio))
		x0 = max(0, lx - expand)
		x1 = min(src_w - 1, rx + expand)
		left_pts.append((x0, y))
		right_pts.append((x1, y))

	if len(left_pts) >= 2:
		poly = np.array(left_pts + list(reversed(right_pts)), dtype=np.int32)
		cv2.fillPoly(mask, [poly], 255)

	# Semi-transparent red overlay with keypoints and lanes on top.
	overlay = image.copy()
	red = np.zeros_like(overlay)
	red[:, :] = (0, 0, 255)  # red in BGR
	alpha = 0.175
	overlay[mask > 0] = cv2.addWeighted(overlay, 1.0 - alpha, red, alpha, 0)[mask > 0]

	# Draw lane lines and keypoints on top of the mask.
	colors = [(255, 0, 0), (0, 255, 255)]
	for idx, lane in enumerate(orig_lane_arrays):
		color = colors[idx % len(colors)]
		pts = [(x, y) for x, y in zip(lane, orig_h_samples) if x >= 0]
		for p in pts:
			cv2.circle(overlay, p, 5, color, -1)
		for i in range(len(pts) - 1):
			cv2.line(overlay, pts[i], pts[i + 1], color, 5)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(output_path), overlay)
	print(f"[Step2-JSON-Mask] Saved JSON-based mask overlay: {output_path}")


def step3_unsafe_mask(
	base_image: np.ndarray,
	lane_arrays: list[list[int]],
	h_samples: list[int],
	mask_path: Path,
	overlay_path: Path,
	expand_ratio: float = 0.2,
) -> None:
	if len(lane_arrays) < 2:
		raise ValueError("Need two lanes for unsafe area mask")

	h, w = base_image.shape[:2]
	left = lane_arrays[0]
	right = lane_arrays[1]
	mask = np.zeros((h, w), dtype=np.uint8)

	for y, lx, rx in zip(h_samples, left, right):
		if not (0 <= y < h):
			continue
		if lx < 0 or rx < 0:
			continue
		if lx > rx:
			lx, rx = rx, lx
		gap = rx - lx
		expand = int(round(gap * expand_ratio))
		x0 = max(0, lx - expand)
		x1 = min(w - 1, rx + expand)
		if x1 > x0:
			mask[y, x0:x1 + 1] = 255

	# Connect sparse sampled rows to form a continuous region.
	kernel = np.ones((9, 9), dtype=np.uint8)
	mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

	overlay = base_image.copy()
	red = np.zeros_like(overlay)
	red[:, :, 2] = 255
	alpha = 0.35
	overlay[mask > 0] = cv2.addWeighted(overlay, 1.0 - alpha, red, alpha, 0)[mask > 0]

	mask_path.parent.mkdir(parents=True, exist_ok=True)
	overlay_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(mask_path), mask)
	cv2.imwrite(str(overlay_path), overlay)


def main() -> None:
	parser = argparse.ArgumentParser(description="Run 3-step JSON to CLRNet visualization pipeline")
	parser.add_argument(
		"--json-path",
		type=Path,
		default=Path("/Users/jinyfeng/Downloads/project-1-at-2026-05-14-00-45-86fdff06.json"),
	)
	parser.add_argument(
		"--image-path",
		type=Path,
		default=Path("/Users/jinyfeng/Downloads/trajectory_video_data/enter_tunnel_head_01_1/frame_000000.jpg"),
	)
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=Path("/Users/jinyfeng/Projects/CLRNet/test_datas/output_json2clrnet"),
	)
	parser.add_argument(
		"--task-index",
		type=int,
		default=2,
		help="1-based Label Studio task index to read (default: 2)",
	)
	parser.add_argument("--expand-ratio", type=float, default=0.2)
	args = parser.parse_args()

	step1_out = args.output_dir / "step1_raw_points_lines.jpg"
	step2_out = args.output_dir / "step2_clrnet_preprocessed_lanes.jpg"
	step2_json = args.output_dir / "step2_clrnet_lane_record.json"
	step2_mask_out = args.output_dir / "step2_clrnet_lanes_with_mask.jpg"
	step2_json_mask_out = args.output_dir / "step2_clrnet_json_mask.jpg"
	step3_mask = args.output_dir / "step3_unsafe_mask.png"
	step3_overlay = args.output_dir / "step3_unsafe_overlay.jpg"

	lanes, src_w, src_h = step1_draw_raw_lanes(
		args.json_path,
		args.image_path,
		step1_out,
		task_index=args.task_index,
	)
	print(f"[Step1] Saved: {step1_out}")
	print(f"[Step1] Task index: {args.task_index}, lane count: {len(lanes)}")

	lane_arrays, h_samples, resized, orig_lane_arrays, orig_h_samples = step2_preprocess_clrnet(
		args.image_path,
		lanes,
		src_w,
		src_h,
		step2_out,
		step2_json,
	)
	print(f"[Step2] Saved: {step2_out}")
	print(f"[Step2] Saved CLRNet json: {step2_json}")

	step2_lane_mask(
		step2_out,
		orig_lane_arrays,
		orig_h_samples,
		src_w,
		src_h,
		step2_mask_out,
		expand_ratio=0.5,
	)

	step2_json_mask(
		step2_json,
		args.image_path,
		src_w,
		src_h,
		step2_json_mask_out,
		expand_ratio=1.0,
	)

	step3_unsafe_mask(
		resized,
		lane_arrays,
		h_samples,
		step3_mask,
		step3_overlay,
		expand_ratio=args.expand_ratio,
	)
	print(f"[Step3] Saved mask: {step3_mask}")
	print(f"[Step3] Saved overlay: {step3_overlay}")


if __name__ == "__main__":
	main()
