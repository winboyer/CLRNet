import argparse
import re
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def english_video_name(stem: str) -> str:
	pattern = r"^(进隧道|出隧道)(\d+)-(车头|车尾)$"
	match = re.match(pattern, stem)
	if not match:
		return re.sub(r"[^A-Za-z0-9_\-]+", "_", stem) or "video"

	direction_cn, index_str, camera_cn = match.groups()
	direction_en = "enter_tunnel" if direction_cn == "进隧道" else "exit_tunnel"
	camera_en = "head" if camera_cn == "车头" else "rear"
	index = int(index_str)
	return f"{direction_en}_{camera_en}_{index:02d}"


def build_unique_path(directory: Path, base_name: str, suffix: str) -> Path:
	candidate = directory / f"{base_name}{suffix}"
	if not candidate.exists():
		return candidate

	count = 1
	while True:
		candidate = directory / f"{base_name}_{count}{suffix}"
		if not candidate.exists():
			return candidate
		count += 1


def extract_frames(video_path: Path, save_root: Path, interval_seconds: float) -> int:
	cap = cv2.VideoCapture(str(video_path))
	if not cap.isOpened():
		raise RuntimeError(f"Cannot open video: {video_path}")

	fps = cap.get(cv2.CAP_PROP_FPS)
	if fps <= 0:
		fps = 25.0
	frame_interval = max(int(round(fps * interval_seconds)), 1)

	frame_dir = save_root / video_path.stem
	frame_dir.mkdir(parents=True, exist_ok=True)

	frame_index = 0
	saved_index = 0
	while True:
		ok, frame = cap.read()
		if not ok:
			break

		if frame_index % frame_interval == 0:
			output_path = frame_dir / f"frame_{saved_index:06d}.jpg"
			cv2.imwrite(str(output_path), frame)
			saved_index += 1
		frame_index += 1

	cap.release()
	return saved_index


def process_videos(data_dir: Path, interval_seconds: float = 0.5) -> None:
	if not data_dir.exists() or not data_dir.is_dir():
		raise FileNotFoundError(f"Directory not found: {data_dir}")

	videos = sorted(
		[
			p
			for p in data_dir.iterdir()
			if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
		]
	)
	if not videos:
		print(f"No videos found in: {data_dir}")
		return

	renamed_videos = []
	for video in videos:
		base_name = english_video_name(video.stem)
		target_path = build_unique_path(video.parent, base_name, video.suffix.lower())
		if video.resolve() != target_path.resolve():
			video.rename(target_path)
			print(f"Renamed: {video.name} -> {target_path.name}")
		renamed_videos.append(target_path)

	frame_root = data_dir / f"frames_every_{interval_seconds:.1f}s"
	frame_root.mkdir(parents=True, exist_ok=True)

	for video_path in renamed_videos:
		saved = extract_frames(video_path, frame_root, interval_seconds)
		print(f"Extracted {saved} frames from {video_path.name}")

	print(f"Done. Frame output directory: {frame_root}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Rename videos to English and extract frames by fixed time interval"
	)
	parser.add_argument(
		"--data-dir",
		type=Path,
		default=Path("/Users/jinyfeng/Downloads/trajectory_video_data"),
		help="Video directory path",
	)
	parser.add_argument(
		"--interval-seconds",
		type=float,
		default=0.5,
		help="Frame extraction interval in seconds",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = parse_args()
	process_videos(args.data_dir, args.interval_seconds)
