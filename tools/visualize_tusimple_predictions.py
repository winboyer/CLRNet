import argparse
import json
from pathlib import Path

import cv2
import numpy as np


COLORS = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
]


def load_jsonl(json_path: Path):
    records = []
    with json_path.open('r', encoding='utf-8') as file:
        for line_num, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'invalid json at line {line_num} in {json_path}: {exc}') from exc
    return records


def build_h_samples_map(label_records):
    h_samples_map = {}
    fallback = None
    for record in label_records:
        raw_file = record.get('raw_file')
        h_samples = record.get('h_samples')
        if not raw_file or not h_samples:
            continue
        h_samples_map[raw_file] = h_samples
        if fallback is None:
            fallback = h_samples
    return h_samples_map, fallback


def draw_prediction(image, lanes, h_samples, coord_width, coord_height, cut_height=None):
    canvas = image.copy()
    image_height, image_width = canvas.shape[:2]
    scale_x = image_width / float(coord_width)
    scale_y = image_height / float(coord_height)

    for lane_idx, lane in enumerate(lanes):
        color = COLORS[lane_idx % len(COLORS)]
        points = []
        for x, y in zip(lane, h_samples):
            if x < 0 or y < 0:
                continue
            points.append((int(round(x * scale_x)), int(round(y * scale_y))))

        if not points:
            continue

        for point in points:
            cv2.circle(canvas, point, 3, color, -1)

        if len(points) >= 2:
            pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=False, color=color, thickness=3)

    if cut_height is not None:
        cut_y = int(round(cut_height * scale_y))
        cv2.line(canvas, (0, cut_y), (canvas.shape[1] - 1, cut_y), (0, 0, 255), 2)
        cv2.putText(
            canvas,
            f'cut_height={cut_height}',
            (8, max(20, cut_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


def main():
    parser = argparse.ArgumentParser(description='Visualize TuSimple prediction json on test images')
    parser.add_argument('--pred-json', type=Path, required=True)
    parser.add_argument('--label-json', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cut-height', type=int, default=None)
    parser.add_argument('--coord-width', type=int, default=1280)
    parser.add_argument('--coord-height', type=int, default=720)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    pred_records = load_jsonl(args.pred_json)
    label_records = load_jsonl(args.label_json)
    h_samples_map, fallback_h_samples = build_h_samples_map(label_records)
    if fallback_h_samples is None:
        raise ValueError(f'no h_samples found in {args.label_json}')

    args.output_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    missing_count = 0
    for index, record in enumerate(pred_records, start=1):
        if args.limit is not None and saved_count >= args.limit:
            break

        raw_file = record.get('raw_file')
        lanes = record.get('lanes', [])
        if not raw_file:
            continue

        image_path = args.data_root / raw_file
        if not image_path.exists():
            missing_count += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            missing_count += 1
            continue

        h_samples = h_samples_map.get(raw_file, fallback_h_samples)
        vis = draw_prediction(
            image,
            lanes,
            h_samples,
            coord_width=args.coord_width,
            coord_height=args.coord_height,
            cut_height=args.cut_height,
        )

        output_path = args.output_dir / raw_file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), vis)
        saved_count += 1

        if index % 200 == 0:
            print(f'processed {index}/{len(pred_records)} records')

    print(f'saved {saved_count} visualizations to {args.output_dir}')
    if missing_count:
        print(f'skipped {missing_count} missing or unreadable images')


if __name__ == '__main__':
    main()