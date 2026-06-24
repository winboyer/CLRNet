import json
from pathlib import Path

import cv2
import numpy as np

JSON_PATH = Path('/Users/jinyfeng/Downloads/TuSimple/tusimple/test_label_new.json')
RAW_ROOT = Path('/Users/jinyfeng/Downloads/TuSimple/tusimple/TUSimple')
OUTPUT_ROOT = RAW_ROOT / 'drawn_test_label_new'

COLORS = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
]


def load_records(json_path: Path):
    records = []
    with json_path.open('r', encoding='utf-8') as file:
        for line_num, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f'Skip invalid line {line_num}: {exc}')
    return records


def draw_lane_points(image, lanes, h_samples):
    image_h, image_w = image.shape[:2]

    for y in h_samples:
        if y < 0 or y >= image_h:
            continue
        y_int = int(y)
        cv2.line(image, (0, y_int), (image_w - 1, y_int), (80, 80, 80), 1)
        cv2.putText(
            image,
            str(y_int),
            (5, max(12, y_int - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for lane_idx, lane in enumerate(lanes):
        color = COLORS[lane_idx % len(COLORS)]
        valid_points = []

        for x, y in zip(lane, h_samples):
            if x < 0 or y < 0:
                continue
            point = (int(x), int(y))
            valid_points.append(point)
            cv2.circle(image, point, 3, color, -1)

        if len(valid_points) >= 2:
            pts = np.array(valid_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(image, [pts], isClosed=False, color=color, thickness=2)

    return image


def process_dataset(json_path: Path, raw_root: Path, output_root: Path):
    output_root.mkdir(parents=True, exist_ok=True)
    records = load_records(json_path)
    saved_count = 0
    missing_count = 0

    for idx, record in enumerate(records, start=1):
        raw_file = record.get('raw_file')
        if not raw_file:
            continue

        image_path = raw_root / raw_file
        if not image_path.exists():
            print(f'Missing image: {image_path}')
            missing_count += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f'Failed to read image: {image_path}')
            missing_count += 1
            continue

        image = draw_lane_points(image, record.get('lanes', []), record.get('h_samples', []))

        output_path = output_root / raw_file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)
        saved_count += 1

        if idx % 200 == 0:
            print(f'Processed {idx}/{len(records)} images...')

    print(f'Done. Saved {saved_count} images to: {output_root}')
    if missing_count:
        print(f'Skipped {missing_count} missing or unreadable images.')


if __name__ == '__main__':
    process_dataset(JSON_PATH, RAW_ROOT, OUTPUT_ROOT)
