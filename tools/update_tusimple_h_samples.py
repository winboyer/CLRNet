import argparse
import json
from pathlib import Path

import numpy as np


TARGET_H_SAMPLES = list(range(60, 720, 10))


def load_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]


def save_jsonl(path: Path, records):
    with path.open('w', encoding='utf-8') as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False))
            file.write('\n')


def resample_lane(old_lane, old_h_samples, new_h_samples):
    valid_points = [(x, y) for x, y in zip(old_lane, old_h_samples) if x >= 0]
    if len(valid_points) < 2:
        return [-2 for _ in new_h_samples]

    ys = np.array([point[1] for point in valid_points], dtype=np.float64)
    xs = np.array([point[0] for point in valid_points], dtype=np.float64)
    order = np.argsort(ys)
    ys = ys[order]
    xs = xs[order]

    lane = []
    for y in new_h_samples:
        if y < ys[0]:
            if len(ys) < 2:
                lane.append(-2)
                continue
            slope = (xs[1] - xs[0]) / (ys[1] - ys[0] + 1e-6)
            x = xs[0] + slope * (y - ys[0])
        elif y > ys[-1]:
            lane.append(-2)
            continue
        else:
            x = np.interp(y, ys, xs)
        lane.append(int(round(x)))
    return lane


def convert_record(record):
    old_h_samples = record['h_samples']
    if old_h_samples == TARGET_H_SAMPLES:
        return record

    new_record = dict(record)
    new_record['h_samples'] = TARGET_H_SAMPLES
    new_record['lanes'] = [
        resample_lane(lane, old_h_samples, TARGET_H_SAMPLES)
        for lane in record['lanes']
    ]
    return new_record


def main():
    parser = argparse.ArgumentParser(description='Rewrite TuSimple json labels to use h_samples starting at 60')
    parser.add_argument('json_files', nargs='+', type=Path)
    parser.add_argument('--backup-suffix', default='.bak_h60')
    args = parser.parse_args()

    for json_path in args.json_files:
        records = load_jsonl(json_path)
        backup_path = json_path.with_name(json_path.name + args.backup_suffix)
        if not backup_path.exists():
            backup_path.write_text(json_path.read_text(encoding='utf-8'), encoding='utf-8')
        updated_records = [convert_record(record) for record in records]
        save_jsonl(json_path, updated_records)
        print(f'updated {json_path} -> h_samples {TARGET_H_SAMPLES[0]}..{TARGET_H_SAMPLES[-1]} ({len(TARGET_H_SAMPLES)})')


if __name__ == '__main__':
    main()