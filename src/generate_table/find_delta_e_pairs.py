
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

SIMPLE_COLUMNS = [
    'color_a_id',
    'color_a_axis',
    'color_a_value',
    'color_b_id',
    'color_b_axis',
    'color_b_value',
    'mixed_L',
    'mixed_a',
    'mixed_b',
]
LAB_COLUMNS = ['mixed_L', 'mixed_a', 'mixed_b']


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Find row pairs in a generated mix table whose Delta E76 is below a threshold.'
    )
    parser.add_argument('--input-csv', default='outputs/aaa_final/generated_interpolated_mix_table_simple.csv')
    parser.add_argument('--output-csv', default='outputs/aaa_final/generated_interpolated_mix_table_delta_e_lt5_pairs.csv')
    parser.add_argument('--summary-json', default='outputs/aaa_final/generated_interpolated_mix_table_delta_e_lt5_pairs.summary.json')
    parser.add_argument('--threshold', type=float, default=5.0)
    parser.add_argument('--chunk-size', type=int, default=512)
    return parser


def find_delta_e_pairs(args: argparse.Namespace) -> dict[str, Any]:
    input_path = Path(args.input_csv)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    missing = [column for column in SIMPLE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f'{input_path} is missing required columns: {missing}')

    labs = df[LAB_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(labs).all():
        bad_rows = np.where(~np.isfinite(labs).all(axis=1))[0][:10].tolist()
        raise ValueError(f'Lab columns contain non-finite values. Example row indices: {bad_rows}')

    threshold = float(args.threshold)
    if threshold <= 0:
        raise ValueError('--threshold must be > 0')
    chunk_size = int(args.chunk_size)
    if chunk_size <= 0:
        raise ValueError('--chunk-size must be > 0')

    fieldnames = ['row_i', 'row_j', 'delta_e76']
    fieldnames += [f'left_{column}' for column in SIMPLE_COLUMNS]
    fieldnames += [f'right_{column}' for column in SIMPLE_COLUMNS]

    pair_count = 0
    min_delta = None
    max_delta = None
    n = len(df)
    with output_path.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        for start in tqdm(range(0, n, chunk_size), desc='pairwise_delta_e', ncols=100):
            end = min(start + chunk_size, n)
            block = labs[start:end]
            delta = block[:, None, :] - labs[None, :, :]
            dist = np.sqrt(np.sum(delta * delta, axis=2))
            row_offsets, col_indices = np.nonzero(dist < threshold)
            if row_offsets.size == 0:
                continue

            row_indices = row_offsets + start
            keep = col_indices > row_indices
            row_indices = row_indices[keep]
            col_indices = col_indices[keep]
            distances = dist[row_offsets[keep], col_indices]

            for row_i, row_j, distance in zip(row_indices, col_indices, distances):
                left = df.iloc[int(row_i)]
                right = df.iloc[int(row_j)]
                row = {
                    'row_i': int(row_i),
                    'row_j': int(row_j),
                    'delta_e76': round(float(distance), 6),
                }
                row.update({f'left_{column}': left[column] for column in SIMPLE_COLUMNS})
                row.update({f'right_{column}': right[column] for column in SIMPLE_COLUMNS})
                writer.writerow(row)

            pair_count += int(len(distances))
            if len(distances):
                batch_min = float(np.min(distances))
                batch_max = float(np.max(distances))
                min_delta = batch_min if min_delta is None else min(min_delta, batch_min)
                max_delta = batch_max if max_delta is None else max(max_delta, batch_max)

    summary = {
        'input_csv': str(input_path),
        'output_csv': str(output_path),
        'threshold': threshold,
        'rows': n,
        'candidate_unordered_pairs': n * (n - 1) // 2,
        'matching_pairs': pair_count,
        'min_delta_e76': None if min_delta is None else round(min_delta, 6),
        'max_delta_e76': None if max_delta is None else round(max_delta, 6),
    }
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        summary['summary_json'] = str(summary_path)
    return summary


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = find_delta_e_pairs(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
