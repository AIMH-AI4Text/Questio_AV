import argparse
import csv
from pathlib import Path


DEFAULT_RESULTS_DIR = Path('results/AV_res_noTolomeo')
DEFAULT_PREFIX = 'feature_ablation'
SUMMARY_SUFFIX = '.summary.txt'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Create a compact CSV table for ablation summary files.'
    )
    parser.add_argument('--results-dir', default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument('--prefix', default=DEFAULT_PREFIX)
    parser.add_argument(
        '--output',
        default=None,
        help='Output CSV path. Defaults to <results-dir>/<prefix>.summary_table.csv',
    )
    return parser.parse_args()


def parse_summary(summary_path):
    metrics = {}
    with open(summary_path, 'r') as fin:
        for line in fin:
            if ':' not in line:
                continue
            key, value = line.strip().split(':', 1)
            metrics[key.strip()] = value.strip()
    return metrics


def extract_ablated_features(summary_path, prefix):
    stem = summary_path.name[: -len(SUMMARY_SUFFIX)]
    all_name = f'{prefix}.all'
    without_prefix = f'{prefix}.without_'

    if stem == all_name:
        return '(none)'
    if stem.startswith(without_prefix):
        removed = stem[len(without_prefix):]
        return removed.replace('__', ', ').replace('_', '-')
    return stem


def summary_sort_key(summary_path, prefix):
    ablated = extract_ablated_features(summary_path, prefix)
    if ablated == '(none)':
        return (0, '')
    return (ablated.count(',') + 1, ablated)


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    pattern = f'{args.prefix}*{SUMMARY_SUFFIX}'
    summaries = sorted(
        results_dir.glob(pattern),
        key=lambda path: summary_sort_key(path, args.prefix),
    )

    if not summaries:
        raise SystemExit(f'No summary files found in {results_dir} for prefix {args.prefix!r}')

    output_path = Path(args.output) if args.output else results_dir / f'{args.prefix}.summary_table.csv'
    rows = []
    for summary_path in summaries:
        metrics = parse_summary(summary_path)
        rows.append({
            'ablated features': extract_ablated_features(summary_path, args.prefix),
            'F1': metrics.get('F1', ''),
            'softF1': metrics.get('Soft F1', ''),
            'FP': metrics.get('FP', ''),
            'FN': metrics.get('FN', ''),
        })

    with open(output_path, 'w', newline='') as fout:
        writer = csv.DictWriter(fout, fieldnames=['ablated features', 'F1', 'softF1', 'FP', 'FN'])
        writer.writeheader()
        writer.writerows(rows)

    print(f'Wrote {len(rows)} rows to {output_path}')


if __name__ == '__main__':
    main()
