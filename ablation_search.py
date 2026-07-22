import argparse
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


DEFAULT_PYTHON_BIN = os.environ.get('PYTHON_BIN', 'python')
DEFAULT_MAIN_SCRIPT = os.environ.get('MAIN_SCRIPT', 'authorship_verification.py')
DEFAULT_TEST_SELECTION = os.environ.get('TEST_SELECTION', 'loo')
DEFAULT_CACHE_FILE = os.environ.get('CACHE_FILE', 'light_processed_docs3.7.7.uvnorm.pkl')
DEFAULT_RESULT_PREFIX = os.environ.get('RESULT_PREFIX', 'feature_ablation')
DEFAULT_TARGET_AUTHOR = os.environ.get('TARGET_AUTHOR', 'Dante')
DEFAULT_RESULTS_DIR = Path(os.environ.get('RESULTS_DIR', 'results/AV_res_noTolomeo'))

DEFAULT_FEATURES = [
    'function-words',
    'verbal-endings',
    'mendenhall',
    'dvma',
    'dvex',
    'sentence-length',
    'pos',
    'dep',
    'char',
]
DEFAULT_DISABLED_FEATURES = [
    'dvsa',
    'punctuation',
    'syllabic-quantities',
]
SUMMARY_SUFFIX = '.summary.txt'
EPS = 1e-12


@dataclass(frozen=True)
class ExperimentScore:
    result_name: str
    removed_features: tuple[str, ...]
    f1: float
    soft_f1: float


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run greedy backward feature ablation for authorship verification.'
    )
    parser.add_argument('--python-bin', default=DEFAULT_PYTHON_BIN)
    parser.add_argument('--main-script', default=DEFAULT_MAIN_SCRIPT)
    parser.add_argument('--test-selection', default=DEFAULT_TEST_SELECTION)
    parser.add_argument('--cache-file', default=DEFAULT_CACHE_FILE)
    parser.add_argument('--result-prefix', default=DEFAULT_RESULT_PREFIX)
    parser.add_argument('--target-author', default=DEFAULT_TARGET_AUTHOR)
    parser.add_argument('--results-dir', default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument('--features', nargs='+', default=DEFAULT_FEATURES)
    parser.add_argument('--disabled-features', nargs='*', default=DEFAULT_DISABLED_FEATURES)
    parser.add_argument('--force', action='store_true', help='Rerun experiments even if results already exist.')
    return parser.parse_args()


def normalize_feature_list(features):
    normalized = []
    seen = set()
    for feature in features:
        feature = feature.strip()
        if not feature or feature in seen:
            continue
        normalized.append(feature)
        seen.add(feature)
    return normalized


def result_name_for(prefix, removed_features):
    if not removed_features:
        return f'{prefix}.all'
    removed_suffix = '__'.join(
        feature.replace('-', '_') for feature in sorted(removed_features)
    )
    return f'{prefix}.without_{removed_suffix}'


def summary_path_for(results_dir, result_name):
    return Path(results_dir) / f'{result_name}{SUMMARY_SUFFIX}'


def csv_path_for(results_dir, result_name):
    return Path(results_dir) / f'{result_name}.csv'


def parse_summary_metrics(summary_path):
    metrics = {}
    with open(summary_path, 'r') as fin:
        for line in fin:
            if ':' not in line:
                continue
            metric, value = line.strip().split(':', 1)
            metric = metric.strip()
            value = value.strip()
            try:
                metrics[metric] = float(value)
            except ValueError:
                continue

    if 'F1' not in metrics or 'Soft F1' not in metrics:
        raise ValueError(f'Missing F1 or Soft F1 in {summary_path}')
    return metrics


def is_better(candidate, incumbent):
    if candidate.f1 > incumbent.f1 + EPS:
        return True
    if math.isclose(candidate.f1, incumbent.f1, rel_tol=0.0, abs_tol=EPS):
        return candidate.soft_f1 > incumbent.soft_f1 + EPS
    return False


def load_experiment_score(results_dir, result_name, removed_features):
    summary_path = summary_path_for(results_dir, result_name)
    metrics = parse_summary_metrics(summary_path)
    return ExperimentScore(
        result_name=result_name,
        removed_features=tuple(sorted(removed_features)),
        f1=metrics['F1'],
        soft_f1=metrics['Soft F1'],
    )


def build_command(args, candidate_features, disabled_features, enabled_features, result_name):
    feature_flags = []
    enabled_set = set(enabled_features)
    for feature in candidate_features:
        prefix = '--' if feature in enabled_set else '--no-'
        feature_flags.append(f'{prefix}{feature}')
    for feature in disabled_features:
        feature_flags.append(f'--no-{feature}')

    return [
        args.python_bin,
        args.main_script,
        '--test',
        args.test_selection,
        '--cache-file',
        args.cache_file,
        '--results',
        result_name,
        '--target',
        args.target_author,
        *feature_flags,
    ]


def ensure_experiment(args, candidate_features, disabled_features, removed_features):
    removed_features = tuple(sorted(removed_features))
    enabled_features = [feature for feature in candidate_features if feature not in removed_features]
    result_name = result_name_for(args.result_prefix, removed_features)
    summary_path = summary_path_for(args.results_dir, result_name)
    csv_path = csv_path_for(args.results_dir, result_name)

    if not args.force and summary_path.exists() and csv_path.exists():
        print(f'Skipping existing experiment: {result_name}')
        return load_experiment_score(args.results_dir, result_name, removed_features)

    cmd = build_command(args, candidate_features, disabled_features, enabled_features, result_name)
    print('\n============================================================')
    print(f'Running: {result_name}')
    print(f'Enabled features: {", ".join(enabled_features)}')
    print('============================================================')
    subprocess.run(cmd, check=True)
    return load_experiment_score(args.results_dir, result_name, removed_features)


def greedy_ablation_search(args):
    candidate_features = normalize_feature_list(args.features)
    disabled_features = normalize_feature_list(args.disabled_features)
    overlap = set(candidate_features) & set(disabled_features)
    if overlap:
        raise ValueError(f'Features cannot be both candidate and disabled: {sorted(overlap)}')
    if not candidate_features:
        raise ValueError('At least one candidate feature is required.')

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)

    removed_features = tuple()
    best_score = ensure_experiment(args, candidate_features, disabled_features, removed_features)
    step = 0

    while True:
        remaining = [feature for feature in candidate_features if feature not in removed_features]
        if len(remaining) <= 1:
            print('\nStopping: only one candidate feature remains.')
            break

        print('\n------------------------------------------------------------')
        print(f'Step {step}')
        print(f'Current best: {best_score.result_name} | F1={best_score.f1:.6f} | Soft F1={best_score.soft_f1:.6f}')
        print(f'Current feature set: {", ".join(remaining)}')
        print('------------------------------------------------------------')

        ablated_scores = []
        for feature in remaining:
            trial_removed = tuple(sorted((*removed_features, feature)))
            score = ensure_experiment(args, candidate_features, disabled_features, trial_removed)
            ablated_scores.append(score)

        challenger = best_score
        for score in ablated_scores:
            if is_better(score, challenger):
                challenger = score

        if challenger is best_score:
            print('\nNo ablated configuration improved over the incumbent. Search finished.')
            break

        removed_features = challenger.removed_features
        best_score = challenger
        step += 1
        print(
            '\nPromoting ablation: '
            f'{best_score.result_name} | F1={best_score.f1:.6f} | Soft F1={best_score.soft_f1:.6f}'
        )

    final_features = [feature for feature in candidate_features if feature not in best_score.removed_features]
    print('\nFinal best configuration:')
    print(f'Result file: {best_score.result_name}')
    print(f'Enabled features: {", ".join(final_features)}')
    print(f'Removed features: {", ".join(best_score.removed_features) if best_score.removed_features else "(none)"}')
    print(f'F1={best_score.f1:.6f}')
    print(f'Soft F1={best_score.soft_f1:.6f}')


if __name__ == '__main__':
    greedy_ablation_search(parse_args())
