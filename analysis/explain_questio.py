import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression

if __package__ is None or __package__ == '':
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import authorship_verification as av
from questio.data_loader import _get_latin_function_words, _get_latin_verbal_endings, load_corpus
from questio.features import (
    FeatureSetReductor,
    FeaturesCharNGram,
    FeaturesDEP,
    FeaturesDistortedView,
    FeaturesFunctionWords,
    FeaturesMendenhall,
    FeaturesPOST,
    FeaturesPunctuation,
    FeaturesSentenceLength,
    FeaturesSyllabicQuantities,
    FeaturesVerbalEndings,
    HstackFeatureSet,
)


DEFAULT_OUTPUT_PREFIX = 'results/explanations/questio_explanations'
DEFAULT_QUERY = av.DEFAULT_TEST_SELECTION


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate global and local feature explanations for a verification query document.'
    )
    parser.add_argument('--query', default=DEFAULT_QUERY, help='Document substring used to identify the query document.')
    parser.add_argument('--target', default=av.TARGET, help='Target author for binary verification.')
    parser.add_argument('--cache-file', default=av.DEFAULT_CACHE_FILE, help='Light cache file to use.')
    parser.add_argument('--output-prefix', default=DEFAULT_OUTPUT_PREFIX, help='Prefix for the output CSV files.')
    parser.add_argument('--top-k', type=int, default=100, help='How many rows to save for each explanation list.')
    parser.add_argument(
        '--non-dantean',
        action='store_true',
        help='Return the strongest anti-target explanations instead of the strongest pro-target ones.',
    )
    parser.add_argument('--C', type=float, required=True, help='Fixed LogisticRegression C hyperparameter.')
    parser.add_argument(
        '--class-weight',
        default='balanced',
        choices=['balanced', 'none'],
        help='Fixed LogisticRegression class_weight hyperparameter.',
    )
    parser.add_argument('--function-words', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['function_words'])
    parser.add_argument('--verbal-endings', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['verbal_endings'])
    parser.add_argument('--mendenhall', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['mendenhall'])
    parser.add_argument('--dvsa', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['dvsa'])
    parser.add_argument('--dvma', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['dvma'])
    parser.add_argument('--dvex', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['dvex'])
    parser.add_argument('--sentence-length', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['sentence_length'])
    parser.add_argument('--pos', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['pos'])
    parser.add_argument('--dep', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['dep'])
    parser.add_argument('--punctuation', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['punctuation'])
    parser.add_argument('--char', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['char'])
    parser.add_argument('--syllabic-quantities', action=argparse.BooleanOptionalAction, default=av.FEATURE_FLAG_DEFAULTS['syllabic_quantities'])
    return parser.parse_args()


def normalize_query(query):
    query = query.strip().lower()
    if 'questio' in query and 'quaestio' not in query:
        query = query.replace('questio', 'quaestio')
    return query


def configure_feature_flags(args):
    av.ENABLED_FEATURE_FLAGS = {
        'function_words': args.function_words,
        'verbal_endings': args.verbal_endings,
        'mendenhall': args.mendenhall,
        'dvsa': args.dvsa,
        'dvma': args.dvma,
        'dvex': args.dvex,
        'sentence_length': args.sentence_length,
        'pos': args.pos,
        'dep': args.dep,
        'punctuation': args.punctuation,
        'char': args.char,
        'syllabic_quantities': args.syllabic_quantities,
    }
    if not any(av.ENABLED_FEATURE_FLAGS.values()):
        raise ValueError('At least one feature vectorizer must be enabled.')


def build_enabled_vectorizers():
    latin_function_words = _get_latin_function_words()
    latin_verbal_endings = _get_latin_verbal_endings()

    function_words_vectorizer = FeaturesFunctionWords(function_words=latin_function_words, ngram_range=(1, 1))
    verbal_endings_vectorizer = FeaturesVerbalEndings(verbal_endings=list(set(latin_verbal_endings)))
    mendenhall_vectorizer = FeaturesMendenhall(upto=20)
    words_masker_sa = FeaturesDistortedView(function_words=latin_function_words, method='DVSA')
    words_masker_ma = FeaturesDistortedView(function_words=latin_function_words, method='DVMA')
    words_masker_ex = FeaturesDistortedView(function_words=latin_function_words, method='DVEX')
    sentence_len_extractor = FeaturesSentenceLength()
    pos_vectorizer = FeaturesPOST(n=(1, 3))
    dep_vectorizer = FeaturesDEP(n=(1, 3))
    punct_vectorizer = FeaturesPunctuation(ngram_range=(1, 1))
    char_extractor = FeaturesCharNGram(n=(1, 3))
    syllabic_quant_extractor = FeaturesSyllabicQuantities()

    vectorizer_builders = [
        ('function_words', function_words_vectorizer),
        ('verbal_endings', verbal_endings_vectorizer),
        ('mendenhall', mendenhall_vectorizer),
        ('dvsa', words_masker_sa),
        ('dvma', words_masker_ma),
        ('dvex', words_masker_ex),
        ('sentence_length', sentence_len_extractor),
        ('pos', pos_vectorizer),
        ('dep', dep_vectorizer),
        ('punctuation', punct_vectorizer),
        ('char', char_extractor),
        ('syllabic_quantities', syllabic_quant_extractor),
    ]
    return [vectorizer for flag, vectorizer in vectorizer_builders if av.ENABLED_FEATURE_FLAGS.get(flag, False)]


def feature_family(vectorizer):
    return str(vectorizer).split(' [', 1)[0]


def raw_feature_names(vectorizer):
    base = getattr(vectorizer, 'vectorizer', None)
    if base is not None and hasattr(base, 'get_feature_names_out'):
        return np.asarray(base.get_feature_names_out(), dtype=object)
    if hasattr(vectorizer, 'get_feature_names_out'):
        return np.asarray(vectorizer.get_feature_names_out(), dtype=object)
    raise AttributeError(f'Cannot recover feature names for {vectorizer}')


def selected_feature_names(reductor):
    names = raw_feature_names(reductor.feature_extractor)
    support = reductor.feat_sel.get_support(indices=True)
    return names[support]


def flatten_row(matrix):
    if issparse(matrix):
        return matrix.toarray().ravel()
    return np.asarray(matrix).ravel()


def find_query_index(filenames, query):
    matches = [i for i, filename in enumerate(filenames) if query in filename.lower()]
    if not matches:
        raise ValueError(f'No documents matched query selector {query!r}.')
    if len(matches) > 1:
        sample = ', '.join(filenames[i] for i in matches[:5])
        raise ValueError(f'Query selector {query!r} matched multiple documents: {sample}')
    return matches[0]


def fit_explainability_stack(dev, test):
    vectorizers = build_enabled_vectorizers()
    hstacker = HstackFeatureSet(vectorizers)

    orig_y_dev = list(dev.y)
    orig_groups_dev = list(dev.groups)
    y_test = list(test.y)

    feature_sets_dev = []
    feature_sets_test = []
    feature_info = []
    groups_dev_oversampled = None
    y_dev_oversampled = None

    for vectorizer in vectorizers:
        print(f'\nExtracting {vectorizer}')
        reductor = FeatureSetReductor(vectorizer, k_ratio=av.K_RATIO)
        features_dev = reductor.fit_transform(dev.X, orig_y_dev)
        features_test = reductor.transform(test.X)

        if av.OVERSAMPLE:
            (
                features_dev,
                y_dev_oversampled,
                _features_test_oversampled,
                _y_test_oversampled,
                groups_dev_oversampled,
            ) = reductor.oversample_DRO(
                Xtr=features_dev,
                ytr=orig_y_dev,
                Xte=features_test,
                yte=y_test,
                groups=orig_groups_dev,
                rebalance_ratio=av.REBALANCE_RATIO,
            )
        else:
            y_dev_oversampled = np.asarray(orig_y_dev)
            groups_dev_oversampled = list(orig_groups_dev)

        feature_sets_dev.append(features_dev)
        feature_sets_test.append(features_test)

        family = feature_family(vectorizer)
        for raw_name in selected_feature_names(reductor):
            feature_info.append({
                'feature': str(raw_name),
                'family': family,
            })

    X_dev = hstacker._hstack(feature_sets_dev)
    X_test = hstacker._hstack(feature_sets_test)
    return X_dev, X_test, np.asarray(y_dev_oversampled), groups_dev_oversampled, feature_info


def build_rows(feature_info, feature_values, weights):
    rows = []
    for index, (info, value, weight) in enumerate(zip(feature_info, feature_values, weights)):
        local_score = float(value * weight)
        rows.append({
            'Feature': info['feature'],
            'Family': info['family'],
            'Feature value': float(value),
            'Weight': float(weight),
            'Local score': local_score,
            '_index': index,
        })
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ['Rank', 'Feature', 'Family', 'Feature value', 'Weight', 'Local score']
    with path.open('w', newline='') as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({
                'Rank': rank,
                'Feature': row['Feature'],
                'Family': row['Family'],
                'Feature value': row['Feature value'],
                'Weight': row['Weight'],
                'Local score': row['Local score'],
            })


def explanation_mode_label(non_dantean):
    return 'non_dantean' if non_dantean else 'dantean'


def select_global_rows(rows, top_k, non_dantean):
    active_rows = [row for row in rows if row['Feature value'] > 0.0]
    if non_dantean:
        active_rows.sort(key=lambda row: (row['Weight'], -row['Feature value'], row['_index']))
    else:
        active_rows.sort(key=lambda row: (-row['Feature value'], -row['Weight'], row['_index']))
    return active_rows[:top_k]


def select_local_rows(rows, top_k, non_dantean):
    if non_dantean:
        active_rows = [row for row in rows if row['Local score'] < 0.0]
        active_rows.sort(key=lambda row: (row['Local score'], row['Weight'], row['_index']))
    else:
        active_rows = [row for row in rows if row['Local score'] > 0.0]
        active_rows.sort(key=lambda row: (-row['Local score'], -row['Weight'], row['_index']))
    return active_rows[:top_k]


def print_preview(title, rows, score_key, top_k=10):
    print()
    print(title)
    print('-' * len(title))
    for rank, row in enumerate(rows[:top_k], start=1):
        print(f"{rank}\t{row['Feature']}\t{row['Family']}\t{row[score_key]:.6f}")


def main():
    args = parse_args()
    query = normalize_query(args.query)
    configure_feature_flags(args)

    av.LIGHT_CACHE_FILE = av._normalize_cache_file(args.cache_file)
    av.TARGET = args.target

    documents, authors, filenames = load_corpus(
        path='./Quaestio-corpus',
        remove_epistles=False,
        remove_test=False,
        remove_egloghe=False,
        remove_anonymus_files=True,
        remove_monarchia=False,
    )
    filenames = [filename + '_0' for filename in filenames]

    query_index = find_query_index(filenames, query)
    query_filename = filenames[query_index]

    processed_documents = av.get_processed_documents(documents, filenames, cache_file=av.LIGHT_CACHE_FILE)
    documents = [processed_documents[filename] for filename in filenames]
    y = [1 if author.rstrip() == args.target else 0 for author in authors]

    dev, test = av.LOO_split(query_index, documents, y, documents[query_index], y[query_index], filenames)
    dev, test = av.segment_data(dev, test)
    dev = av.get_processed_segments(processed_documents, dev, dataset='training')
    test = av.get_processed_segments(processed_documents, test, dataset='test')

    X_dev, X_test, y_dev, _groups_dev, feature_info = fit_explainability_stack(dev, test)

    class_weight = None if args.class_weight == 'none' else args.class_weight
    clf = LogisticRegression(
        random_state=av.RANDOM_STATE,
        max_iter=5000,
        C=args.C,
        class_weight=class_weight,
    )
    clf.fit(X_dev, y_dev)

    weights = np.asarray(clf.coef_).ravel()
    feature_values = flatten_row(X_test)
    rows = build_rows(feature_info, feature_values, weights)

    global_rows = select_global_rows(rows, args.top_k, args.non_dantean)
    local_rows = select_local_rows(rows, args.top_k, args.non_dantean)

    output_prefix = Path(args.output_prefix)
    mode_label = explanation_mode_label(args.non_dantean)
    global_path = output_prefix.with_suffix('')
    global_path = global_path.parent / f'{global_path.name}.{mode_label}.global.csv'
    local_path = output_prefix.with_suffix('')
    local_path = local_path.parent / f'{local_path.name}.{mode_label}.local.csv'

    write_rows(global_path, global_rows)
    write_rows(local_path, local_rows)

    print(f'Query document: {query_filename[:-2]}')
    print(f'Classifier hyperparameters: C={args.C}, class_weight={class_weight}')
    print(f'Explanation polarity: {"non-Dantean" if args.non_dantean else "Dantean"}')
    print(f'Saved global explanations to {global_path}')
    print(f'Saved local explanations to {local_path}')

    print_preview(
        'Top global non-Dantean explanations' if args.non_dantean else 'Top global Dantean explanations',
        global_rows,
        'Weight' if args.non_dantean else 'Feature value',
    )
    print_preview(
        'Top local non-Dantean explanations' if args.non_dantean else 'Top local Dantean explanations',
        local_rows,
        'Local score',
    )


if __name__ == '__main__':
    main()
