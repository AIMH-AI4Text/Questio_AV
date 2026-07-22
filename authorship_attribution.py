import argparse
import csv
import os
import pickle
import time
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import get_context

# Keep BLAS/OpenMP thread pools under control when we parallelize at the
# leave-one-out loop level. External environment variables still take priority.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np
from nltk import sent_tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from tqdm import tqdm

from questio.data_loader import load_corpus, _get_latin_function_words, _get_latin_verbal_endings
from questio.features import (
    FeatureSetReductor,
    FeaturesCharNGram,
    FeaturesDEP,
    FeaturesDistortedView,
    FeaturesFunctionWords,
    FeaturesMendenhall,
    FeaturesPOST,
    FeaturesSentenceLength,
    FeaturesVerbalEndings,
    HstackFeatureSet,
)
from questio.light_docs import LightDoc
from questio.splitting import Segmentation


DEFAULT_CACHE_FILE = '.cache/light_processed_docs3.7.7.uvnorm.pkl'
DEFAULT_TEST_SELECTION = 'dante - quaestio'
DEFAULT_RESULTS_NAME = 'Attribution.nocalib'
FEATURE_FLAG_DEFAULTS = {
    'function_words': False,
    'verbal_endings': True,
    'mendenhall': True,
    'dvsa': False,
    'dvma': False,
    'dvex': True,
    'sentence_length': True,
    'pos': True,
    'dep': False,
    'punctuation': False,
    'char': True,
    'syllabic_quantities': False,
}

LIGHT_CACHE_FILE = DEFAULT_CACHE_FILE
N_JOBS = 75
SEGMENT_MIN_TOKEN_SIZE = 400
RANDOM_STATE = 0
K_RATIO = 1.0
RESULT_DIR = 'results/AA_res_noTolomeo'
OUT_RESULT_FILE = DEFAULT_RESULTS_NAME
OUT_RESULT_SUMMARY_FILE = OUT_RESULT_FILE + '.summary'
GLOBAL_TUNING_FOLDS = 3
SAFE_AUTHOR_MIN_DOCS = 3

TEST_DOCUMENT = DEFAULT_TEST_SELECTION
TEST_SELECTION = DEFAULT_TEST_SELECTION
ONLY_ONE_TEST = True
REMOVE_MONO_AUTHORS = False
ENABLED_FEATURE_FLAGS = FEATURE_FLAG_DEFAULTS.copy()
RUN_AUTHOR_LABELS = ()
TUNED_MODEL_PARAMS = None
TUNING_INFO = {}

_PARALLEL_DOCUMENTS = None
_PARALLEL_AUTHORS = None
_PARALLEL_FILENAMES = None
_PARALLEL_PROCESSED_DOCUMENTS = None
_PARALLEL_AUTHOR_LABELS = None
_PARALLEL_MODEL_PARAMS = None


@dataclass
class SplitData:
    X: list
    y: list
    groups: list
    fragment_spans: dict = field(default_factory=dict)


def _normalize_cache_file(cache_file):
    return cache_file if os.path.dirname(cache_file) else os.path.join('.cache', cache_file)


def _is_questio(filename):
    return ' quaestio' in filename.lower()


def _display_doc_name(filename):
    return filename[:-2] if filename.endswith('_0') else filename


def _group_to_document_key(group):
    return group.rsplit('_', 1)[0]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run multiclass authorship attribution experiments with configurable feature sets.'
    )
    parser.add_argument(
        '--test',
        default=DEFAULT_TEST_SELECTION,
        help='Document substring to test, or "loo" to run leave-one-out on all non-singleton authors.',
    )
    parser.add_argument(
        '--results',
        default=DEFAULT_RESULTS_NAME,
        help='Base name for the CSV results file; the summary name is deduced from this value.',
    )
    parser.add_argument(
        '--cache-file',
        default=DEFAULT_CACHE_FILE,
        help='Cache file to use. If only a filename is provided, it is resolved inside .cache/.',
    )
    parser.add_argument(
        '--remove-mono-authors',
        action='store_true',
        help='Remove from the outset all authors with only one document in the loaded corpus.',
    )

    parser.add_argument('--function-words', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['function_words'])
    parser.add_argument('--verbal-endings', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['verbal_endings'])
    parser.add_argument('--mendenhall', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['mendenhall'])
    parser.add_argument('--dvsa', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['dvsa'])
    parser.add_argument('--dvma', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['dvma'])
    parser.add_argument('--dvex', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['dvex'])
    parser.add_argument('--sentence-length', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['sentence_length'])
    parser.add_argument('--pos', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['pos'])
    parser.add_argument('--dep', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['dep'])
    parser.add_argument('--punctuation', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['punctuation'])
    parser.add_argument('--char', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['char'])
    parser.add_argument('--syllabic-quantities', action=argparse.BooleanOptionalAction, default=FEATURE_FLAG_DEFAULTS['syllabic_quantities'])
    return parser.parse_args()


def configure_run(args):
    global LIGHT_CACHE_FILE
    global OUT_RESULT_FILE
    global OUT_RESULT_SUMMARY_FILE
    global TEST_DOCUMENT
    global TEST_SELECTION
    global ONLY_ONE_TEST
    global REMOVE_MONO_AUTHORS
    global ENABLED_FEATURE_FLAGS

    TEST_SELECTION = args.test.strip().lower()
    if 'questio' in TEST_SELECTION and 'quaestio' not in TEST_SELECTION:
        TEST_SELECTION = TEST_SELECTION.replace('questio', 'quaestio')
    if TEST_SELECTION == 'loo':
        TEST_DOCUMENT = ''
        ONLY_ONE_TEST = False
    else:
        TEST_DOCUMENT = TEST_SELECTION
        ONLY_ONE_TEST = True

    REMOVE_MONO_AUTHORS = args.remove_mono_authors
    LIGHT_CACHE_FILE = _normalize_cache_file(args.cache_file)
    OUT_RESULT_FILE = args.results
    OUT_RESULT_SUMMARY_FILE = OUT_RESULT_FILE + '.summary'
    ENABLED_FEATURE_FLAGS = {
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

    if not any(ENABLED_FEATURE_FLAGS.values()):
        raise ValueError('At least one feature vectorizer must be enabled.')


def get_processed_documents(documents, filenames, cache_file=LIGHT_CACHE_FILE):
    print('Processing documents.\n')

    if os.path.exists(cache_file):
        print(f'Loading cache from {cache_file}')
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        missing = [filename for filename in filenames if filename not in cache]
        if missing:
            sample = ', '.join(missing[:5])
            raise KeyError(f'missing {len(missing)} documents in cache {sample}')
        return {filename: cache[filename] for filename in filenames}

    import spacy

    nlp = spacy.load('la_core_web_lg')
    nlp.max_length = max(len(document) for document in documents)

    print('Processing docs.\n')
    cache = {}
    for filename, document in tqdm(zip(filenames, documents), total=len(documents), desc='spacy processing'):
        cache[filename] = LightDoc.from_spacy(nlp(document))

    cache_parent = os.path.dirname(cache_file)
    if cache_parent:
        os.makedirs(cache_parent, exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f'Light cache stored in {cache_file}\n')
    return {filename: cache[filename] for filename in filenames}


def find_segment(segment, processed_document):
    start_segment = sent_tokenize(segment)[0]
    start_idx = processed_document.text.find(start_segment)
    end_idx = start_idx + len(segment)

    processed_seg = processed_document.char_span(start_idx, end_idx, alignment_mode='expand')
    if not processed_seg:
        processed_seg = processed_document.char_span(start_idx, end_idx - 1, alignment_mode='expand')
    return processed_seg


def get_processed_segments(processed_docs, split_data, dataset=''):
    print(f'Extracting processed {dataset} segments.')

    processed_X = []
    fragment_char_spans = split_data.fragment_spans or {}
    for segment, group in tqdm(zip(split_data.X, split_data.groups), total=len(split_data.X), desc='Progress'):
        document_key = _group_to_document_key(group)
        ent_doc_processed = processed_docs[document_key]

        if group.endswith('_0_0'):
            processed_X.append(ent_doc_processed)
            continue

        span = fragment_char_spans.get(group)
        if span is not None:
            start_idx, end_idx = span
            processed_segment = ent_doc_processed.char_span(start_idx, end_idx, alignment_mode='expand')
        else:
            processed_segment = find_segment(segment, ent_doc_processed)

        if not processed_segment:
            processed_segment = find_segment(segment, ent_doc_processed)

        processed_X.append(processed_segment)

    return SplitData(
        X=processed_X,
        y=split_data.y,
        groups=split_data.groups,
        fragment_spans=split_data.fragment_spans,
    )


def segment_training_data(split_data):
    segmentator = Segmentation(
        split_policy='by_sentence',
        tokens_per_fragment=SEGMENT_MIN_TOKEN_SIZE,
        keep_full=True,
    )
    splitted_docs = segmentator.fit_transform(
        documents=split_data.X,
        authors=split_data.y,
        filenames=split_data.groups,
    )
    return SplitData(
        X=splitted_docs[0],
        y=splitted_docs[1],
        groups=segmentator.groups,
        fragment_spans=segmentator.fragment_char_spans,
    )


def build_feature_extractors():
    latin_function_words = _get_latin_function_words()
    latin_verbal_endings = _get_latin_verbal_endings()

    function_words_vectorizer = FeaturesFunctionWords(function_words=latin_function_words, ngram_range=(1, 1))
    verbal_endings_vectorizer = FeaturesVerbalEndings(verbal_endings=list(set(latin_verbal_endings)))
    mendenhall_vectorizer = FeaturesMendenhall(upto=20)
    words_masker_SA = FeaturesDistortedView(function_words=latin_function_words, method='DVSA')
    words_masker_MA = FeaturesDistortedView(function_words=latin_function_words, method='DVMA')
    words_masker_EX = FeaturesDistortedView(function_words=latin_function_words, method='DVEX')
    sentence_len_extractor = FeaturesSentenceLength()
    pos_vectorizer = FeaturesPOST(n=(1, 3))
    dep_vectorizer = FeaturesDEP(n=(1, 3))
    char_extractor = FeaturesCharNGram(n=(1, 3))

    vectorizer_builders = [
        ('function_words', function_words_vectorizer),
        ('verbal_endings', verbal_endings_vectorizer),
        ('mendenhall', mendenhall_vectorizer),
        ('dvsa', words_masker_SA),
        ('dvma', words_masker_MA),
        ('dvex', words_masker_EX),
        ('sentence_length', sentence_len_extractor),
        ('pos', pos_vectorizer),
        ('dep', dep_vectorizer),
        ('char', char_extractor),
    ]
    return [vectorizer for flag, vectorizer in vectorizer_builders if ENABLED_FEATURE_FLAGS.get(flag, False)]


def fit_feature_stack(train_docs, y_train):
    print('Extracting feature vectors for training.')
    feature_extractors = build_feature_extractors()
    reductors = []
    feature_sets = []

    for feature_extractor in feature_extractors:
        print('\nExtracting', feature_extractor)
        reductor = FeatureSetReductor(feature_extractor, k_ratio=K_RATIO)
        feature_matrix = reductor.fit_transform(train_docs, y_train)
        print(
            f'Feature family size: {feature_extractor} -> '
            f'{reductor.features_in} raw features, {feature_matrix.shape[1]} selected features'
        )
        feature_sets.append(feature_matrix)
        reductors.append(reductor)

    stacked = HstackFeatureSet()._hstack(feature_sets)
    print('X_train_stacked shape:', stacked.shape)
    return reductors, stacked, tuple(feature_extractors)


def macro_f1_from_predictions(estimator, X, y_true):
    y_pred = estimator.predict(X)
    return f1_score(y_true, y_pred, average='macro', zero_division=1)


def transform_feature_stack(reductors, documents):
    print('Extracting feature vectors for test documents.')
    feature_sets = [reductor.transform(documents) for reductor in reductors]
    stacked = HstackFeatureSet()._hstack(feature_sets)
    print('X_test_stacked shape:', stacked.shape)
    return stacked


def get_test_indices(authors, filenames):
    author_counts = Counter(authors)

    if TEST_DOCUMENT:
        indices = [i for i, filename in enumerate(filenames) if TEST_DOCUMENT in filename.lower()]
        if not indices:
            raise ValueError(f'No documents matched test selector {TEST_DOCUMENT!r}.')

        for i in indices:
            if not _is_questio(filenames[i]) and author_counts[authors[i]] < 2:
                raise ValueError(
                    f'Cannot test {_display_doc_name(filenames[i])!r}: author {authors[i]!r} has only one document, '
                    'so the class would disappear from training.'
                )
        return indices

    return [
        i
        for i, filename in enumerate(filenames)
        if not _is_questio(filename) and author_counts[authors[i]] >= 2
    ]


def build_global_tuning_subset(authors, filenames, excluded_indices=()):
    excluded_indices = set(excluded_indices)
    candidate_indices = [
        i
        for i, filename in enumerate(filenames)
        if i not in excluded_indices and not _is_questio(filename)
    ]
    candidate_counts = Counter(authors[i] for i in candidate_indices)
    safe_authors = sorted(
        author for author, count in candidate_counts.items() if count >= SAFE_AUTHOR_MIN_DOCS
    )
    safe_indices = [i for i in candidate_indices if authors[i] in safe_authors]
    return safe_indices, candidate_counts, safe_authors


def tune_global_hyperparameters(documents, authors, filenames, processed_documents, excluded_test_indices=()):
    safe_indices, candidate_counts, safe_authors = build_global_tuning_subset(
        authors,
        filenames,
        excluded_indices=excluded_test_indices,
    )

    if len(safe_authors) < 2:
        raise ValueError(
            'The safe subset for global tuning contains fewer than two authors. '
            'Consider lowering SAFE_AUTHOR_MIN_DOCS or changing the corpus filters.'
        )

    print('Global tuning subset authors:')
    for author in safe_authors:
        print(f'  {author}: {candidate_counts[author]} documents')
    print(f'Global tuning will use {GLOBAL_TUNING_FOLDS} grouped folds.\n')

    tuning_split = SplitData(
        X=[documents[i] for i in safe_indices],
        y=[authors[i] for i in safe_indices],
        groups=[filenames[i] for i in safe_indices],
    )
    tuning_split = segment_training_data(tuning_split)
    tuning_split = get_processed_segments(processed_documents, tuning_split, dataset='global tuning')

    reductors, X_tune, feature_extractors = fit_feature_stack(tuning_split.X, tuning_split.y)
    groups_tune = [_group_to_document_key(group) for group in tuning_split.groups]

    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=5000)
    param_grid = {
        'C': np.logspace(-4, 4, 17),
        'class_weight': ['balanced', None],
    }
    cv = StratifiedGroupKFold(
        n_splits=GLOBAL_TUNING_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    grid = GridSearchCV(
        model,
        param_grid=param_grid,
        cv=cv,
        n_jobs=N_JOBS,
        scoring=macro_f1_from_predictions,
        verbose=True,
        refit=True,
    )
    grid.fit(X_tune, tuning_split.y, groups=groups_tune)

    print('Global tuning best params:', grid.best_params_)
    print('Global tuning best macro-F1:', grid.best_score_)
    print()

    return grid.best_params_, {
        'safe_authors': tuple(safe_authors),
        'safe_counts': {author: candidate_counts[author] for author in safe_authors},
        'best_score': float(grid.best_score_),
        'feature_extractors': tuple(str(extractor) for extractor in feature_extractors),
        'n_safe_documents': len(safe_indices),
        'n_safe_training_items': len(tuning_split.X),
    }


def _init_parallel_state(documents, authors, filenames, processed_documents, run_author_labels, model_params):
    global _PARALLEL_DOCUMENTS
    global _PARALLEL_AUTHORS
    global _PARALLEL_FILENAMES
    global _PARALLEL_PROCESSED_DOCUMENTS
    global _PARALLEL_AUTHOR_LABELS
    global _PARALLEL_MODEL_PARAMS

    _PARALLEL_DOCUMENTS = documents
    _PARALLEL_AUTHORS = authors
    _PARALLEL_FILENAMES = filenames
    _PARALLEL_PROCESSED_DOCUMENTS = processed_documents
    _PARALLEL_AUTHOR_LABELS = run_author_labels
    _PARALLEL_MODEL_PARAMS = model_params


def _save_probability_columns(probabilities, classes_, author_labels):
    row = {f'Proba::{author}': 0.0 for author in author_labels}
    for author, probability in zip(classes_, probabilities):
        row[f'Proba::{author}'] = float(probability)
    return row


def _run_single_test_index(i):
    documents = _PARALLEL_DOCUMENTS
    authors = _PARALLEL_AUTHORS
    filenames = _PARALLEL_FILENAMES
    processed_documents = _PARALLEL_PROCESSED_DOCUMENTS
    run_author_labels = _PARALLEL_AUTHOR_LABELS
    model_params = _PARALLEL_MODEL_PARAMS

    doc_name = filenames[i]
    print('Test document:', _display_doc_name(doc_name))
    start_time_single_iteration = time.time()
    np.random.seed(RANDOM_STATE)

    dev_indices = [
        j for j, filename in enumerate(filenames)
        if j != i and not _is_questio(filename)
    ]
    dev = SplitData(
        X=[documents[j] for j in dev_indices],
        y=[authors[j] for j in dev_indices],
        groups=[filenames[j] for j in dev_indices],
    )
    test_doc = processed_documents[doc_name]
    true_author = authors[i]

    dev = segment_training_data(dev)
    dev = get_processed_segments(processed_documents, dev, dataset='training')

    reductors, X_dev, feature_extractors = fit_feature_stack(dev.X, dev.y)
    X_test = transform_feature_stack(reductors, [test_doc])

    clf = LogisticRegression(random_state=RANDOM_STATE, max_iter=5000, **model_params)
    clf.fit(X_dev, dev.y)

    probabilities = clf.predict_proba(X_test)[0]
    predicted_author = clf.classes_[int(np.argmax(probabilities))]
    predicted_author_proba = float(np.max(probabilities))
    probability_columns = _save_probability_columns(probabilities, clf.classes_, run_author_labels)

    row = {
        'Document test': _display_doc_name(doc_name),
        'True author': true_author,
        'Predicted author': predicted_author,
        'Predicted author proba': predicted_author_proba,
        'Correct': int(predicted_author == true_author),
        'Model': 'Logistic Regressor',
        'Features': '; '.join(feature.__class__.__name__ for feature in feature_extractors),
        'Best params': str(model_params),
        **probability_columns,
    }

    return {
        'doc_name': doc_name,
        'elapsed_minutes': round((time.time() - start_time_single_iteration) / 60, 2),
        'row': row,
    }


def results_fieldnames():
    probability_columns = [f'Proba::{author}' for author in RUN_AUTHOR_LABELS]
    return [
        'Document test',
        'True author',
        'Predicted author',
        'Predicted author proba',
        'Correct',
        'Model',
        'Features',
        'Best params',
        *probability_columns,
    ]


def save_res(row, file_name):
    path = f'./{RESULT_DIR}/{file_name}.csv'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = results_fieldnames()

    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)



def sort_results_csv(file_name):
    path = f'./{RESULT_DIR}/{file_name}.csv'
    if not os.path.exists(path):
        return

    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not fieldnames or not rows:
        return

    rows.sort(key=lambda row: (row.get('True author', ''), row.get('Document test', '')))

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def save_run_summary(rows, file_name):
    summary_path = f'./{RESULT_DIR}/{file_name}.txt'
    print(f'Saving summary in {summary_path}\n')

    y_true = [row['True author'] for row in rows]
    y_pred = [row['Predicted author'] for row in rows]
    accuracy = accuracy_score(y_true, y_pred) if rows else 0.0
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=1) if rows else 0.0

    with open(summary_path, 'w', newline='') as f:
        f.write('Authorship Attribution Run Summary\n')
        f.write(f'Random seed: {RANDOM_STATE}\n')
        f.write(f'Test selection: {TEST_SELECTION}\n')
        f.write(f'Remove mono authors: {REMOVE_MONO_AUTHORS}\n')
        f.write(f'Total evaluated documents: {len(rows)}\n')
        f.write(f'Evaluated authors: {len(set(y_true))}\n')
        f.write(f'Accuracy: {accuracy:.6f}\n')
        f.write(f'Macro F1: {macro_f1:.6f}\n')
        f.write('\n')
        f.write('Global tuning\n')
        f.write(f'Grouped CV folds: {GLOBAL_TUNING_FOLDS}\n')
        f.write(f'Safe author minimum documents: {SAFE_AUTHOR_MIN_DOCS}\n')
        f.write(f'Safe tuning documents: {TUNING_INFO.get("n_safe_documents", 0)}\n')
        f.write(f'Safe tuning training items: {TUNING_INFO.get("n_safe_training_items", 0)}\n')
        f.write(f'Best macro F1: {TUNING_INFO.get("best_score", 0.0):.6f}\n')
        f.write(f'Best params: {TUNED_MODEL_PARAMS}\n')
        f.write('Safe authors:\n')
        for author in TUNING_INFO.get('safe_authors', ()): 
            count = TUNING_INFO.get('safe_counts', {}).get(author, 0)
            f.write(f'  {author}: {count}\n')
        f.write('\n')
        f.write('Enabled features:\n')
        for flag, enabled in ENABLED_FEATURE_FLAGS.items():
            if enabled:
                f.write(f'  {flag}\n')



def build_model():
    global RUN_AUTHOR_LABELS
    global TUNED_MODEL_PARAMS
    global TUNING_INFO

    print('Building authorship attribution model')
    print(f'Test selection: {TEST_SELECTION}')
    print(f'Cache file: {LIGHT_CACHE_FILE}')
    print(f'Remove mono authors: {REMOVE_MONO_AUTHORS}')
    print('Enabled features:', ', '.join(flag for flag, enabled in ENABLED_FEATURE_FLAGS.items() if enabled))

    start_time = time.time()

    documents, authors, filenames = load_corpus(
        path='./Quaestio-corpus',
        remove_epistles=False,
        remove_test=False,
        remove_egloghe=False,
        remove_anonymus_files=True,
        remove_unique_authors=REMOVE_MONO_AUTHORS,
        remove_monarchia=False,
    )
    filenames = [filename + '_0' for filename in filenames]

    author_counts = Counter(authors)
    print('Authors with one document:', sum(1 for count in author_counts.values() if count == 1))
    print('Authors with at least two documents:', sum(1 for count in author_counts.values() if count >= 2))
    print(f'Authors in safe tuning subset (at least {SAFE_AUTHOR_MIN_DOCS} documents):', sum(1 for count in author_counts.values() if count >= SAFE_AUTHOR_MIN_DOCS))

    processed_documents = get_processed_documents(
        documents,
        filenames,
        cache_file=LIGHT_CACHE_FILE,
    )

    documents = [processed_documents[filename] for filename in filenames]
    RUN_AUTHOR_LABELS = tuple(sorted(set(authors)))

    test_indices = get_test_indices(authors, filenames)
    print(f'Testing on {len(test_indices)} document(s).')

    tuning_exclusions = tuple(test_indices) if ONLY_ONE_TEST else tuple()
    TUNED_MODEL_PARAMS, TUNING_INFO = tune_global_hyperparameters(
        documents,
        authors,
        filenames,
        processed_documents,
        excluded_test_indices=tuning_exclusions,
    )

    n_workers = min(N_JOBS, len(test_indices))
    print(f'Running {len(test_indices)} attribution iterations with {n_workers} worker(s).\n')

    if n_workers <= 1:
        _init_parallel_state(documents, authors, filenames, processed_documents, RUN_AUTHOR_LABELS, TUNED_MODEL_PARAMS)
        iteration_results = [_run_single_test_index(i) for i in test_indices]
    else:
        ctx = get_context('fork')
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_parallel_state,
            initargs=(documents, authors, filenames, processed_documents, RUN_AUTHOR_LABELS, TUNED_MODEL_PARAMS),
        ) as pool:
            iteration_results = list(pool.imap(_run_single_test_index, test_indices))

    all_rows = [result['row'] for result in iteration_results]

    for row in all_rows:
        save_res(row, file_name=OUT_RESULT_FILE)

    sort_results_csv(OUT_RESULT_FILE)

    if all_rows:
        save_run_summary(all_rows, OUT_RESULT_SUMMARY_FILE)

    print(
        'Time spent for authorship attribution:',
        round((time.time() - start_time) / 60, 2),
        'minutes.',
    )


if __name__ == '__main__':
    args = parse_args()
    configure_run(args)
    build_model()
