import argparse
import os
import pickle
from pathlib import Path

if __package__ is None or __package__ == '':
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression

import authorship_verification as av
from questio.data_loader import load_corpus, _get_latin_function_words, _get_latin_verbal_endings
from questio.dro import DistributionalRandomOversampling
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
from questio.splitting import Segmentation


DEFAULT_OUTPUT = 'results/questio_heatmap/questio_w400_s1.pkl'
DEFAULT_WINDOW_SIZE = 400
DEFAULT_STRIDE = 1
DEFAULT_TEST_SAMPLES = 100


def parse_args():
    parser = argparse.ArgumentParser(
        description='Score sliding windows of the Questio with the Dante verification pipeline and store an intermediate result file.'
    )
    parser.add_argument('--query', default=av.DEFAULT_TEST_SELECTION, help='Document substring used to identify the query document.')
    parser.add_argument('--target', default=av.TARGET, help='Target author for the verifier.')
    parser.add_argument('--cache-file', default=av.DEFAULT_CACHE_FILE, help='Light cache file to use.')
    parser.add_argument('--output', default=DEFAULT_OUTPUT, help='Intermediate pickle file to create.')
    parser.add_argument('--window-size', type=int, default=DEFAULT_WINDOW_SIZE, help='Sliding window size in tokens.')
    parser.add_argument('--stride', type=int, default=DEFAULT_STRIDE, help='Sliding window stride in tokens.')
    parser.add_argument('--test-samples', type=int, default=DEFAULT_TEST_SAMPLES, help='Number of DRO test replicas per window.')
    parser.add_argument(
        '--calib',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Calibrate the verifier after model selection.',
    )
    parser.add_argument('--force', action='store_true', help='Regenerate the intermediate file even if it already exists.')
    return parser.parse_args()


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


def get_query_index(filenames, query):
    matches = [i for i, filename in enumerate(filenames) if query.lower() in filename.lower()]
    if not matches:
        raise ValueError(f'No documents matched query selector {query!r}.')
    if len(matches) > 1:
        sample = ', '.join(filenames[i] for i in matches[:5])
        raise ValueError(f'Query selector {query!r} matched multiple documents: {sample}')
    return matches[0]


def prepare_training_split(processed_documents, authors, filenames, target_author, excluded_index):
    train_indices = [
        i for i, filename in enumerate(filenames)
        if i != excluded_index and ' quaestio' not in filename.lower()
    ]

    train_docs = [processed_documents[filenames[i]] for i in train_indices]
    y_train = [1 if authors[i].rstrip() == target_author else 0 for i in train_indices]
    train_groups = [filenames[i] for i in train_indices]

    segmentator = Segmentation(
        split_policy='by_sentence',
        tokens_per_fragment=av.SEGMENT_MIN_TOKEN_SIZE,
    )
    segmented_docs, segmented_labels = segmentator.fit_transform(
        documents=train_docs,
        authors=y_train,
        filenames=train_groups,
    )
    dev = av.SplitData(
        X=segmented_docs,
        y=segmented_labels,
        groups=segmentator.groups,
        fragment_spans=segmentator.fragment_char_spans,
    )
    dev = av.get_processed_segments(processed_documents, dev, dataset='training')
    return dev


def build_query_windows(query_doc, window_size, stride):
    n_tokens = len(query_doc)
    if n_tokens < window_size:
        raise ValueError(f'Query document has only {n_tokens} tokens, which is smaller than window size {window_size}.')

    starts = list(range(0, n_tokens - window_size + 1, stride))
    windows = [query_doc[start:start + window_size] for start in starts]
    return windows, starts


def oversample_feature_set(reductor, Xtr, ytr, Xte, groups, rebalance_ratio, test_samples):
    ytr = np.asarray(ytr)
    samples = DistributionalRandomOversampling(rebalance_ratio=rebalance_ratio)._samples_to_match_ratio(ytr)
    group_roots = [group.split('_0')[0] for group in groups]
    groups_oversampled = [group_roots[i] for i in np.repeat(np.arange(len(group_roots)), samples)]
    y_oversampled = ytr[np.repeat(np.arange(len(ytr)), samples)]

    if hasattr(reductor.feature_extractor, 'n_training_terms'):
        dro = DistributionalRandomOversampling(rebalance_ratio=rebalance_ratio)
        Xtr_over, _ = dro.fit_transform(Xtr, ytr, reductor.feature_extractor.n_training_terms)
        test_sample_array = np.full(Xte.shape[0], test_samples, dtype=int)
        Xte_over = dro.transform(Xte, reductor.feature_extractor.n_test_terms, samples=test_sample_array)
    else:
        Xtr_over = np.asarray(Xtr)[np.repeat(np.arange(Xtr.shape[0]), samples)]
        test_indices = np.repeat(np.arange(Xte.shape[0]), test_samples)
        Xte_over = np.asarray(Xte)[test_indices]

    return Xtr_over, y_oversampled, Xte_over, groups_oversampled


def build_feature_matrices(dev, query_windows, test_samples):
    vectorizers = build_enabled_vectorizers()
    feature_sets_dev = []
    feature_sets_test = []
    orig_groups_dev = dev.groups.copy()
    orig_y_dev = np.asarray(dev.y)
    y_dev_out = orig_y_dev
    groups_dev_out = orig_groups_dev

    for vectorizer in vectorizers:
        print('\nExtracting', vectorizer)
        reductor = FeatureSetReductor(vectorizer, k_ratio=av.K_RATIO)
        features_dev = reductor.fit_transform(dev.X, orig_y_dev)
        features_test = reductor.transform(query_windows)

        if av.OVERSAMPLE:
            features_dev, y_dev_out, features_test, groups_dev_out = oversample_feature_set(
                reductor,
                features_dev,
                orig_y_dev,
                features_test,
                orig_groups_dev,
                rebalance_ratio=av.REBALANCE_RATIO,
                test_samples=test_samples,
            )

        feature_sets_dev.append(features_dev)
        feature_sets_test.append(features_test)

    X_dev = HstackFeatureSet()._hstack(feature_sets_dev)
    X_test = HstackFeatureSet()._hstack(feature_sets_test)
    return X_dev, X_test, y_dev_out, groups_dev_out, tuple(vectorizers)


def aggregate_window_probabilities(probabilities, n_windows, test_samples):
    if test_samples <= 1:
        return probabilities
    reshaped = probabilities.reshape(n_windows, test_samples)
    return np.median(reshaped, axis=1)


def aggregate_token_scores(window_scores, window_starts, n_tokens, window_size):
    score_deltas = np.zeros(n_tokens + 1, dtype=float)
    count_deltas = np.zeros(n_tokens + 1, dtype=float)

    for start, score in zip(window_starts, window_scores):
        end = start + window_size
        score_deltas[start] += score
        score_deltas[end] -= score
        count_deltas[start] += 1.0
        count_deltas[end] -= 1.0

    score_sums = np.cumsum(score_deltas[:-1])
    counts = np.cumsum(count_deltas[:-1])
    token_scores = np.divide(score_sums, counts, out=np.zeros_like(score_sums), where=counts > 0)
    return token_scores, counts


def collect_token_metadata(doc):
    token_texts = []
    token_starts = []
    token_lengths = []
    for token in doc:
        token_texts.append(token.text)
        token_starts.append(token.idx)
        token_lengths.append(len(token.text))
    return token_texts, token_starts, token_lengths


def main():
    args = parse_args()
    output_path = Path(args.output)
    if output_path.exists() and not args.force:
        print(f'Intermediate file already exists at {output_path}. Skipping scoring.')
        return

    av.CALIBRATE = args.calib
    av.LIGHT_CACHE_FILE = av._normalize_cache_file(args.cache_file)
    av.ONLY_ONE_TEST = True
    av.TEST_SELECTION = args.query.lower()
    av.TEST_DOCUMENT = av.TEST_SELECTION

    documents, authors, filenames = load_corpus(
        path='./Quaestio-corpus',
        remove_epistles=False,
        remove_test=False,
        remove_egloghe=False,
        remove_anonymus_files=True,
        remove_monarchia=False,
    )
    filenames = [filename + '_0' for filename in filenames]

    processed_documents = av.get_processed_documents(
        documents,
        filenames,
        cache_file=av.LIGHT_CACHE_FILE,
    )

    query_index = get_query_index(filenames, args.query)
    query_filename = filenames[query_index]
    query_doc = processed_documents[query_filename]

    print(f'Query document: {query_filename[:-2]}')
    print(f'Target author: {args.target}')
    print(f'Calibration: {av.CALIBRATE}')

    dev = prepare_training_split(
        processed_documents,
        authors,
        filenames,
        target_author=args.target,
        excluded_index=query_index,
    )
    query_windows, window_starts = build_query_windows(
        query_doc,
        window_size=args.window_size,
        stride=args.stride,
    )
    print(f'Generated {len(query_windows)} sliding windows.')

    X_dev, X_test, y_dev, groups_dev, vectorizers = build_feature_matrices(
        dev,
        query_windows,
        test_samples=args.test_samples,
    )

    clf = av.model_trainer(
        X_dev,
        y_dev,
        groups_dev,
        model=LogisticRegression(random_state=av.RANDOM_STATE),
        model_name='Logistic Regressor',
    )

    probabilities = clf.predict_proba(X_test)[:, 1]
    if av.OVERSAMPLE:
        window_scores = aggregate_window_probabilities(
            probabilities,
            n_windows=len(query_windows),
            test_samples=args.test_samples,
        )
    else:
        window_scores = probabilities

    token_scores, token_cover_counts = aggregate_token_scores(
        window_scores,
        window_starts,
        n_tokens=len(query_doc),
        window_size=args.window_size,
    )
    token_texts, token_starts, token_lengths = collect_token_metadata(query_doc)

    result = {
        'query': args.query,
        'query_filename': query_filename[:-2],
        'query_author': authors[query_index],
        'target_author': args.target,
        'cache_file': av.LIGHT_CACHE_FILE,
        'calibration': av.CALIBRATE,
        'window_size': args.window_size,
        'stride': args.stride,
        'test_samples': args.test_samples,
        'oversample': av.OVERSAMPLE,
        'rebalance_ratio': av.REBALANCE_RATIO,
        'model_name': 'Logistic Regressor',
        'enabled_feature_flags': dict(av.ENABLED_FEATURE_FLAGS),
        'feature_names': [str(vectorizer) for vectorizer in vectorizers],
        'processed_text': query_doc.text,
        'token_texts': token_texts,
        'token_starts': token_starts,
        'token_lengths': token_lengths,
        'token_scores': token_scores,
        'token_cover_counts': token_cover_counts,
        'window_starts': window_starts,
        'window_scores': window_scores,
        'n_tokens': len(query_doc),
        'n_windows': len(query_windows),
        'display_note': 'Visualization refers to the processed cached text, not to the raw source file.',
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f'Saved intermediate result to {output_path}')


if __name__ == '__main__':
    main()
