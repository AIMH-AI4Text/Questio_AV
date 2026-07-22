import argparse
import os
import pickle
from pathlib import Path

if __package__ is None or __package__ == '':
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from sklearn.metrics.pairwise import cosine_similarity

from questio.data_loader import load_corpus, _get_latin_function_words, _get_latin_verbal_endings
from questio.features import (
    FeatureSetReductor,
    FeaturesCharNGram,
    FeaturesDistortedView,
    FeaturesFunctionWords,
    FeaturesMendenhall,
    FeaturesPOST,
    FeaturesSentenceLength,
    FeaturesVerbalEndings,
    HstackFeatureSet,
)
from questio.light_docs import LightDoc


DEFAULT_CACHE_FILE = '.cache/light_processed_docs3.7.7.uvnorm.pkl'
DEFAULT_QUERY = 'dante - quaestio'
DEFAULT_TOP_K = 10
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
K_RATIO = 1.0


def normalize_cache_file(cache_file):
    return cache_file if os.path.dirname(cache_file) else os.path.join('.cache', cache_file)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Find the most similar corpus texts to a query document using the default feature configuration.'
    )
    parser.add_argument('--query', default=DEFAULT_QUERY, help='Document substring used to identify the query document.')
    parser.add_argument('--top-k', type=int, default=DEFAULT_TOP_K, help='Number of most similar texts to show.')
    parser.add_argument('--cache-file', default=DEFAULT_CACHE_FILE, help='Light cache file to use.')
    return parser.parse_args()


def get_processed_documents(documents, filenames, cache_file):
    cache_file = normalize_cache_file(cache_file)
    if os.path.exists(cache_file):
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
    cache = {filename: LightDoc.from_spacy(nlp(document)) for filename, document in zip(filenames, documents)}
    cache_parent = os.path.dirname(cache_file)
    if cache_parent:
        os.makedirs(cache_parent, exist_ok=True)
    with open(cache_file, 'wb') as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    return cache


def build_feature_extractors():
    latin_function_words = _get_latin_function_words()
    latin_verbal_endings = _get_latin_verbal_endings()

    function_words_vectorizer = FeaturesFunctionWords(function_words=latin_function_words, ngram_range=(1, 1))
    verbal_endings_vectorizer = FeaturesVerbalEndings(verbal_endings=list(set(latin_verbal_endings)))
    mendenhall_vectorizer = FeaturesMendenhall(upto=20)
    words_masker_ex = FeaturesDistortedView(function_words=latin_function_words, method='DVEX')
    sentence_len_extractor = FeaturesSentenceLength()
    pos_vectorizer = FeaturesPOST(n=(1, 3))
    char_extractor = FeaturesCharNGram(n=(1, 3))

    vectorizer_builders = [
        ('function_words', function_words_vectorizer),
        ('verbal_endings', verbal_endings_vectorizer),
        ('mendenhall', mendenhall_vectorizer),
        ('dvex', words_masker_ex),
        ('sentence_length', sentence_len_extractor),
        ('pos', pos_vectorizer),
        ('char', char_extractor),
    ]
    return [vectorizer for flag, vectorizer in vectorizer_builders if FEATURE_FLAG_DEFAULTS.get(flag, False)]


def build_document_matrix(documents, authors):
    feature_extractors = build_feature_extractors()
    reductors = []
    feature_sets = []
    for feature_extractor in feature_extractors:
        reductor = FeatureSetReductor(feature_extractor, k_ratio=K_RATIO)
        feature_sets.append(reductor.fit_transform(documents, authors))
        reductors.append(reductor)
    return HstackFeatureSet()._hstack(feature_sets), tuple(feature_extractors)


def split_filename(filename):
    if ' - ' in filename:
        author, title = filename.split(' - ', 1)
        return author, title
    return '', filename


def main():
    args = parse_args()

    documents, authors, filenames = load_corpus(
        path='./Quaestio-corpus',
        remove_epistles=False,
        remove_test=False,
        remove_egloghe=False,
        remove_anonymus_files=True,
        remove_unique_authors=False,
        remove_monarchia=False,
    )
    filenames = [filename + '_0' for filename in filenames]

    processed_documents = get_processed_documents(documents, filenames, args.cache_file)
    processed_list = [processed_documents[filename] for filename in filenames]

    query_matches = [i for i, filename in enumerate(filenames) if args.query.lower() in filename.lower()]
    if not query_matches:
        raise ValueError(f'No documents matched query selector {args.query!r}.')
    if len(query_matches) > 1:
        matches = ', '.join(filenames[i] for i in query_matches)
        raise ValueError(f'Query selector {args.query!r} matched multiple documents: {matches}')
    query_idx = query_matches[0]

    X, feature_extractors = build_document_matrix(processed_list, authors)
    similarities = cosine_similarity(X[query_idx], X).ravel()

    ranked_indices = [
        i for i in similarities.argsort()[::-1]
        if i != query_idx
    ][:args.top_k]

    query_name = filenames[query_idx][:-2]
    print(f'Query: {query_name}')
    print('Features:', ', '.join(feature.__class__.__name__ for feature in feature_extractors))
    print()

    for rank, i in enumerate(ranked_indices, start=1):
        author, title = split_filename(filenames[i][:-2])
        print(f'{rank}\t{author}\t{title}\t{similarities[i]:.6f}')


if __name__ == '__main__':
    main()
