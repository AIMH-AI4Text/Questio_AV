import argparse
import os
from dataclasses import dataclass, field

# Keep BLAS/OpenMP thread pools under control when we parallelize at the
# leave-one-out loop level. External environment variables still take priority.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

from random import randint
import time
from tqdm import tqdm
import csv
import pickle
import numpy as np
from multiprocessing import get_context
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
#from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from questio.data_loader import load_corpus, _get_latin_function_words, _get_latin_verbal_endings
from questio.splitting import Segmentation
import spacy
import nltk
from nltk import sent_tokenize
from questio.light_docs import LightDoc
from questio.features import ( 
    FeaturesFunctionWords, 
    FeaturesDistortedView, 
    FeaturesMendenhall, 
    FeaturesSentenceLength, 
    FeaturesPOST, 
    FeatureSetReductor,
    FeaturesDEP,
    FeaturesPunctuation,
    HstackFeatureSet,
    FeaturesCharNGram, 
    FeaturesVerbalEndings,
    FeaturesSyllabicQuantities
)


DEFAULT_CACHE_FILE = '.cache/light_processed_docs3.7.7.uvnorm.pkl'
DEFAULT_TEST_SELECTION = 'dante - quaestio'
DEFAULT_RESULTS_NAME = 'DanteVerifier.postAblation.calib'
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
OVERSAMPLE = True
REBALANCE_RATIO = 0.2
RESULT_DIR='results/AV_res_noTolomeo'
OUT_RESULT_FILE = DEFAULT_RESULTS_NAME
OUT_RESULT_SUMMARY_FILE = OUT_RESULT_FILE + '.summary'

global TEST_DOCUMENT
TEST_DOCUMENT = DEFAULT_TEST_SELECTION
TEST_SELECTION = DEFAULT_TEST_SELECTION
TARGET= 'Dante'
REMOVE_TEST = False
ONLY_ONE_TEST = True
ENABLED_FEATURE_FLAGS = FEATURE_FLAG_DEFAULTS.copy()
CALIBRATE = False
CALIBRATION_FOLDS = 5

_PARALLEL_DOCUMENTS = None
_PARALLEL_LABELS = None
_PARALLEL_FILENAMES = None
_PARALLEL_PROCESSED_DOCUMENTS = None
_PARALLEL_TARGET = None


@dataclass
class SplitData:
    X: list
    y: list
    groups: list
    fragment_spans: dict = field(default_factory=dict)


def _normalize_cache_file(cache_file):
    return cache_file if os.path.dirname(cache_file) else os.path.join('.cache', cache_file)


def parse_args():
    parser = argparse.ArgumentParser(description='Run authorship verification experiments with configurable feature sets.')
    parser.add_argument('--test', default=DEFAULT_TEST_SELECTION, help='Document substring to test, or "loo" to run leave-one-out without Dante - Quaestio in the pool.')
    parser.add_argument('--results', default=DEFAULT_RESULTS_NAME, help='Base name for the CSV results file; the summary name is deduced from this value.')
    parser.add_argument('--cache-file', default=DEFAULT_CACHE_FILE, help='Cache file to use. If only a filename is provided, it is resolved inside .cache/.')
    parser.add_argument('--target', default=TARGET, help='Target author for binary authorship verification.')
    parser.add_argument('--calib', action='store_true', help='Calibrate the selected classifier after model selection.')
    parser.add_argument(
        '--dro',
        action=argparse.BooleanOptionalAction,
        default=OVERSAMPLE,
        help='Enable or disable Distributional Random Oversampling.',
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
    global TARGET
    global REMOVE_TEST
    global ONLY_ONE_TEST
    global ENABLED_FEATURE_FLAGS
    global CALIBRATE
    global OVERSAMPLE

    TEST_SELECTION = args.test.strip().lower()
    if 'questio' in TEST_SELECTION and 'quaestio' not in TEST_SELECTION:
        TEST_SELECTION = TEST_SELECTION.replace('questio', 'quaestio')
    if TEST_SELECTION == 'loo':
        TEST_DOCUMENT = ''
        REMOVE_TEST = True
        ONLY_ONE_TEST = False
    else:
        TEST_DOCUMENT = TEST_SELECTION
        REMOVE_TEST = False
        ONLY_ONE_TEST = True

    TARGET = args.target
    CALIBRATE = args.calib
    OVERSAMPLE = args.dro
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


def LOO_split(i, X, y, doc, ylabel, filenames):
    doc_name = filenames[i]
    print('Test document:', doc_name[:-2])
    dev = SplitData(
        X=list(X[:i]) + list(X[i + 1:]),
        y=list(y[:i]) + list(y[i + 1:]),
        groups=list(filenames[:i]) + list(filenames[i + 1:]),
    )
    test = SplitData(
        X=[doc],
        y=[int(ylabel)],
        groups=[doc_name],
    )
    return dev, test


def filter_data(docs, authors, filenames, min_tokens=45000, ignore=[]):
    author_data = dict()
    for author in np.unique(authors):
        for i, doc in enumerate(docs):
            if authors[i] == author and author not in ignore:
                sentences = nltk.sent_tokenize(doc)
                #num_sentences = len(sentences)
                tokens = [nltk.word_tokenize(sent) for sent in sentences]
                num_tokens = np.sum([len(toks) for toks in tokens])
                author_data[author] = author_data.get(author, 0) + num_tokens 
    author_data = {author: toks for author, toks in author_data.items() if toks >= min_tokens}
    authors_to_loop = list(author_data.keys())
    print('\nTotal authors:', len(list(author_data.keys())))

    print('\nAggregate statistics:')
    print('Mean tokens:', np.mean(list(author_data.values())),
          '\nStd:',  np.std(list(author_data.values())))
    
    docs_filtered=list()
    filenames_filtered = list()
    for i,doc in enumerate(docs):
        if authors[i] in authors_to_loop:
            docs_filtered.append(doc)
            filenames_filtered.append(filenames[i])

    return docs_filtered, authors_to_loop, filenames_filtered


def segment_data(dev, test):
    whole_docs_len = len(test.y)

    segmentator_dev = Segmentation(split_policy='by_sentence', tokens_per_fragment=SEGMENT_MIN_TOKEN_SIZE)
    splitted_docs_dev = segmentator_dev.fit_transform(documents=dev.X, authors=dev.y, filenames=dev.groups)

    segmentator_test = Segmentation(split_policy='by_sentence', tokens_per_fragment=SEGMENT_MIN_TOKEN_SIZE)
    splitted_docs_test = segmentator_test.transform(documents=test.X, authors=test.y, filenames=test.groups)
    test_groups = segmentator_test.groups

    dev = SplitData(
        X=splitted_docs_dev[0],
        y=splitted_docs_dev[1],
        groups=segmentator_dev.groups,
        fragment_spans=segmentator_dev.fragment_char_spans,
    )
    test = SplitData(
        X=splitted_docs_test[0][:whole_docs_len],
        y=splitted_docs_test[1][:whole_docs_len],
        groups=test_groups[:whole_docs_len],
        fragment_spans=segmentator_test.fragment_char_spans,
    )

    print('Segmentation done.\n')
    print('Data partitioned.\n')

    return dev, test


def get_processed_documents(documents, filenames, cache_file=LIGHT_CACHE_FILE):

    print('Processing documents.\n')

    if os.path.exists(cache_file):
        print(f'Loading cache from {cache_file}')
        import sys
        import light_docs as legacy_light_docs

        sys.modules.setdefault('light_docs', legacy_light_docs)
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        missing = [filename for filename in filenames if filename not in cache]
        if missing:
            sample = ', '.join(missing[:5])
            raise KeyError(f'missing {len(missing)} documents in cache {sample}')
        return {filename: cache[filename] for filename in filenames}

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

    start_segment = sent_tokenize(segment)[0] # language?
    start_idx = processed_document.text.find(start_segment)
    end_idx = start_idx + len(segment)
   
    processed_seg = processed_document.char_span(start_idx, end_idx, alignment_mode='expand')
    if not processed_seg:
        processed_seg = processed_document.char_span(start_idx, end_idx-1, alignment_mode='expand')
    return processed_seg


def _group_to_document_key(group):
    return group.rsplit('_', 1)[0]


def get_processed_segments(processed_docs, split_data, dataset=''):
    print(f'Extracting processed {dataset} segments.')

    none_count = 0
    total = 0
    processed_X = []
    fragment_char_spans = split_data.fragment_spans or {}
    for segment, group in tqdm(zip(split_data.X, split_data.groups), total=len(split_data.X), desc='Progress'):
        document_key = _group_to_document_key(group)
        ent_doc_processed = processed_docs[document_key]

        if group.endswith('_0_0'):  # entire doc
            processed_X.append(ent_doc_processed)
        else:
            span = fragment_char_spans.get(group)
            if span is not None:
                start_idx, end_idx = span
                processed_segment = ent_doc_processed.char_span(start_idx, end_idx, alignment_mode='expand')
            else:
                processed_segment = find_segment(segment, ent_doc_processed)

            if not processed_segment:
                processed_segment = find_segment(segment, ent_doc_processed)

            if not processed_segment:
                none_count += 1
            processed_X.append(processed_segment)
            total += 1

    return SplitData(
        X=processed_X,
        y=split_data.y,
        groups=split_data.groups,
        fragment_spans=split_data.fragment_spans,
    )


def compute_feature_set_idx(vectorizers, feature_sets_dev):
    start_idx = 0
    end_idx = 0
    feature_sets_idxs = {}
    for vect, fset in zip(vectorizers, feature_sets_dev):
        if isinstance(fset, list):
            fset = np.array(fset)
        
        if len(fset.shape) == 1:
            fset = fset.reshape(-1, 1)
        
        feature_shape = fset.shape[1]
        end_idx += feature_shape
        feature_sets_idxs[vect] = (start_idx, end_idx)
        start_idx = end_idx
        # calcolare anche quello degli embeddings sarebbe inutile?
    return feature_sets_idxs


def extract_feature_vectors(dev, test, oversample=None):

    if oversample is None:
        oversample = OVERSAMPLE

    print('Extracting feature vectors.')
    print(f'DRO enabled during feature extraction: {oversample}')

    processed_docs_dev = dev.X
    processed_docs_test = test.X
    y_dev = dev.y
    y_test = test.y
    groups_dev = dev.groups

    latin_function_words = _get_latin_function_words()
    
    latin_verbal_endings = _get_latin_verbal_endings()


    function_words_vectorizer = FeaturesFunctionWords(function_words=latin_function_words, ngram_range=(1,1))
    verbal_endings_vectorizer = FeaturesVerbalEndings(verbal_endings=list(set(latin_verbal_endings)))
    mendenhall_vectorizer = FeaturesMendenhall(upto=20)
    words_masker_SA = FeaturesDistortedView(function_words=latin_function_words, method='DVSA')
    words_masker_MA = FeaturesDistortedView(function_words=latin_function_words, method='DVMA')
    words_masker_EX = FeaturesDistortedView(function_words=latin_function_words, method='DVEX')
    sentence_len_extractor = FeaturesSentenceLength()
    POS_vectorizer = FeaturesPOST(n=(1,3)) 
    DEP_vectorizer = FeaturesDEP(n=(1,3)) 
    punct_vectorizer = FeaturesPunctuation(ngram_range=(1,1))
    char_extractor = FeaturesCharNGram(n=(1,3)) 
    syllabic_quant_extractor = FeaturesSyllabicQuantities()

    vectorizer_builders = [
        ('function_words', function_words_vectorizer),
        ('verbal_endings', verbal_endings_vectorizer),
        ('mendenhall', mendenhall_vectorizer),
        #('dvsa', words_masker_SA),
        ('dvma', words_masker_MA),
        ('dvex', words_masker_EX),
        ('sentence_length', sentence_len_extractor),
        ('pos', POS_vectorizer),
        ('dep', DEP_vectorizer),
        #('punctuation', punct_vectorizer),
        ('char', char_extractor),
        #('syllabic_quantities', syllabic_quant_extractor),  
    ]
    vectorizers = [vectorizer for flag, vectorizer in vectorizer_builders if ENABLED_FEATURE_FLAGS.get(flag, False)]

    hstacker = HstackFeatureSet(vectorizers)
    feature_sets_dev = []
    feature_sets_test = []
    feature_sets_dev_orig = []
    feature_sets_test_orig = []

    orig_groups_dev = groups_dev.copy()
    
    for vectorizer in vectorizers:
        #extractor =  FeatureSetReductor(vectorizer)
        print('\nExtracting', vectorizer)

        reductor = FeatureSetReductor(vectorizer, k_ratio=K_RATIO)

        features_set_dev = reductor.fit_transform(processed_docs_dev, y_dev)        
        features_set_test = reductor.transform(processed_docs_test)        
        print(
            f'Feature family size: {vectorizer} -> '
            f'{reductor.features_in} raw features, {features_set_dev.shape[1]} selected features'
        )

        if oversample:
            feature_sets_dev_orig.append(features_set_dev)
            feature_sets_test_orig.append(features_set_test)

            features_set_dev, y_dev_oversampled, features_set_test, y_test_oversampled, groups_dev = reductor.oversample_DRO(Xtr=features_set_dev, ytr=y_dev, Xte=features_set_test, yte=y_test, groups=orig_groups_dev, rebalance_ratio=REBALANCE_RATIO)
            feature_sets_dev.append(features_set_dev)
            feature_sets_test.append(features_set_test)            
        else:
            feature_sets_dev.append(features_set_dev)
            feature_sets_test.append(features_set_test)

    #orig_feature_sets_idxs = compute_feature_set_idx(vectorizers, feature_sets_dev_orig)
    feature_sets_idxs = compute_feature_set_idx(vectorizers, feature_sets_dev)

    print('Feature sets computed:', len(feature_sets_dev))
    print('Stacking feature vectors')
    #if len(feature_sets_dev_orig) > 0:
    #    X_dev_stacked_orig = hstacker._hstack(feature_sets_dev_orig)
    #    X_test_stacked_orig = hstacker._hstack(feature_sets_test_orig)

    X_dev_stacked = hstacker._hstack(feature_sets_dev)
    X_test_stacked = hstacker._hstack(feature_sets_test)

    print('X_dev_stacked shape:', X_dev_stacked.shape)
    print('X_test_stacked shape:', X_test_stacked.shape)

    y_dev = y_dev_oversampled if oversample else y_dev
    y_test = y_test_oversampled if oversample else y_test

    print(f'Vector document final shape: {X_dev_stacked.shape}')

    return X_dev_stacked, X_test_stacked, y_dev, y_test, groups_dev, feature_sets_idxs
    

def model_trainer(X_dev_stacked, y_dev, groups_dev, model, model_name):
    param_grid = {
        'C': np.logspace(-4,4,17),
        'class_weight':['balanced', None]
    } 

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    f1 = make_scorer(f1_score, zero_division=1)

    n_jobs = N_JOBS if ONLY_ONE_TEST else 1
    print(f'Starting optimization with {n_jobs=}')
    grid = GridSearchCV(
        model,
        param_grid=param_grid,
        cv=cv,
        n_jobs=n_jobs,
        scoring=f1,
        verbose=True,
        refit=not CALIBRATE,
    )
    grid.fit(X_dev_stacked, y_dev, groups=groups_dev)

    print('Model fitted. Best params:', grid.best_params_)
    print('Best scores:', grid.best_score_)
    print()

    if not CALIBRATE:
        return grid.best_estimator_, grid.best_params_

    print(f'Calibrating {model_name} with {CALIBRATION_FOLDS}-fold CalibratedClassifierCV.\n')
    optimized_model = clone(model).set_params(**grid.best_params_)
    calibrated_model = CalibratedClassifierCV(
        estimator=optimized_model,
        cv=CALIBRATION_FOLDS,
    )
    calibrated_model.fit(X_dev_stacked, y_dev)
    return calibrated_model, grid.best_params_


def get_scores(clf, X_test, y_test):
    print('Evaluating performance...')

    true_label = y_test

    y_test = np.array(y_test * X_test.shape[0]) 
    y_pred = clf.predict(X_test)

    prediction_ave = np.mean(y_pred)
    prediction_vote = int(1*(prediction_ave>0.5))     

    probabilistc_classifier = hasattr(clf, 'predict_proba')
    if probabilistc_classifier:
        probabilities = clf.predict_proba(X_test)
        posterior_proba = np.median(probabilities[:,1])
        print('Posterior probability (median over synthetic examples):', posterior_proba)
    else:        
        posterior_proba = prediction_ave
        print('Crisp decision (average over synthetic examples):', posterior_proba)
        
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary', zero_division=1.0) # pos_label='1')
    # precision, recall, _, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=1.0)
    cf = confusion_matrix(y_test, y_pred, labels=[0,1]).ravel() #(tn, fp, fn, tp)

    print(f'Crisp Prediction: {prediction_vote}')
    print(f'Prediction average: {prediction_ave:6f} (tn={cf[0]}, fp{cf[1]}, fn={cf[2]}, tp={cf[3]})')
    print(f'Posterior Probability: {posterior_proba:6f}')
    print(f'True Label: {true_label}')
    print(f'Correct: {true_label==prediction_vote}')    

    return true_label, prediction_ave, prediction_vote, accuracy, f1, cf, posterior_proba


def document_soft_masses(true_label, posterior_proba):
    true_label = int(np.ravel(true_label)[0])
    positive_mass = float(posterior_proba)
    negative_mass = 1.0 - positive_mass
    if true_label == 1:
        return positive_mass, 0.0, 0.0, negative_mass
    return 0.0, negative_mass, positive_mass, 0.0


def save_res(row, file_name):
    path = f'./{RESULT_DIR}/{file_name}.csv'

    true_label = int(np.ravel(row['true_label'])[0])
    prediction_vote = int(row['prediction_vote'])
    tn, fp, fn, tp = map(int, np.ravel(row['cf']))
    soft_tp = float(row['soft_tp'])
    soft_tn = float(row['soft_tn'])
    soft_fp = float(row['soft_fp'])
    soft_fn = float(row['soft_fn'])

    data = {
        'Target author': row['target_author'],
        'Document test': row['doc_name'],
        'Proba': row['posterior_proba'],
        'Decision': prediction_vote,
        'True label': true_label,
        'Correct': int(prediction_vote == true_label),
        'TP': tp,
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'Soft TP': soft_tp,
        'Soft TN': soft_tn,
        'Soft FP': soft_fp,
        'Soft FN': soft_fn,
        'Model': row['model_name'],
        'Best params': str(row['best_params']),
        'Calibration': bool(row['calibration']),
        'DRO': bool(row['dro']),
        'Features': '; '.join(feature.__class__.__name__ for feature in row['features']),
    }
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(data)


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

    rows.sort(key=lambda row: (row.get('Document test', ''), row.get('Model', '')))

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_run_summary(rows, target_author, file_name):
    summary_path = f'./{RESULT_DIR}/{file_name}.txt'
    print(f'Saving summary in {summary_path}\n')

    rows_by_model = {}
    for row in rows:
        rows_by_model.setdefault(row['model_name'], []).append(row)

    with open(summary_path, 'w', newline='') as f:
        f.write('Authorship Verification Run Summary\n')
        f.write(f'Target author: {target_author}\n')
        f.write(f'Random seed: {RANDOM_STATE}\n')
        f.write(f'Test selection: {TEST_SELECTION}\n')
        f.write(f'DRO: {OVERSAMPLE}\n')
        f.write(f'Total evaluated documents: {len(rows)}\n')
        f.write('\n')

        for model_name, model_rows in rows_by_model.items():
            tp = sum(1 for row in model_rows if int(np.ravel(row['true_label'])[0]) == 1 and int(row['prediction_vote']) == 1)
            tn = sum(1 for row in model_rows if int(np.ravel(row['true_label'])[0]) == 0 and int(row['prediction_vote']) == 0)
            fp = sum(1 for row in model_rows if int(np.ravel(row['true_label'])[0]) == 0 and int(row['prediction_vote']) == 1)
            fn = sum(1 for row in model_rows if int(np.ravel(row['true_label'])[0]) == 1 and int(row['prediction_vote']) == 0)

            soft_tp = sum(float(row['soft_tp']) for row in model_rows)
            soft_tn = sum(float(row['soft_tn']) for row in model_rows)
            soft_fp = sum(float(row['soft_fp']) for row in model_rows)
            soft_fn = sum(float(row['soft_fn']) for row in model_rows)

            n_docs = len(model_rows)
            correct = tp + tn
            accuracy = correct / n_docs if n_docs else 0.0
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            soft_precision = soft_tp / (soft_tp + soft_fp) if (soft_tp + soft_fp) else 0.0
            soft_recall = soft_tp / (soft_tp + soft_fn) if (soft_tp + soft_fn) else 0.0
            soft_f1 = 2 * soft_precision * soft_recall / (soft_precision + soft_recall) if (soft_precision + soft_recall) else 0.0
            mean_proba = float(np.mean([row['posterior_proba'] for row in model_rows])) if model_rows else 0.0

            f.write(f'Model: {model_name}\n')
            f.write(f'Documents: {n_docs}\n')
            f.write(f'Accuracy: {accuracy:.6f}\n')
            f.write(f'F1: {f1:.6f}\n')
            f.write(f'Precision: {precision:.6f}\n')
            f.write(f'Recall: {recall:.6f}\n')
            f.write(f'Soft F1: {soft_f1:.6f}\n')
            f.write(f'Soft Precision: {soft_precision:.6f}\n')
            f.write(f'Soft Recall: {soft_recall:.6f}\n')
            f.write(f'Mean probability: {mean_proba:.6f}\n')
            f.write(f'TP: {tp}\n')
            f.write(f'TN: {tn}\n')
            f.write(f'FP: {fp}\n')
            f.write(f'FN: {fn}\n')
            f.write(f'Soft TP mass: {soft_tp:.6f}\n')
            f.write(f'Soft TN mass: {soft_tn:.6f}\n')
            f.write(f'Soft FP mass: {soft_fp:.6f}\n')
            f.write(f'Soft FN mass: {soft_fn:.6f}\n')
            f.write('\n')

def _init_parallel_state(documents, y, filenames, processed_documents, target):
    global _PARALLEL_DOCUMENTS
    global _PARALLEL_LABELS
    global _PARALLEL_FILENAMES
    global _PARALLEL_PROCESSED_DOCUMENTS
    global _PARALLEL_TARGET

    _PARALLEL_DOCUMENTS = documents
    _PARALLEL_LABELS = y
    _PARALLEL_FILENAMES = filenames
    _PARALLEL_PROCESSED_DOCUMENTS = processed_documents
    _PARALLEL_TARGET = target


def _run_single_test_index(i):
    documents = _PARALLEL_DOCUMENTS
    y = _PARALLEL_LABELS
    filenames = _PARALLEL_FILENAMES
    processed_documents = _PARALLEL_PROCESSED_DOCUMENTS
    target = _PARALLEL_TARGET

    doc = documents[i]
    ylabel = y[i]
    start_time_single_iteration = time.time()
    np.random.seed(RANDOM_STATE)

    dev, test = LOO_split(i, documents, y, doc, ylabel, filenames)
    dev, test = segment_data(dev, test)

    dev = get_processed_segments(
        processed_documents,
        dev,
        dataset='training',
    )

    test = get_processed_segments(
        processed_documents,
        test,
        dataset='test',
    )

    X_dev, X_test, y_dev, y_test, groups_dev, feature_idxs = extract_feature_vectors(dev, test)

    models = [
        (LogisticRegression(random_state=RANDOM_STATE), 'Logistic Regressor')
        #(LinearSVC(random_state=RANDOM_STATE), 'LinearSVM')
    ]

    doc_name = test.groups[0][:-2]
    rows = []
    for model, model_name in models:
        print(f'\nBuilding {model_name} classifier...\n')
        clf, best_params = model_trainer(X_dev, y_dev, groups_dev, model=model, model_name=model_name)
        true_label, prediction_ave, prediction_vote, _accuracy, _f1, cf, posterior_proba = get_scores(clf, X_test, y_test)
        soft_tp, soft_tn, soft_fp, soft_fn = document_soft_masses(true_label, posterior_proba)
        rows.append({
            'target_author': target,
            'true_label': true_label, 
            'prediction_ave': prediction_ave, 
            'prediction_vote': prediction_vote,
            'posterior_proba': posterior_proba,
            'cf': cf,
            'soft_tp': soft_tp,
            'soft_tn': soft_tn,
            'soft_fp': soft_fp,
            'soft_fn': soft_fn,
            'model_name': model_name,
            'best_params': best_params,
            'calibration': CALIBRATE,
            'dro': OVERSAMPLE,
            'doc_name': doc_name,
            'features': tuple(feature_idxs.keys()),
        })

    return {
        'doc_name': doc_name,
        'elapsed_minutes': round((time.time() - start_time_single_iteration) / 60, 2),
        'rows': rows,
    }


def build_model(target):
    print('Building LOO model for author', target)
    print(f'Test selection: {TEST_SELECTION}')
    print(f'Cache file: {LIGHT_CACHE_FILE}')
    print(f'DRO: {OVERSAMPLE}')
    print('Enabled features:', ', '.join(flag for flag, enabled in ENABLED_FEATURE_FLAGS.items() if enabled))

    start_time = time.time()

    documents, authors, filenames = load_corpus(
        path='./Quaestio-corpus',
        remove_epistles=False,
        remove_test=REMOVE_TEST,
        remove_egloghe=False,
        remove_anonymus_files=True,
        remove_monarchia=False,
    )
    filenames = [filename + '_0' for filename in filenames]

    processed_documents = get_processed_documents(
        documents,
        filenames,
        cache_file=LIGHT_CACHE_FILE,
    )

    # Use processed docs directly so segmentation can reuse cached sentence boundaries.
    documents = [processed_documents[filename] for filename in filenames]

    y = [1 if author.rstrip() == target else 0 for author in authors]

    print('Label count: ', np.unique(y, return_counts=True))

    test_indices = [i for i, filename in enumerate(filenames) if TEST_DOCUMENT and TEST_DOCUMENT in filename.lower()] if TEST_DOCUMENT else list(range(len(documents)))

    n_workers = min(N_JOBS, len(test_indices))
    print(f'Running {len(test_indices)} leave-one-out iterations with {n_workers} worker(s).\n')

    if n_workers <= 1:
        _init_parallel_state(documents, y, filenames, processed_documents, target)
        iteration_results = [_run_single_test_index(i) for i in test_indices]
    else:
        ctx = get_context('fork')
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_parallel_state,
            initargs=(documents, y, filenames, processed_documents, target),
        ) as pool:
            iteration_results = list(pool.imap(_run_single_test_index, test_indices))

    all_rows = [row for result in iteration_results for row in result['rows']]

    for result in iteration_results:        
        for row in result['rows']:
            save_res(row, file_name=OUT_RESULT_FILE)

    sort_results_csv(OUT_RESULT_FILE)

    if all_rows:
        save_run_summary(all_rows, target, OUT_RESULT_SUMMARY_FILE)

    print(f'Time spent for model building for author {target}:', round((time.time() - start_time) / 60, 2), 'minutes.')

if __name__ == '__main__':
    args = parse_args()
    configure_run(args)
    build_model(target=TARGET)
