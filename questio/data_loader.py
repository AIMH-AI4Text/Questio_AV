import os
import sys
from os.path import join
import collections
from glob import glob, escape
from pathlib import Path
from itertools import chain
import numpy as np
from tqdm import tqdm
import re
import unicodedata
from collections import Counter

# ------------------------------------------------------------------------
# document loading routine
# ------------------------------------------------------------------------

def _get_latin_function_words():
    return ['et',  'in',  'de',  'ad',  'non',  'ut', 'cum', 'per', 'a', 'sed', 'que', 'quia', 'ex', 'sic',
                        'si', 'etiam', 'idest', 'nam', 'unde', 'ab', 'uel', 'sicut', 'ita', 'enim', 'scilicet', 'nec',
                        'pro', 'autem', 'ibi',  'dum', 'uero', 'tamen', 'inter', 'ideo', 'propter', 'contra', 'sub',
                        'quomodo', 'ubi', 'super', 'iam', 'tam', 'hec', 'post', 'quasi', 'ergo', 'inde', 'e', 'tunc',
                        'atque', 'ac', 'sine', 'nisi', 'nunc', 'quando', 'ne', 'usque', 'siue', 'aut', 'igitur', 'circa',
                        'quidem', 'supra', 'ante', 'adhuc', 'seu' , 'apud', 'olim', 'statim', 'satis', 'ob', 'quoniam',
                        'postea', 'nunquam']
    
def _get_latin_verbal_endings():
    return ['o', 'eo', 'io', 'as', 'es', 'is', 'at', 'et', 'amus', 'emus', 'atis',
                'etis', 'itis', 'ant', 'ent', 'unt', 'iunt', 'or', 'eor', 'ior', 'aris', 'eris', 'iris',
                'atur', 'etur', 'itur', 'amur', 'emur', 'imur', 'amini', 'emini', 'imini',
                'antur', 'entur', 'untur', 'iuntur', 'abam', 'ebam', 'iebam', 'abas',
                'ebas', 'iebas', 'abat', 'ebat', 'iebat', 'abamus', 'ebamus', 'iebamus',
                'abatis', 'ebatis', 'iebatis', 'abant', 'ebant', 'iebant', 'abar', 'ebar',
                'iebar', 'abaris', 'ebaris', 'iebaris', 'abatur', 'ebatur', 'iebatur',
                'abamur', 'ebamur', 'iebamur', 'abamini', 'ebamini', 'iebamini',
                'abantur', 'ebantur', 'iebantur', 'abo', 'ebo', 'am', 'iam', 'abis', 'ebis',
                'ies', 'abit', 'ebit', 'iet', 'abimus', 'ebimus', 'iemus', 'abitis',
                'ebitis', 'ietis', 'abunt', 'ebunt', 'ient', 'abor', 'ebor', 'ar', 'iar',
                'aberis', 'eberis', 'ieris', 'abitur', 'ebitur', 'ietur', 'abimur', 'ebimur',
                'iemur', 'abimini', 'ebimini', 'iemini', 'abuntur', 'ebuntur', 'ientur',
                'i', 'isti', 'it', 'imus', 'istis', 'erunt', 'em', 'eam', 'eas', 'ias', 'eat', 'iat',
                'eamus', 'iamus', 'eatis', 'iatis', 'eant', 'iant', 'er', 'ear', 'earis', 'iaris',
                'eatur', 'iatur', 'eamur', 'iamur', 'eamini', 'iamini', 'eantur', 'iantur',
                'rem', 'res', 'ret', 'remus', 'retis', 'rent', 'rer', 'reris', 'retur', 'remur',
                'remini', 'rentur', 'erim', 'issem', 'isses', 'isset', 'issemus', 'issetis',
                'issent', 'a', 'ate', 'e', 'ete', 'ite', 'are', 'ere', 'ire', 'ato', 'eto', 'ito',
                'atote', 'etote', 'itote', 'anto', 'ento', 'unto', 'iunto', 'ator', 'etor',
                'itor', 'aminor', 'eminor', 'iminor', 'antor', 'entor', 'untor', 'iuntor',
                'ari', 'eri', 'iri', 'andi', 'ando', 'andum', 'andus', 'ande', 'ans', 'antis',
                'anti', 'antem', 'antes', 'antium', 'antibus', 'antia', 'esse', 'sum',
                'est', 'sumus', 'estis', 'sunt', 'eram', 'eras', 'erat', 'eramus', 'eratis',
                'erant', 'ero', 'erit', 'erimus', 'eritis', 'erint', 'sim', 'sis', 'sit',
                'simus', 'sitis', 'sint', 'essem', 'esses', 'esset', 'essemus', 'essetis',
                'essent', 'fui', 'fuisti', 'fuit', 'fuimus', 'fuistis', 'fuerunt', 'este', 'esto',
                'estote', 'sunto']





def remove_pattern(doc, start_symbol, end_symbol, counter):
    #assert counter[start_symbol] == counter[end_symbol], 'wrong number of {}{} found'.format(start_symbol,end_symbol)
    search = True
    while search:
        start = doc.find(start_symbol)
        if start > -1:
            end = doc[start + 1:].find(end_symbol)
            doc = doc[:start] + doc[start + 1 + end + 1:]
        else:
            search = False
    return doc

def clean_texts(text):
    text = re.sub("\n+", " ", text)
    text = re.sub("\s+", " ", text)
    text = re.sub('\*.*?\*', "", text)
    text = re.sub('\{.*?\}', "", text)
    text = re.sub('[0-9]', "", text)
    text = re.sub("\n+", " ", text)
    text = re.sub("\s+", " ", text)
    text = text.lower()
    text = text.replace('v', 'u')
    text = text.replace('j', 'i')
    text = re.sub('\.\s+(?=\.)|\.\.+', "", text)
    text = re.sub("\n+", " ", text)
    text = re.sub("\s+", " ", text)
    text = re.sub("\(|\)|\[|\]", "", text)
    text = re.sub("\—|\–|\-|\_", "", text)
    text = re.sub("\‹|\›|\»|\«|\=|\/|\\|\~|\§|\*|\#|\@|\^|\“|\”|\‘|\’", "", text)
    text = re.sub("\&dagger;|\&amacr;|\&emacr;|\&imacr;|\&omacr;|\&umacr;|\&lsquo;|\&rsquo;|\&rang;|\&lang;|\&lsqb;", "", text)
    text = re.sub("\?|\!|\:|\;", ".", text)
    text = text.replace("'", "")
    text = text.replace('"', '')
    text = text.replace(".,", ".")
    text = text.replace(",.", ".")
    text = text.replace(" .", ".")
    text = text.replace(" ,", ",")
    text = re.sub('(\.)+', ".", text)
    text = re.sub('(\,)+', "", text)
    text = text.replace("á", "a")
    text = text.replace("é", "e")
    text = text.replace("í", "i")
    text = text.replace("ó", "o")
    text = text.replace("ç", "")
    text = re.sub("\n+", " ", text)
    text = re.sub("\s+", " ", text)
    return text


# removes citations in format:
#    *latino*
#    {volgare}
def  remove_citations(doc, clean_text=False):
    counter = collections.Counter(doc)
    doc = remove_pattern(doc, start_symbol='*', end_symbol='*', counter=counter)
    doc = remove_pattern(doc, start_symbol='{', end_symbol='}', counter=counter)

    doc = ' '.join(doc.split())
    doc = doc.lower()

    # if clean_text:
    #     clean_texts()
    return doc


def normalize_latin_for_spacy(text):
    """Apply conservative cleanup plus the historical v/u normalization before spaCy processing."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = text.replace('\x00', '')
    text = text.replace('V', 'U').replace('v', 'u')

    return text.strip()


def load_medlatin_singlecorpus(path, unknown_target=None, train_skip_prefix='Epistola'):
    """
    Function used to load the Corpus I and Corpus II for authorship attribution.
    The corpus is assumed to contain files named according to <author>_<text_name>.txt.
    :param path: the path containing the texts, each named as <author>_<text_name>.txt
    :param positive_author: the author that defines the positive class for verification
    :param unknown_target: if specified, is the path to the unknown document whose paternity is to be check (w.r.t.
    the positive_author)
    :param train_skip_prefix: specify a prefix for documents that should be skipped
    :return: a tuple containing the positive documents, negative documents, paths to positive documents, paths to
    negative documents, and the unknown document if that was specified (otherwise an empty list)
    """
    # load the training data (all documents but Epistolas 1 and 2)
    filenames = []
    authors = []
    documents = []
    ndocs=0
    dirs = os.listdir(path)
    for file in tqdm(dirs, total=len(dirs), desc='loading: ' + path):
        if file.startswith(train_skip_prefix):
            print('found a file that will be skipped: ', file)
            sys.exit(0)
        if f'{path}/{file}' == unknown_target: continue
        file_name = file.replace('.txt','')
        author, textname = file_name.split('_')
        text = open(join(path,file), encoding= "utf8").read()
        text = remove_citations(text)

        documents.append(text)
        filenames.append(file_name)
        authors.append(author)
        ndocs += 1

    return documents, authors, filenames


def load_medlatin_corpus(path, unknown_target=None, train_skip_prefix='Epistola'):
    docsEpi, authorsEpi, filesEpi = load_medlatin_singlecorpus(f'{path}/MedLatinEpi', unknown_target, train_skip_prefix)
    docsLit, authorsLit, filesLit = load_medlatin_singlecorpus(f'{path}/MedLatinLit', unknown_target, train_skip_prefix)
    docs = docsEpi+docsLit
    authors = authorsEpi+authorsLit
    filenames = filesEpi+filesLit
    return docs, authors, filenames


def load_quaestio_corpus(path):
    authors, documents, filenames = [], [], []
    dirs = glob(f'{path}/*/')
    for dirname in tqdm(dirs, total=len(dirs), desc='loading: ' + path):
        dir = Path(dirname)
        author = dir.name
        author = author.replace(' ', '')
        if '(' in author:
            author = author[:author.index('(')]
        if ']' in author:
            author = author[author.index(']')+1:]

        dirname = escape(dirname)
        # print(f'opening {dirname}')
        for doc in glob(f'{dirname}/*.txt'):
            doc = Path(doc)
            # print('\topening', doc.name)
            text = open(str(doc), 'rt').read()
            # print('\t\texerpt:', text[:50], '...')
            authors.append(author)
            documents.append(text)
            filenames.append(doc.name.replace('.txt', ''))

    return documents, authors, filenames


def load_corpus(path, remove_epistles=False, remove_test=True, remove_egloghe=False, remove_anonymus_files=False, remove_unique_authors=False, remove_monarchia=False):
    print('Loading data.\n')
    filenames = []
    authors = []
    documents = []
    ndocs=0
    dirs = os.listdir(path)
    for file in tqdm(dirs, total=len(dirs), desc='loading: ' + path):
        if file.endswith('txt'):
            
            if remove_epistles:
                files_removed = 0
                if 'epistola' in file.lower():
                    print('removing', file)
                    files_removed += 1
                    continue
            
            if remove_egloghe:
                if 'egloga' in file.lower():
                    print('removing egloga', file)
                    continue

            if remove_test:
                if ' quaestio' in file.lower():
                    print('removing test document', file)
                    continue

            if remove_anonymus_files:

                if 'misc' in file.lower():
                    print(f'Removing miscelaneous text "{file}"')
                    continue

                if 'anonymus' in file.lower():
                    print(f'Removing anonymus text "{file}"')
                    continue

            if remove_monarchia:
                if 'monarchia' in file.lower():
                        print('removing document', file)
                        continue
            
            
            file_name = file.replace('.txt','')
            author, textname = file_name.split('-')
            text = open(join(path,file), encoding= "utf8", errors='ignore').read()

            #cleaning
            text = re.sub('\{[^{}]*\}', "", text)
            text = re.sub('\*[^**]*\*', "", text)
            text = text.lower()
            text = re.sub(r'<\w>(.*?)</\w>', r'\1', text)
            text = normalize_latin_for_spacy(text)
            #text = remove_citations(text) # da rivedere
   
            documents.append(text)
            filenames.append(file_name)
            authors.append(author.strip())
            ndocs += 1

    if remove_unique_authors:
        print('removing unique authors')
        filtered_authors, indices_to_remove = remove_unique_elements_and_save_indices(authors)
        filtered_documents = [doc for i, doc in enumerate(documents) if i not in indices_to_remove]
        filtered_filenames = [filename for i, filename in enumerate(filenames) if i not in indices_to_remove]

        print('Total filtered documents:', len(filtered_documents))
        print('Total filtered authors:', len(list(set(filtered_authors))))
        return filtered_documents, filtered_authors, filtered_filenames
        
    print('Total documents:', len(documents))
    print('Total authors:', len(list(set(authors))))
    print('Data loaded.\n')

    return documents, authors, filenames


def remove_unique_elements_and_save_indices(lst):
    # Conta le occorrenze di ciascun elemento
    element_counts = Counter(lst)
    
    # Trova gli indici degli elementi unici
    unique_indices = [i for i, elem in enumerate(lst) if element_counts[elem] == 1]
    
    # Rimuovi gli elementi unici dalla lista originale
    lst_filtered = [elem for elem in lst if element_counts[elem] > 1]
    print(len(lst_filtered))
    
    return lst_filtered, unique_indices

# # Esempio di utilizzo
# lista = [1, 2, 3, 2, 4, 5, 3, 6]
# lista_filtrata, indici_unici = remove_unique_elements_and_save_indices(lista)

# print("Lista filtrata:", lista_filtrata)
# print("Indici degli elementi unici:", indici_unici)


def load_corpora(path, medlatinepi=True, medlatinlit=True, quaestio=True):
    #assert medlatinepi or medlatinlit or quaestio or medspanish, 'nothing to load, abort'
    outs = []
    if medlatinepi:
        outs.append(load_medlatin_singlecorpus(f'{path}/MedLatin/Corpora/MedLatinEpi'))
    if medlatinlit:
        outs.append(load_medlatin_singlecorpus(f'{path}/MedLatin/Corpora/MedLatinLit'))
    if quaestio:
        outs.append(load_quaestio_corpus(f'{path}/Progetto Quaestio')) 
    docs = list(chain.from_iterable(docs for docs, authors, filenames in outs))
    authors = list(chain.from_iterable(authors for docs, authors, filenames in outs))
    filenames = list(chain.from_iterable(filenames for docs, authors, filenames in outs))
    return docs, authors, filenames


if __name__ == '__main__':

    documents, authors, filenames = load_corpus('../../LatinCorpus')
    print(f'read {len(documents)} documents')
    print(f'#authors {len(set(authors))}')



