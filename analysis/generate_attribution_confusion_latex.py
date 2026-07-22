import argparse
import csv
from collections import defaultdict
from pathlib import Path


AUTHOR_DISPLAY_NAMES = {
    'Albertus Magnus': 'Albertus Magnus',
    'Antonio Pelacani da Parma': 'Antonio Pelacani da Parma',
    'Bartholomeus de Bononia': 'Bartholomeus de Bononia',
    'BeneFlorentinus': 'Bene Florentinus',
    'BenvenutoDaImola': 'Benvenuto da Imola',
    'BoncompagnoDaSigna': 'Boncompagno da Signa',
    'Cicchus Esculanus': 'Cicchus Esculanus',
    'ClaraAssisiensis': 'Clare of Assisi',
    'Dante': 'Dante Alighieri',
    'FilippoVillani': 'Filippo Villani',
    'GiovanniBoccaccio': 'Giovanni Boccaccio',
    'GiovanniDelVirgilio': 'Giovanni Del Virgilio',
    'Girardus Cremonensis': 'Girardus Cremonensis',
    'GrazioloBambaglioli': 'Graziolo Bambaglioli',
    'Guglielmo di Moerbeke': 'Guglielmo di Moerbeke',
    'Guido Vernani': 'Guido Vernani',
    'GuidoDaPisa': 'Guido da Pisa',
    'GuidoDeColumnis': 'Guido de Columnis',
    'GuidoFaba': 'Guido Faba',
    'IacobusDeVaragine': 'Iacobus de Varagine',
    'Iohannes De Sacrobosco': 'Iohannes de Sacrobosco',
    'Iohannes Peckham': 'Iohannes Peckham',
    'IohannesDeAppia': 'Iohannes de Appia',
    'IohannesDePlanoCarpini': 'Iohannes de Plano Carpini',
    'IulianusDeSpira': 'Iulianus de Spira',
    'Kilwardby': 'Kilwardby',
    'Michael Scotus': 'Michael Scotus',
    'NicolaTrevet': 'Nicholas Trevet',
    'Nicole Oresme': 'Nicole Oresme',
    'PierDellaVigna': 'Pietro della Vigna',
    'PietroAlighieri': 'Pietro Alighieri',
    'Ptolemaeus Lucensis': 'Ptolemaeus Lucensis',
    'RaimundusLullus': 'Raimundus Lullus',
    'Robertus Anglicus': 'Robertus Anglicus',
    'Robertus Grosseteste': 'Robertus Grosseteste',
    'RyccardusDeSanctoGermano': 'Ryccardus de Sancto Germano',
    'Thomas De Aquino': 'Thomas De Aquino',
    'ZonoDeMagnalis': 'Zono de Magnalis',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate a LaTeX confusion-matrix table from an authorship attribution CSV.'
    )
    parser.add_argument('input_csv', help='Attribution CSV result file.')
    parser.add_argument(
        '--output',
        default=None,
        help='Output LaTeX path. Defaults to <input>.confusion.tex',
    )
    parser.add_argument(
        '--caption',
        default=(
            'Contingency table deriving from our authorship attribution experiments; '
            'correct attributions are displayed in black circles while misattributions '
            'are displayed in grey circles.'
        ),
        help='Table caption.',
    )
    parser.add_argument('--label', default='tab:confusionAA', help='LaTeX label.')
    parser.add_argument(
        '--include-zero-predicted',
        action='store_true',
        help='Keep author columns even if they are never predicted. By default, columns follow the CSV class set.',
    )
    return parser.parse_args()


def latex_escape(text):
    replacements = {
        '\\': r'\textbackslash{}',
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
    }
    return ''.join(replacements.get(char, char) for char in text)


def display_name(author):
    return AUTHOR_DISPLAY_NAMES.get(author, author)


def column_authors(fieldnames, rows, include_zero_predicted=False):
    proba_columns = [field for field in fieldnames if field.startswith('Proba::')]
    if proba_columns:
        authors = [field.split('::', 1)[1] for field in proba_columns]
        if include_zero_predicted:
            return authors
        predicted = {row['Predicted author'] for row in rows}
        return [author for author in authors if author in predicted or author in {row['True author'] for row in rows}]
    seen = []
    for author in [row['True author'] for row in rows] + [row['Predicted author'] for row in rows]:
        if author not in seen:
            seen.append(author)
    return seen


def row_authors(rows, column_order):
    true_authors = []
    for row in rows:
        author = row['True author']
        if author not in true_authors:
            true_authors.append(author)
    ordered = [author for author in column_order if author in true_authors]
    remaining = [author for author in true_authors if author not in ordered]
    return ordered + remaining


def build_confusion(rows, row_order, column_order):
    matrix = defaultdict(lambda: defaultdict(int))
    for row in rows:
        matrix[row['True author']][row['Predicted author']] += 1
    return [
        [matrix[row_author][col_author] for col_author in column_order]
        for row_author in row_order
    ]


def render_count(value, is_diagonal):
    if value == 0:
        return '0'
    if is_diagonal:
        return rf'\correct{{{value}}}'
    return rf'\wrong{{{value}}}'


def generate_table(rows, caption, label, include_zero_predicted=False):
    if not rows:
        raise ValueError('Input CSV has no data rows.')

    fieldnames = list(rows[0].keys())
    column_order = column_authors(fieldnames, rows, include_zero_predicted=include_zero_predicted)
    row_order = row_authors(rows, column_order)
    matrix = build_confusion(rows, row_order, column_order)

    col_spec = '|c|l|' + ('c' * len(column_order)) + '|'
    header_rotated = ' & '.join(
        rf'\rotatebox{{90}}{{{latex_escape(display_name(author))}}}'
        for author in column_order
    )

    multirow_prefix = rf' \multirow{{{len(row_order)}}}{{*}}{{\rotatebox{{90}}{{True Author}}}}'

    lines = [
        r'\begin{table*}[htb]',
        r' \begin{center}',
        rf' \begin{{tabular}}{{{col_spec}}}',
        rf' \cline{{3-{len(column_order) + 2}}}',
        rf' \multicolumn{{2}}{{c|}}{{}} & \multicolumn{{{len(column_order)}}}{{c|}}{{Predicted Author}} \\',
        rf' \cline{{3-{len(column_order) + 2}}}',
        rf' \multicolumn{{2}}{{c|}}{{}} & {header_rotated} \\',
        r' \hline',
    ]

    for row_index, (author, counts) in enumerate(zip(row_order, matrix)):
        display = latex_escape(display_name(author))
        rendered_counts = ' & '.join(
            render_count(value, row_author == col_author)
            for value, row_author, col_author in zip(counts, [author] * len(column_order), column_order)
        )
        prefix = multirow_prefix if row_index == 0 else ' '
        line = f'{prefix} & {display} & {rendered_counts} \\\\'
        lines.append(line)

    lines.extend([
        r' \hline',
        r' \end{tabular}',
        r' \end{center}',
        rf' \caption{{\label{{{label}}} {latex_escape(caption)}}}',
        r'\end{table*}',
    ])
    return '\n'.join(lines) + '\n'


def main():
    args = parse_args()
    input_path = Path(args.input_csv)
    output_path = Path(args.output) if args.output else input_path.with_suffix('.confusion.tex')

    with input_path.open(newline='') as fin:
        rows = list(csv.DictReader(fin))

    latex_table = generate_table(
        rows,
        caption=args.caption,
        label=args.label,
        include_zero_predicted=args.include_zero_predicted,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex_table, encoding='utf8')

    print(f'Wrote LaTeX confusion table to {output_path}')


if __name__ == '__main__':
    main()
