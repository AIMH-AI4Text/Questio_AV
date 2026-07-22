import argparse
import html
import pickle
from pathlib import Path

import numpy as np


DEFAULT_INPUT = 'results/questio_heatmap/questio_w400_s1.pkl'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Render an HTML heatmap from a Questio sliding-window score file.'
    )
    parser.add_argument('--input', default=DEFAULT_INPUT, help='Intermediate pickle file produced by questio_sliding_window_scores.py')
    parser.add_argument('--output', default=None, help='HTML file to create. Defaults to <input>.html')
    parser.add_argument('--title', default='Questio Dantean Heatmap', help='HTML page title.')
    parser.add_argument('--max-alpha', type=float, default=0.85, help='Maximum alpha channel for token background coloring.')
    parser.add_argument('--gamma', type=float, default=1.0, help='Exponent applied to scores before color interpolation.')
    return parser.parse_args()


def token_color(score, max_alpha, gamma):
    clamped = min(max(float(score), 0.0), 1.0)
    alpha = max_alpha * (clamped ** gamma)
    return f'rgba(0, 110, 0, {alpha:.4f})'


def render_tokens(data, max_alpha, gamma):
    text = data['processed_text']
    token_texts = data['token_texts']
    token_starts = data['token_starts']
    token_lengths = data['token_lengths']
    token_scores = data['token_scores']

    parts = []
    cursor = 0
    for token_text, start, length, score in zip(token_texts, token_starts, token_lengths, token_scores):
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        color = token_color(score, max_alpha=max_alpha, gamma=gamma)
        parts.append(
            '<span class="tok" '
            f'style="background-color: {color};" '
            f'title="score={float(score):.4f}">{html.escape(token_text)}</span>'
        )
        cursor = start + length
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))
    return ''.join(parts)


def build_html(data, rendered_tokens, title):
    token_scores = np.asarray(data['token_scores'], dtype=float)
    window_scores = np.asarray(data['window_scores'], dtype=float)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #f6f1e7;
      --ink: #1f241f;
      --panel: #fffdfa;
      --accent: #0b6e0b;
      --muted: #6f746f;
      --border: #d7d0c2;
    }}
    body {{
      margin: 0;
      padding: 2rem;
      background: linear-gradient(180deg, #efe7d6 0%, var(--bg) 35%, #f8f4ec 100%);
      color: var(--ink);
      font-family: Georgia, 'Times New Roman', serif;
    }}
    main {{
      max-width: 1100px;
      margin: 0 auto;
      background: var(--panel);
      border: 1px solid var(--border);
      box-shadow: 0 18px 45px rgba(0, 0, 0, 0.08);
      border-radius: 18px;
      overflow: hidden;
    }}
    header {{
      padding: 1.5rem 1.75rem 1rem 1.75rem;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(135deg, rgba(11, 110, 11, 0.10), rgba(255, 255, 255, 0.6));
    }}
    h1 {{
      margin: 0 0 0.5rem 0;
      font-size: 1.9rem;
    }}
    .meta {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 0.6rem 1.2rem;
      font-size: 0.95rem;
    }}
    .meta strong {{
      color: var(--accent);
    }}
    .legend {{
      padding: 1rem 1.75rem;
      border-bottom: 1px solid var(--border);
      background: #faf8f2;
    }}
    .legend-bar {{
      height: 16px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: linear-gradient(90deg, rgba(0,110,0,0.00) 0%, rgba(0,110,0,0.85) 100%);
      margin: 0.45rem 0 0.4rem 0;
    }}
    .legend-scale {{
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      color: var(--muted);
    }}
    .text {{
      padding: 1.6rem 1.75rem 2rem 1.75rem;
      line-height: 1.9;
      font-size: 1.08rem;
      white-space: pre-wrap;
      word-break: normal;
    }}
    .tok {{
      border-radius: 0.18em;
      padding: 0.02em 0.04em;
      transition: filter 120ms ease;
    }}
    .tok:hover {{
      filter: brightness(0.92);
    }}
    footer {{
      padding: 1rem 1.75rem 1.5rem 1.75rem;
      color: var(--muted);
      font-size: 0.92rem;
      border-top: 1px solid var(--border);
      background: #fbfaf7;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{html.escape(title)}</h1>
      <div class="meta">
        <div><strong>Document</strong>: {html.escape(data['query_filename'])}</div>
        <div><strong>Query selector</strong>: {html.escape(data['query'])}</div>
        <div><strong>Target author</strong>: {html.escape(data['target_author'])}</div>
        <div><strong>Model</strong>: {html.escape(data['model_name'])}</div>
        <div><strong>Window</strong>: {data['window_size']} tokens</div>
        <div><strong>Stride</strong>: {data['stride']} token(s)</div>
        <div><strong>Sliding windows</strong>: {data['n_windows']}</div>
        <div><strong>Calibration</strong>: {data['calibration']}</div>
      </div>
    </header>
    <section class="legend">
      <div><strong>Dantean intensity</strong></div>
      <div class="legend-bar"></div>
      <div class="legend-scale">
        <span>0.0 not Dantean at all</span>
        <span>1.0 maximally Dantean</span>
      </div>
    </section>
    <section class="text">{rendered_tokens}</section>
    <footer>
      <div><strong>Token score range</strong>: min={token_scores.min():.4f}, mean={token_scores.mean():.4f}, max={token_scores.max():.4f}</div>
      <div><strong>Window score range</strong>: min={window_scores.min():.4f}, mean={window_scores.mean():.4f}, max={window_scores.max():.4f}</div>
      <div>{html.escape(data['display_note'])}</div>
      <div>Enabled features: {html.escape(', '.join(flag for flag, enabled in data['enabled_feature_flags'].items() if enabled))}</div>
    </footer>
  </main>
</body>
</html>
"""


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix('.html')

    with input_path.open('rb') as f:
        data = pickle.load(f)

    rendered_tokens = render_tokens(data, max_alpha=args.max_alpha, gamma=args.gamma)
    html_text = build_html(data, rendered_tokens, title=args.title)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding='utf-8')
    print(f'Wrote HTML heatmap to {output_path}')


if __name__ == '__main__':
    main()
