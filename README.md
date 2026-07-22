# Authorship Verification: the Quaestio de aqua et terra

This repository contains the code and results for our experiments on medieval Latin authorship verification and authorship attribution, with a special focus on *Quaestio de aqua et terra*.

The repository currently includes:

- the **verification** pipeline (`authorship_verification.py`)
- the **attribution** pipeline (`authorship_attribution.py`)
- the reusable feature-extraction and preprocessing code under `questio/`
- selected analysis scripts under `analysis/`
- the corpus under `Quaestio-corpus/`
- the experiment outputs under `results/`


## Repository Structure

### Core experiment scripts

- `authorship_verification.py`
  Binary authorship verification. By default, it runs the Dante-vs-rest verifier with the post-ablation feature configuration. It supports:
  - single-document testing
  - leave-one-out (`--test loo`)
  - optional calibration (`--calib`)
  - optional disabling of DRO (`--no-dro`)
  - feature-family toggles from the command line

- `authorship_attribution.py`
  Multiclass authorship attribution. It supports:
  - single-document testing
  - leave-one-out (`--test loo`)
  - optional removal of singleton authors (`--remove-mono-authors`)
  - export of posterior probabilities for all candidate authors

- `ablation_search.py`
  Greedy backward feature ablation for the verification setup.

- `run_feature_ablation.sh`
  Convenience launcher for the ablation search.

### Analysis scripts

The `analysis/` directory contains supporting scripts used to inspect results or produce secondary analyses; the most important ones include:

- `analysis/explain_questio.py`: positive and negative local/global feature explanations
- `analysis/find_similar_texts.py`: nearest-neighbour search for a query text

## Environment

Make sure you install the packages required by the scripts you plan to run, in particular:

- Python 3.10
- `numpy`
- `scipy`
- `scikit-learn`
- `nltk`
- `tqdm`
- `spacy`
- the Latin spaCy model `la_core_web_lg`

You should also download the NLTK sentence tokenizer resources, e.g.:

```python
import nltk
nltk.download('punkt_tab')
```

## Important Note on spaCy and Reproducibility

The original preprocessing cache was generated with an older Latin spaCy setup (v 3.7.7). In practice, reproducing exactly the same processed documents with a fresh modern spaCy installation is difficult.
For this reason, the repository includes the precomputed light cache file:

- `.cache/light_processed_docs3.7.7.uvnorm.pkl`

This cache should be treated as part of the reproducible experimental material. The current experiments are designed to load this cache directly rather than rebuild it from scratch. If you prefer to use the current spaCy version, simply set the variable DEFAULT_CACHE_FILE to a new cache filename that will be created the first time and dumped for subsequent faster runs. For example:

```bash
python authorship_attribution.py \
  --test "dante - quaestio" \
  --results aa_questio \
  --cache-file my_new_cache.pkl
```

## Main Commands

### Authorship verification

Single test document:

```bash
python authorship_verification.py \
  --test "dante - quaestio" \
  --results DanteVerifier.postAblation.calib \
  --target Dante \
  --calib
```

Leave-one-out:

```bash
python authorship_verification.py \
  --test loo \
  --results DanteVerifier.postAblation.calib \
  --target Dante \
  --calib
```


### Authorship attribution

Leave-one-out on authors with at least two texts:

```bash
python authorship_attribution.py \
  --test loo \
  --results aa_loo_nomono \
  --remove-mono-authors
```

Run only on the *Quaestio*:

```bash
python authorship_attribution.py \
  --test "dante - quaestio" \
  --results aa_questio \
```

## Included Results

The repository intentionally includes the result files. Important result directories include:

- `results/verification/`: authorship verification runs, ablation results, and summaries
- `results/attribution/`: authorship attribution runs and summaries
- `results/explanations/`: explanation tables for the *Quaestio*
- `results/questio_heatmap/`: intermediate and rendered heatmap outputs

