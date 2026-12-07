# AGENTS.md — Jigsaw Toxic Comment Classification

## 1. Role and project context

You are the coding agent for a **student end-to-end NLP / machine-learning project**, not a production ML platform and not a novel research paper. Work as a careful, pragmatic data scientist: prefer correct, readable, reproducible experiments over complex architecture or impressive-looking dashboards.

The goal is to analyze English Wikipedia comments and predict **six independent binary toxicity labels**:

`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.

This is **multi-label text classification**, not ordinary multiclass classification, binary hate-speech detection, or sentiment analysis. A comment may have zero, one, or multiple positive labels. The eventual deliverables are exploratory analysis, preprocessing decisions, five comparable modelling scenarios, evaluation, and a small Streamlit demo. The primary learning outcomes are **EDA, preprocessing, modelling, and rigorous interpretation of results**.

### Source data

- Kaggle: **Jigsaw Toxic Comment Classification Challenge**.
- Provided archive: `jigsaw-toxic-comment-classification-challenge.zip` (locate by filename; do not hard-code a user's machine-specific absolute path).
- Nested members include `train.csv.zip`, `test.csv.zip`, `test_labels.csv.zip`, `sample_submission.csv.zip`.
- The principal dataset is the labeled **`train.csv`** inside `train.csv.zip`.
- Verified against the supplied original archive (2026-12-01): **159,571 rows, 8 columns, 0 missing cells, 0 exact duplicate comment strings**; positive labels: `toxic=15294`, `severe_toxic=1595`, `obscene=8449`, `threat=478`, `insult=7877`, `identity_hate=1405`.
- A simple normalization (`strip` + lowercase + collapse whitespace) identified **258 duplicate rows beyond first occurrences, distributed across 235 groups**, including **41 groups with conflicting label vectors**. These are preliminary audit references; recompute in the notebook and report your own verified numbers. Changing normalization rules may change the counts.
- The official competition `test_labels.csv` may contain `-1` entries: do not treat them as binary ground truth or merge them into training indiscriminately.

### Research reference

The supplied 2026 IEEE conference paper, **“An Integrated Transformer Architecture for Automated Detection of Toxic Language and Sentiment in Online Comments”** (DOI: `10.1109/IC-ICNS68863.2026.11537651`), uses BERT on Jigsaw's six toxicity labels and separately RoBERTa on Sentiment140 for sentiment, then combines predictions in an app. **Our project uses only the Jigsaw toxicity task.** Do not add Sentiment140, RoBERTa sentiment analysis, or Django merely to copy the paper. Treat reported paper metrics as *literature claims*, not locally achieved scores. Its dataset/split/support reporting needs critical reading; do not assume its results are directly reproducible.

## 2. Five team scenarios — shared context, NOT today's assignment

| ID | Experimental question | Intended method |
| --- | --- | --- |
| S1 | How strong is a simple baseline? | Word TF-IDF `(1,2)` + one-vs-rest Logistic Regression, unweighted |
| S2 | Does weighting help minority labels? | Same as S1, but `class_weight="balanced"` for each binary classifier |
| S3 | Do character patterns help with obfuscated spelling? | Character TF-IDF `(3,5)` + one-vs-rest Logistic Regression, unweighted |
| S4 | Does changing classifier help? | Same word TF-IDF as S1 + one-vs-rest Linear SVM, unweighted |
| S5 | Does contextual representation help? | Fine-tune `distilbert-base-uncased` with six-label BCE-with-logits |

All scenarios must eventually share the **same curated rows, six target columns, and persisted train/validation/test indices**, with comparable metrics and leakage controls. S1 vs S2/S3/S4 are relatively controlled comparisons. S5 is an **end-to-end model-family comparison**; its differences cannot be attributed solely to one preprocessing operation. A simple Streamlit app may later run the chosen model. LinearSVC decision scores are **not probabilities** unless calibrated properly.

**Do not implement these models until explicitly asked. The immediate task is EDA.**

## 3. Immediate scope: EDA ONLY

On the current request, create **one clean, executable Jupyter notebook**:

`notebooks/01_jigsaw_eda.ipynb`

Its purpose is to validate and understand the original dataset, then produce evidence-based recommendations for both TF-IDF and DistilBERT. Do **not** train classifiers, fit TF-IDF, tune hyperparameters, resample, implement a production pipeline, deploy Streamlit, or modify original CSV files during EDA.

A concise markdown report is optional **only if requested**; the notebook must be the single source of truth. Do not create a forest of helper modules, package structures, registries, CLI scripts, classes, configurations, or documents for this stage.

### Recommended notebook sequence

1. **Title, goals, scope**: short Markdown; identify this as Jigsaw multi-label EDA.
2. **Imports, paths, setup**: few dependencies; deterministic sample seed (e.g. 42); find and read `train.csv` from nested ZIP in memory; no need to extract whole archive. Fail with an actionable error if the archive is missing.
3. **Data integrity**: shape, columns, dtypes, label binary validity, missing/blank text, duplicate IDs, exact and normalized duplicate counts. Display **small and safely truncated** samples.
4. **Duplicate conflicts**: count normalized duplicate groups and conflicting six-label vectors; show a small set of masked/truncated examples; do not silently delete or reconcile.
5. **Target distribution**: positive/negative counts and rates for six labels; `any_toxic` indicator **for EDA only**; number of positive labels per row; label cardinality/density.
6. **Label relationships**: co-occurrence matrix, conditional probabilities, top label combinations; explain that multiple positive labels may overlap.
7. **Text properties**: character and approximate word counts, percentiles, length distributions, long-text outliers, comparisons by `any_toxic` and label.
8. **Selected linguistic patterns**: URL, markup, repeated punctuation, capitalization, newline and non-ASCII incidence where useful; do not confuse all such patterns with noise.
9. **Lexical exploration**: top word/unigram and bigram frequencies, contrasting selected subsets; avoid printing offensive material gratuitously. Fit statistical counts on the analysis sample only as descriptive EDA; **never label this as a deployed feature model**.
10. **Optional DistilBERT token-length audit**: only if tokenizer is already available or can be loaded without disrupting the run. Quantify fraction of comments exceeding 128/256/512 tokens, accounting for special tokens. Sampling is fine if documented; do not confuse word counts with tokenizer counts. If dependencies/download unavailable, record as a limitation and move on.
11. **EDA findings → decisions**: a compact summary table: `finding | numerical evidence | implications for TF-IDF | implications for DistilBERT | remaining uncertainty`.
12. **Validation and finish**: check asserted invariants, summarize key risks, record analyses skipped and next steps. Do not proceed to training.

Use a Markdown explanation directly **after each meaningful table or figure**, with: *what we see → why it matters → what we should investigate/do next*. Be skeptical of claims unsupported by data. Use simple visuals with readable axes and consistent denominators. Limit plots to useful questions, not plot count targets.

## 4. Code quality and notebook conventions

**Prioritize clean, educational, maintainable notebook code. No overengineering.**

- Use straightforward `pandas`, `numpy`, `matplotlib`/`seaborn`, and `scikit-learn` utilities only when they add value. Transformer tokenizer is optional for the token-length audit.
- Prefer short cells and meaningful variable names: `df`, `label_cols`, `label_counts`, `comment_length`, etc.
- Avoid giant cells, deeply nested functions, unnecessary classes, decorators, abstract interfaces, data loaders, custom frameworks, `src/` scaffolding, Hydra/MLflow/W&B, databases, and complex logging.
- Keep transformations transparent. Add a short helper function **only if logic is reused or meaningfully clarified**. Do not create a helper for every one-line operation.
- Separate source dataframe from temporary analysis columns. Avoid accidental mutation; use `.copy()` if necessary.
- Put a plain-English explanation for every non-obvious assumption (normalization, sampling, definition of a label statistic, limits of tokenizer estimates).
- Show figures inline in the notebook. Save PNGs only if explicitly requested; do not create dozens of redundant artifacts.
- Use a small number of clear Markdown headings, progress-friendly section numbering, and a final summary so a teammate can see where execution stopped.
- Show runtime progress only for genuinely slow work (e.g. near-duplicate/token-length scans), and make expensive analyses optional or sampled.
- Do not spam warnings, print complete long comments, or dump huge DataFrames.
- Keep notebook cells executable top to bottom on a clean kernel. **No hidden global state** from previous runs.
- Avoid `pip install` inside every notebook run. If a needed dependency is missing, state one minimal installation command and implement a reasonable fallback when possible.
- Prefer CPU-friendly EDA; do not require GPU for this phase.
- Use relative paths from project root or a simple user-editable `DATA_PATH`; never use a developer's private absolute directory.

### Computation and memory

159K comments are manageable in pandas, but pairwise near-duplicate scans are not. Never compute O(N²) text similarity. Prefer sample-based diagnostics or efficient candidate generation only if clearly justified. Do not convert a full sparse TF-IDF matrix to dense. When using NLP tokenizers on the full corpus, batch and report progress or take a documented reproducible sample. Favor reliable completion over exhaustive expensive extras.

## 5. Experimental integrity rules (for future modelling)

1. **Single authoritative dataset preparation and split** for the team; export split IDs only when the team approves a concrete duplicate/conflict policy. Target is 80/10/10, but proportions are a plan, not a verified split.
2. Resolve duplicate groups **before split**, or keep all equivalent comments in the same split; assess group-aware leakage and limitations of iterative multi-label stratification.
3. Fit vocabulary and IDF **on training only**. Validation selects settings/thresholds. Test is held out until final evaluation.
4. For fair comparison, keep labels, rows, splits, and evaluation protocol constant. **Do not force identical text normalization on TF-IDF and DistilBERT** when inappropriate.
5. Do not automatically remove negation words, punctuation, capitalization, or offensive terms; these can carry predictive information.
6. Avoid standard SMOTE on high-dimensional sparse TF-IDF with multi-label targets as a default. S2 uses class weighting, not SMOTE; other sampling methods need explicit approval and controlled evaluation.
7. Report **macro-F1, micro-F1, per-label precision/recall/F1 and PR-AUC**, plus confusion matrices per binary label where useful. Accuracy alone is misleading due to extreme imbalance.
8. Start with threshold 0.5 where probability scores exist; if tuning, choose thresholds **using validation only** under the same policy. For LinearSVC, raw scores are not probabilities and zero is the default decision boundary; calibrate with a valid procedure if probabilities are needed.
9. Record random seeds, versions, runtime/hardware, and costs for meaningful comparisons. Transformer preprocessing includes proper tokenizer, dynamic padding, and evidence-informed `max_length`.
10. Clearly separate **observed results**, **paper-reported results**, **assumptions**, and **proposals**. Never fabricate results or present unrun experiments as completed.

## 6. Scope control and completion criteria

Before adding a feature, ask: **Does this help answer an EDA question or support a justified preprocessing decision?** If no, omit it. Do not create an app, architecture diagram, five notebooks, training code, synthetic text examples, dashboards, or extra configuration files unless directly requested.

The EDA task is complete when:

- `notebooks/01_jigsaw_eda.ipynb` exists and runs top-to-bottom (or clearly flags a documented optional dependency limitation).
- Dataset counts, target distributions, duplicate conflicts, label overlaps, and text properties are calculated from the actual source.
- Each key visualization has a short, evidence-based interpretation.
- A final summary identifies leakage/imbalance risks and recommends **separate** traditional-ML and DistilBERT preprocessing, without training either.
- The original source data are unchanged.

In your final chat response, report: notebook path; analyses performed; 5–8 key numeric findings; what could not be verified; and the next safe step. Be concise and critical, not congratulatory.

**Operating principle: simple code, honest analysis, reproducible notebooks, one step at a time.**
