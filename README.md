# AI Career Intelligence Platform

A resume-to-job matching system that ranks the most relevant job postings for a candidate resume using semantic similarity and skill overlap.

## Problem statement

Job seekers face thousands of postings that describe the same role in different words. Keyword-only search misses relevant jobs whose descriptions use synonyms, while skills are listed inconsistently ("Python", "python", "py"). The goal is to combine a semantic representation of job postings and resumes with explicit skill extraction, and surface the top jobs with explainable match signals — not a black-box "hire/no-hire" score.

## Key features

- **Semantic matching** with Sentence-BERT embeddings over job titles + descriptions.
- **Skill extraction** from free text using a curated 117-skill dictionary.
- **Skill-gap analysis** — for each recommendation, which skills the candidate matches and which are missing.
- **Combined ranking** — semantic similarity and skill overlap blended into one score.
- **Streamlit demo** — paste a resume or upload a PDF, get a Top-10 ranking with scores and matched/missing skills.

## Architecture / workflow

All analysis lives in Jupyter notebooks (`notebooks/01`–`06`). Each notebook saves its artifacts to `models/`; the Streamlit app (`app/app.py`) only loads those artifacts and does inference — it never retrains.

```
raw postings.csv ──▶ 01 clean ──▶ 02 EDA ──▶ 03 TF-IDF baseline
                                          ──▶ 04 Sentence-BERT embeddings
                                          ──▶ 05 skill dictionary + extraction
                                          ──▶ 06 ranking + benchmark
                                                │
                                                ▼
                                      models/ (artifacts)
                                                │
                                                ▼
                                     app/app.py (Streamlit, Top-10)
```

## Dataset and limitations

- **Source:** LinkedIn Job Postings (2023–2024) — Kaggle by Arsh Koneru; mirror used: Hugging Face `datastax/linkedin_job_listings`, `postings.csv` (123,849 rows × 31 columns, ~493 MB). License: CC BY-SA 4.0 (research/educational use).
- **After cleaning:** 123,699 job postings with cleaned title, description, company, location, employment type, experience level, and (sparse) salary.
- The raw data is git-ignored. Download it once before running the notebooks:

```powershell
curl.exe -L --fail -o data\raw\postings.csv `
  "https://huggingface.co/datasets/datastax/linkedin_job_listings/resolve/main/postings.csv"
```

- **Snapshot scope:** the data covers roughly a four-week, US-centric window — not the full 2023–2024 market. `skills_desc` was found unreliable and is excluded from the primary pipeline.

## Methodology

1. **Data cleaning (01)** — missing-value strategy, text cleaning (incl. mojibake artifacts), salary winsorization, and normalization of title/location/experience/work-type. Kept as side-information, not part of the match score.
2. **EDA (02)** — title/company/location distributions, description-length analysis, salary and temporal coverage. Findings: the market is an extreme long tail, descriptions are long and rich enough for text matching.
3. **TF-IDF baseline (03)** — TF-IDF over `title_clean + description_clean` (n-grams 1–2, `min_df=3`, sublinear TF), cosine similarity ranking.
4. **Sentence-BERT (04)** — `all-MiniLM-L6-v2` (384-dim, L2-normalized) embeddings of the same job text; corpus cached in `models/corpus_embeddings.npy` (float16). No fine-tuning.
5. **Skill extraction (05)** — a curated dictionary of 117 canonical skills with aliases; verb-guards prevent false hits ("excel at…", "react quickly…"); outputs `models/skill_dictionary.json` and a 123,699 × 117 job-skill matrix.
6. **Skill-gap analysis (05)** — for a job, skill match ratio = |candidate skills ∩ job skills| / |job skills|; jobs with no detected skills score 0.
7. **Job ranking (06)** — combines the two signals into `recommend_jobs()`:

```
final_score = 0.7 × semantic_similarity + 0.3 × skill_match_ratio
```

where `semantic_similarity = max(cosine_similarity, 0)` and `skill_match_ratio` is the skill-match ratio above. Weights and formula are stored in `models/ranking_config.json`, and the app reads them from there.

## Evaluation results

The benchmark uses **pseudo-candidates**: 300 postings are held out (fixed seed 42), and each becomes a query built from its own title, experience level, and top-20 high-IDF keywords. Relevance is defined as **duplicate clusters** — postings with near-identical descriptions. **This is weakly supervised and is NOT real hiring or shortlisting data.** Held-out postings remain in the index, which inflates recall; the setup and this caveat are documented in every saved config.

| Method | P@5 | R@5 | MRR | NDCG@5 |
|--------|-----|-----|-----|--------|
| TF-IDF (title + description) | 0.301 | 0.987 | 0.951 | 0.960 |
| Sentence-BERT only | 0.212 | 0.733 | 0.646 | 0.665 |
| Skill-only | 0.000 | 0.000 | 0.000 | 0.000 |
| Combined (0.7 semantic + 0.3 skill) | 0.207 | 0.712 | 0.629 | 0.647 |

Reading: TF-IDF's high recall comes from verbatim keyword overlap, which the duplicate-cluster relevance rewards. Sentence-BERT finds matches beyond exact terms but at lower overall recall — it did **not** beat TF-IDF on this benchmark. Skill-only alone cannot rank jobs (all zeros), so skills enter at a 30% weight. The combined model is never worse than both single signals. On real hiring data with genuine labels, these numbers would not transfer directly.

## Streamlit demo

```powershell
pip install -r requirements.txt
streamlit run app/app.py
```

Requires the artifacts in `models/` (generated by notebooks 03–06; large binaries are git-ignored). The app:

- accepts a **paste-in resume text**, a **PDF resume** (PyMuPDF text extraction), and an optional target role;
- returns a **Top-10 ranking** over the full catalog (~124k postings) with `semantic_similarity`, `skill_match_percentage`, `final_match_score`;
- shows **matched and missing skills** per job and a candidate summary of strongest / most-missing skills;
- charts the three scores side by side.

## Project structure

```
.
├── app/                 # Streamlit demo (app/app.py)
├── assets/              # placeholder for charts / images
├── data/
│   ├── raw/             # postings.csv (git-ignored, re-downloadable)
│   └── processed/       # cleaned_job_postings.parquet (git-ignored)
├── models/              # artifacts (large binaries git-ignored; *.json tracked)
├── notebooks/
│   ├── 01_data_collection_and_cleaning.ipynb
│   ├── 02_eda_and_data_analysis.ipynb
│   ├── 03_resume_job_matching_baseline.ipynb
│   ├── 04_transformer_semantic_matching.ipynb
│   ├── 05_skill_gap_analysis.ipynb
│   └── 06_job_recommendation_ranking.ipynb
├── .gitignore
├── PROJECT_STATUS.md    # detailed status, artifacts, and results
├── README.md
└── requirements.txt
```

## Installation and usage

```powershell
# app dependencies
pip install -r requirements.txt

# run the demo (needs models/ artifacts present)
streamlit run app/app.py

# run the notebooks end-to-end (from the project root)
pip install scikit-learn jupyter nbformat nbclient nbconvert ipykernel
jupyter notebook    # then Run All in notebooks/01..06
```

The first app run downloads the Sentence-BERT model (~90 MB). Re-running notebooks 01–06 takes roughly 15 minutes and regenerates all artifacts.

## Limitations

- **Evaluation is not real hiring data.** The pseudo-candidate, duplicate-cluster benchmark cannot measure actual shortlisting or hiring performance.
- Held-out postings remain in the index, inflating recall.
- Sentence-BERT is not fine-tuned for this domain and truncates descriptions at 256 tokens; TF-IDF only matches verbatim terms.
- The skill dictionary is curated (117 skills) and misses long-tail or newer skills; the skill signal alone scored 0 on this benchmark.
- The dataset is a ~4-week, US-centric snapshot; salary and experience coverage are partial.
- The app uses roughly ~500 MB of RAM (embeddings + model).

## Future improvements

- Fine-tune Sentence-BERT (or a cross-encoder reranker) on domain data.
- Evaluate on real hiring outcomes (applications, interviews, hires) instead of duplicate clusters.
- Expand the skill dictionary into a versioned taxonomy with synonyms and hierarchy.
- Combine dense retrieval with BM25 hybrid search and a second-stage reranker.
- Fold salary, experience level, location, and employment-type fit into the final score.
- Add reverse search (job → matching candidate profiles) and user-adjustable weights.
