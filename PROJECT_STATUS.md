# Project Status — AI Career Intelligence Platform

Last audit: 2026-08-16 · Python 3.13 · pyarrow 24.0.0. All notebooks re-executed end-to-end with 0 errors.

## 1. Pipeline (notebooks)

| # | Notebook | Purpose | Cells | Re-run time |
|---|----------|---------|-------|-------------|
| 01 | `01_data_collection_and_cleaning.ipynb` | Load raw `postings.csv`, document source, initial inspection, missing-value strategy, text cleaning, salary/experience/work-type/title/location cleaning, save `cleaned_job_postings.{parquet,csv}` | 96 | ~2 min |
| 02 | `02_eda_and_data_analysis.ipynb` | Exploratory analysis: titles, categories, experience, employment type, location, company, description/skills/salary, temporal coverage, data quality | 69 | ~0.5 min |
| 03 | `03_resume_job_matching_baseline.ipynb` | TF-IDF (title+desc) cosine baseline; 300 pseudo-candidate benchmark; saves `tfidf_vectorizer.pkl` + `tfidf_config.json` | 32 | ~5 min |
| 04 | `04_transformer_semantic_matching.ipynb` | Sentence-BERT (all-MiniLM-L6-v2) corpus + query embeddings; TF-IDF vs SBERT comparison; error analysis; saves `corpus_embeddings.npy`, `corpus_job_ids.npy`, `sbert_config.json` | 40 | ~5 min |
| 05 | `05_skill_gap_analysis.ipynb` | Skill dictionary, corpus-wide skill extraction, skill-gap analysis; saves `skill_dictionary.json` | 21 | ~1 min |
| 06 | `06_job_recommendation_ranking.ipynb` | Combined scoring formula, `recommend_jobs()` API, single-signal vs combined benchmark, error analysis; saves `ranking_config.json` | 21 | ~3 min |

Reproducibility: benchmark seed fixed at 42 (`np.random.default_rng(42)` in notebooks 03/04/06). Re-execution reproduced every metric bit-identical (see §3).

## 2. Artifacts (`models/`)

| File | Size | Source |
|------|------|--------|
| `corpus_embeddings.npy` | 95 MB | Notebook 04 (float16) — 123,699 × 384 |
| `corpus_job_ids.npy` | 1.0 MB | Notebook 04 — aligned 1:1 with the catalog |
| `tfidf_vectorizer.pkl` | 10.8 MB | Notebook 03 |
| `job_skill_matrix.npz` | 15.0 MB | Derived from notebook 05/06 skill extraction — 123,699 × 117 (uint8) + per-job counts |
| `skill_dictionary.json` | 20 KB | Notebook 05 — 117 canonical skills |
| `ranking_config.json` | ~2 KB | Notebook 06 — scoring formula + benchmark results |
| `sbert_config.json` | ~2 KB | Notebook 04 — encoder + TF-IDF/SBERT metrics |
| `tfidf_config.json` | ~2 KB | Notebook 03 — TF-IDF metrics |

Verified: all load; `corpus_job_ids` order == catalog order; skill matrix re-extraction matches the catalog on a 200-job random sample (0 mismatches); app scoring formula matches `ranking_config.json`.

## 3. Evaluation results (300 pseudo-candidates, seed 42, relevance = duplicate cluster; held-out postings remain in index — disclosed)

| Method | P@5 | R@5 | MRR | NDCG@5 |
|--------|-----|-----|-----|--------|
| TF-IDF (title+desc) — Step 4 baseline | 0.301 | 0.987 | 0.951 | 0.960 |
| A. SBERT only | 0.212 | 0.733 | 0.646 | 0.665 |
| B. Skill only | 0.000 | 0.000 | 0.000 | 0.000 |
| C. Combined (0.7·semantic + 0.3·skill) | 0.207 | 0.712 | 0.629 | 0.647 |

Takeaways: TF-IDF's high recall is driven by verbatim keyword overlap; SBERT generalizes beyond exact terms but at lower overall recall; skill-only is not a standalone ranker, so skills enter at a 30% weight; combined is never worse than both signals.

## 4. Streamlit app (`app/app.py`)

- Loads only saved artifacts (no training) and returns a **Top-10** recommendation table with `semantic_similarity`, `skill_match_percentage`, `final_match_score`, `matched_skills`, `missing_skills`.
- Formula (from `ranking_config.json`): `final = 0.7 · max(cosine, 0) + 0.3 · skill_match_ratio`.
- Inputs: pasted text and/or PDF resume (PyMuPDF), optional target role.
- Verified: AppTest text path, AppTest PDF path, missing-artifact error path, headless `streamlit run` (HTTP 200, `/_stcore/health` = ok).

## 5. How to run

```powershell
# Notebooks (from the project root; ~15 min total)
pip install -r requirements.txt
pip install scikit-learn jupyter nbformat nbclient nbconvert ipykernel   # notebook-only extras
jupyter notebook                                    # then Run All in notebooks/01..06

# App (artifacts from notebooks 03-06 must exist in models/)
streamlit run app/app.py
```

## 6. Known limitations

- Benchmark is pseudo/weakly-supervised (no real hiring ground truth); held-out postings remain in the index, which inflates recall — disclosed in every config.
- SBERT is not fine-tuned and truncates at 256 tokens; TF-IDF only matches verbatim terms.
- Skill dictionary is curated (117 skills); long-tail or newer skills are missed; skill signal alone scores 0 on this benchmark.
- Dataset is a ~4-week, US-centric snapshot of LinkedIn postings; salary/experience coverage is partial.
- App needs ~500 MB RAM (95 MB embeddings + SBERT model). First run downloads the SBERT model (~90 MB).
- Notebook 01 also emits a redundant `data/processed/cleaned_job_postings.csv` (~916 MB) alongside the parquet (both git-ignored).
