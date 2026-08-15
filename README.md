# AI Career Intelligence Platform — Resume & Job Matching System

A portfolio-level AI/ML project that builds a **resume ↔ job matching** system: it learns to represent
job postings and candidate resumes in a shared semantic space, extracts structured signals
(skills, experience, education), and recommends the best-matching jobs for a given resume
(and vice versa).

## Project Goal

Given a candidate resume and a pool of job postings, the system should:

1. **Parse** and extract structured fields from free-form text (skills, experience, education).
2. **Embed** resumes and job postings into a shared vector space (semantic matching).
3. **Score** the fit between a resume and each job (skill overlap + semantic similarity + salary/level fit).
4. **Recommend** the top-N jobs for a resume with explainable match signals.

## Repository Structure

```
AI-Career-Intelligence/
│
├── notebooks/                 # ALL analysis lives here (data, EDA, features, training)
│   └── 01_data_collection_and_cleaning.ipynb
│
├── data/
│   ├── raw/                   # Original downloaded dataset (postings.csv)
│   └── processed/             # Cleaned, feature-engineered datasets (built in later steps)
│
├── models/                    # Saved model artifacts (built in later steps)
├── app/                       # Streamlit app (built in the final step)
├── assets/                    # Charts / artifacts referenced by the notebooks
├── requirements.txt
├── README.md
└── .gitignore
```

**Design rule:** all data processing, EDA, feature engineering, and ML/DL training happens inside
Jupyter notebooks (`.ipynb`). No standalone Python scripts are used for preprocessing or training.
The Streamlit app (built at the end) only consumes artifacts produced by the notebooks.

## Dataset

- **Source:** [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
  by Arsh Koneru on Kaggle (scraped with the open-source
  [LinkedIn Job Scraper](https://github.com/arshka/LinkedIn-Job-Scraper)).
- **Mirror used:** Hugging Face `datastax/linkedin_job_listings`, file `postings.csv`
  (123,849 rows × 31 columns, ~493 MB).
- **License:** CC BY-SA 4.0 (research / educational use). The HF mirror declares no explicit
  license — see notebook 01 for details.
- **Key fields:** `job_id`, `title`, `company_name`, `location`, `description`, `min_salary`,
  `max_salary`, `normalized_salary`, `pay_period`, `formatted_work_type`, `work_type`,
  `formatted_experience_level`, `remote_allowed`, `skills_desc`, `views`, `applies`, ... (31 total).

### Downloading the data

The raw file is large and git-ignored. Download it once with:

```powershell
curl.exe -L --fail -o data\raw\postings.csv `
  "https://huggingface.co/datasets/datastax/linkedin_job_listings/resolve/main/postings.csv"
```

Verify integrity (SHA-256 `DE33F27C8D1B226014E0CEDE003404E9B0ACB66DB718671FDA9B3E3538ECA6EA`).

> A single dataset containing **both** real resumes and real job postings with ground-truth
> match labels is not publicly available. Our approach (documented in the notebooks):
> use this realistic job-posting dataset as the job side, then construct the candidate
> (resume) side in a later step from synthetic-but-realistic profiles, creating matching
> pairs **without data leakage** (e.g. train/test splits that never share text between sides).

## Roadmap

| Step | Notebook | What it does |
|------|----------|--------------|
| 1 | `01_data_collection_and_cleaning.ipynb` | Load raw data, document source, initial inspection |
| 2 | `02_eda_and_data_cleaning.ipynb` | Cleaning, missing-value strategy, salary normalization, text cleaning |
| 3 | `03_feature_engineering_skill_extraction.ipynb` | Skill / experience / education extraction, matching-pair construction |
| 4 | `04_semantic_matching_models.ipynb` | Embeddings + similarity + ML/DL matching models |
| 5 | `05_recommendation_evaluation.ipynb` | Top-N recommendation evaluation |
| 6 | `app/` | Streamlit app consuming the saved models (final step) |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```

Then open `notebooks/01_data_collection_and_cleaning.ipynb` and run all cells
(run from the project root so relative data paths resolve).

## Status

Step 1 (data collection & initial inspection) complete. Subsequent steps are built one at a time.
