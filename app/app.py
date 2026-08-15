"""AI Career Intelligence Platform - Step 8 Streamlit demo app.

Loads only existing artifacts from models/ and performs inference with the
Step 7 ranking formula (recommend_jobs). No training, no notebook analysis.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymupdf
import streamlit as st
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_job_postings.parquet"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DISCLAIMER = (
    "This system estimates job relevance based on semantic similarity and detected "
    "skills. It does not predict hiring or selection probability."
)

REQUIRED_FILES = {
    "job catalog": DATA_PATH,
    "corpus embeddings": MODELS_DIR / "corpus_embeddings.npy",
    "corpus job ids": MODELS_DIR / "corpus_job_ids.npy",
    "skill dictionary": MODELS_DIR / "skill_dictionary.json",
    "job skill matrix": MODELS_DIR / "job_skill_matrix.npz",
    "ranking config": MODELS_DIR / "ranking_config.json",
}


# ---------------------------------------------------------------------------
# Artifact loaders (cached, inference only)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_catalog() -> pd.DataFrame:
    return pd.read_parquet(
        DATA_PATH, columns=["job_id", "title_clean", "company_clean", "location_clean"]
    )


@st.cache_resource(show_spinner=False)
def load_embeddings():
    corpus_embs = np.load(MODELS_DIR / "corpus_embeddings.npy").astype(np.float32)
    job_ids = np.load(MODELS_DIR / "corpus_job_ids.npy")
    return corpus_embs, job_ids


@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_skill_matrix():
    data = np.load(MODELS_DIR / "job_skill_matrix.npz")
    return data["J"], data["job_skill_counts"]


@st.cache_resource(show_spinner=False)
def load_ranking_config():
    with open(MODELS_DIR / "ranking_config.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_matcher():
    with open(MODELS_DIR / "skill_dictionary.json", encoding="utf-8") as f:
        dictionary = json.load(f)
    skills = {canon: info["aliases"] for canon, info in dictionary["skills"].items()}
    token_to_canon = {}
    phrase_to_canon = {}
    for canon, aliases in skills.items():
        for alias in aliases:
            (phrase_to_canon if " " in alias else token_to_canon)[alias] = canon
    phrase_re = re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrase_to_canon) + r")(?![a-z0-9])"
    )
    canonicals = sorted(skills)
    return {
        "canonicals": canonicals,
        "skill_index": {s: i for i, s in enumerate(canonicals)},
        "token_to_canon": token_to_canon,
        "phrase_to_canon": phrase_to_canon,
        "phrase_re": phrase_re,
        "verb_guard": {
            "excel": {"at", "in"},
            "react": {"to", "quickly", "well", "fast"},
            "spark": {
                "your", "interest", "career", "new", "creativity", "innovation",
                "conversation", "dialogue", "change", "action", "growth", "ideas",
                "idea", "enthusiasm", "passion", "curiosity", "imagination",
                "engagement", "awareness", "a", "an",
            },
        },
        "punct": ".,;:!?()[]{}<>=+-*@\\'`|/~#$%^&:",
    }


# ---------------------------------------------------------------------------
# Inference logic (identical to Step 7)
# ---------------------------------------------------------------------------
def extract_skills(text: str, matcher: dict) -> list[str]:
    low = (text or "").lower()
    tokens = low.split()
    skills = set()
    n = len(tokens)
    for i, tok in enumerate(tokens):
        t = tok.strip(matcher["punct"])
        if t in matcher["verb_guard"]:
            nxt = tokens[i + 1].strip(matcher["punct"]) if i + 1 < n else ""
            if nxt in matcher["verb_guard"][t]:
                continue
        canon = matcher["token_to_canon"].get(tok)
        if canon is None:
            canon = matcher["token_to_canon"].get(t)
        if canon:
            skills.add(canon)
    for phrase in matcher["phrase_re"].findall(low):
        skills.add(matcher["phrase_to_canon"][phrase])
    return sorted(skills)


def skill_match_scores(cand_skills: list[str], matcher: dict, J: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if not cand_skills:
        return np.zeros(J.shape[0], dtype=np.float32)
    cols = np.array([matcher["skill_index"][s] for s in cand_skills])
    overlap = J[:, cols].sum(axis=1).astype(np.float32)
    return np.divide(overlap, counts, out=np.zeros_like(overlap, dtype=np.float32), where=counts > 0)


def job_skills_for(idx: int, matcher: dict, J: np.ndarray) -> list[str]:
    return [matcher["canonicals"][c] for c in np.flatnonzero(J[idx])]


def recommend_jobs(profile: str, top_k: int = 10) -> tuple[pd.DataFrame, list[str]]:
    cfg = load_ranking_config()
    sem_weight = cfg["scoring"]["semantic_weight"]
    skill_weight = cfg["scoring"]["skill_weight"]

    df = load_catalog()
    corpus_embs, job_ids = load_embeddings()
    matcher = load_matcher()
    J, counts = load_skill_matrix()
    model = load_model()

    if len(job_ids) != len(df) or not bool((job_ids == df["job_id"].to_numpy()).all()):
        raise RuntimeError("Embedding/job-id order mismatch with the job catalog.")

    cand_skills = extract_skills(profile, matcher)
    qvec = model.encode([profile], normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)[0]
    sem = np.maximum(corpus_embs @ qvec, 0.0)
    skill = skill_match_scores(cand_skills, matcher, J, counts)
    final = sem_weight * sem + skill_weight * skill

    order = np.argsort(-final)[:top_k]
    cand_set = set(cand_skills)
    rows = []
    for r, i in enumerate(order, 1):
        job_skills = set(job_skills_for(i, matcher, J))
        rows.append({
            "rank": r,
            "job_id": int(job_ids[i]),
            "title": df["title_clean"].iloc[i],
            "company": df["company_clean"].iloc[i],
            "location": df["location_clean"].iloc[i],
            "semantic_similarity": round(float(sem[i]), 4),
            "skill_match_percentage": round(100.0 * float(skill[i]), 1),
            "final_match_score": round(float(final[i]), 4),
            "matched_skills": sorted(job_skills & cand_set),
            "missing_skills": sorted(job_skills - cand_set),
        })
    return pd.DataFrame(rows), cand_skills


# ---------------------------------------------------------------------------
# PDF input handling
# ---------------------------------------------------------------------------
def extract_pdf_text(uploaded_file) -> str:
    try:
        with pymupdf.open(stream=uploaded_file.read(), filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
    except Exception:
        raise ValueError("Could not read the PDF - the file may be invalid or corrupted.")
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("The PDF contains no extractable text (e.g. it may be a scanned image).")
    return text


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def strongest_skills(recs: pd.DataFrame, cand_skills: list[str]) -> list[str]:
    counts = Counter(s for sk in recs["matched_skills"] for s in sk)
    if not counts:
        return list(cand_skills)
    return [s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def common_missing_skills(recs: pd.DataFrame) -> list[str]:
    counts = Counter(s for sk in recs["missing_skills"] for s in sk)
    return [s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def scores_chart(recs: pd.DataFrame):
    titles = [t[:42] + ("..." if len(t) > 42 else "") for t in recs["title"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Semantic similarity", x=recs["semantic_similarity"],
                         y=titles, orientation="h"))
    fig.add_trace(go.Bar(name="Skill match %",
                         x=[v / 100 for v in recs["skill_match_percentage"]],
                         y=titles, orientation="h"))
    fig.add_trace(go.Bar(name="Final match score", x=recs["final_match_score"],
                         y=titles, orientation="h"))
    fig.update_layout(
        barmode="group",
        height=max(420, 34 * len(recs)),
        yaxis={"autorange": "reversed", "title": None},
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="AI Career Intelligence Platform",
        page_icon=":briefcase:",
        layout="wide",
    )

    st.title("AI Career Intelligence Platform")
    st.caption("Job recommendation demo - Sentence-BERT semantic similarity + skill matching (Step 7 ranking).")

    missing = [name for name, path in REQUIRED_FILES.items() if not path.exists()]
    if missing:
        st.error("Required artifacts are missing from models/: " + ", ".join(missing))
        st.info("Run the Step 5-7 notebooks first (or restore the artifacts) before starting the app.")
        st.stop()

    st.subheader("1. Your profile")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        resume_text = st.text_area(
            "Paste your resume text",
            height=240,
            placeholder="e.g. Senior Python developer with AWS, Docker, Kubernetes, SQL and machine learning experience.",
        )
    with col2:
        pdf_file = st.file_uploader("...or upload a PDF resume", type=["pdf"])
        target_role = st.text_input("Target role (optional)", placeholder="e.g. Data Scientist")

    if st.button("Analyze", type="primary"):
        try:
            profile_parts = []
            if pdf_file is not None:
                profile_parts.append(extract_pdf_text(pdf_file))
            if resume_text and resume_text.strip():
                profile_parts.append(resume_text.strip())
            if target_role and target_role.strip():
                profile_parts.append(target_role.strip())
            if not profile_parts:
                st.error("Please provide a resume - either paste text or upload a PDF.")
                return

            profile = " ".join(profile_parts)
            with st.spinner("Ranking ~124k job postings..."):
                t0 = time.time()
                recs, cand_skills = recommend_jobs(profile, top_k=10)
            st.session_state["results"] = (recs, cand_skills, time.time() - t0)
        except ValueError as e:
            st.error(str(e))
            return
        except Exception as e:
            st.error("Something went wrong during analysis: %s" % e)
            return

    if "results" not in st.session_state:
        st.info("Provide a resume (paste or upload a PDF) and press **Analyze** to see your top job matches.")
        st.markdown(f"*{DISCLAIMER}*")
        return

    recs, cand_skills, elapsed = st.session_state["results"]

    st.subheader("2. Top 10 recommendations")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Postings ranked", f"{len(load_embeddings()[0]):,}")
    c2.metric("Skills detected", len(cand_skills))
    c3.metric("Top match score", f"{recs.iloc[0]['final_match_score']:.3f}")
    c4.metric("Top skill match", f"{recs.iloc[0]['skill_match_percentage']:.0f}%")

    display_cols = [
        "rank", "job_id", "title", "company", "location",
        "semantic_similarity", "skill_match_percentage", "final_match_score",
        "matched_skills", "missing_skills",
    ]
    st.dataframe(recs[display_cols], width="stretch", hide_index=True)
    st.caption(f"Ranked in {elapsed:.1f}s against the full catalog.")

    st.subheader("3. Candidate summary")
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Your strongest matching skills**")
        strong = strongest_skills(recs, cand_skills)
        st.write("  •  ".join(strong) if strong else "No skills detected in the profile.")
    with col4:
        st.markdown("**Most common missing skills**")
        missing_common = common_missing_skills(recs)
        st.write("  •  ".join(missing_common) if missing_common
                 else "No missing skills among the top recommendations.")

    st.subheader("4. Score comparison")
    st.plotly_chart(scores_chart(recs), width="stretch")

    st.markdown(f"*{DISCLAIMER}*")


if __name__ == "__main__":
    main()
