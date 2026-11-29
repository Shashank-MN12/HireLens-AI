"""Pair-level features shared by training, analysis, and live prediction."""

from __future__ import annotations

import re

import pandas as pd

from src.preprocessing import clean_text, extract_requirements, extract_skills


def pair_features(resume: object, job_description: object) -> dict:
    resume_text, job_text = clean_text(resume), clean_text(job_description)
    candidate_skills = set(extract_skills(resume_text))
    requirements = extract_requirements(job_text)
    all_required = set(requirements["mandatory"] + requirements["preferred"])
    mandatory, preferred = set(requirements["mandatory"]), set(requirements["preferred"])
    words_r = set(re.findall(r"[a-z0-9+#.]+", resume_text.lower()))
    words_j = set(re.findall(r"[a-z0-9+#.]+", job_text.lower()))
    word_union = words_r | words_j
    return {
        "combined_text": f"resume: {resume_text} job: {job_text}",
        "skill_coverage": len(all_required & candidate_skills) / max(1, len(all_required)),
        "mandatory_coverage": len(mandatory & candidate_skills) / max(1, len(mandatory)),
        "preferred_coverage": len(preferred & candidate_skills) / max(1, len(preferred)),
        "word_overlap": len(words_r & words_j) / max(1, len(word_union)),
        "resume_word_count": len(resume_text.split()),
        "job_word_count": len(job_text.split()),
        "candidate_skill_count": len(candidate_skills),
        "required_skill_count": len(all_required),
    }


NUMERIC_FEATURES = [
    "skill_coverage", "mandatory_coverage", "preferred_coverage", "word_overlap",
    "resume_word_count", "job_word_count", "candidate_skill_count", "required_skill_count",
]


def feature_frame(resume: object, job_description: object) -> pd.DataFrame:
    # The fitted pipeline owns feature extraction and vocabulary transformation.
    return pd.DataFrame([{
        "resume_text": clean_text(resume),
        "job_description": clean_text(job_description),
    }])
