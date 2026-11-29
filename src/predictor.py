"""Explainable hybrid resume/job prediction interface."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np

from src.catalog import KNOWN_ROLES, RELATED_SKILLS
from src.features import NUMERIC_FEATURES, feature_frame
from src.preprocessing import (
    CANONICAL_SKILLS, PREFERRED_MARKERS, clean_text, extract_requirements,
    find_skill_mentions,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "hirelens_model.joblib"
CLASS_SCORE = {0: 5.0, 1: 55.0, 2: 95.0}


@lru_cache(maxsize=2)
def _load_bundle(path: str):
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model is missing at {model_path}. Run python scripts/prepare_data.py "
            "and python scripts/train_model.py first."
        )
    return joblib.load(model_path)


def _years(text: str) -> int | None:
    patterns = [
        r"(?:at least\s+|minimum(?: of)?\s+|min\.?\s*)?(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+)?experience",
        r"(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:in|of)\s+(?:the\s+)?(?:field|industry|work)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return int(match.group(1))
    return None


def _experience(resume: str, job: str) -> dict:
    need, have = _years(job), _years(resume)
    requirement_clause = next(
        (part for part in re.split(r"(?<=[.!?;])\s+|\n+", job) if _years(part) is not None),
        "",
    )
    requirement_type = "preferred" if PREFERRED_MARKERS.search(requirement_clause) else "mandatory"
    if need is None:
        status = "not_specified"
        explanation = "The job description does not state a numeric experience requirement."
    elif have is None:
        status = "not_stated"
        explanation = f"The job asks for {need}+ years; the resume does not state a numeric duration."
    elif have >= need:
        status = "meets_stated_requirement"
        explanation = f"The resume states {have} years; the job asks for {need}+."
    else:
        status = "below_stated_requirement"
        explanation = f"The resume states {have} years; the job asks for {need}+."
    return {
        "status": status, "required_years": need, "resume_years": have,
        "requirement_type": requirement_type if need is not None else None,
        "explanation": explanation,
    }


DEGREE_RANK = {
    "high school": 1, "associate": 2, "bachelor": 3, "bachelors": 3, "bachelor's": 3,
    "b.s.": 3, "b.a.": 3, "undergraduate": 3, "master": 4, "masters": 4,
    "master's": 4, "m.s.": 4, "m.a.": 4, "mba": 4, "ph.d.": 5, "phd": 5, "doctorate": 5,
}


def _degree_rank(text: str) -> tuple[int | None, str | None]:
    low = text.lower()
    patterns = [
        (5, "doctoral degree", r"\b(ph\.?d\.?|doctorate|doctoral degree)\b"),
        (4, "master's degree", r"\b(master'?s?|m\.?s\.?|m\.?a\.?|mba)\b"),
        (3, "bachelor's degree", r"\b(bachelor'?s?|b\.?s\.?|b\.?a\.?|undergraduate)\b"),
        (2, "associate degree", r"\bassociate(?:'s)?\b"),
        (1, "high school", r"\b(high school|secondary school)\b"),
    ]
    for rank, label, pattern in patterns:
        if re.search(pattern, low):
            return rank, label
    return None, None


def _qualification(resume: str, job: str) -> dict:
    req, have = _degree_rank(job), _degree_rank(resume)
    requirement_clause = next(
        (part for part in re.split(r"(?<=[.!?;])\s+|\n+", job) if _degree_rank(part)[0] is not None),
        "",
    )
    requirement_type = "preferred" if PREFERRED_MARKERS.search(requirement_clause) else "mandatory"
    if req[0] is None:
        status = "not_specified"
        explanation = "No degree requirement was detected in the job description."
    elif have[0] is None:
        status = "not_stated"
        explanation = f"The job mentions {req[1]}; the resume does not state a degree level."
    elif have[0] >= req[0]:
        status = "meets_stated_requirement"
        explanation = f"The resume states {have[1]}, at or above the job's {req[1]} level."
    else:
        status = "below_stated_requirement"
        explanation = f"The resume states {have[1]}; the job mentions {req[1]}."
    return {
        "status": status, "required_level": req[1], "resume_level": have[1],
        "requirement_type": requirement_type if req[0] is not None else None,
        "explanation": explanation,
    }


def _is_negated(text: str, skill: str) -> bool:
    pattern = rf"\b(no|without|lack(?:s|ing)?|not experienced with|not proficient in)\b(?:\s+\w+){{0,4}}\s+{re.escape(skill)}\b"
    return bool(re.search(pattern, text, re.I))


def _unseen_terms(job: str) -> list[str]:
    """Find likely unrecognized terms only in explicitly labeled skill lists."""
    found: set[str] = set()
    for clause in re.split(r"(?<=[.!?;])\s+|\n+", job):
        if not re.search(r"(required skills?|must[- ]have|preferred skills?|nice[- ]to[- ]have)", clause, re.I):
            continue
        segment = re.sub(
            r"^.*?(required skills?|must[- ]have|preferred skills?|nice[- ]to[- ]have)\s*:?\s*",
            "", clause, flags=re.I,
        )
        for skill in CANONICAL_SKILLS:
            segment = re.sub(r"(?<![\w])" + re.escape(skill) + r"(?![\w])", " ", segment, flags=re.I)
        segment = re.sub(r"\b(and|or|with|plus|preferred|required|skills?|experience|years?)\b", " ", segment, flags=re.I)
        for token in re.split(r"[,/|]+", segment):
            token = re.sub(r"^[\s:.-]+|[\s:.-]+$", "", token)
            token = re.sub(r"\s+", " ", token)
            if 2 <= len(token) <= 40 and re.search(r"[A-Za-z]", token) and len(token.split()) <= 4:
                if token.lower() not in {s.lower() for s in CANONICAL_SKILLS}:
                    found.add(token)
    return sorted(found)


def _role_known(job: str) -> bool:
    low = job.lower()
    return any(title in low for title in KNOWN_ROLES)


def _distribution(estimator, matrix) -> tuple[list[float], str]:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(matrix)[0]
        return [float(x) for x in proba], "uncalibrated model probabilities"
    decision = np.asarray(estimator.decision_function(matrix))
    if decision.ndim == 1:
        decision = np.array([-decision[0], decision[0]])
    decision = decision[0] if decision.ndim > 1 else decision
    scores = np.exp(decision - np.max(decision))
    scores = scores / max(scores.sum(), 1e-12)
    return [float(x) for x in scores], "softmax of decision scores (not a probability)"


def _top_model_features(model, matrix, class_index: int, limit: int = 5) -> list[dict]:
    transformer = model.named_steps["features"]
    classifier = model.named_steps["classifier"]
    names = list(transformer.vectorizer_.get_feature_names_out()) + NUMERIC_FEATURES
    explainable_numeric = {"skill_coverage", "mandatory_coverage", "preferred_coverage"}
    explainable = {
        i for i, name in enumerate(names)
        if name in CANONICAL_SKILLS or name in explainable_numeric
    }
    if hasattr(classifier, "coef_"):
        row_index = list(classifier.classes_).index(class_index)
        contributions = np.asarray(matrix.multiply(classifier.coef_[row_index]).toarray()).ravel()
    elif hasattr(classifier, "feature_importances_"):
        contributions = np.asarray(matrix.toarray()).ravel() * classifier.feature_importances_
    else:
        return []
    positive = np.asarray([i for i in explainable if contributions[i] > 0], dtype=int)
    chosen = positive[np.argsort(contributions[positive])[-limit:][::-1]]
    return [
        {"feature": str(names[i]), "contribution": round(float(contributions[i]), 4)}
        for i in chosen
    ]


def predict(resume: str, job_description: str) -> dict[str, Any]:
    """Return JSON-serializable suitability analysis for one resume/job pair."""
    if not isinstance(resume, str) or not isinstance(job_description, str):
        raise TypeError("resume and job_description must both be strings.")
    resume_text, job_text = clean_text(resume), clean_text(job_description)
    if not resume_text or not job_text:
        raise ValueError("Both resume and job description must contain readable text.")
    if len(resume_text) > 100_000 or len(job_text) > 100_000:
        raise ValueError("Input is too long (maximum 100,000 characters per field).")

    bundle = _load_bundle(str(MODEL_PATH))
    model = bundle["model"]
    model_name = bundle["model_name"]
    X = feature_frame(resume_text, job_text)
    transformer = model.named_steps["features"]
    classifier = model.named_steps["classifier"]
    transformed = transformer.transform(X)
    predicted = int(classifier.predict(transformed)[0])
    distribution, confidence_method = _distribution(classifier, transformed)
    confidence = float(max(distribution))
    model_score = sum(CLASS_SCORE.get(i, 50.0) * p for i, p in enumerate(distribution))
    model_features = _top_model_features(model, transformed, predicted)

    resume_mentions = find_skill_mentions(resume_text)
    positive_mentions = {
        skill: excerpts for skill, excerpts in resume_mentions.items()
        if not _is_negated(resume_text, skill)
    }
    requirements = extract_requirements(job_text)
    mandatory = requirements["mandatory"]
    preferred = requirements["preferred"]
    exact_matched = sorted(set(mandatory + preferred) & set(positive_mentions))
    missing_mandatory = []
    for skill in sorted(set(mandatory) - set(positive_mentions)):
        negated = _is_negated(resume_text, skill)
        missing_mandatory.append({
            "skill": skill,
            "status": "confirmed_mismatch" if negated else "not_found_in_resume",
            "evidence_status": "explicitly_denied" if negated else "not_documented",
        })
    missing_preferred = sorted(set(preferred) - set(positive_mentions))
    related = []
    for required_skill in mandatory + preferred:
        for candidate_skill, related_skills in RELATED_SKILLS.items():
            if required_skill in related_skills and candidate_skill in positive_mentions:
                related.append({
                    "requirement": required_skill,
                    "related_resume_skill": candidate_skill,
                    "note": "Related signal only; it does not count as an exact mandatory match.",
                    "evidence": positive_mentions[candidate_skill][0],
                })
    mandatory_score = len(set(mandatory) & set(positive_mentions)) / max(1, len(mandatory))
    preferred_score = len(set(preferred) & set(positive_mentions)) / max(1, len(preferred))
    skill_score = len(set(mandatory + preferred) & set(positive_mentions)) / max(1, len(set(mandatory + preferred)))
    if mandatory:
        evidence_score = 75 * mandatory_score + 25 * preferred_score
    elif preferred:
        evidence_score = 100 * preferred_score
    else:
        evidence_score = 0.0
    matching_score = round(max(0.0, min(100.0, 0.55 * model_score + 0.45 * evidence_score)), 1)

    experience = _experience(resume_text, job_text)
    qualification = _qualification(resume_text, job_text)
    hard_mismatch = any(
        item["status"] == "confirmed_mismatch" for item in missing_mandatory
    ) or (
        experience["status"] == "below_stated_requirement"
        and experience.get("requirement_type") == "mandatory"
    ) or (
        qualification["status"] == "below_stated_requirement"
        and qualification.get("requirement_type") == "mandatory"
    )
    if hard_mismatch:
        matching_score = min(matching_score, 69.0)
    if matching_score >= 70 and not hard_mismatch:
        suitability = "Suitable"
    elif matching_score >= 40:
        suitability = "Partially Suitable"
    else:
        suitability = "Unsuitable"

    unknown = _unseen_terms(job_text)
    vectorizer = model.named_steps["features"].vectorizer_
    tokens = vectorizer.build_analyzer()(f"resume: {resume_text} job: {job_text}")
    vocab = vectorizer.vocabulary_
    oov_ratio = sum(token not in vocab for token in tokens) / max(1, len(tokens))
    warnings = [
        "Training labels are simulated; model scores do not estimate recruiter agreement or hiring outcomes.",
        "Confidence is an uncalibrated model score and must not be read as a probability of job success.",
    ]
    if len(resume_text.split()) < 20 or len(job_text.split()) < 15:
        warnings.append("One or both inputs are short; extracted evidence and model output may be unstable.")
    if not mandatory and not preferred:
        warnings.append("No catalog skill requirements were detected; the score has weak evidence.")
    if unknown:
        warnings.append("Some explicitly listed job skill terms are outside the starter catalog and cannot be verified.")
    if not _role_known(job_text):
        warnings.append("Job role is outside the starter catalog; the text model can still score it, but role-specific coverage is limited.")
    if experience["status"] == "not_stated":
        warnings.append("Experience is not stated in the resume; this is missing information, not a confirmed mismatch.")
    if qualification["status"] == "not_stated":
        warnings.append("Qualification is not stated in the resume; this is missing information, not a confirmed mismatch.")
    if confidence < 0.5:
        warnings.append("Model class scores are close; treat the predicted category as uncertain.")
    if oov_ratio > 0.35:
        warnings.append("Many input terms are outside the training vocabulary; prediction reliability may be lower.")

    matched = [{
        "skill": skill,
        "evidence": positive_mentions[skill][0],
        "requirement_type": "mandatory" if skill in mandatory else "preferred",
    } for skill in exact_matched]
    explanations = [
        f"The model's predicted class is {bundle['class_names'][predicted]} using {model_name}.",
        f"Exact skill evidence covers {mandatory_score:.0%} of mandatory and {preferred_score:.0%} of preferred requirements.",
        experience["explanation"],
        qualification["explanation"],
    ]
    if model_features:
        explanations.append(
            "Top positive model signals: "
            + ", ".join(item["feature"] for item in model_features)
            + "."
        )
    return {
        "matching_score": matching_score,
        "suitability": suitability,
        "matched_skills": matched,
        "missing_mandatory_requirements": missing_mandatory,
        "missing_preferred_requirements": missing_preferred,
        "unseen_job_skills": unknown,
        "related_skill_signals": related,
        "experience_assessment": experience,
        "qualification_assessment": qualification,
        "prediction_explanation": explanations,
        "model_feature_evidence": model_features,
        "confidence": round(confidence, 4),
        "confidence_method": confidence_method,
        "model_prediction": bundle["class_names"][predicted],
        "skill_coverage": round(float(skill_score), 4),
        "mandatory_coverage": round(float(mandatory_score), 4),
        "warnings": warnings,
    }


def predict_json(resume: str, job_description: str) -> str:
    """Convenience wrapper for integrations that require serialized JSON."""
    return json.dumps(predict(resume, job_description), ensure_ascii=False)
