"""Deterministic synthetic resume/job-pair data for a transparent prototype."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from src.catalog import ROLE_SKILLS

LABELS = {0: "Unsuitable", 1: "Partially Suitable", 2: "Suitable"}
SEED = 2026


def _choose_resume_skills(rng: random.Random, label: int, must: list[str], preferred: list[str]) -> list[str]:
    if label == 0:
        # Most mandatory evidence is absent; occasional transferable skills
        # make these examples less trivial than wholly unrelated profiles.
        selected = rng.sample(must, min(rng.randint(0, 1), len(must)))
        if preferred and rng.random() < 0.2:
            selected += rng.sample(preferred, 1)
    elif label == 1:
        n_must = rng.randint(max(1, len(must) // 2 - 1), max(1, len(must) // 2))
        selected = rng.sample(must, min(n_must, len(must)))
        if preferred and rng.random() < 0.65:
            selected += rng.sample(preferred, 1)
    else:
        selected = list(must)
        selected += [x for x in preferred if rng.random() < 0.8]
        # Occasionally omit one requirement to create realistic borderline fits.
        if len(selected) > 3 and rng.random() < 0.25:
            selected.remove(rng.choice(selected))
    return list(dict.fromkeys(selected))


def generate_pairs(seed: int = SEED, examples_per_class_per_role: int = 12) -> pd.DataFrame:
    """Generate balanced scenarios; labels encode simulated skill evidence only."""
    rng = random.Random(seed)
    other_skills = sorted({s for role in ROLE_SKILLS.values() for s in role["skills"]})
    rows: list[dict] = []
    for role_id, role in sorted(ROLE_SKILLS.items()):
        skills = role["skills"]
        for label in (0, 1, 2):
            for replicate in range(examples_per_class_per_role):
                sample_id = f"{role_id}_{label}_{replicate:03d}"
                shuffled = skills[:]
                rng.shuffle(shuffled)
                n_must = rng.randint(3, min(5, len(shuffled) - 1))
                must, preferred = shuffled[:n_must], shuffled[n_must:n_must + 2]
                candidate_skills = _choose_resume_skills(rng, label, must, preferred)
                # Background skills are sampled from elsewhere to challenge
                # systems that reward any overlap instead of relevant overlap.
                background = [s for s in other_skills if s not in skills]
                candidate_skills += rng.sample(background, min(rng.randint(0, 2), len(background)))
                candidate_skills = list(dict.fromkeys(candidate_skills))
                years_required = rng.choice([1, 2, 3, 5])
                years_claimed = rng.choice([0, 1, 2, 3, 4, 6, 8])
                resume_body = "; ".join(
                    f"Applied {skill} in a project and documented the outcome" for skill in candidate_skills
                )
                resume = (
                    f"{role['title']} candidate with {years_claimed} years of relevant experience. "
                    f"Skills and project evidence: {resume_body}. "
                    "Education: Bachelor's degree."
                )
                job = (
                    f"Role: {role['title']}. We need a professional with at least {years_required} years of experience. "
                    f"Required skills: {', '.join(must)}. "
                    f"Preferred skills: {', '.join(preferred)}. "
                    "A bachelor's degree is preferred."
                )
                must_covered = len(set(must) & set(candidate_skills))
                coverage = len(set(must + preferred) & set(candidate_skills)) / len(must + preferred)
                rows.append({
                    "pair_id": sample_id,
                    "occupation_group": role_id,
                    "candidate_id": f"candidate_{sample_id}",
                    "job_id": f"job_{role_id}_{replicate:03d}",
                    "job_title": role["title"],
                    "resume_text": resume,
                    "job_description": job,
                    "resume_skills": "|".join(candidate_skills),
                    "mandatory_skills": "|".join(must),
                    "preferred_skills": "|".join(preferred),
                    "mandatory_coverage": must_covered / len(must),
                    "skill_coverage": coverage,
                    "resume_word_count": len(resume.split()),
                    "job_word_count": len(job.split()),
                    "experience_years_claimed": years_claimed,
                    "experience_years_required": years_required,
                    "label_id": label,
                    "label": LABELS[label],
                })
    return pd.DataFrame(rows)


def write_dataset(output_path: str | Path, seed: int = SEED) -> pd.DataFrame:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = generate_pairs(seed=seed)
    data.to_csv(output_path, index=False)
    return data


if __name__ == "__main__":
    path = Path("data/processed/synthetic_pairs.csv")
    data = write_dataset(path)
    print(f"Wrote {len(data)} synthetic pairs to {path}")
    print(data["label"].value_counts().sort_index().to_string())
