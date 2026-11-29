"""Conservative text cleaning and evidence extraction utilities."""

from __future__ import annotations

import re

from src.catalog import ROLE_SKILLS, SKILL_ALIASES


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Keep line breaks because PDF text often uses them to separate resume
    # sections and bullet points; flattening them makes evidence excerpts huge.
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _skill_terms() -> list[tuple[str, str]]:
    canonical = {s.lower(): s.lower() for role in ROLE_SKILLS.values() for s in role["skills"]}
    terms = list(canonical.items())
    for alias, target in SKILL_ALIASES.items():
        terms.append((alias.lower(), target.lower()))
    return sorted(set(terms), key=lambda pair: (-len(pair[0]), pair[0]))


SKILL_TERMS = _skill_terms()
CANONICAL_SKILLS = sorted({target for _, target in SKILL_TERMS})
SKILL_PATTERNS = [
    (re.compile(r"(?<![\w])" + re.escape(term) + r"(?![\w])", re.IGNORECASE), canonical)
    for term, canonical in SKILL_TERMS
]


def find_skill_mentions(text: str) -> dict[str, list[str]]:
    """Map canonical skill names to short source excerpts that support them."""
    text = clean_text(text)
    found: dict[str, list[str]] = {}
    for pattern, canonical in SKILL_PATTERNS:
        for match in pattern.finditer(text):
            separators = (".", ";", ",", ":", "\n", "|")
            start = max(text.rfind(mark, 0, match.start()) for mark in separators) + 1
            ends = [
                position for mark in separators
                if (position := text.find(mark, match.end())) >= 0
            ]
            end = min(ends) if ends else len(text)
            excerpt = text[start:end].strip()
            values = found.setdefault(canonical, [])
            if excerpt and excerpt not in values:
                values.append(excerpt[:240])
    return found


def extract_skills(text: str) -> list[str]:
    return sorted(find_skill_mentions(text))


PREFERRED_MARKERS = re.compile(r"\b(preferred|preferably|nice[- ]to[- ]have|bonus|a plus|desirable|optional)\b", re.I)
MANDATORY_MARKERS = re.compile(r"\b(required|must[- ]have|must|required to|minimum|mandatory|need to|essential)\b", re.I)


def extract_requirements(job_description: str) -> dict[str, list[str]]:
    """Classify skill mentions using sentence markers and list-section headings."""
    text = clean_text(job_description)
    result = {"mandatory": [], "preferred": []}
    clauses = re.split(r"(?<=[.!?;])\s+|\n+", text)
    current_bucket = "mandatory"
    for clause in clauses:
        if PREFERRED_MARKERS.search(clause):
            current_bucket = "preferred"
        elif MANDATORY_MARKERS.search(clause):
            current_bucket = "mandatory"
        for skill in find_skill_mentions(clause):
            result[current_bucket].append(skill)
    result["mandatory"] = sorted(set(result["mandatory"]))
    result["preferred"] = sorted(set(result["preferred"]) - set(result["mandatory"]))
    return result
