"""Regression tests for preprocessing, synthetic data, and the prediction contract."""

from __future__ import annotations

import json
import unittest

from src.data_generation import generate_pairs
from src.predictor import predict
from src.preprocessing import extract_requirements, extract_skills, find_skill_mentions


class PreprocessingTests(unittest.TestCase):
    def test_skill_synonyms_normalize(self):
        self.assertIn("javascript", extract_skills("Built a frontend app using JS and ReactJS."))
        self.assertIn("postgresql", extract_skills("Managed Postgres databases."))
        self.assertIn("scikit-learn", extract_skills("Used sklearn for classification."))

    def test_required_and_preferred_are_separate(self):
        result = extract_requirements(
            "Required skills: Python and SQL. Preferred skills: Tableau and statistics."
        )
        self.assertEqual(set(result["mandatory"]), {"python", "sql"})
        self.assertEqual(set(result["preferred"]), {"tableau", "statistics"})

    def test_pdf_like_sections_keep_skill_evidence_local(self):
        mentions = find_skill_mentions("TECHNICAL SKILLS\nPython, SQL\nPROJECTS\nBuilt a dashboard with Tableau.")
        self.assertEqual(mentions["python"][0], "Python")
        self.assertEqual(mentions["sql"][0], "SQL")
        self.assertEqual(mentions["tableau"][0], "Built a dashboard with Tableau")

    def test_required_and_preferred_bullet_headings_carry_priority(self):
        result = extract_requirements(
            "Required skills:\nPython\nSQL\nPreferred skills:\nTableau\nStatistics"
        )
        self.assertEqual(set(result["mandatory"]), {"python", "sql"})
        self.assertEqual(set(result["preferred"]), {"tableau", "statistics"})

    def test_generation_is_reproducible_and_balanced(self):
        first, second = generate_pairs(seed=17), generate_pairs(seed=17)
        self.assertTrue(first.equals(second))
        self.assertEqual(first["pair_id"].nunique(), len(first))
        self.assertEqual(first["label"].value_counts().nunique(), 1)


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.job = (
            "Role: Data Analyst. Required skills: Python, SQL, Tableau. "
            "Preferred skills: statistics. At least 3 years of experience is required. "
            "A bachelor's degree is required."
        )

    def test_prediction_is_json_serializable_and_evidence_aware(self):
        result = predict(
            "Data analyst with 4 years of experience. Python, SQL, Tableau. Bachelor's degree.",
            self.job,
        )
        json.dumps(result)
        self.assertGreaterEqual(result["matching_score"], 0)
        self.assertLessEqual(result["matching_score"], 100)
        self.assertEqual(result["experience_assessment"]["status"], "meets_stated_requirement")
        self.assertEqual(result["qualification_assessment"]["status"], "meets_stated_requirement")
        self.assertTrue(result["matched_skills"])

    def test_missing_evidence_is_not_a_confirmed_mismatch(self):
        result = predict("Data analyst with a bachelor's degree and 4 years of experience.", self.job)
        missing = {item["skill"]: item["status"] for item in result["missing_mandatory_requirements"]}
        self.assertEqual(missing["python"], "not_found_in_resume")

    def test_explicit_denial_is_a_confirmed_mismatch(self):
        result = predict(
            "Data analyst with 4 years of experience. No experience with Python. "
            "SQL and Tableau. Bachelor's degree.",
            self.job,
        )
        missing = {item["skill"]: item["status"] for item in result["missing_mandatory_requirements"]}
        self.assertEqual(missing["python"], "confirmed_mismatch")

    def test_unseen_skill_is_reported_without_guessing(self):
        result = predict(
            "Data analyst with Python, SQL, and 4 years of experience. Bachelor's degree.",
            "Role: Data Analyst. Required skills: Python, ZetaFlow, SQL.",
        )
        self.assertIn("ZetaFlow", result["unseen_job_skills"])
        self.assertTrue(any("outside the starter catalog" in x for x in result["warnings"]))

    def test_unfamiliar_role_and_skill_are_flagged(self):
        result = predict(
            "Built tools with Python and SQL.",
            "Role: Quantum Materials Cartographer. Required skills: Python, ZetaFlow.",
        )
        self.assertIn("ZetaFlow", result["unseen_job_skills"])
        self.assertTrue(any("outside the starter catalog" in x for x in result["warnings"]))
        self.assertTrue(any("outside the starter catalog" in x and "role" in x for x in result["warnings"]))

    def test_job_without_catalog_requirements_warns_about_weak_evidence(self):
        result = predict("Some resume text describing assorted experience.", "Role: New kind of work.")
        self.assertEqual(result["missing_mandatory_requirements"], [])
        self.assertTrue(any("weak evidence" in x for x in result["warnings"]))

    def test_malformed_inputs_raise_clear_errors(self):
        with self.assertRaises(ValueError):
            predict("", self.job)
        with self.assertRaises(TypeError):
            predict(None, self.job)
        with self.assertRaises(ValueError):
            predict("x" * 100_001, self.job)


if __name__ == "__main__":
    unittest.main()
