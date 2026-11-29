"""Small, transparent role/skill catalog used by the synthetic benchmark."""

CATALOG_VERSION = "1.0"

# Canonical names are used in generated examples; aliases support natural user
# wording at inference time. Related skills are deliberately suggestions, not
# exact substitutes for a stated requirement.
ROLE_SKILLS = {
    "data_analyst": {
        "title": "Data Analyst",
        "skills": ["SQL", "Python", "Excel", "Tableau", "statistics", "data visualization", "data cleaning", "business analysis"],
    },
    "machine_learning_engineer": {
        "title": "Machine Learning Engineer",
        "skills": ["Python", "scikit-learn", "machine learning", "statistics", "PyTorch", "feature engineering", "Docker", "model deployment"],
    },
    "data_scientist": {
        "title": "Data Scientist",
        "skills": ["Python", "SQL", "statistics", "machine learning", "pandas", "data visualization", "experimentation", "scikit-learn"],
    },
    "software_engineer": {
        "title": "Software Engineer",
        "skills": ["Python", "Java", "Git", "REST APIs", "SQL", "unit testing", "data structures", "Linux"],
    },
    "frontend_developer": {
        "title": "Frontend Developer",
        "skills": ["JavaScript", "TypeScript", "React", "HTML", "CSS", "accessibility", "responsive design", "Git"],
    },
    "backend_developer": {
        "title": "Backend Developer",
        "skills": ["Python", "Java", "REST APIs", "SQL", "PostgreSQL", "Docker", "Linux", "unit testing"],
    },
    "devops_engineer": {
        "title": "DevOps Engineer",
        "skills": ["Linux", "Docker", "Kubernetes", "Terraform", "CI/CD", "AWS", "monitoring", "Python"],
    },
    "cybersecurity_analyst": {
        "title": "Cybersecurity Analyst",
        "skills": ["network security", "Linux", "SIEM", "incident response", "vulnerability assessment", "Python", "firewalls", "log analysis"],
    },
    "database_administrator": {
        "title": "Database Administrator",
        "skills": ["SQL", "PostgreSQL", "Oracle", "database backup", "performance tuning", "Linux", "data modeling", "monitoring"],
    },
    "qa_engineer": {
        "title": "QA Engineer",
        "skills": ["test automation", "Selenium", "pytest", "API testing", "CI/CD", "Java", "SQL", "test planning"],
    },
    "product_manager": {
        "title": "Product Manager",
        "skills": ["roadmap planning", "user research", "stakeholder management", "data analysis", "Agile", "prioritization", "product analytics", "communication"],
    },
    "business_analyst": {
        "title": "Business Analyst",
        "skills": ["requirements analysis", "SQL", "Excel", "process mapping", "data analysis", "stakeholder management", "documentation", "communication"],
    },
    "ux_designer": {
        "title": "UX Designer",
        "skills": ["Figma", "user research", "prototyping", "accessibility", "usability testing", "interaction design", "wireframing", "communication"],
    },
    "cloud_engineer": {
        "title": "Cloud Engineer",
        "skills": ["AWS", "Azure", "Terraform", "Kubernetes", "Linux", "networking", "Docker", "monitoring"],
    },
    "data_engineer": {
        "title": "Data Engineer",
        "skills": ["Python", "SQL", "Apache Spark", "Airflow", "ETL", "data modeling", "Docker", "AWS"],
    },
    "hr_specialist": {
        "title": "Human Resources Specialist",
        "skills": ["recruiting", "interviewing", "employee relations", "HRIS", "labor regulations", "communication", "documentation", "confidentiality"],
    },
}

SKILL_ALIASES = {
    "js": "javascript", "reactjs": "react", "node.js": "node.js",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "postgres": "postgresql", "postgresql db": "postgresql",
    "py torch": "pytorch", "ml": "machine learning",
    "natural language processing": "nlp", "continuous integration/continuous deployment": "ci/cd",
    "continuous integration and continuous delivery": "ci/cd", "amazon web services": "aws",
    "microsoft azure": "azure", "user experience research": "user research",
    "quality assurance": "qa", "restful api": "rest apis", "restful apis": "rest apis",
}

RELATED_SKILLS = {
    "machine learning": {"statistics", "feature engineering", "scikit-learn"},
    "scikit-learn": {"machine learning"},
    "pytorch": {"machine learning"},
    "data visualization": {"tableau", "data analysis"},
    "aws": {"cloud computing", "azure"},
    "azure": {"cloud computing", "aws"},
    "docker": {"kubernetes", "containerization"},
    "kubernetes": {"docker"},
    "sql": {"postgresql", "oracle"},
    "user research": {"usability testing"},
}

KNOWN_ROLES = {v["title"].lower(): v["title"] for v in ROLE_SKILLS.values()}
