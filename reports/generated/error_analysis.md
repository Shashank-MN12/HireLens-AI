# Held-out error analysis

> These are errors against simulated labels in held-out occupation groups, not errors against recruiter decisions.

The selected model made 27 errors among 144 held-out synthetic pairs.

## Case 1: database_administrator_1_002

- Role group: Database Administrator (database_administrator)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.17; mandatory coverage: 0.25
- Resume skills: Oracle|Java|labor regulations
- Required job skills: performance tuning|data modeling|SQL|Oracle
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 2: machine_learning_engineer_1_000

- Role group: Machine Learning Engineer (machine_learning_engineer)
- Simulated label: Partially Suitable; model output: Suitable
- Required-skill coverage: 0.33; mandatory coverage: 0.50
- Resume skills: model deployment|statistics|labor regulations
- Required job skills: model deployment|scikit-learn|statistics|Docker
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 3: product_manager_1_000

- Role group: Product Manager (product_manager)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.20; mandatory coverage: 0.33
- Resume skills: product analytics
- Required job skills: communication|product analytics|roadmap planning
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 4: ux_designer_1_003

- Role group: UX Designer (ux_designer)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.20; mandatory coverage: 0.33
- Resume skills: Figma
- Required job skills: wireframing|Figma|accessibility
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 5: database_administrator_1_006

- Role group: Database Administrator (database_administrator)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.14; mandatory coverage: 0.20
- Resume skills: data modeling|data analysis
- Required job skills: performance tuning|data modeling|monitoring|SQL|Oracle
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 6: machine_learning_engineer_1_003

- Role group: Machine Learning Engineer (machine_learning_engineer)
- Simulated label: Partially Suitable; model output: Suitable
- Required-skill coverage: 0.40; mandatory coverage: 0.33
- Resume skills: PyTorch|statistics
- Required job skills: PyTorch|machine learning|Python
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 7: product_manager_1_004

- Role group: Product Manager (product_manager)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.14; mandatory coverage: 0.20
- Resume skills: prioritization
- Required job skills: roadmap planning|stakeholder management|prioritization|product analytics|user research
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 8: ux_designer_1_004

- Role group: UX Designer (ux_designer)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.14; mandatory coverage: 0.20
- Resume skills: prototyping|networking
- Required job skills: user research|prototyping|communication|wireframing|usability testing
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 9: database_administrator_1_011

- Role group: Database Administrator (database_administrator)
- Simulated label: Partially Suitable; model output: Unsuitable
- Required-skill coverage: 0.14; mandatory coverage: 0.20
- Resume skills: Linux
- Required job skills: Linux|Oracle|monitoring|PostgreSQL|database backup
- Likely cause to investigate: Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.
- Measurable follow-up: Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.

## Case 10: machine_learning_engineer_0_001

- Role group: Machine Learning Engineer (machine_learning_engineer)
- Simulated label: Unsuitable; model output: Partially Suitable
- Required-skill coverage: 0.17; mandatory coverage: 0.00
- Resume skills: feature engineering|user research|firewalls
- Required job skills: machine learning|Docker|PyTorch|scikit-learn
- Likely cause to investigate: False positive: generated profile had low mandatory coverage but enough shared role terms to cross the model boundary.
- Measurable follow-up: Add hard-negative examples with same-domain vocabulary, then compare precision and false-positive rate on held-out role groups.
