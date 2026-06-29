# File 03 Equity and Model Governance Memo

Generated: 2026-06-28 21:51:52.816319

## Objective
Evaluate whether the high-cost patient risk model creates meaningful differences in selection, error rates, calibration, and care-management prioritization across patient groups.

## What This File Adds
This file moves beyond overall model performance by reviewing group-level outcomes, threshold sensitivity, calibration gaps, intersectional segments, governance risks, and monitoring requirements.

## Key Review Counts
- Protected group variables reviewed: 5
- Group calibration rows reviewed: 19
- Threshold sensitivity rows flagged by the 80 percent screen: 47
- Intersectional segments reviewed: 60

## Interpretation
Fairness results should be interpreted as a governance screen, not as a final legal or clinical conclusion. Groups with small sample sizes should be reviewed carefully because their error rates can be unstable.

## Recommended Governance Position
Use the model as decision support with human review, threshold monitoring, calibration checks, and equity review before any operational rollout.

## New Outputs
- `03_governance_input_validation.csv`
- `03_fairness_threshold_sensitivity.csv`
- `03_group_calibration_summary.csv`
- `03_intersectional_fairness_segments.csv`
- `03_governance_risk_register.csv`
- `03_model_monitoring_plan.csv`
- `03_tableau_equity_governance_dashboard.csv`
- `03_EQUITY_GOVERNANCE_MEMO.md`

## Limitation
The analysis identifies areas for review but does not prove causality. It should be paired with domain expertise, operational context, and policy review.