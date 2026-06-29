# File 02 ROI Decision Memo

Generated: 2026-06-28 22:28:54.090388

## Business Objective
Estimate whether targeted care-management outreach could generate positive financial value when applied to patients ranked by predicted high-cost risk.

## Method
The analysis ranks patients using the model score from File 01, applies multiple selection rules, varies intervention cost and effectiveness assumptions, and calculates expected gross savings, expected net savings, ROI, and break-even points.

## Key Scenario Summary
- Best selection rule by expected net savings: top_20_percent
- Patients selected in best scenario: 174
- Intervention cost per patient in best scenario: $250.00
- Effectiveness assumption in best scenario: 30.00%
- Expected net savings in best scenario: $9,647,365.81
- Gross ROI in best scenario: 222.78
- Positive net-savings scenarios tested: 336

## Interpretation
The strongest ROI scenarios are expected to come from targeting the highest-risk patients first, because the expected cost-risk proxy is most concentrated in the top of the risk distribution.

## Key Outputs
- `02_roi_input_validation.csv`
- `02_intervention_scenario_grid.csv`
- `02_capacity_budget_frontier.csv`
- `02_roi_break_even_analysis.csv`
- `02_sensitivity_tornado_summary.csv`
- `02_high_value_patient_segments.csv`
- `02_tableau_roi_decision_dashboard.csv`
- `02_ROI_DECISION_MEMO.md`

## Governance Notes
ROI estimates are assumption-driven and should be interpreted as planning scenarios, not guaranteed savings. Any real deployment should validate intervention cost, achievable effectiveness, operational capacity, patient eligibility, and equity impacts.