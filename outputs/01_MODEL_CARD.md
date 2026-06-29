# File 01 Model Card: High-Cost Patient Risk Model

Generated: 2026-06-28 21:19:34.215846

## Business Objective
Predict which patients are most likely to become high-cost patients in the next 12 months so care management resources can be prioritized.

## Model Output
Primary prediction column: `predicted_high_cost_risk`

## Target
Target column: `high_cost_next_12mo`

## Project Strength
This file connects predictive modeling to business decision-making through risk deciles, threshold strategy, lift analysis, patient-level action tiers, and model governance outputs.

## Key Outputs
- `scored_patients.csv`
- `01_feature_importance.csv`
- `01_prediction_distribution_summary.csv`
- `01_threshold_strategy_table.csv`
- `01_decile_lift_and_capture_table.csv`
- `01_care_management_action_table.csv`
- `01_model_validation_checklist.csv`

## Recommended Use
Use the highest-risk deciles as the first review group for care management outreach. Thresholds should be selected based on available care management capacity, cost of outreach, and acceptable false-positive rate.

## Governance Notes
Predictions should not be used as the only basis for clinical decisions. The model should be reviewed for fairness, calibration, drift, and clinical reasonableness before production use.

## Next Improvement
Connect this model to File 03 equity governance and File 04 Tableau exports for executive-facing storytelling.

## Top Decile Snapshot
Patients in top decile: 87
Average predicted risk in top decile: 0.8060
Actual high-cost rate in top decile: 0.5402