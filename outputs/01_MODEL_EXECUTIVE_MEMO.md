# File 01 Executive Model Memo

Generated: 2026-06-28 21:19:45.012261

## Business Objective
Identify patients most likely to become high-cost in the next 12 months so care management resources can be prioritized toward the highest-risk groups.

## Why This File Is More Than a Model
This file compares predictive performance against simple baselines, checks calibration, estimates metric uncertainty, tests leakage sensitivity, and translates patient scores into action-oriented risk drivers.

## Key Model Decision Evidence
- Top-decile precision for final model: 0.5402
- Top-decile recall/capture rate for final model: 0.5402
- Lift versus population in top decile: 5.3961
- Mean absolute calibration error across risk bins: 0.1797

## New File 01 Outputs
- `01_baseline_comparison.csv`
- `01_calibration_table.csv`
- `01_model_metric_confidence_intervals.csv`
- `01_leakage_sensitivity_results.csv`
- `01_patient_risk_driver_summary.csv`
- `01_MODEL_EXECUTIVE_MEMO.md`

## Recommended Business Use
Use risk deciles and threshold strategy together. The highest-risk patients should be reviewed first, but final outreach decisions should consider capacity, care-management cost, clinical judgment, and equity review.

## Governance Warning
This model should not be used as the sole basis for clinical decisions. It should be monitored for calibration, fairness, drift, and false-positive burden before production use.

## Project Framing
This file connects model training, validation, and business decision support.