# Display fallback for running notebook-exported code as a Python script
try:
    display
except NameError:
    def display(obj):
        print(obj)

# %% [markdown]
# # File 02: ROI Sensitivity Analysis
#
# This script turns model scores into ROI and business decision analysis.
# It compares different care-management capacity thresholds, intervention
# costs, and savings assumptions.

# %%
import pandas as pd
import numpy as np
from pathlib import Path

def find_project_root():
    current = Path.cwd()
    if current.name.lower() in ["notebooks", "py_versions"]:
        return current.parent
    return current

PROJECT_ROOT = find_project_root()
OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Outputs folder:", OUTPUTS)

# %%
# 1. Load scored patients

scored_path = OUTPUTS / "scored_patients.csv"

if not scored_path.exists():
    raise FileNotFoundError(
        "Missing outputs/scored_patients.csv. Run Notebook 02 first."
    )

scored_patients = pd.read_csv(scored_path)

print("Scored patients shape:", scored_patients.shape)
display(scored_patients.head())

required_cols = [
    "predicted_high_cost_risk",
    "risk_decile",
    "high_cost_next_12mo"
]

missing_cols = [col for col in required_cols if col not in scored_patients.columns]

if missing_cols:
    raise ValueError(f"Missing required columns for ROI analysis: {missing_cols}")

if "future_12mo_cost" not in scored_patients.columns:
    scored_patients["future_12mo_cost"] = scored_patients["high_cost_next_12mo"] * scored_patients["high_cost_next_12mo"].mean()

# %%
# 2. Business assumptions

business_assumptions = pd.DataFrame({
    "assumption": [
        "intervention_cost_low",
        "intervention_cost_base",
        "intervention_cost_high",
        "savings_rate_low",
        "savings_rate_base",
        "savings_rate_high"
    ],
    "value": [
        250,
        500,
        1000,
        0.10,
        0.20,
        0.30
    ],
    "description": [
        "Lower-bound cost per selected care-management patient",
        "Base-case cost per selected care-management patient",
        "Higher-bound cost per selected care-management patient",
        "Lower-bound percent of future cost avoided",
        "Base-case percent of future cost avoided",
        "Higher-bound percent of future cost avoided"
    ]
})

display(business_assumptions)

business_assumptions.to_csv(
    OUTPUTS / "03_business_assumptions.csv",
    index=False
)

# %%
# 3. ROI sensitivity grid

intervention_costs = [250, 500, 1000]
savings_rates = [0.10, 0.20, 0.30]
risk_decile_thresholds = list(range(1, 11))

roi_rows = []

total_patients = len(scored_patients)
total_high_cost_patients = scored_patients["high_cost_next_12mo"].sum()

for threshold in risk_decile_thresholds:
    selected = scored_patients[
        scored_patients["risk_decile"] >= threshold
    ].copy()

    patients_selected = len(selected)
    selection_rate = patients_selected / total_patients if total_patients > 0 else np.nan

    actual_high_cost_selected = selected["high_cost_next_12mo"].sum()
    recall_high_cost = (
        actual_high_cost_selected / total_high_cost_patients
        if total_high_cost_patients > 0 else np.nan
    )

    precision_selected = (
        selected["high_cost_next_12mo"].mean()
        if patients_selected > 0 else np.nan
    )

    for intervention_cost in intervention_costs:
        for savings_rate in savings_rates:
            gross_savings = (
                selected["future_12mo_cost"] *
                selected["high_cost_next_12mo"] *
                savings_rate
            ).sum()

            total_intervention_cost = patients_selected * intervention_cost
            net_savings = gross_savings - total_intervention_cost

            roi = (
                net_savings / total_intervention_cost
                if total_intervention_cost > 0 else np.nan
            )

            roi_rows.append({
                "risk_decile_threshold": threshold,
                "patients_selected": patients_selected,
                "selection_rate": selection_rate,
                "actual_high_cost_selected": actual_high_cost_selected,
                "precision_selected": precision_selected,
                "recall_high_cost_patients": recall_high_cost,
                "intervention_cost_per_patient": intervention_cost,
                "savings_rate": savings_rate,
                "gross_savings": gross_savings,
                "total_intervention_cost": total_intervention_cost,
                "net_savings": net_savings,
                "roi": roi
            })

roi_sensitivity_grid = pd.DataFrame(roi_rows)

display(roi_sensitivity_grid.head(50))

roi_sensitivity_grid.to_csv(
    OUTPUTS / "02_roi_sensitivity_grid.csv",
    index=False
)

print("Saved: 02_roi_sensitivity_grid.csv")

# %%
# 4. Base-case strategy summary

base_case = roi_sensitivity_grid[
    (roi_sensitivity_grid["intervention_cost_per_patient"] == 500) &
    (roi_sensitivity_grid["savings_rate"] == 0.20)
].copy()

base_case = base_case.sort_values("risk_decile_threshold")

display(base_case)

base_case.to_csv(
    OUTPUTS / "02_roi_base_case_by_threshold.csv",
    index=False
)

# %%
# 5. Recommended strategy

valid_base_case = base_case[base_case["patients_selected"] > 0].copy()

if len(valid_base_case) > 0:
    recommended_strategy = valid_base_case.sort_values(
        ["net_savings", "roi"],
        ascending=False
    ).head(1)
else:
    recommended_strategy = pd.DataFrame()

display(recommended_strategy)

recommended_strategy.to_csv(
    OUTPUTS / "03_recommended_roi_strategy.csv",
    index=False
)

# %%
# 6. Scenario labels for Tableau

def scenario_label(row):
    cost = row["intervention_cost_per_patient"]
    savings = row["savings_rate"]

    if cost == 500 and savings == 0.20:
        return "Base case"
    elif cost <= 250 and savings >= 0.30:
        return "Optimistic"
    elif cost >= 1000 and savings <= 0.10:
        return "Conservative"
    else:
        return "Sensitivity case"

roi_sensitivity_grid["scenario_label"] = roi_sensitivity_grid.apply(
    scenario_label,
    axis=1
)

scenario_summary = (
    roi_sensitivity_grid.groupby("scenario_label")
    .agg(
        scenarios=("scenario_label", "count"),
        avg_net_savings=("net_savings", "mean"),
        max_net_savings=("net_savings", "max"),
        avg_roi=("roi", "mean"),
        max_roi=("roi", "max")
    )
    .reset_index()
)

display(scenario_summary)

scenario_summary.to_csv(
    OUTPUTS / "02_roi_scenario_summary.csv",
    index=False
)

# %%
# 7. Patient-level ROI fields for Tableau

scored_patients["base_case_intervention_cost"] = 500
scored_patients["base_case_savings_rate"] = 0.20
scored_patients["base_case_gross_savings_proxy"] = (
    scored_patients["future_12mo_cost"] *
    scored_patients["high_cost_next_12mo"] *
    scored_patients["base_case_savings_rate"]
)
scored_patients["base_case_net_value_proxy"] = (
    scored_patients["base_case_gross_savings_proxy"] -
    scored_patients["base_case_intervention_cost"]
)

scored_patients.to_csv(
    OUTPUTS / "02_patient_level_roi_fields.csv",
    index=False
)

print("Saved: 02_patient_level_roi_fields.csv")
print("File 02 ROI sensitivity analysis complete.")


# %%
# File 02 ROI validation and decision-support outputs

print("\nStarting File 02 ROI validation and decision-support outputs...")

from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

try:
    PROJECT_ROOT
except NameError:
    current_folder = Path.cwd()

    if current_folder.name.lower() in ["py_versions", "notebooks"]:
        PROJECT_ROOT = current_folder.parent
    else:
        PROJECT_ROOT = current_folder

try:
    OUTPUTS
except NameError:
    OUTPUTS = PROJECT_ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

scored_path = OUTPUTS / "scored_patients.csv"

if not scored_path.exists():
    raise FileNotFoundError("Missing outputs/scored_patients.csv. Run File 01 before File 02.")

roi_scored = pd.read_csv(scored_path)

if "PATIENT" not in roi_scored.columns:
    roi_scored["PATIENT"] = range(1, len(roi_scored) + 1)

score_col_candidates = [
    "predicted_high_cost_risk",
    "high_cost_risk_score",
    "risk_score",
    "predicted_probability"
]

score_col = None

for candidate in score_col_candidates:
    if candidate in roi_scored.columns:
        score_col = candidate
        break

if score_col is None:
    raise ValueError("Could not find a predicted risk score column in scored_patients.csv.")

target_col = "high_cost_next_12mo" if "high_cost_next_12mo" in roi_scored.columns else None

if "risk_decile" not in roi_scored.columns:
    roi_scored["risk_decile"] = pd.qcut(
        roi_scored[score_col].rank(method="first"),
        q=10,
        labels=False
    ) + 1

# ------------------------------------------------------------
# 02.1 ROI input validation
# ------------------------------------------------------------

cost_proxy_source = None

for candidate in [
    "prior_total_cost",
    "prior_procedure_cost",
    "HEALTHCARE_EXPENSES",
    "prior_avg_cost",
    "future_12mo_cost"
]:
    if candidate in roi_scored.columns:
        cost_proxy_source = candidate
        break

if cost_proxy_source is None:
    roi_scored["roi_cost_proxy"] = 10000
    cost_proxy_source = "default_10000_proxy"
else:
    roi_scored["roi_cost_proxy"] = pd.to_numeric(
        roi_scored[cost_proxy_source],
        errors="coerce"
    ).fillna(0).clip(lower=0)

roi_scored["expected_cost_risk_proxy"] = (
    pd.to_numeric(roi_scored[score_col], errors="coerce").fillna(0).clip(lower=0)
    * roi_scored["roi_cost_proxy"]
)

validation_rows = [
    {
        "check_name": "scored_patients_exists",
        "status": "PASS",
        "details": str(scored_path)
    },
    {
        "check_name": "risk_score_column_found",
        "status": "PASS" if score_col is not None else "FAIL",
        "details": score_col if score_col is not None else "No risk score column found."
    },
    {
        "check_name": "target_column_available",
        "status": "PASS" if target_col is not None else "REVIEW",
        "details": target_col if target_col is not None else "No observed target column found."
    },
    {
        "check_name": "roi_cost_proxy_source",
        "status": "PASS",
        "details": cost_proxy_source
    },
    {
        "check_name": "patients_available_for_roi",
        "status": "PASS" if len(roi_scored) > 0 else "FAIL",
        "details": f"{len(roi_scored)} patients available."
    },
    {
        "check_name": "risk_score_missing_rate",
        "status": "PASS" if roi_scored[score_col].isna().mean() == 0 else "REVIEW",
        "details": f"Missing rate: {roi_scored[score_col].isna().mean():.4f}"
    }
]

roi_input_validation = pd.DataFrame(validation_rows)

roi_input_validation.to_csv(
    OUTPUTS / "02_roi_input_validation.csv",
    index=False
)

print("Saved: 02_roi_input_validation.csv")


# ------------------------------------------------------------
# 02.2 Intervention scenario grid
# ------------------------------------------------------------

def select_patients(frame, rule_name):
    sorted_frame = frame.sort_values(score_col, ascending=False).copy()

    if rule_name == "top_5_percent":
        n = max(1, int(np.ceil(len(sorted_frame) * 0.05)))
        return sorted_frame.head(n)
    if rule_name == "top_10_percent":
        n = max(1, int(np.ceil(len(sorted_frame) * 0.10)))
        return sorted_frame.head(n)
    if rule_name == "top_15_percent":
        n = max(1, int(np.ceil(len(sorted_frame) * 0.15)))
        return sorted_frame.head(n)
    if rule_name == "top_20_percent":
        n = max(1, int(np.ceil(len(sorted_frame) * 0.20)))
        return sorted_frame.head(n)
    if rule_name == "risk_decile_10":
        return sorted_frame[sorted_frame["risk_decile"] >= 10]
    if rule_name == "risk_deciles_9_10":
        return sorted_frame[sorted_frame["risk_decile"] >= 9]
    if rule_name == "risk_score_at_least_50":
        return sorted_frame[sorted_frame[score_col] >= 0.50]
    if rule_name == "risk_score_at_least_70":
        return sorted_frame[sorted_frame[score_col] >= 0.70]

    return sorted_frame.head(0)


selection_rules = [
    "top_5_percent",
    "top_10_percent",
    "top_15_percent",
    "top_20_percent",
    "risk_decile_10",
    "risk_deciles_9_10",
    "risk_score_at_least_50",
    "risk_score_at_least_70"
]

intervention_costs = [250, 500, 750, 1000, 1500, 2000, 2500]
effectiveness_rates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

scenario_rows = []

total_actual_high_cost = (
    roi_scored[target_col].sum()
    if target_col is not None
    else np.nan
)

for rule_name in selection_rules:
    selected = select_patients(roi_scored, rule_name)

    if len(selected) == 0:
        continue

    selected_expected_cost_proxy = selected["expected_cost_risk_proxy"].sum()
    selected_avg_risk = selected[score_col].mean()
    selected_avg_cost_proxy = selected["roi_cost_proxy"].mean()

    if target_col is not None:
        selected_actual_high_cost = selected[target_col].sum()
        selected_actual_high_cost_rate = selected[target_col].mean()
        selected_capture_rate = (
            selected_actual_high_cost / total_actual_high_cost
            if total_actual_high_cost > 0
            else np.nan
        )
    else:
        selected_actual_high_cost = np.nan
        selected_actual_high_cost_rate = np.nan
        selected_capture_rate = np.nan

    for intervention_cost_per_patient in intervention_costs:
        for effectiveness_rate in effectiveness_rates:
            total_intervention_cost = len(selected) * intervention_cost_per_patient
            expected_gross_savings = selected_expected_cost_proxy * effectiveness_rate
            expected_net_savings = expected_gross_savings - total_intervention_cost
            gross_roi = (
                expected_gross_savings / total_intervention_cost
                if total_intervention_cost > 0
                else np.nan
            )
            net_roi = (
                expected_net_savings / total_intervention_cost
                if total_intervention_cost > 0
                else np.nan
            )
            break_even_effectiveness_rate = (
                total_intervention_cost / selected_expected_cost_proxy
                if selected_expected_cost_proxy > 0
                else np.nan
            )

            scenario_rows.append({
                "selection_rule": rule_name,
                "selected_patients": len(selected),
                "selected_rate": len(selected) / len(roi_scored),
                "intervention_cost_per_patient": intervention_cost_per_patient,
                "effectiveness_rate": effectiveness_rate,
                "total_intervention_cost": total_intervention_cost,
                "expected_gross_savings": expected_gross_savings,
                "expected_net_savings": expected_net_savings,
                "gross_roi": gross_roi,
                "net_roi": net_roi,
                "break_even_effectiveness_rate": break_even_effectiveness_rate,
                "avg_predicted_risk": selected_avg_risk,
                "avg_cost_proxy": selected_avg_cost_proxy,
                "actual_high_cost_patients_selected": selected_actual_high_cost,
                "actual_high_cost_rate_selected": selected_actual_high_cost_rate,
                "actual_high_cost_capture_rate": selected_capture_rate,
                "cost_proxy_source": cost_proxy_source
            })

intervention_scenario_grid = pd.DataFrame(scenario_rows)

if len(intervention_scenario_grid) > 0:
    max_net = intervention_scenario_grid["expected_net_savings"].max()

    intervention_scenario_grid["best_net_savings_flag"] = (
        intervention_scenario_grid["expected_net_savings"] == max_net
    )

    intervention_scenario_grid["roi_status"] = np.select(
        [
            intervention_scenario_grid["expected_net_savings"] > 0,
            intervention_scenario_grid["expected_net_savings"] == 0
        ],
        [
            "Positive expected net savings",
            "Break-even"
        ],
        default="Negative expected net savings"
    )

intervention_scenario_grid.to_csv(
    OUTPUTS / "02_intervention_scenario_grid.csv",
    index=False
)

print("Saved: 02_intervention_scenario_grid.csv")


# ------------------------------------------------------------
# 02.3 Capacity and budget frontier
# ------------------------------------------------------------

budget_levels = [10000, 25000, 50000, 75000, 100000, 150000, 250000, 500000]
budget_costs = [500, 1000, 1500, 2000]
budget_effectiveness_rates = [0.10, 0.15, 0.20, 0.25]

frontier_rows = []

ranked = roi_scored.sort_values(score_col, ascending=False).copy()

for budget in budget_levels:
    for intervention_cost_per_patient in budget_costs:
        capacity = int(budget // intervention_cost_per_patient)
        capacity = min(capacity, len(ranked))

        if capacity <= 0:
            continue

        selected = ranked.head(capacity)

        selected_expected_cost_proxy = selected["expected_cost_risk_proxy"].sum()

        for effectiveness_rate in budget_effectiveness_rates:
            total_intervention_cost = capacity * intervention_cost_per_patient
            expected_gross_savings = selected_expected_cost_proxy * effectiveness_rate
            expected_net_savings = expected_gross_savings - total_intervention_cost

            frontier_rows.append({
                "budget": budget,
                "intervention_cost_per_patient": intervention_cost_per_patient,
                "effectiveness_rate": effectiveness_rate,
                "selected_patients": capacity,
                "budget_used": total_intervention_cost,
                "budget_utilization_rate": total_intervention_cost / budget,
                "avg_selected_risk": selected[score_col].mean(),
                "expected_gross_savings": expected_gross_savings,
                "expected_net_savings": expected_net_savings,
                "gross_roi": expected_gross_savings / total_intervention_cost if total_intervention_cost > 0 else np.nan,
                "net_roi": expected_net_savings / total_intervention_cost if total_intervention_cost > 0 else np.nan
            })

capacity_budget_frontier = pd.DataFrame(frontier_rows)

if len(capacity_budget_frontier) > 0:
    capacity_budget_frontier["best_scenario_for_budget"] = (
        capacity_budget_frontier.groupby("budget")["expected_net_savings"]
        .transform("max")
        .eq(capacity_budget_frontier["expected_net_savings"])
    )

capacity_budget_frontier.to_csv(
    OUTPUTS / "02_capacity_budget_frontier.csv",
    index=False
)

print("Saved: 02_capacity_budget_frontier.csv")


# ------------------------------------------------------------
# 02.4 Break-even analysis
# ------------------------------------------------------------

break_even_rows = []

capacity_rules_for_break_even = [
    "top_5_percent",
    "top_10_percent",
    "top_15_percent",
    "top_20_percent",
    "risk_decile_10",
    "risk_deciles_9_10"
]

assumed_effectiveness_for_cost = 0.15
assumed_cost_for_effectiveness = 1000

for rule_name in capacity_rules_for_break_even:
    selected = select_patients(roi_scored, rule_name)

    if len(selected) == 0:
        continue

    selected_expected_cost_proxy = selected["expected_cost_risk_proxy"].sum()

    break_even_cost_per_patient = (
        selected_expected_cost_proxy * assumed_effectiveness_for_cost / len(selected)
        if len(selected) > 0
        else np.nan
    )

    break_even_effectiveness_rate = (
        len(selected) * assumed_cost_for_effectiveness / selected_expected_cost_proxy
        if selected_expected_cost_proxy > 0
        else np.nan
    )

    break_even_rows.append({
        "selection_rule": rule_name,
        "selected_patients": len(selected),
        "selected_rate": len(selected) / len(roi_scored),
        "selected_expected_cost_proxy": selected_expected_cost_proxy,
        "assumed_effectiveness_for_cost": assumed_effectiveness_for_cost,
        "break_even_intervention_cost_per_patient": break_even_cost_per_patient,
        "assumed_cost_for_effectiveness": assumed_cost_for_effectiveness,
        "break_even_effectiveness_rate": break_even_effectiveness_rate,
        "avg_predicted_risk": selected[score_col].mean()
    })

roi_break_even_analysis = pd.DataFrame(break_even_rows)

roi_break_even_analysis.to_csv(
    OUTPUTS / "02_roi_break_even_analysis.csv",
    index=False
)

print("Saved: 02_roi_break_even_analysis.csv")


# ------------------------------------------------------------
# 02.5 Sensitivity tornado summary
# ------------------------------------------------------------

base_rule = "risk_decile_10"
base_cost = 1000
base_effectiveness = 0.15
base_savings_factor = 1.00

base_selected = select_patients(roi_scored, base_rule)

base_expected_cost_proxy = base_selected["expected_cost_risk_proxy"].sum()
base_total_cost = len(base_selected) * base_cost
base_net_savings = (base_expected_cost_proxy * base_effectiveness * base_savings_factor) - base_total_cost

tornado_rows = []

def add_tornado_row(parameter, value, selected, cost, effectiveness, savings_factor):
    expected_cost_proxy = selected["expected_cost_risk_proxy"].sum()
    total_cost = len(selected) * cost
    gross_savings = expected_cost_proxy * effectiveness * savings_factor
    net_savings = gross_savings - total_cost

    tornado_rows.append({
        "base_selection_rule": base_rule,
        "parameter_changed": parameter,
        "parameter_value": value,
        "selected_patients": len(selected),
        "intervention_cost_per_patient": cost,
        "effectiveness_rate": effectiveness,
        "savings_realization_factor": savings_factor,
        "expected_net_savings": net_savings,
        "difference_from_base_net_savings": net_savings - base_net_savings
    })

for value in [0.05, 0.10, 0.20, 0.25, 0.30]:
    add_tornado_row(
        "effectiveness_rate",
        value,
        base_selected,
        base_cost,
        value,
        base_savings_factor
    )

for value in [250, 500, 750, 1500, 2000, 2500]:
    add_tornado_row(
        "intervention_cost_per_patient",
        value,
        base_selected,
        value,
        base_effectiveness,
        base_savings_factor
    )

for value in [0.50, 0.75, 1.25, 1.50]:
    add_tornado_row(
        "savings_realization_factor",
        value,
        base_selected,
        base_cost,
        base_effectiveness,
        value
    )

for value in ["top_5_percent", "top_10_percent", "top_15_percent", "top_20_percent", "risk_deciles_9_10"]:
    selected = select_patients(roi_scored, value)

    add_tornado_row(
        "selection_rule",
        value,
        selected,
        base_cost,
        base_effectiveness,
        base_savings_factor
    )

sensitivity_tornado_summary = pd.DataFrame(tornado_rows)

sensitivity_tornado_summary.to_csv(
    OUTPUTS / "02_sensitivity_tornado_summary.csv",
    index=False
)

print("Saved: 02_sensitivity_tornado_summary.csv")


# ------------------------------------------------------------
# 02.6 Clinical and cost segment summary
# ------------------------------------------------------------

segment_frame = roi_scored.copy()

if "chronic_condition_burden" in segment_frame.columns:
    try:
        segment_frame["clinical_complexity_segment"] = pd.qcut(
            segment_frame["chronic_condition_burden"].rank(method="first"),
            q=3,
            labels=["Lower clinical burden", "Moderate clinical burden", "Higher clinical burden"]
        )
    except Exception:
        segment_frame["clinical_complexity_segment"] = "Clinical burden not segmented"
elif "condition_count" in segment_frame.columns:
    try:
        segment_frame["clinical_complexity_segment"] = pd.qcut(
            segment_frame["condition_count"].rank(method="first"),
            q=3,
            labels=["Lower condition count", "Moderate condition count", "Higher condition count"]
        )
    except Exception:
        segment_frame["clinical_complexity_segment"] = "Condition count not segmented"
else:
    segment_frame["clinical_complexity_segment"] = "Clinical fields unavailable"

try:
    segment_frame["cost_history_segment"] = pd.qcut(
        segment_frame["roi_cost_proxy"].rank(method="first"),
        q=3,
        labels=["Lower prior cost", "Moderate prior cost", "Higher prior cost"]
    )
except Exception:
    segment_frame["cost_history_segment"] = "Cost segment unavailable"

segment_group_cols = [
    "risk_decile",
    "clinical_complexity_segment",
    "cost_history_segment"
]

segment_agg = {
    "patients": ("PATIENT", "count"),
    "avg_predicted_risk": (score_col, "mean"),
    "avg_cost_proxy": ("roi_cost_proxy", "mean"),
    "expected_cost_risk_proxy": ("expected_cost_risk_proxy", "sum")
}

if target_col is not None:
    segment_agg["actual_high_cost_rate"] = (target_col, "mean")
    segment_agg["actual_high_cost_patients"] = (target_col, "sum")

high_value_patient_segments = (
    segment_frame
    .groupby(segment_group_cols)
    .agg(**segment_agg)
    .reset_index()
    .sort_values(
        ["risk_decile", "expected_cost_risk_proxy"],
        ascending=[False, False]
    )
)

high_value_patient_segments.to_csv(
    OUTPUTS / "02_high_value_patient_segments.csv",
    index=False
)

print("Saved: 02_high_value_patient_segments.csv")


# ------------------------------------------------------------
# 02.7 Tableau-ready ROI decision dashboard
# ------------------------------------------------------------

tableau_roi_dashboard = intervention_scenario_grid.copy()

if len(tableau_roi_dashboard) > 0:
    tableau_roi_dashboard["scenario_label"] = (
        tableau_roi_dashboard["selection_rule"].astype(str)
        + " | Cost $"
        + tableau_roi_dashboard["intervention_cost_per_patient"].astype(int).astype(str)
        + " | Effect "
        + (tableau_roi_dashboard["effectiveness_rate"] * 100).round(0).astype(int).astype(str)
        + "%"
    )

    tableau_roi_dashboard["decision_priority"] = np.select(
        [
            tableau_roi_dashboard["best_net_savings_flag"] == True,
            tableau_roi_dashboard["expected_net_savings"] > 0,
            tableau_roi_dashboard["break_even_effectiveness_rate"] <= 0.20
        ],
        [
            "Highest expected net savings",
            "Positive expected net savings",
            "Near break-even under reasonable assumptions"
        ],
        default="Requires stronger assumptions"
    )

tableau_roi_dashboard.to_csv(
    OUTPUTS / "02_tableau_roi_decision_dashboard.csv",
    index=False
)

print("Saved: 02_tableau_roi_decision_dashboard.csv")


# ------------------------------------------------------------
# 02.8 Copy existing ROI outputs into File 02 naming convention
# ------------------------------------------------------------

copy_pairs = {
    "roi_sensitivity_results.csv": "02_roi_sensitivity_results.csv",
    "roi_budget_frontier.csv": "02_roi_budget_frontier.csv",
    "conservative_roi_scenarios.csv": "02_conservative_roi_scenarios.csv",
    "top_roi_sensitivity_scenarios.csv": "02_top_roi_sensitivity_scenarios.csv",
    "roi_assumption_summary.csv": "02_roi_assumption_summary.csv",
    "efficient_budget_frontier.csv": "02_efficient_budget_frontier.csv"
}

for old_name, new_name in copy_pairs.items():
    old_path = OUTPUTS / old_name
    new_path = OUTPUTS / new_name

    if old_path.exists():
        try:
            pd.read_csv(old_path).to_csv(new_path, index=False)
            print(f"Saved: {new_name}")
        except Exception as e:
            print(f"Skipped copying {old_name}: {e}")


# ------------------------------------------------------------
# 02.9 ROI decision memo
# ------------------------------------------------------------

if len(intervention_scenario_grid) > 0:
    best_scenario = (
        intervention_scenario_grid
        .sort_values("expected_net_savings", ascending=False)
        .head(1)
    )

    best_selection_rule = best_scenario["selection_rule"].iloc[0]
    best_selected_patients = int(best_scenario["selected_patients"].iloc[0])
    best_cost = float(best_scenario["intervention_cost_per_patient"].iloc[0])
    best_effectiveness = float(best_scenario["effectiveness_rate"].iloc[0])
    best_net_savings = float(best_scenario["expected_net_savings"].iloc[0])
    best_roi = float(best_scenario["gross_roi"].iloc[0])
else:
    best_selection_rule = "No scenario available"
    best_selected_patients = 0
    best_cost = np.nan
    best_effectiveness = np.nan
    best_net_savings = np.nan
    best_roi = np.nan

positive_scenario_count = (
    int((intervention_scenario_grid["expected_net_savings"] > 0).sum())
    if len(intervention_scenario_grid) > 0
    else 0
)

memo_lines = [
    "# File 02 ROI Decision Memo",
    "",
    f"Generated: {datetime.now()}",
    "",
    "## Business Objective",
    "Estimate whether targeted care-management outreach could generate positive financial value when applied to patients ranked by predicted high-cost risk.",
    "",
    "## Method",
    "The analysis ranks patients using the model score from File 01, applies multiple selection rules, varies intervention cost and effectiveness assumptions, and calculates expected gross savings, expected net savings, ROI, and break-even points.",
    "",
    "## Key Scenario Summary",
    f"- Best selection rule by expected net savings: {best_selection_rule}",
    f"- Patients selected in best scenario: {best_selected_patients}",
    f"- Intervention cost per patient in best scenario: ${best_cost:,.2f}",
    f"- Effectiveness assumption in best scenario: {best_effectiveness:.2%}",
    f"- Expected net savings in best scenario: ${best_net_savings:,.2f}",
    f"- Gross ROI in best scenario: {best_roi:.2f}",
    f"- Positive net-savings scenarios tested: {positive_scenario_count}",
    "",
    "## Interpretation",
    "The strongest ROI scenarios are expected to come from targeting the highest-risk patients first, because the expected cost-risk proxy is most concentrated in the top of the risk distribution.",
    "",
    "## Key Outputs",
    "- `02_roi_input_validation.csv`",
    "- `02_intervention_scenario_grid.csv`",
    "- `02_capacity_budget_frontier.csv`",
    "- `02_roi_break_even_analysis.csv`",
    "- `02_sensitivity_tornado_summary.csv`",
    "- `02_high_value_patient_segments.csv`",
    "- `02_tableau_roi_decision_dashboard.csv`",
    "- `02_ROI_DECISION_MEMO.md`",
    "",
    "## Governance Notes",
    "ROI estimates are assumption-driven and should be interpreted as planning scenarios, not guaranteed savings. Any real deployment should validate intervention cost, achievable effectiveness, operational capacity, patient eligibility, and equity impacts."
]

memo_path = OUTPUTS / "02_ROI_DECISION_MEMO.md"
memo_path.write_text("\n".join(memo_lines), encoding="utf-8")

print("Saved: 02_ROI_DECISION_MEMO.md")

print("File 02 ROI validation and decision-support outputs complete.")
# END FILE 02 ROI DECISION-SUPPORT OUTPUTS
