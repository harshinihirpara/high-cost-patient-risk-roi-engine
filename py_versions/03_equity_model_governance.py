try:
    display
except NameError:
    def display(obj):
        print(obj)

# %% [markdown]
# # Notebook 04: Model Governance, Equity, and Business Value
#
# This script evaluates model performance, calibration, subgroup fairness,
# error rates, 80-percent-rule flags, and business value by threshold.

# %%
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

def find_project_root():
    current = Path.cwd()
    if current.name.lower() in ["notebooks", "py_versions"]:
        return current.parent
    return current

PROJECT_ROOT = find_project_root()
OUTPUTS = PROJECT_ROOT / "outputs"
PROCESSED = PROJECT_ROOT / "data" / "processed"

OUTPUTS.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("Project root:", PROJECT_ROOT)
print("Outputs folder:", OUTPUTS)
print("Processed folder:", PROCESSED)

# %%
# 1. Load scored patients and model table

scored_path = OUTPUTS / "scored_patients.csv"
model_table_path = PROCESSED / "patient_model_table.parquet"

if not scored_path.exists():
    raise FileNotFoundError("Missing outputs/scored_patients.csv. Run Notebook 02 first.")

if not model_table_path.exists():
    raise FileNotFoundError("Missing data/processed/patient_model_table.parquet.")

scored_patients = pd.read_csv(scored_path)
model_df = pd.read_parquet(model_table_path)

print("Scored patients:", scored_patients.shape)
print("Model table:", model_df.shape)

display(scored_patients.head())

# %%
# 2. Merge demographic fields

demographic_cols = [
    "PATIENT",
    "age",
    "GENDER",
    "RACE",
    "ETHNICITY",
    "MARITAL",
    "INCOME"
]

available_demo_cols = [
    col for col in demographic_cols
    if col in model_df.columns
]

if "PATIENT" not in available_demo_cols:
    raise ValueError("PATIENT column is required in model_df for demographic merge.")

equity_df = scored_patients.merge(
    model_df[available_demo_cols].drop_duplicates("PATIENT"),
    on="PATIENT",
    how="left",
    suffixes=("", "_demo")
)

print("Equity patient-level table:", equity_df.shape)
display(equity_df.head())

# %%
# 3. Create demographic groups and prediction flags

if "age" in equity_df.columns:
    equity_df["age_group"] = pd.cut(
        equity_df["age"],
        bins=[0, 18, 35, 50, 65, 120],
        labels=["0-18", "19-35", "36-50", "51-65", "66+"],
        include_lowest=True
    )
else:
    equity_df["age_group"] = "Unknown"

if "INCOME" in equity_df.columns:
    equity_df["income_group"] = pd.qcut(
        equity_df["INCOME"].rank(method="first"),
        q=4,
        labels=[
            "Low income",
            "Lower-middle income",
            "Upper-middle income",
            "High income"
        ]
    )
else:
    equity_df["income_group"] = "Unknown"

equity_df["predicted_high_cost_top_decile"] = (
    equity_df["risk_decile"] == 10
).astype(int)

equity_df["false_positive"] = (
    (equity_df["predicted_high_cost_top_decile"] == 1) &
    (equity_df["high_cost_next_12mo"] == 0)
).astype(int)

equity_df["false_negative"] = (
    (equity_df["predicted_high_cost_top_decile"] == 0) &
    (equity_df["high_cost_next_12mo"] == 1)
).astype(int)

display(equity_df.head())

# %%
# 4. Data quality audit

required_cols = [
    "PATIENT",
    "predicted_high_cost_risk",
    "risk_decile",
    "high_cost_next_12mo",
    "care_management_candidate",
    "future_12mo_cost",
    "expected_net_value_proxy",
    "GENDER",
    "RACE",
    "ETHNICITY",
    "age_group",
    "income_group"
]

available_required_cols = [
    col for col in required_cols
    if col in equity_df.columns
]

data_quality_audit = pd.DataFrame({
    "column": available_required_cols,
    "missing_values": [
        equity_df[col].isna().sum()
        for col in available_required_cols
    ],
    "missing_rate": [
        equity_df[col].isna().mean()
        for col in available_required_cols
    ],
    "unique_values": [
        equity_df[col].nunique(dropna=True)
        for col in available_required_cols
    ]
})

project_health_summary = pd.DataFrame([{
    "total_patients": len(equity_df),
    "duplicate_patient_ids": equity_df["PATIENT"].duplicated().sum(),
    "actual_high_cost_rate": equity_df["high_cost_next_12mo"].mean(),
    "avg_predicted_risk": equity_df["predicted_high_cost_risk"].mean(),
    "care_management_selection_rate": equity_df["care_management_candidate"].mean(),
    "avg_future_12mo_cost": equity_df["future_12mo_cost"].mean() if "future_12mo_cost" in equity_df.columns else np.nan,
    "total_expected_net_value_proxy": equity_df["expected_net_value_proxy"].sum() if "expected_net_value_proxy" in equity_df.columns else np.nan
}])

display(data_quality_audit)
display(project_health_summary)

# %%
# 5. Model performance

y_true = equity_df["high_cost_next_12mo"].astype(int)
y_score = equity_df["predicted_high_cost_risk"]
y_top_decile = equity_df["predicted_high_cost_top_decile"]

base_rate = y_true.mean()

model_performance_summary = pd.DataFrame([{
    "roc_auc": roc_auc_score(y_true, y_score),
    "pr_auc": average_precision_score(y_true, y_score),
    "brier_score": brier_score_loss(y_true, y_score),
    "base_high_cost_rate": base_rate,
    "top_decile_precision": equity_df.loc[y_top_decile == 1, "high_cost_next_12mo"].mean(),
    "top_decile_recall": equity_df.loc[y_true == 1, "predicted_high_cost_top_decile"].mean(),
    "top_decile_lift": equity_df.loc[y_top_decile == 1, "high_cost_next_12mo"].mean() / base_rate
}])

display(model_performance_summary)

# %%
# 6. Calibration by decile

calibration_by_decile = (
    equity_df.groupby("risk_decile")
    .agg(
        patients=("PATIENT", "count"),
        avg_predicted_risk=("predicted_high_cost_risk", "mean"),
        actual_high_cost_rate=("high_cost_next_12mo", "mean"),
        care_management_selection_rate=("care_management_candidate", "mean")
    )
    .reset_index()
    .sort_values("risk_decile")
)

if "future_12mo_cost" in equity_df.columns:
    calibration_by_decile = calibration_by_decile.merge(
        equity_df.groupby("risk_decile")
        .agg(avg_future_cost=("future_12mo_cost", "mean"))
        .reset_index(),
        on="risk_decile",
        how="left"
    )

if "expected_net_value_proxy" in equity_df.columns:
    calibration_by_decile = calibration_by_decile.merge(
        equity_df.groupby("risk_decile")
        .agg(avg_expected_net_value_proxy=("expected_net_value_proxy", "mean"))
        .reset_index(),
        on="risk_decile",
        how="left"
    )

calibration_by_decile["calibration_error"] = (
    calibration_by_decile["avg_predicted_risk"] -
    calibration_by_decile["actual_high_cost_rate"]
).abs()

calibration_by_decile["lift_vs_population"] = (
    calibration_by_decile["actual_high_cost_rate"] / base_rate
)

display(calibration_by_decile)

# %%
# 7. Equity and governance summaries

group_cols = [
    col for col in [
        "GENDER",
        "RACE",
        "ETHNICITY",
        "age_group",
        "income_group"
    ]
    if col in equity_df.columns
]

def equity_summary_by_group(df, group_col):
    agg_dict = {
        "patients": ("PATIENT", "count"),
        "avg_predicted_risk": ("predicted_high_cost_risk", "mean"),
        "actual_high_cost_rate": ("high_cost_next_12mo", "mean"),
        "care_management_selection_rate": ("care_management_candidate", "mean"),
        "selected_patients": ("care_management_candidate", "sum")
    }

    if "future_12mo_cost" in df.columns:
        agg_dict["avg_future_cost"] = ("future_12mo_cost", "mean")

    if "expected_net_value_proxy" in df.columns:
        agg_dict["avg_expected_net_value_proxy"] = ("expected_net_value_proxy", "mean")
        agg_dict["total_expected_net_value_proxy"] = ("expected_net_value_proxy", "sum")

    summary = (
        df.groupby(group_col, observed=False)
        .agg(**agg_dict)
        .reset_index()
        .rename(columns={group_col: "group_value"})
    )

    summary.insert(0, "group_variable", group_col)

    return summary

equity_all = pd.concat(
    [equity_summary_by_group(equity_df, col) for col in group_cols],
    ignore_index=True
)

display(equity_all)

# %%
def governance_metrics_by_group_advanced(df, group_col, min_group_size=20):
    rows = []

    for group_value, group_df in df.groupby(group_col, observed=False):
        n = len(group_df)

        y_true_group = group_df["high_cost_next_12mo"].astype(int)
        y_pred_group = group_df["predicted_high_cost_top_decile"].astype(int)

        actual_positive = y_true_group.sum()
        actual_negative = n - actual_positive
        predicted_positive = y_pred_group.sum()

        true_positive = ((y_true_group == 1) & (y_pred_group == 1)).sum()
        false_positive = ((y_true_group == 0) & (y_pred_group == 1)).sum()
        true_negative = ((y_true_group == 0) & (y_pred_group == 0)).sum()
        false_negative = ((y_true_group == 1) & (y_pred_group == 0)).sum()

        row = {
            "group_variable": group_col,
            "group_value": group_value,
            "patients": n,
            "meets_min_group_size": n >= min_group_size,
            "actual_high_cost_rate": y_true_group.mean(),
            "avg_predicted_risk": group_df["predicted_high_cost_risk"].mean(),
            "predicted_high_cost_rate": y_pred_group.mean(),
            "care_management_selection_rate": group_df["care_management_candidate"].mean(),
            "true_positives": true_positive,
            "false_positives": false_positive,
            "true_negatives": true_negative,
            "false_negatives": false_negative,
            "precision": true_positive / predicted_positive if predicted_positive > 0 else np.nan,
            "recall": true_positive / actual_positive if actual_positive > 0 else np.nan,
            "false_positive_rate": false_positive / actual_negative if actual_negative > 0 else np.nan,
            "false_negative_rate": false_negative / actual_positive if actual_positive > 0 else np.nan
        }

        if "future_12mo_cost" in group_df.columns:
            row["avg_future_cost"] = group_df["future_12mo_cost"].mean()

        if "expected_net_value_proxy" in group_df.columns:
            row["avg_expected_net_value_proxy"] = group_df["expected_net_value_proxy"].mean()
            row["total_expected_net_value_proxy"] = group_df["expected_net_value_proxy"].sum()

        rows.append(row)

    result = pd.DataFrame(rows)

    max_selection_rate = result["care_management_selection_rate"].max()

    result["selection_rate_ratio_vs_highest_group"] = (
        result["care_management_selection_rate"] / max_selection_rate
    )

    result["possible_80_percent_rule_flag"] = (
        result["selection_rate_ratio_vs_highest_group"] < 0.80
    )

    return result

governance_all_advanced = pd.concat(
    [governance_metrics_by_group_advanced(equity_df, col) for col in group_cols],
    ignore_index=True
)

display(governance_all_advanced)

# %%
# 8. Disparity checks

disparity_rows = []

for group_var in group_cols:
    temp = governance_all_advanced[
        governance_all_advanced["group_variable"] == group_var
    ].copy()

    temp = temp[temp["meets_min_group_size"] == True]

    disparity_rows.append({
        "group_variable": group_var,
        "groups_compared": temp["group_value"].nunique(),
        "max_selection_rate": temp["care_management_selection_rate"].max(),
        "min_selection_rate": temp["care_management_selection_rate"].min(),
        "selection_rate_gap": temp["care_management_selection_rate"].max() - temp["care_management_selection_rate"].min(),
        "max_false_positive_rate": temp["false_positive_rate"].max(),
        "min_false_positive_rate": temp["false_positive_rate"].min(),
        "false_positive_rate_gap": temp["false_positive_rate"].max() - temp["false_positive_rate"].min(),
        "max_false_negative_rate": temp["false_negative_rate"].max(),
        "min_false_negative_rate": temp["false_negative_rate"].min(),
        "false_negative_rate_gap": temp["false_negative_rate"].max() - temp["false_negative_rate"].min(),
        "any_80_percent_rule_flag": temp["possible_80_percent_rule_flag"].any()
    })

disparity_checks = pd.DataFrame(disparity_rows)

display(disparity_checks)

# %%
# 9. Business value by risk threshold

threshold_rows = []

total_actual_high_cost = equity_df["high_cost_next_12mo"].sum()

for decile_threshold in range(1, 11):
    selected = equity_df[equity_df["risk_decile"] >= decile_threshold]

    threshold_rows.append({
        "risk_decile_threshold": decile_threshold,
        "patients_selected": len(selected),
        "selection_rate": len(selected) / len(equity_df),
        "actual_high_cost_rate_selected": selected["high_cost_next_12mo"].mean(),
        "avg_predicted_risk_selected": selected["predicted_high_cost_risk"].mean(),
        "avg_future_cost_selected": selected["future_12mo_cost"].mean() if "future_12mo_cost" in selected.columns else np.nan,
        "avg_expected_net_value_proxy_selected": selected["expected_net_value_proxy"].mean() if "expected_net_value_proxy" in selected.columns else np.nan,
        "total_expected_net_value_proxy_selected": selected["expected_net_value_proxy"].sum() if "expected_net_value_proxy" in selected.columns else np.nan,
        "recall_of_high_cost_patients": selected["high_cost_next_12mo"].sum() / total_actual_high_cost if total_actual_high_cost > 0 else np.nan
    })

business_value_by_threshold = pd.DataFrame(threshold_rows)

display(business_value_by_threshold)

# %%
# 10. Save outputs

equity_df.to_csv(OUTPUTS / "tableau_patient_level_equity.csv", index=False)
equity_all.to_csv(OUTPUTS / "tableau_equity_group_summary.csv", index=False)
model_performance_summary.to_csv(OUTPUTS / "tableau_model_performance_summary.csv", index=False)
calibration_by_decile.to_csv(OUTPUTS / "tableau_calibration_by_decile.csv", index=False)
governance_all_advanced.to_csv(OUTPUTS / "tableau_fairness_governance_summary.csv", index=False)
disparity_checks.to_csv(OUTPUTS / "tableau_governance_disparity_checks.csv", index=False)
business_value_by_threshold.to_csv(OUTPUTS / "tableau_business_value_by_threshold.csv", index=False)
data_quality_audit.to_csv(OUTPUTS / "tableau_data_quality_audit.csv", index=False)
project_health_summary.to_csv(OUTPUTS / "tableau_project_health_summary.csv", index=False)

print("Saved File 03 governance, equity, and dashboard-ready outputs.")
print("File 03 equity and model governance complete.")


# %%
# File 03 final governance, fairness validation, and monitoring outputs

print("\nStarting File 03 final governance, fairness validation, and monitoring outputs...")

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
    raise FileNotFoundError("Missing outputs/scored_patients.csv. Run File 01 before File 03.")

gov_df = pd.read_csv(scored_path)

score_col = "predicted_high_cost_risk"

if score_col not in gov_df.columns:
    raise ValueError("predicted_high_cost_risk was not found in scored_patients.csv.")

target_col = "high_cost_next_12mo"

if target_col not in gov_df.columns:
    raise ValueError("high_cost_next_12mo was not found in scored_patients.csv.")

if "risk_decile" not in gov_df.columns:
    gov_df["risk_decile"] = pd.qcut(
        gov_df[score_col].rank(method="first"),
        q=10,
        labels=False
    ) + 1

if "care_management_candidate" not in gov_df.columns:
    gov_df["care_management_candidate"] = (gov_df["risk_decile"] == 10).astype(int)

# Create stable demographic groups if needed
if "age_group" not in gov_df.columns and "age" in gov_df.columns:
    gov_df["age_group"] = pd.cut(
        gov_df["age"],
        bins=[-1, 18, 35, 50, 65, 200],
        labels=["0-18", "19-35", "36-50", "51-65", "66+"]
    ).astype(str)

if "income_group" not in gov_df.columns and "INCOME" in gov_df.columns:
    try:
        gov_df["income_group"] = pd.qcut(
            gov_df["INCOME"].rank(method="first"),
            q=4,
            labels=[
                "Lower income",
                "Lower-middle income",
                "Upper-middle income",
                "Higher income"
            ]
        ).astype(str)
    except Exception:
        gov_df["income_group"] = "Income group unavailable"

protected_group_cols = [
    col for col in [
        "GENDER",
        "RACE",
        "ETHNICITY",
        "age_group",
        "income_group"
    ]
    if col in gov_df.columns
]

# ------------------------------------------------------------
# 03.1 Governance input validation
# ------------------------------------------------------------

validation_rows = []

required_columns = [
    "PATIENT",
    score_col,
    "risk_decile",
    "care_management_candidate",
    target_col
]

for col in required_columns:
    validation_rows.append({
        "check_name": f"required_column_{col}",
        "status": "PASS" if col in gov_df.columns else "FAIL",
        "details": col
    })

validation_rows.extend([
    {
        "check_name": "patients_available",
        "status": "PASS" if len(gov_df) > 0 else "FAIL",
        "details": f"{len(gov_df)} patients available."
    },
    {
        "check_name": "duplicate_patient_ids",
        "status": "PASS" if "PATIENT" in gov_df.columns and gov_df["PATIENT"].duplicated().sum() == 0 else "REVIEW",
        "details": (
            f"{gov_df['PATIENT'].duplicated().sum()} duplicate patient IDs."
            if "PATIENT" in gov_df.columns
            else "PATIENT column unavailable."
        )
    },
    {
        "check_name": "protected_group_columns_available",
        "status": "PASS" if len(protected_group_cols) > 0 else "REVIEW",
        "details": ", ".join(protected_group_cols)
    },
    {
        "check_name": "risk_score_missing_rate",
        "status": "PASS" if gov_df[score_col].isna().mean() == 0 else "REVIEW",
        "details": f"Missing risk score rate: {gov_df[score_col].isna().mean():.4f}"
    }
])

governance_input_validation = pd.DataFrame(validation_rows)

governance_input_validation.to_csv(
    OUTPUTS / "03_governance_input_validation.csv",
    index=False
)

print("Saved: 03_governance_input_validation.csv")


# ------------------------------------------------------------
# 03.2 Threshold fairness sensitivity
# ------------------------------------------------------------

def safe_rate(numerator, denominator):
    return numerator / denominator if denominator and denominator > 0 else np.nan


threshold_rows = []

threshold_rules = [
    {
        "threshold_rule": "top_5_percent",
        "cutoff": gov_df[score_col].quantile(0.95)
    },
    {
        "threshold_rule": "top_10_percent",
        "cutoff": gov_df[score_col].quantile(0.90)
    },
    {
        "threshold_rule": "top_15_percent",
        "cutoff": gov_df[score_col].quantile(0.85)
    },
    {
        "threshold_rule": "top_20_percent",
        "cutoff": gov_df[score_col].quantile(0.80)
    },
    {
        "threshold_rule": "risk_score_at_least_50",
        "cutoff": 0.50
    },
    {
        "threshold_rule": "risk_score_at_least_70",
        "cutoff": 0.70
    }
]

for rule in threshold_rules:
    temp = gov_df.copy()
    temp["selected_under_threshold"] = (temp[score_col] >= rule["cutoff"]).astype(int)

    for group_col in protected_group_cols:
        grouped = []

        for group_value, group_df in temp.groupby(group_col, dropna=False):
            selected = group_df["selected_under_threshold"] == 1
            actual_positive = group_df[target_col] == 1
            actual_negative = group_df[target_col] == 0

            tp = int((selected & actual_positive).sum())
            fp = int((selected & actual_negative).sum())
            tn = int((~selected & actual_negative).sum())
            fn = int((~selected & actual_positive).sum())

            selected_patients = int(selected.sum())
            patients = len(group_df)

            grouped.append({
                "threshold_rule": rule["threshold_rule"],
                "risk_score_cutoff": rule["cutoff"],
                "group_variable": group_col,
                "group_value": group_value,
                "patients": patients,
                "selected_patients": selected_patients,
                "selection_rate": safe_rate(selected_patients, patients),
                "actual_high_cost_rate": group_df[target_col].mean(),
                "avg_predicted_risk": group_df[score_col].mean(),
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
                "precision": safe_rate(tp, tp + fp),
                "recall": safe_rate(tp, tp + fn),
                "false_positive_rate": safe_rate(fp, fp + tn),
                "false_negative_rate": safe_rate(fn, fn + tp)
            })

        grouped_df = pd.DataFrame(grouped)

        if len(grouped_df) == 0:
            continue

        max_selection_rate = grouped_df["selection_rate"].max()

        grouped_df["selection_rate_ratio_vs_highest_group"] = (
            grouped_df["selection_rate"] / max_selection_rate
            if max_selection_rate > 0
            else np.nan
        )

        grouped_df["possible_80_percent_rule_flag"] = (
            grouped_df["selection_rate_ratio_vs_highest_group"] < 0.80
        )

        threshold_rows.append(grouped_df)

if len(threshold_rows) > 0:
    fairness_threshold_sensitivity = pd.concat(threshold_rows, ignore_index=True)
else:
    fairness_threshold_sensitivity = pd.DataFrame()

fairness_threshold_sensitivity.to_csv(
    OUTPUTS / "03_fairness_threshold_sensitivity.csv",
    index=False
)

print("Saved: 03_fairness_threshold_sensitivity.csv")


# ------------------------------------------------------------
# 03.3 Group calibration summary
# ------------------------------------------------------------

calibration_rows = []

for group_col in protected_group_cols:
    for group_value, group_df in gov_df.groupby(group_col, dropna=False):
        if len(group_df) < 10:
            reliability_note = "Small group size; interpret carefully."
        else:
            reliability_note = "Meets minimum size for directional review."

        calibration_rows.append({
            "group_variable": group_col,
            "group_value": group_value,
            "patients": len(group_df),
            "avg_predicted_risk": group_df[score_col].mean(),
            "actual_high_cost_rate": group_df[target_col].mean(),
            "calibration_gap_actual_minus_predicted": (
                group_df[target_col].mean() - group_df[score_col].mean()
            ),
            "absolute_calibration_gap": abs(
                group_df[target_col].mean() - group_df[score_col].mean()
            ),
            "selected_rate": group_df["care_management_candidate"].mean(),
            "reliability_note": reliability_note
        })

group_calibration_summary = pd.DataFrame(calibration_rows)

group_calibration_summary.to_csv(
    OUTPUTS / "03_group_calibration_summary.csv",
    index=False
)

print("Saved: 03_group_calibration_summary.csv")


# ------------------------------------------------------------
# 03.4 Intersectional fairness segments
# ------------------------------------------------------------

intersectional_pairs = []

if "GENDER" in gov_df.columns and "RACE" in gov_df.columns:
    intersectional_pairs.append(("GENDER", "RACE"))

if "GENDER" in gov_df.columns and "ETHNICITY" in gov_df.columns:
    intersectional_pairs.append(("GENDER", "ETHNICITY"))

if "RACE" in gov_df.columns and "income_group" in gov_df.columns:
    intersectional_pairs.append(("RACE", "income_group"))

if "age_group" in gov_df.columns and "income_group" in gov_df.columns:
    intersectional_pairs.append(("age_group", "income_group"))

intersectional_rows = []

for col_a, col_b in intersectional_pairs:
    temp = gov_df.copy()
    temp["intersectional_group"] = (
        temp[col_a].astype(str) + " | " + temp[col_b].astype(str)
    )

    for group_value, group_df in temp.groupby("intersectional_group", dropna=False):
        patients = len(group_df)

        selected = group_df["care_management_candidate"] == 1
        actual_positive = group_df[target_col] == 1
        actual_negative = group_df[target_col] == 0

        tp = int((selected & actual_positive).sum())
        fp = int((selected & actual_negative).sum())
        tn = int((~selected & actual_negative).sum())
        fn = int((~selected & actual_positive).sum())

        intersectional_rows.append({
            "intersectional_definition": f"{col_a} + {col_b}",
            "intersectional_group": group_value,
            "patients": patients,
            "meets_min_group_size_30": patients >= 30,
            "actual_high_cost_rate": group_df[target_col].mean(),
            "avg_predicted_risk": group_df[score_col].mean(),
            "selection_rate": group_df["care_management_candidate"].mean(),
            "selected_patients": int(selected.sum()),
            "precision": safe_rate(tp, tp + fp),
            "recall": safe_rate(tp, tp + fn),
            "false_positive_rate": safe_rate(fp, fp + tn),
            "false_negative_rate": safe_rate(fn, fn + tp)
        })

intersectional_fairness_segments = pd.DataFrame(intersectional_rows)

if len(intersectional_fairness_segments) > 0:
    max_selection_by_definition = intersectional_fairness_segments.groupby(
        "intersectional_definition"
    )["selection_rate"].transform("max")

    intersectional_fairness_segments["selection_rate_ratio_vs_highest_segment"] = (
        intersectional_fairness_segments["selection_rate"] / max_selection_by_definition
    )

    intersectional_fairness_segments["possible_80_percent_rule_flag"] = (
        intersectional_fairness_segments["selection_rate_ratio_vs_highest_segment"] < 0.80
    )

intersectional_fairness_segments.to_csv(
    OUTPUTS / "03_intersectional_fairness_segments.csv",
    index=False
)

print("Saved: 03_intersectional_fairness_segments.csv")


# ------------------------------------------------------------
# 03.5 Governance risk register
# ------------------------------------------------------------

risk_register_rows = []

if len(fairness_threshold_sensitivity) > 0:
    threshold_flags = int(fairness_threshold_sensitivity["possible_80_percent_rule_flag"].sum())
else:
    threshold_flags = 0

if len(group_calibration_summary) > 0:
    max_calibration_gap = group_calibration_summary["absolute_calibration_gap"].max()
else:
    max_calibration_gap = np.nan

small_group_count = 0

for group_col in protected_group_cols:
    small_group_count += int((gov_df[group_col].value_counts(dropna=False) < 30).sum())

risk_register_rows.extend([
    {
        "risk_area": "Selection disparity",
        "risk_level": "Review" if threshold_flags > 0 else "Monitor",
        "evidence": f"{threshold_flags} threshold/group combinations flagged under the 80 percent selection-rate screen.",
        "recommended_action": "Review flagged groups before using a fixed outreach threshold."
    },
    {
        "risk_area": "Calibration by group",
        "risk_level": "Review" if pd.notna(max_calibration_gap) and max_calibration_gap > 0.20 else "Monitor",
        "evidence": f"Maximum absolute group calibration gap: {max_calibration_gap:.4f}" if pd.notna(max_calibration_gap) else "Calibration gap unavailable.",
        "recommended_action": "Compare predicted risk and observed high-cost rate by group before deployment."
    },
    {
        "risk_area": "Small group reliability",
        "risk_level": "Review" if small_group_count > 0 else "Monitor",
        "evidence": f"{small_group_count} protected-group categories have fewer than 30 patients.",
        "recommended_action": "Do not over-interpret fairness metrics for very small groups."
    },
    {
        "risk_area": "Clinical use limitation",
        "risk_level": "High caution",
        "evidence": "The model ranks risk but does not replace clinical review.",
        "recommended_action": "Use predictions as decision support, not as the sole basis for patient outreach or care decisions."
    },
    {
        "risk_area": "ROI assumption dependency",
        "risk_level": "Review",
        "evidence": "ROI estimates depend on intervention cost, savings rate, patient eligibility, and operational capacity.",
        "recommended_action": "Connect File 02 assumptions with File 03 equity review before selecting a care-management policy."
    },
    {
        "risk_area": "Model drift",
        "risk_level": "Monitor",
        "evidence": "Future patient mix, utilization, and cost patterns may differ from the historical data.",
        "recommended_action": "Track model performance, calibration, and group-level selection rates over time."
    }
])

governance_risk_register = pd.DataFrame(risk_register_rows)

governance_risk_register.to_csv(
    OUTPUTS / "03_governance_risk_register.csv",
    index=False
)

print("Saved: 03_governance_risk_register.csv")


# ------------------------------------------------------------
# 03.6 Model monitoring plan
# ------------------------------------------------------------

monitoring_plan = pd.DataFrame([
    {
        "monitoring_area": "Data quality",
        "metric": "Missingness, duplicate patient IDs, required columns",
        "recommended_frequency": "Each model refresh",
        "trigger_for_review": "Required fields missing, duplicate patient IDs, or major missingness increase",
        "owner_type": "Analytics or data quality reviewer"
    },
    {
        "monitoring_area": "Predictive performance",
        "metric": "ROC AUC, PR AUC, top-decile precision, top-decile recall",
        "recommended_frequency": "Quarterly or each retraining cycle",
        "trigger_for_review": "Material decline from baseline model performance",
        "owner_type": "Model reviewer"
    },
    {
        "monitoring_area": "Calibration",
        "metric": "Predicted risk versus observed high-cost rate by decile and group",
        "recommended_frequency": "Quarterly or after outcome labels mature",
        "trigger_for_review": "Large calibration gap or consistent over/under-prediction",
        "owner_type": "Model reviewer"
    },
    {
        "monitoring_area": "Equity",
        "metric": "Selection rate, false positive rate, false negative rate, recall, precision by group",
        "recommended_frequency": "Each policy or threshold change",
        "trigger_for_review": "80 percent screen flag, large error-rate gap, or small-group instability",
        "owner_type": "Governance reviewer"
    },
    {
        "monitoring_area": "Business impact",
        "metric": "Outreach capacity, intervention cost, savings realization, net ROI",
        "recommended_frequency": "Monthly during pilot, quarterly after stabilization",
        "trigger_for_review": "Negative net value, low engagement, or capacity mismatch",
        "owner_type": "Operations or care management lead"
    },
    {
        "monitoring_area": "Human review",
        "metric": "Percent of selected cases reviewed before action",
        "recommended_frequency": "Ongoing",
        "trigger_for_review": "Automated decisions made without review for high-impact actions",
        "owner_type": "Clinical or operational reviewer"
    }
])

monitoring_plan.to_csv(
    OUTPUTS / "03_model_monitoring_plan.csv",
    index=False
)

print("Saved: 03_model_monitoring_plan.csv")


# ------------------------------------------------------------
# 03.7 Tableau-ready equity dashboard
# ------------------------------------------------------------

dashboard_parts = []

if len(group_calibration_summary) > 0:
    temp = group_calibration_summary.copy()
    temp["dashboard_section"] = "Group calibration"
    dashboard_parts.append(temp)

if len(fairness_threshold_sensitivity) > 0:
    temp = (
        fairness_threshold_sensitivity
        .groupby(["threshold_rule", "group_variable", "group_value"], dropna=False)
        .agg(
            patients=("patients", "first"),
            selection_rate=("selection_rate", "first"),
            actual_high_cost_rate=("actual_high_cost_rate", "first"),
            avg_predicted_risk=("avg_predicted_risk", "first"),
            precision=("precision", "first"),
            recall=("recall", "first"),
            false_positive_rate=("false_positive_rate", "first"),
            false_negative_rate=("false_negative_rate", "first"),
            possible_80_percent_rule_flag=("possible_80_percent_rule_flag", "first")
        )
        .reset_index()
    )

    temp["dashboard_section"] = "Threshold sensitivity"
    dashboard_parts.append(temp)

if len(dashboard_parts) > 0:
    tableau_equity_dashboard = pd.concat(dashboard_parts, ignore_index=True, sort=False)
else:
    tableau_equity_dashboard = pd.DataFrame()

tableau_equity_dashboard.to_csv(
    OUTPUTS / "03_tableau_equity_governance_dashboard.csv",
    index=False
)

print("Saved: 03_tableau_equity_governance_dashboard.csv")


# ------------------------------------------------------------
# 03.8 Governance memo
# ------------------------------------------------------------

valid_groups_reviewed = len(group_calibration_summary)
fairness_flags = int(
    fairness_threshold_sensitivity["possible_80_percent_rule_flag"].sum()
) if len(fairness_threshold_sensitivity) > 0 else 0

intersectional_segments_reviewed = len(intersectional_fairness_segments)

memo_lines = [
    "# File 03 Equity and Model Governance Memo",
    "",
    f"Generated: {datetime.now()}",
    "",
    "## Objective",
    "Evaluate whether the high-cost patient risk model creates meaningful differences in selection, error rates, calibration, and care-management prioritization across patient groups.",
    "",
    "## What This File Adds",
    "This file moves beyond overall model performance by reviewing group-level outcomes, threshold sensitivity, calibration gaps, intersectional segments, governance risks, and monitoring requirements.",
    "",
    "## Key Review Counts",
    f"- Protected group variables reviewed: {len(protected_group_cols)}",
    f"- Group calibration rows reviewed: {valid_groups_reviewed}",
    f"- Threshold sensitivity rows flagged by the 80 percent screen: {fairness_flags}",
    f"- Intersectional segments reviewed: {intersectional_segments_reviewed}",
    "",
    "## Interpretation",
    "Fairness results should be interpreted as a governance screen, not as a final legal or clinical conclusion. Groups with small sample sizes should be reviewed carefully because their error rates can be unstable.",
    "",
    "## Recommended Governance Position",
    "Use the model as decision support with human review, threshold monitoring, calibration checks, and equity review before any operational rollout.",
    "",
    "## New Outputs",
    "- `03_governance_input_validation.csv`",
    "- `03_fairness_threshold_sensitivity.csv`",
    "- `03_group_calibration_summary.csv`",
    "- `03_intersectional_fairness_segments.csv`",
    "- `03_governance_risk_register.csv`",
    "- `03_model_monitoring_plan.csv`",
    "- `03_tableau_equity_governance_dashboard.csv`",
    "- `03_EQUITY_GOVERNANCE_MEMO.md`",
    "",
    "## Limitation",
    "The analysis identifies areas for review but does not prove causality. It should be paired with domain expertise, operational context, and policy review."
]

memo_path = OUTPUTS / "03_EQUITY_GOVERNANCE_MEMO.md"
memo_path.write_text("\n".join(memo_lines), encoding="utf-8")

print("Saved: 03_EQUITY_GOVERNANCE_MEMO.md")

print("File 03 final governance, fairness validation, and monitoring outputs complete.")
# END FILE 03 FINAL GOVERNANCE UPGRADE
