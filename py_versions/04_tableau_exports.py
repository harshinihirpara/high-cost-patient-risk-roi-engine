try:
    display
except NameError:
    def display(obj):
        print(obj)

# %% [markdown]
# # Notebook 05: Tableau Export Package
#
# This script creates a clean Tableau-ready export folder with curated CSVs,
# a dashboard manifest, data dictionary, and executive KPI summary.

# %%
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import shutil

def find_project_root():
    current = Path.cwd()
    if current.name.lower() in ["notebooks", "py_versions"]:
        return current.parent
    return current

PROJECT_ROOT = find_project_root()
OUTPUTS = PROJECT_ROOT / "outputs"
TABLEAU_DIR = OUTPUTS / "tableau_package"
TABLEAU_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Tableau package folder:", TABLEAU_DIR)

# %%
# 1. Define expected Tableau outputs

expected_files = {
    "tableau_patient_level_equity.csv": "Patient-level model scores, demographics, risk deciles, and equity fields",
    "tableau_equity_group_summary.csv": "Aggregated selection and outcome rates by demographic group",
    "tableau_model_performance_summary.csv": "Overall model performance KPIs",
    "tableau_calibration_by_decile.csv": "Predicted vs actual risk by model decile",
    "tableau_fairness_governance_summary.csv": "Fairness, error-rate, and 80-percent-rule governance metrics",
    "tableau_governance_disparity_checks.csv": "Highest-level disparity gaps by demographic dimension",
    "tableau_business_value_by_threshold.csv": "Business value by risk threshold",
    "02_roi_sensitivity_grid.csv": "ROI sensitivity across cost, savings, and threshold assumptions",
    "02_roi_base_case_by_threshold.csv": "Base-case ROI threshold analysis",
    "03_recommended_roi_strategy.csv": "Recommended business strategy based on ROI"
}

manifest_rows = []

for filename, description in expected_files.items():
    source = OUTPUTS / filename
    destination = TABLEAU_DIR / filename

    exists = source.exists()

    if exists:
        shutil.copy2(source, destination)

    manifest_rows.append({
        "file_name": filename,
        "description": description,
        "available": exists,
        "source_path": str(source),
        "tableau_package_path": str(destination) if exists else "",
        "last_checked": datetime.now()
    })

dashboard_manifest = pd.DataFrame(manifest_rows)

display(dashboard_manifest)

dashboard_manifest.to_csv(
    TABLEAU_DIR / "dashboard_manifest.csv",
    index=False
)

print("Saved: dashboard_manifest.csv")

# %%
# 2. Load available files for executive summary

def safe_read_csv(filename):
    path = OUTPUTS / filename
    if path.exists():
        return pd.read_csv(path)
    return None

patient_level = safe_read_csv("tableau_patient_level_equity.csv")
performance = safe_read_csv("tableau_model_performance_summary.csv")
calibration = safe_read_csv("tableau_calibration_by_decile.csv")
governance = safe_read_csv("tableau_fairness_governance_summary.csv")
disparity = safe_read_csv("tableau_governance_disparity_checks.csv")
business_value = safe_read_csv("tableau_business_value_by_threshold.csv")
roi_base = safe_read_csv("02_roi_base_case_by_threshold.csv")

# %%
# 3. Executive KPI summary

kpi_rows = []

def add_kpi(metric, value, category, interpretation):
    kpi_rows.append({
        "metric": metric,
        "value": value,
        "category": category,
        "interpretation": interpretation
    })

if patient_level is not None:
    add_kpi(
        "Total patients",
        len(patient_level),
        "Population",
        "Total patients included in the analytic model."
    )

    if "high_cost_next_12mo" in patient_level.columns:
        add_kpi(
            "Population high-cost rate",
            patient_level["high_cost_next_12mo"].mean(),
            "Population",
            "Share of patients who became high-cost in the next 12 months."
        )

    if "care_management_candidate" in patient_level.columns:
        add_kpi(
            "Care-management selection rate",
            patient_level["care_management_candidate"].mean(),
            "Operations",
            "Share of patients selected by the model for care management."
        )

if performance is not None and len(performance) > 0:
    row = performance.iloc[0].to_dict()

    for metric in [
        "roc_auc",
        "pr_auc",
        "brier_score",
        "top_decile_precision",
        "top_decile_recall",
        "top_decile_lift"
    ]:
        if metric in row:
            add_kpi(
                metric,
                row[metric],
                "Model performance",
                f"Model performance metric: {metric}."
            )

if business_value is not None and len(business_value) > 0:
    best_value = business_value.sort_values(
        "total_expected_net_value_proxy_selected",
        ascending=False
    ).head(1)

    if len(best_value) > 0:
        add_kpi(
            "Best expected-value threshold",
            best_value.iloc[0]["risk_decile_threshold"],
            "Business value",
            "Risk decile threshold with the highest total expected net value proxy."
        )

if roi_base is not None and len(roi_base) > 0:
    best_roi = roi_base.sort_values(
        "net_savings",
        ascending=False
    ).head(1)

    if len(best_roi) > 0:
        add_kpi(
            "Best base-case ROI threshold",
            best_roi.iloc[0]["risk_decile_threshold"],
            "ROI",
            "Risk threshold with the highest base-case net savings."
        )

        add_kpi(
            "Best base-case net savings",
            best_roi.iloc[0]["net_savings"],
            "ROI",
            "Highest net savings under base-case assumptions."
        )

if disparity is not None and len(disparity) > 0:
    add_kpi(
        "Governance dimensions with 80-percent-rule flags",
        disparity["any_80_percent_rule_flag"].sum() if "any_80_percent_rule_flag" in disparity.columns else np.nan,
        "Fairness governance",
        "Number of demographic dimensions with possible 80-percent-rule selection-rate flags."
    )

executive_kpi_summary = pd.DataFrame(kpi_rows)

display(executive_kpi_summary)

executive_kpi_summary.to_csv(
    TABLEAU_DIR / "executive_kpi_summary.csv",
    index=False
)

print("Saved: executive_kpi_summary.csv")

# %%
# 4. Data dictionary for Tableau

dictionary_rows = []

table_descriptions = {
    "tableau_patient_level_equity.csv": "Use for patient-level drilldowns, filters, distributions, and detailed model score analysis.",
    "tableau_equity_group_summary.csv": "Use for demographic group comparison charts.",
    "tableau_model_performance_summary.csv": "Use for KPI cards.",
    "tableau_calibration_by_decile.csv": "Use for calibration and lift charts.",
    "tableau_fairness_governance_summary.csv": "Use for fairness dashboards and governance monitoring.",
    "tableau_governance_disparity_checks.csv": "Use for executive fairness flag summary.",
    "tableau_business_value_by_threshold.csv": "Use for business strategy threshold charts.",
    "02_roi_sensitivity_grid.csv": "Use for ROI scenario dashboards.",
    "02_roi_base_case_by_threshold.csv": "Use for base-case ROI line charts."
}

for filename in expected_files:
    path = TABLEAU_DIR / filename

    if path.exists():
        df = pd.read_csv(path)

        for col in df.columns:
            dictionary_rows.append({
                "file_name": filename,
                "table_purpose": table_descriptions.get(filename, ""),
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_rate": df[col].isna().mean(),
                "unique_values": df[col].nunique(dropna=True),
                "sample_values": ", ".join(df[col].dropna().astype(str).head(3).tolist())
            })

data_dictionary = pd.DataFrame(dictionary_rows)

display(data_dictionary.head(100))

data_dictionary.to_csv(
    TABLEAU_DIR / "tableau_data_dictionary.csv",
    index=False
)

print("Saved: tableau_data_dictionary.csv")

# %%
# 5. Dashboard blueprint

dashboard_blueprint = pd.DataFrame([
    {
        "dashboard": "Executive Overview",
        "recommended_data_source": "executive_kpi_summary.csv, tableau_model_performance_summary.csv, tableau_business_value_by_threshold.csv",
        "main_visuals": "KPI cards, threshold strategy chart, top-decile lift card",
        "business_question": "How strong is the model and what value does it create?"
    },
    {
        "dashboard": "Model Performance",
        "recommended_data_source": "tableau_model_performance_summary.csv, tableau_calibration_by_decile.csv",
        "main_visuals": "ROC AUC card, PR AUC card, calibration by decile, lift by decile",
        "business_question": "Does the model successfully rank high-cost patients?"
    },
    {
        "dashboard": "Care Management Strategy",
        "recommended_data_source": "tableau_business_value_by_threshold.csv, 02_roi_sensitivity_grid.csv",
        "main_visuals": "Patients selected by threshold, recall by threshold, net savings, ROI sensitivity heatmap",
        "business_question": "How many patients should the care-management team select?"
    },
    {
        "dashboard": "Fairness and Governance",
        "recommended_data_source": "tableau_fairness_governance_summary.csv, tableau_governance_disparity_checks.csv",
        "main_visuals": "Selection-rate comparison, false-negative-rate comparison, 80-percent-rule flags",
        "business_question": "Is the model operating consistently across demographic groups?"
    },
    {
        "dashboard": "Patient-Level Drilldown",
        "recommended_data_source": "tableau_patient_level_equity.csv",
        "main_visuals": "Patient risk table, filters by risk decile and demographic group, predicted risk distribution",
        "business_question": "Which patients are highest priority for intervention?"
    }
])

display(dashboard_blueprint)

dashboard_blueprint.to_csv(
    TABLEAU_DIR / "dashboard_blueprint.csv",
    index=False
)

print("Saved: dashboard_blueprint.csv")

# %%
# 6. README for Tableau package

readme_text = f"""
Healthcare High-Cost Patient Risk and ROI Engine
Tableau Export Package
Generated: {datetime.now()}

Purpose:
This package contains Tableau-ready data outputs for a healthcare analytics portfolio project.
The project predicts high-cost patients, evaluates model performance, estimates ROI, and audits fairness across demographic groups.

Recommended Tableau Dashboards:
1. Executive Overview
2. Model Performance
3. Care Management Strategy
4. Fairness and Governance
5. Patient-Level Drilldown

Key Files:
- executive_kpi_summary.csv
- dashboard_manifest.csv
- tableau_data_dictionary.csv
- dashboard_blueprint.csv
- tableau_patient_level_equity.csv
- tableau_model_performance_summary.csv
- tableau_calibration_by_decile.csv
- tableau_fairness_governance_summary.csv
- tableau_business_value_by_threshold.csv
- 02_roi_sensitivity_grid.csv

Suggested Project Framing:
Built an end-to-end healthcare analytics system that identifies high-cost patients, evaluates model performance, estimates care-management ROI, and audits model equity across demographic groups.
"""

(TABLEAU_DIR / "README_TABLEAU_PACKAGE.txt").write_text(
    readme_text.strip(),
    encoding="utf-8"
)

print("Saved: README_TABLEAU_PACKAGE.txt")
print("\nTableau package complete.")
print("Folder:", TABLEAU_DIR)
