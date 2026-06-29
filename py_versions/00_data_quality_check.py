# %% [markdown]
# # Notebook 01: Data Quality, Project Audit, and Source Inventory
#
# This script audits the healthcare analytics project before modeling.
# It creates file inventories, missing-value summaries, duplicate checks,
# numeric summaries, and Tableau-ready data quality outputs.

# %%
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Notebook-safe display function
try:
    display
except NameError:
    def display(obj):
        print(obj)


def find_project_root():
    current = Path.cwd()
    if current.name.lower() in ["notebooks", "py_versions"]:
        return current.parent
    return current

PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Raw data folder:", RAW_DIR)
print("Processed data folder:", PROCESSED_DIR)
print("Outputs folder:", OUTPUTS)

# %%
# 1. File inventory

file_rows = []

for path in PROJECT_ROOT.rglob("*"):
    if path.is_file() and ".git" not in str(path):
        file_rows.append({
            "file_name": path.name,
            "relative_path": str(path.relative_to(PROJECT_ROOT)),
            "suffix": path.suffix.lower(),
            "size_mb": path.stat().st_size / (1024 * 1024),
            "modified_time": datetime.fromtimestamp(path.stat().st_mtime)
        })

file_inventory = pd.DataFrame(file_rows).sort_values(
    ["suffix", "relative_path"]
)

display(file_inventory.head(50))

file_inventory.to_csv(
    OUTPUTS / "01_project_file_inventory.csv",
    index=False
)

print("Saved: 01_project_file_inventory.csv")

# %%
# 2. Load available CSV and Parquet files

data_files = []

for folder in [RAW_DIR, PROCESSED_DIR]:
    if folder.exists():
        data_files.extend(list(folder.glob("*.csv")))
        data_files.extend(list(folder.glob("*.parquet")))

datasets = {}

for file in data_files:
    try:
        if file.suffix.lower() == ".csv":
            df = pd.read_csv(file, low_memory=False)
        elif file.suffix.lower() == ".parquet":
            df = pd.read_parquet(file)
        else:
            continue

        key = file.stem
        datasets[key] = df
        print(f"Loaded {file.name}: {df.shape}")

    except Exception as e:
        print(f"Could not load {file.name}: {e}")

print("\nDatasets loaded:", list(datasets.keys()))

# %%
# 3. Dataset-level data quality summary

quality_rows = []

for name, df in datasets.items():
    duplicate_rows = df.duplicated().sum()

    possible_id_cols = [
        col for col in df.columns
        if col.upper() in ["PATIENT", "ID", "ENCOUNTER", "CODE", "ORGANIZATION"]
        or "id" in col.lower()
    ]

    quality_rows.append({
        "dataset": name,
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_rows": duplicate_rows,
        "duplicate_row_rate": duplicate_rows / len(df) if len(df) > 0 else np.nan,
        "total_missing_values": df.isna().sum().sum(),
        "overall_missing_rate": df.isna().sum().sum() / (df.shape[0] * df.shape[1]) if df.shape[0] * df.shape[1] > 0 else np.nan,
        "possible_id_columns": ", ".join(possible_id_cols)
    })

data_quality_summary = pd.DataFrame(quality_rows)

display(data_quality_summary)

data_quality_summary.to_csv(
    OUTPUTS / "01_data_quality_summary.csv",
    index=False
)

print("Saved: 01_data_quality_summary.csv")

# %%
# 4. Column-level profiling

column_rows = []

for name, df in datasets.items():
    for col in df.columns:
        series = df[col]

        column_rows.append({
            "dataset": name,
            "column": col,
            "dtype": str(series.dtype),
            "missing_count": series.isna().sum(),
            "missing_rate": series.isna().mean(),
            "unique_values": series.nunique(dropna=True),
            "sample_values": ", ".join(series.dropna().astype(str).head(3).tolist())
        })

column_profile = pd.DataFrame(column_rows)

display(column_profile.head(100))

column_profile.to_csv(
    OUTPUTS / "01_column_profile.csv",
    index=False
)

print("Saved: 01_column_profile.csv")

# %%
# 5. Numeric summary for all datasets

numeric_rows = []

for name, df in datasets.items():
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        s = df[col].dropna()

        numeric_rows.append({
            "dataset": name,
            "column": col,
            "count": s.count(),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "p25": s.quantile(0.25),
            "median": s.median(),
            "p75": s.quantile(0.75),
            "max": s.max()
        })

numeric_summary = pd.DataFrame(numeric_rows)

display(numeric_summary.head(100))

numeric_summary.to_csv(
    OUTPUTS / "01_numeric_summary.csv",
    index=False
)

print("Saved: 01_numeric_summary.csv")

# %%
# 6. Executive data audit summary

executive_audit_summary = pd.DataFrame([{
    "datasets_loaded": len(datasets),
    "total_rows_across_loaded_datasets": sum(len(df) for df in datasets.values()),
    "total_columns_across_loaded_datasets": sum(df.shape[1] for df in datasets.values()),
    "files_in_project": len(file_inventory),
    "csv_files_found": (file_inventory["suffix"] == ".csv").sum(),
    "parquet_files_found": (file_inventory["suffix"] == ".parquet").sum(),
    "notebook_files_found": (file_inventory["suffix"] == ".ipynb").sum(),
    "python_files_found": (file_inventory["suffix"] == ".py").sum()
}])

display(executive_audit_summary)

executive_audit_summary.to_csv(
    OUTPUTS / "01_executive_data_audit_summary.csv",
    index=False
)

print("Saved: 01_executive_data_audit_summary.csv")
print("\nNotebook 01 complete.")


# %%
# 7. Advanced data quality scoring and issue detection

HIGH_MISSING_THRESHOLD = 0.40
MODERATE_MISSING_THRESHOLD = 0.10
HIGH_DUPLICATE_THRESHOLD = 0.05
MODERATE_DUPLICATE_THRESHOLD = 0.01
HIGH_CARDINALITY_THRESHOLD = 100

def quality_grade(score):
    if pd.isna(score):
        return "Unknown"
    if score >= 90:
        return "A - Ready"
    if score >= 80:
        return "B - Mostly Ready"
    if score >= 70:
        return "C - Usable With Review"
    if score >= 60:
        return "D - Needs Cleaning"
    return "F - High Risk"

data_quality_scorecard = data_quality_summary.copy()

data_quality_scorecard["missing_penalty"] = (
    data_quality_scorecard["overall_missing_rate"].fillna(0) * 100
).clip(upper=35)

data_quality_scorecard["duplicate_penalty"] = (
    data_quality_scorecard["duplicate_row_rate"].fillna(0) * 100
).clip(upper=20)

data_quality_scorecard["data_quality_score"] = (
    100
    - data_quality_scorecard["missing_penalty"]
    - data_quality_scorecard["duplicate_penalty"]
).clip(lower=0).round(2)

data_quality_scorecard["data_quality_grade"] = data_quality_scorecard["data_quality_score"].apply(quality_grade)

display(data_quality_scorecard)

data_quality_scorecard.to_csv(
    OUTPUTS / "01_data_quality_scorecard.csv",
    index=False
)

print("Saved: 01_data_quality_scorecard.csv")


# %%
# 8. Dataset-level issue log

dataset_issue_rows = []

for _, row in data_quality_scorecard.iterrows():
    if row["overall_missing_rate"] >= HIGH_MISSING_THRESHOLD:
        dataset_issue_rows.append({
            "dataset": row["dataset"],
            "issue_type": "High overall missingness",
            "severity": "High",
            "metric": "overall_missing_rate",
            "value": row["overall_missing_rate"],
            "recommendation": "Review source completeness before modeling."
        })
    elif row["overall_missing_rate"] >= MODERATE_MISSING_THRESHOLD:
        dataset_issue_rows.append({
            "dataset": row["dataset"],
            "issue_type": "Moderate overall missingness",
            "severity": "Medium",
            "metric": "overall_missing_rate",
            "value": row["overall_missing_rate"],
            "recommendation": "Consider imputation, missingness indicators, or field exclusion."
        })

    if row["duplicate_row_rate"] >= HIGH_DUPLICATE_THRESHOLD:
        dataset_issue_rows.append({
            "dataset": row["dataset"],
            "issue_type": "High duplicate row rate",
            "severity": "High",
            "metric": "duplicate_row_rate",
            "value": row["duplicate_row_rate"],
            "recommendation": "Deduplicate or confirm duplicates are clinically meaningful."
        })
    elif row["duplicate_row_rate"] >= MODERATE_DUPLICATE_THRESHOLD:
        dataset_issue_rows.append({
            "dataset": row["dataset"],
            "issue_type": "Moderate duplicate row rate",
            "severity": "Medium",
            "metric": "duplicate_row_rate",
            "value": row["duplicate_row_rate"],
            "recommendation": "Investigate duplicate records before modeling."
        })

data_quality_issues = pd.DataFrame(dataset_issue_rows)

display(data_quality_issues)

data_quality_issues.to_csv(
    OUTPUTS / "01_data_quality_issues.csv",
    index=False
)

print("Saved: 01_data_quality_issues.csv")


# %%
# 9. Advanced column profile with issue flags

advanced_column_profile = column_profile.copy()

advanced_column_profile["is_empty_column"] = advanced_column_profile["missing_rate"] == 1
advanced_column_profile["is_constant_or_single_value"] = advanced_column_profile["unique_values"] <= 1
advanced_column_profile["is_high_missing"] = advanced_column_profile["missing_rate"] >= HIGH_MISSING_THRESHOLD
advanced_column_profile["is_moderate_missing"] = (
    (advanced_column_profile["missing_rate"] >= MODERATE_MISSING_THRESHOLD)
    & (advanced_column_profile["missing_rate"] < HIGH_MISSING_THRESHOLD)
)

advanced_column_profile.to_csv(
    OUTPUTS / "01_column_profile_advanced.csv",
    index=False
)

print("Saved: 01_column_profile_advanced.csv")

column_issue_rows = []

for _, row in advanced_column_profile.iterrows():
    if row["is_empty_column"]:
        column_issue_rows.append({
            "dataset": row["dataset"],
            "column": row["column"],
            "issue_type": "Empty column",
            "severity": "High",
            "metric": "missing_rate",
            "value": row["missing_rate"],
            "recommendation": "Drop this field before modeling."
        })
    elif row["is_high_missing"]:
        column_issue_rows.append({
            "dataset": row["dataset"],
            "column": row["column"],
            "issue_type": "High column missingness",
            "severity": "High",
            "metric": "missing_rate",
            "value": row["missing_rate"],
            "recommendation": "Review source capture or exclude/impute carefully."
        })
    elif row["is_moderate_missing"]:
        column_issue_rows.append({
            "dataset": row["dataset"],
            "column": row["column"],
            "issue_type": "Moderate column missingness",
            "severity": "Medium",
            "metric": "missing_rate",
            "value": row["missing_rate"],
            "recommendation": "Consider imputation or a missingness indicator."
        })

    if row["is_constant_or_single_value"]:
        column_issue_rows.append({
            "dataset": row["dataset"],
            "column": row["column"],
            "issue_type": "Constant or single-value column",
            "severity": "Low",
            "metric": "unique_values",
            "value": row["unique_values"],
            "recommendation": "Drop this field because it likely adds no predictive signal."
        })

column_quality_issues = pd.DataFrame(column_issue_rows)

display(column_quality_issues.head(100))

column_quality_issues.to_csv(
    OUTPUTS / "01_column_quality_issues.csv",
    index=False
)

print("Saved: 01_column_quality_issues.csv")


# %%
# 10. Numeric outlier profile

numeric_profile_rows = []

for name, df in datasets.items():
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        s = df[col].dropna()

        if len(s) == 0:
            continue

        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = ((s < lower_bound) | (s > upper_bound)).sum()
        zero_count = (s == 0).sum()
        negative_count = (s < 0).sum()

        numeric_profile_rows.append({
            "dataset": name,
            "column": col,
            "count": s.count(),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "p01": s.quantile(0.01),
            "p05": s.quantile(0.05),
            "p25": q1,
            "median": s.median(),
            "p75": q3,
            "p95": s.quantile(0.95),
            "p99": s.quantile(0.99),
            "max": s.max(),
            "iqr": iqr,
            "lower_outlier_bound": lower_bound,
            "upper_outlier_bound": upper_bound,
            "outlier_count": outlier_count,
            "outlier_rate": outlier_count / len(s),
            "zero_count": zero_count,
            "zero_rate": zero_count / len(s),
            "negative_count": negative_count,
            "negative_rate": negative_count / len(s)
        })

numeric_profile_advanced = pd.DataFrame(numeric_profile_rows)

display(numeric_profile_advanced.head(100))

numeric_profile_advanced.to_csv(
    OUTPUTS / "01_numeric_profile_advanced.csv",
    index=False
)

print("Saved: 01_numeric_profile_advanced.csv")


# %%
# 11. Categorical cardinality profile

categorical_rows = []

for name, df in datasets.items():
    categorical_cols = [
        col for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    for col in categorical_cols:
        s = df[col].dropna().astype(str)

        if len(s) == 0:
            continue

        value_counts = s.value_counts(dropna=True)
        top_value = value_counts.index[0]
        top_count = value_counts.iloc[0]
        unique_values = s.nunique()

        if unique_values > HIGH_CARDINALITY_THRESHOLD:
            cardinality_level = "High cardinality"
        elif unique_values <= 10:
            cardinality_level = "Low cardinality"
        else:
            cardinality_level = "Medium cardinality"

        categorical_rows.append({
            "dataset": name,
            "column": col,
            "count": len(s),
            "unique_values": unique_values,
            "cardinality_level": cardinality_level,
            "top_value": top_value,
            "top_value_count": top_count,
            "top_value_rate": top_count / len(s),
            "sample_values": " | ".join(s.head(5).tolist())
        })

categorical_profile = pd.DataFrame(categorical_rows)

display(categorical_profile.head(100))

categorical_profile.to_csv(
    OUTPUTS / "01_categorical_profile_advanced.csv",
    index=False
)

print("Saved: 01_categorical_profile_advanced.csv")


# %%
# 12. Date field profile

date_rows = []

for name, df in datasets.items():
    for col in df.columns:
        col_lower = col.lower()

        if not any(word in col_lower for word in ["date", "time", "start", "stop", "birth"]):
            continue

        parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
        now_utc = pd.Timestamp.now(tz="UTC")

        date_rows.append({
            "dataset": name,
            "column": col,
            "original_dtype": str(df[col].dtype),
            "parsed_non_null_count": parsed.notna().sum(),
            "parsed_rate": parsed.notna().mean(),
            "min_date": parsed.min(),
            "max_date": parsed.max(),
            "future_dates_count": (parsed > now_utc).sum(),
            "sample_values": " | ".join(df[col].dropna().astype(str).head(5).tolist())
        })

date_profile = pd.DataFrame(date_rows)

display(date_profile.head(100))

date_profile.to_csv(
    OUTPUTS / "01_date_profile_advanced.csv",
    index=False
)

print("Saved: 01_date_profile_advanced.csv")


# %%
# 13. Healthcare modeling readiness summary

readiness_rows = []

for name, df in datasets.items():
    columns_lower = [col.lower() for col in df.columns]

    has_patient_id = any("patient" in col for col in columns_lower)
    has_cost_field = any(
        "cost" in col
        or "expense" in col
        or "claim" in col
        or "paid" in col
        or "charge" in col
        for col in columns_lower
    )
    has_date_field = any(
        "date" in col
        or "time" in col
        or "start" in col
        or "stop" in col
        for col in columns_lower
    )
    has_demographic_field = any(
        col in columns_lower
        for col in ["gender", "race", "ethnicity", "income", "marital", "age"]
    )

    readiness_score = 0
    readiness_score += 25 if has_patient_id else 0
    readiness_score += 25 if has_cost_field else 0
    readiness_score += 20 if has_date_field else 0
    readiness_score += 15 if has_demographic_field else 0
    readiness_score += 15 if len(df) > 0 else 0

    readiness_rows.append({
        "dataset": name,
        "has_patient_identifier": has_patient_id,
        "has_cost_or_claim_field": has_cost_field,
        "has_date_or_time_field": has_date_field,
        "has_demographic_field": has_demographic_field,
        "rows": len(df),
        "columns": df.shape[1],
        "healthcare_modeling_readiness_score": readiness_score,
        "readiness_grade": quality_grade(readiness_score)
    })

healthcare_modeling_readiness = pd.DataFrame(readiness_rows)

display(healthcare_modeling_readiness)

healthcare_modeling_readiness.to_csv(
    OUTPUTS / "01_healthcare_modeling_readiness.csv",
    index=False
)

print("Saved: 01_healthcare_modeling_readiness.csv")


# %%
# 14. Tableau-ready quality dashboard

tableau_quality_dashboard = data_quality_scorecard.copy()

if len(column_quality_issues) > 0:
    issue_counts = (
        column_quality_issues.groupby(["dataset", "severity"])
        .size()
        .reset_index(name="issue_count")
        .pivot(index="dataset", columns="severity", values="issue_count")
        .fillna(0)
        .reset_index()
    )

    for severity in ["High", "Medium", "Low"]:
        if severity not in issue_counts.columns:
            issue_counts[severity] = 0

    issue_counts = issue_counts.rename(columns={
        "High": "high_severity_column_issues",
        "Medium": "medium_severity_column_issues",
        "Low": "low_severity_column_issues"
    })

    tableau_quality_dashboard = tableau_quality_dashboard.merge(
        issue_counts,
        on="dataset",
        how="left"
    )
else:
    tableau_quality_dashboard["high_severity_column_issues"] = 0
    tableau_quality_dashboard["medium_severity_column_issues"] = 0
    tableau_quality_dashboard["low_severity_column_issues"] = 0

for col in [
    "high_severity_column_issues",
    "medium_severity_column_issues",
    "low_severity_column_issues"
]:
    if col not in tableau_quality_dashboard.columns:
        tableau_quality_dashboard[col] = 0

    tableau_quality_dashboard[col] = tableau_quality_dashboard[col].fillna(0).astype(int)

tableau_quality_dashboard["dashboard_status"] = np.select(
    [
        tableau_quality_dashboard["high_severity_column_issues"] > 0,
        tableau_quality_dashboard["medium_severity_column_issues"] > 0,
        tableau_quality_dashboard["data_quality_score"] >= 90
    ],
    [
        "Needs urgent review",
        "Review recommended",
        "Ready for modeling"
    ],
    default="Usable with caution"
)

display(tableau_quality_dashboard)

tableau_quality_dashboard.to_csv(
    OUTPUTS / "01_tableau_data_quality_dashboard.csv",
    index=False
)

print("Saved: 01_tableau_data_quality_dashboard.csv")


# %%
# 15. Audit README

audit_readme_lines = [
    "# Notebook 01 Data Quality and Governance Audit",
    "",
    f"Generated: {datetime.now()}",
    "",
    "This audit checks source inventory, missingness, duplicates, column quality, numeric outliers, categorical cardinality, date fields, healthcare modeling readiness, and Tableau-ready governance outputs.",
    "",
    "Main outputs:",
    "1. 01_project_file_inventory.csv",
    "2. 01_data_quality_summary.csv",
    "3. 01_data_quality_scorecard.csv",
    "4. 01_data_quality_issues.csv",
    "5. 01_column_profile.csv",
    "6. 01_column_profile_advanced.csv",
    "7. 01_column_quality_issues.csv",
    "8. 01_numeric_summary.csv",
    "9. 01_numeric_profile_advanced.csv",
    "10. 01_categorical_profile_advanced.csv",
    "11. 01_date_profile_advanced.csv",
    "12. 01_healthcare_modeling_readiness.csv",
    "13. 01_tableau_data_quality_dashboard.csv",
    "14. 01_executive_data_audit_summary.csv",
    "",
    "Portfolio framing: This notebook demonstrates data quality engineering, healthcare analytics governance, auditability, and modeling readiness before predictive modeling."
]

readme_path = OUTPUTS / "01_DATA_AUDIT_README.md"
readme_path.write_text("\n".join(audit_readme_lines), encoding="utf-8")

print("Saved: 01_DATA_AUDIT_README.md")
print("\nAdvanced Notebook 01 upgrade complete.")
# END RECRUITER LEVEL NOTEBOOK 01 UPGRADE


# %%
# Final advanced analytics File 00 upgrades:
# dataset contracts, data dictionary, grain validation, leakage screen, executive memo

print("\nStarting final advanced analytics File 00 audit upgrades...")

import pandas as pd
import numpy as np
from datetime import datetime

try:
    OUTPUTS
except NameError:
    OUTPUTS = PROJECT_ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 00.1 Dataset contract tests
# ------------------------------------------------------------

expected_contracts = {
    "patients": {
        "required_columns_any_case": [
            "Id", "BIRTHDATE", "GENDER", "RACE", "ETHNICITY",
            "HEALTHCARE_EXPENSES", "HEALTHCARE_COVERAGE", "INCOME"
        ],
        "business_purpose": "Patient demographics and baseline cost/covariate foundation."
    },
    "encounters": {
        "required_columns_any_case": [
            "Id", "PATIENT", "START", "STOP", "ENCOUNTERCLASS"
        ],
        "business_purpose": "Utilization and encounter history for risk modeling."
    },
    "conditions": {
        "required_columns_any_case": [
            "PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START"
        ],
        "business_purpose": "Clinical condition burden and chronic disease flags."
    },
    "medications": {
        "required_columns_any_case": [
            "PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START"
        ],
        "business_purpose": "Medication burden and clinical complexity."
    },
    "procedures": {
        "required_columns_any_case": [
            "PATIENT", "ENCOUNTER", "CODE", "DESCRIPTION", "START"
        ],
        "business_purpose": "Procedure history and cost/procedure utilization."
    },
    "claims": {
        "required_columns_any_case": [
            "PATIENTID", "SERVICEDATE"
        ],
        "business_purpose": "Claims/cost signal for financial risk analysis."
    },
    "claims_transactions": {
        "required_columns_any_case": [
            "PATIENTID", "CLAIMID"
        ],
        "business_purpose": "Claim transaction detail for payment and cost analysis."
    },
    "patient_model_table": {
        "required_columns_any_case": [
            "PATIENT", "future_12mo_cost", "high_cost_next_12mo"
        ],
        "business_purpose": "Final patient-level modeling table."
    }
}

contract_rows = []

available_dataset_names = set(datasets.keys())

for dataset_name, contract in expected_contracts.items():
    dataset_exists = dataset_name in available_dataset_names

    if dataset_exists:
        df = datasets[dataset_name]
        actual_cols = list(df.columns)
        actual_cols_lower = {c.lower(): c for c in actual_cols}
        rows = len(df)
    else:
        actual_cols = []
        actual_cols_lower = {}
        rows = 0

    missing_cols = []

    for required_col in contract["required_columns_any_case"]:
        if required_col.lower() not in actual_cols_lower:
            missing_cols.append(required_col)

    if not dataset_exists:
        status = "FAIL - Dataset missing"
    elif rows == 0:
        status = "FAIL - Dataset empty"
    elif len(missing_cols) > 0:
        status = "REVIEW - Required columns missing"
    else:
        status = "PASS"

    contract_rows.append({
        "dataset": dataset_name,
        "dataset_exists": dataset_exists,
        "rows": rows,
        "required_columns_checked": ", ".join(contract["required_columns_any_case"]),
        "missing_required_columns": ", ".join(missing_cols),
        "contract_status": status,
        "business_purpose": contract["business_purpose"]
    })

dataset_contract_tests = pd.DataFrame(contract_rows)

dataset_contract_tests.to_csv(
    OUTPUTS / "00_dataset_contract_tests.csv",
    index=False
)

print("Saved: 00_dataset_contract_tests.csv")


# ------------------------------------------------------------
# 00.2 Portfolio data dictionary
# ------------------------------------------------------------

def classify_column_role(column_name):
    col = str(column_name).lower()

    if col in ["patient", "patientid"] or "patient" in col:
        return "patient_identifier"
    if col in ["encounter", "encounterid"] or "encounter" in col:
        return "encounter_identifier"
    if col == "id" or col.endswith("id") or col.endswith("_id"):
        return "administrative_identifier"
    if any(word in col for word in ["date", "time", "start", "stop", "birth", "death"]):
        return "date_time"
    if any(word in col for word in ["cost", "expense", "coverage", "paid", "payment", "charge", "claim"]):
        return "financial_or_claims"
    if col in ["gender", "race", "ethnicity", "income", "marital", "age"]:
        return "demographic"
    if any(word in col for word in ["condition", "diagnosis", "disease", "asthma", "diabetes", "copd", "hypertension", "depression", "obesity"]):
        return "clinical_condition"
    if any(word in col for word in ["medication", "drug", "procedure", "encounters", "burden"]):
        return "utilization_or_clinical_feature"
    if any(word in col for word in ["target", "future", "next", "predicted", "risk_score", "high_cost_next"]):
        return "target_or_prediction_related"
    return "general_feature_or_attribute"


def assess_leakage_risk(column_name):
    col = str(column_name).lower()

    high_terms = [
        "future", "next_12mo", "high_cost_next", "target",
        "predicted", "prediction", "risk_score", "risk_decile"
    ]

    medium_terms = [
        "deathdate", "stop", "end_date", "lastbilled",
        "outcome", "final", "post"
    ]

    if any(term in col for term in high_terms):
        return "High"
    if any(term in col for term in medium_terms):
        return "Medium"
    return "Low"


dictionary_rows = []

for dataset_name, df in datasets.items():
    for col in df.columns:
        s = df[col]

        dictionary_rows.append({
            "dataset": dataset_name,
            "column": col,
            "dtype": str(s.dtype),
            "column_role": classify_column_role(col),
            "missing_count": int(s.isna().sum()),
            "missing_rate": float(s.isna().mean()),
            "unique_values": int(s.nunique(dropna=True)),
            "sample_values": " | ".join(s.dropna().astype(str).head(5).tolist()),
            "leakage_risk_level": assess_leakage_risk(col),
            "recommended_modeling_use": (
                "Exclude from model features"
                if assess_leakage_risk(col) == "High"
                else "Review before modeling"
                if assess_leakage_risk(col) == "Medium"
                else "Candidate feature or metadata"
            )
        })

data_dictionary = pd.DataFrame(dictionary_rows)

data_dictionary.to_csv(
    OUTPUTS / "00_data_dictionary.csv",
    index=False
)

print("Saved: 00_data_dictionary.csv")


# ------------------------------------------------------------
# 00.3 Patient grain validation
# ------------------------------------------------------------

def find_col_by_candidates(df, candidates):
    lower_map = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


grain_rows = []

for dataset_name, df in datasets.items():
    patient_col = find_col_by_candidates(df, ["PATIENT", "PATIENTID", "patient"])
    encounter_col = find_col_by_candidates(df, ["ENCOUNTER", "ENCOUNTERID", "encounter"])
    claim_col = find_col_by_candidates(df, ["CLAIMID", "CLAIM_ID", "claimid"])
    id_col = find_col_by_candidates(df, ["Id", "ID", "id"])

    rows = len(df)
    unique_patients = df[patient_col].nunique(dropna=True) if patient_col else np.nan
    unique_encounters = df[encounter_col].nunique(dropna=True) if encounter_col else np.nan
    unique_claims = df[claim_col].nunique(dropna=True) if claim_col else np.nan
    unique_ids = df[id_col].nunique(dropna=True) if id_col else np.nan

    if patient_col is None:
        inferred_grain = "reference_or_non_patient_table"
    elif rows == unique_patients:
        inferred_grain = "patient_level"
    elif encounter_col is not None and rows == unique_encounters:
        inferred_grain = "encounter_level"
    elif claim_col is not None and rows == unique_claims:
        inferred_grain = "claim_level"
    else:
        inferred_grain = "event_or_transaction_level"

    grain_rows.append({
        "dataset": dataset_name,
        "rows": rows,
        "patient_column": patient_col if patient_col else "",
        "unique_patients": unique_patients,
        "rows_per_patient_avg": rows / unique_patients if patient_col and unique_patients > 0 else np.nan,
        "encounter_column": encounter_col if encounter_col else "",
        "unique_encounters": unique_encounters,
        "claim_column": claim_col if claim_col else "",
        "unique_claims": unique_claims,
        "id_column": id_col if id_col else "",
        "unique_ids": unique_ids,
        "inferred_data_grain": inferred_grain
    })

patient_grain_validation = pd.DataFrame(grain_rows)

patient_grain_validation.to_csv(
    OUTPUTS / "00_patient_grain_validation.csv",
    index=False
)

print("Saved: 00_patient_grain_validation.csv")


# ------------------------------------------------------------
# 00.4 Model leakage risk report
# ------------------------------------------------------------

leakage_rows = []

for _, row in data_dictionary.iterrows():
    risk_level = row["leakage_risk_level"]

    if risk_level in ["High", "Medium"]:
        if risk_level == "High":
            recommendation = "Exclude from model features unless intentionally used as target/output."
        else:
            recommendation = "Review timing carefully before modeling to avoid look-ahead bias."

        leakage_rows.append({
            "dataset": row["dataset"],
            "column": row["column"],
            "column_role": row["column_role"],
            "leakage_risk_level": risk_level,
            "recommended_action": recommendation,
            "reason": "Column name suggests future, outcome, post-period, prediction, or end-state information."
        })

model_leakage_risk_report = pd.DataFrame(leakage_rows)

model_leakage_risk_report.to_csv(
    OUTPUTS / "00_model_leakage_risk_report.csv",
    index=False
)

print("Saved: 00_model_leakage_risk_report.csv")


# ------------------------------------------------------------
# 00.5 Executive data quality memo
# ------------------------------------------------------------

total_datasets = len(datasets)
total_rows = sum(len(df) for df in datasets.values())
contract_pass = int((dataset_contract_tests["contract_status"] == "PASS").sum())
contract_review = int((dataset_contract_tests["contract_status"] != "PASS").sum())
high_leakage_cols = int((model_leakage_risk_report["leakage_risk_level"] == "High").sum()) if len(model_leakage_risk_report) > 0 else 0
medium_leakage_cols = int((model_leakage_risk_report["leakage_risk_level"] == "Medium").sum()) if len(model_leakage_risk_report) > 0 else 0

memo_lines = [
    "# File 00 Executive Data Quality Memo",
    "",
    f"Generated: {datetime.now()}",
    "",
    "## Purpose",
    "This file audits the raw and processed healthcare data before modeling. The goal is to prove that the project does not jump directly into machine learning without checking completeness, grain, required fields, and leakage risk.",
    "",
    "## Audit Scope",
    f"- Datasets loaded: {total_datasets}",
    f"- Total rows across loaded datasets: {total_rows:,}",
    f"- Dataset contract tests passed: {contract_pass}",
    f"- Dataset contract tests needing review: {contract_review}",
    f"- High leakage-risk columns flagged: {high_leakage_cols}",
    f"- Medium leakage-risk columns flagged: {medium_leakage_cols}",
    "",
    "## Why This Matters",
    "In healthcare analytics, model quality depends on whether the data is complete, correctly joined, defined at the right patient grain, and free from future information that would not be available at prediction time.",
    "",
    "## New File 00 Outputs",
    "- `00_dataset_contract_tests.csv`",
    "- `00_data_dictionary.csv`",
    "- `00_patient_grain_validation.csv`",
    "- `00_model_leakage_risk_report.csv`",
    "- `00_DATA_QUALITY_EXECUTIVE_MEMO.md`",
    "",
    "## Project Framing",
    "This audit documents data quality, governance checks, and modeling readiness for a healthcare decision-support workflow."
]

memo_path = OUTPUTS / "00_DATA_QUALITY_EXECUTIVE_MEMO.md"
memo_path.write_text("\n".join(memo_lines), encoding="utf-8")

print("Saved: 00_DATA_QUALITY_EXECUTIVE_MEMO.md")

print("Final advanced analytics File 00 audit upgrades complete.")
# END FILE 00 UPGRADE
