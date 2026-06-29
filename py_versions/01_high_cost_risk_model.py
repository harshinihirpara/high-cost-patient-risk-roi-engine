try:
    display
except NameError:
    def display(obj):
        print(obj)

# %% [markdown]
# # Notebook 02: High-Cost Patient Risk Model
#
# This script builds a high-cost patient prediction model, evaluates model
# performance, scores every patient, assigns risk deciles, and creates
# outputs for ROI and Tableau analysis.

# %%
import pandas as pd
import numpy as np
from pathlib import Path
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    confusion_matrix
)

def find_project_root():
    current = Path.cwd()
    if current.name.lower() in ["notebooks", "py_versions"]:
        return current.parent
    return current

PROJECT_ROOT = find_project_root()
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
MODELS = PROJECT_ROOT / "models"

OUTPUTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Processed folder:", PROCESSED)
print("Outputs folder:", OUTPUTS)

# %%
# 1. Load patient modeling table

model_table_path = PROCESSED / "patient_model_table.parquet"

if not model_table_path.exists():
    raise FileNotFoundError(
        "Missing data/processed/patient_model_table.parquet. "
        "Run your data preparation notebook before this script."
    )

model_df = pd.read_parquet(model_table_path)

print("Model table shape:", model_df.shape)
display(model_df.head())

# %%
# 2. Create or validate target variable

if "high_cost_next_12mo" not in model_df.columns:
    if "future_12mo_cost" not in model_df.columns:
        raise ValueError(
            "Need either high_cost_next_12mo or future_12mo_cost to create the target."
        )

    cutoff = model_df["future_12mo_cost"].quantile(0.80)

    model_df["high_cost_next_12mo"] = (
        model_df["future_12mo_cost"] >= cutoff
    ).astype(int)

    print(f"Created high_cost_next_12mo using top 20% future cost cutoff: {cutoff:,.2f}")
else:
    print("Using existing high_cost_next_12mo target.")

target = "high_cost_next_12mo"

target_summary = model_df[target].value_counts(dropna=False).reset_index()
target_summary.columns = [target, "patients"]
target_summary["rate"] = target_summary["patients"] / len(model_df)

display(target_summary)

target_summary.to_csv(
    OUTPUTS / "02_target_distribution.csv",
    index=False
)

# %%
# 3. Select features while avoiding leakage

id_cols = [
    "PATIENT",
    "patient",
    "Id",
    "ID"
]

leakage_cols = [
    target,
    "future_12mo_cost",
    "future_cost",
    "expected_net_value_proxy",
    "care_management_candidate",
    "risk_decile",
    "predicted_high_cost_risk",
    "predicted_high_cost_top_decile",
    "false_positive",
    "false_negative"
]

drop_cols = [
    col for col in id_cols + leakage_cols
    if col in model_df.columns
]

feature_cols = [
    col for col in model_df.columns
    if col not in drop_cols
]

if not feature_cols:
    raise ValueError("No usable feature columns found after removing ID and leakage columns.")

X = model_df[feature_cols].copy()
y = model_df[target].astype(int)

numeric_features = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

print("Feature columns:", len(feature_cols))
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

feature_metadata = pd.DataFrame({
    "feature": feature_cols,
    "feature_type": [
        "numeric" if col in numeric_features else "categorical"
        for col in feature_cols
    ]
})

feature_metadata.to_csv(
    OUTPUTS / "02_feature_metadata.csv",
    index=False
)

display(feature_metadata.head(50))

# %%
# 4. Train-test split

if y.nunique() < 2:
    raise ValueError("Target has only one class. Cannot train classification model.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# %%
# 5. Preprocessing and model candidates

try:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", encoder)
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ],
    remainder="drop"
)

model_candidates = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

# %%
# 6. Train and evaluate candidate models

performance_rows = []
trained_models = {}

for model_name, estimator in model_candidates.items():
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])

    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred_top_decile = (
        y_prob >= np.quantile(y_prob, 0.90)
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_top_decile).ravel()

    performance_rows.append({
        "model_name": model_name,
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "brier_score": brier_score_loss(y_test, y_prob),
        "top_decile_precision": precision_score(y_test, y_pred_top_decile, zero_division=0),
        "top_decile_recall": recall_score(y_test, y_pred_top_decile, zero_division=0),
        "top_decile_f1": f1_score(y_test, y_pred_top_decile, zero_division=0),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn
    })

    trained_models[model_name] = pipe

model_performance = pd.DataFrame(performance_rows).sort_values(
    ["pr_auc", "roc_auc"],
    ascending=False
)

display(model_performance)

model_performance.to_csv(
    OUTPUTS / "02_model_performance_comparison.csv",
    index=False
)

best_model_name = model_performance.iloc[0]["model_name"]
best_model = trained_models[best_model_name]

print("Best model:", best_model_name)

# %%
# 7. Score all patients

scored_patients = model_df.copy()

scored_patients["predicted_high_cost_risk"] = best_model.predict_proba(X)[:, 1]

scored_patients["risk_decile"] = pd.qcut(
    scored_patients["predicted_high_cost_risk"].rank(method="first"),
    q=10,
    labels=False
) + 1

scored_patients["care_management_candidate"] = (
    scored_patients["risk_decile"] == 10
).astype(int)

if "future_12mo_cost" in scored_patients.columns:
    avg_future_cost = scored_patients["future_12mo_cost"].mean()
else:
    avg_future_cost = 0

scored_patients["expected_net_value_proxy"] = (
    scored_patients["predicted_high_cost_risk"] * avg_future_cost
)

patient_id_col = "PATIENT" if "PATIENT" in scored_patients.columns else None

output_cols = []

if patient_id_col:
    output_cols.append(patient_id_col)

priority_cols = [
    "predicted_high_cost_risk",
    "risk_decile",
    "care_management_candidate",
    "high_cost_next_12mo",
    "future_12mo_cost",
    "expected_net_value_proxy"
]

output_cols.extend([col for col in priority_cols if col in scored_patients.columns])

for col in scored_patients.columns:
    if col not in output_cols:
        output_cols.append(col)

scored_patients = scored_patients[output_cols]

display(scored_patients.head())

scored_patients.to_csv(
    OUTPUTS / "scored_patients.csv",
    index=False
)

print("Saved: scored_patients.csv")

# %%
# 8. Risk decile summary

risk_decile_summary = (
    scored_patients.groupby("risk_decile")
    .agg(
        patients=(patient_id_col if patient_id_col else "risk_decile", "count"),
        avg_predicted_risk=("predicted_high_cost_risk", "mean"),
        actual_high_cost_rate=("high_cost_next_12mo", "mean"),
        selected_rate=("care_management_candidate", "mean"),
        avg_expected_net_value_proxy=("expected_net_value_proxy", "mean")
    )
    .reset_index()
    .sort_values("risk_decile")
)

if "future_12mo_cost" in scored_patients.columns:
    cost_summary = (
        scored_patients.groupby("risk_decile")
        .agg(avg_future_12mo_cost=("future_12mo_cost", "mean"))
        .reset_index()
    )
    risk_decile_summary = risk_decile_summary.merge(cost_summary, on="risk_decile", how="left")

population_rate = scored_patients["high_cost_next_12mo"].mean()

risk_decile_summary["lift_vs_population"] = (
    risk_decile_summary["actual_high_cost_rate"] / population_rate
)

display(risk_decile_summary)

risk_decile_summary.to_csv(
    OUTPUTS / "02_risk_decile_summary.csv",
    index=False
)

# %%
# 9. Feature importance

feature_importance = None

try:
    fitted_preprocessor = best_model.named_steps["preprocessor"]
    fitted_model = best_model.named_steps["model"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    if hasattr(fitted_model, "feature_importances_"):
        importances = fitted_model.feature_importances_
    elif hasattr(fitted_model, "coef_"):
        importances = np.abs(fitted_model.coef_[0])
    else:
        importances = None

    if importances is not None:
        feature_importance = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)

        display(feature_importance.head(30))

        feature_importance.to_csv(
            OUTPUTS / "01_feature_importance.csv",
            index=False
        )

        print("Saved: 01_feature_importance.csv")

except Exception as e:
    print("Feature importance could not be extracted:", e)

# %%
# 10. Save model artifact

with open(MODELS / "high_cost_risk_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Saved model: models/high_cost_risk_model.pkl")
print("File 01 high-cost risk model complete.")


# %%
# advanced analytics model governance, threshold strategy, and portfolio outputs

print("\nStarting advanced analytics File 01 governance outputs...")

from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

try:
    OUTPUTS
except NameError:
    OUTPUTS = PROJECT_ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

# Load scored patients from memory if available, otherwise from disk
try:
    msba_scored = scored_patients.copy()
except NameError:
    scored_path = OUTPUTS / "scored_patients.csv"
    if scored_path.exists():
        msba_scored = pd.read_csv(scored_path)
    else:
        raise FileNotFoundError("Could not find scored_patients.csv. Run the model section first.")

# Identify score and target columns safely
possible_score_cols = [
    "predicted_high_cost_risk",
    "high_cost_risk_score",
    "risk_score",
    "predicted_probability"
]

score_col = None
for col in possible_score_cols:
    if col in msba_scored.columns:
        score_col = col
        break

if score_col is None:
    raise ValueError("Could not find a predicted risk/probability column in scored_patients.")

target_col = "high_cost_next_12mo" if "high_cost_next_12mo" in msba_scored.columns else None

# Ensure risk decile exists
if "risk_decile" not in msba_scored.columns:
    msba_scored["risk_decile"] = pd.qcut(
        msba_scored[score_col].rank(method="first"),
        q=10,
        labels=False
    ) + 1

# 1. Clean 01-prefixed feature importance file
old_feature_path = OUTPUTS / "01_feature_importance.csv"
new_feature_path = OUTPUTS / "01_feature_importance.csv"

if old_feature_path.exists():
    feature_importance_msba = pd.read_csv(old_feature_path)
    feature_importance_msba.to_csv(new_feature_path, index=False)
    print("Saved: 01_feature_importance.csv")

# 2. Prediction distribution
prediction_distribution = pd.DataFrame([{
    "patients_scored": len(msba_scored),
    "score_column": score_col,
    "target_column": target_col if target_col else "Not available",
    "min_predicted_risk": msba_scored[score_col].min(),
    "p10_predicted_risk": msba_scored[score_col].quantile(0.10),
    "p25_predicted_risk": msba_scored[score_col].quantile(0.25),
    "median_predicted_risk": msba_scored[score_col].median(),
    "p75_predicted_risk": msba_scored[score_col].quantile(0.75),
    "p90_predicted_risk": msba_scored[score_col].quantile(0.90),
    "max_predicted_risk": msba_scored[score_col].max(),
    "average_predicted_risk": msba_scored[score_col].mean()
}])

prediction_distribution.to_csv(
    OUTPUTS / "01_prediction_distribution_summary.csv",
    index=False
)

print("Saved: 01_prediction_distribution_summary.csv")

# 3. Threshold strategy table
threshold_rows = []

for threshold in np.round(np.arange(0.05, 0.96, 0.05), 2):
    predicted_positive = msba_scored[score_col] >= threshold
    selected_count = int(predicted_positive.sum())
    selected_rate = selected_count / len(msba_scored) if len(msba_scored) > 0 else np.nan

    row = {
        "threshold": threshold,
        "selected_patients": selected_count,
        "selected_rate": selected_rate,
        "not_selected_patients": int((~predicted_positive).sum())
    }

    if target_col is not None:
        actual_positive = msba_scored[target_col] == 1

        tp = int((predicted_positive & actual_positive).sum())
        fp = int((predicted_positive & ~actual_positive).sum())
        tn = int((~predicted_positive & ~actual_positive).sum())
        fn = int((~predicted_positive & actual_positive).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision == precision and recall == recall and (precision + recall) > 0
            else np.nan
        )

        row.update({
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1_score": f1,
            "captured_high_cost_patients": tp,
            "missed_high_cost_patients": fn
        })

    threshold_rows.append(row)

threshold_strategy = pd.DataFrame(threshold_rows)

threshold_strategy.to_csv(
    OUTPUTS / "01_threshold_strategy_table.csv",
    index=False
)

print("Saved: 01_threshold_strategy_table.csv")

# 4. Decile lift and cumulative capture table
agg_dict = {
    "patients": ("PATIENT", "count") if "PATIENT" in msba_scored.columns else (score_col, "count"),
    "avg_predicted_risk": (score_col, "mean"),
    "min_predicted_risk": (score_col, "min"),
    "max_predicted_risk": (score_col, "max")
}

if target_col is not None:
    agg_dict["actual_high_cost_rate"] = (target_col, "mean")
    agg_dict["actual_high_cost_patients"] = (target_col, "sum")

if "future_12mo_cost" in msba_scored.columns:
    agg_dict["avg_future_12mo_cost"] = ("future_12mo_cost", "mean")

if "expected_avoided_cost_proxy" in msba_scored.columns:
    agg_dict["avg_expected_avoided_cost_proxy"] = ("expected_avoided_cost_proxy", "mean")

decile_lift = (
    msba_scored
    .groupby("risk_decile")
    .agg(**agg_dict)
    .reset_index()
    .sort_values("risk_decile", ascending=False)
)

if target_col is not None:
    population_rate = msba_scored[target_col].mean()
    total_positive = msba_scored[target_col].sum()

    decile_lift["lift_vs_population"] = (
        decile_lift["actual_high_cost_rate"] / population_rate
        if population_rate > 0 else np.nan
    )

    decile_lift["cumulative_high_cost_patients_captured"] = decile_lift["actual_high_cost_patients"].cumsum()
    decile_lift["cumulative_capture_rate"] = (
        decile_lift["cumulative_high_cost_patients_captured"] / total_positive
        if total_positive > 0 else np.nan
    )

decile_lift.to_csv(
    OUTPUTS / "01_decile_lift_and_capture_table.csv",
    index=False
)

print("Saved: 01_decile_lift_and_capture_table.csv")

# 5. Business action table for care management
business_action = msba_scored.copy()

business_action["risk_action_tier"] = np.select(
    [
        business_action["risk_decile"] >= 10,
        business_action["risk_decile"] >= 8,
        business_action["risk_decile"] >= 6
    ],
    [
        "Tier 1: Highest priority outreach",
        "Tier 2: Monitor and consider outreach",
        "Tier 3: Preventive monitoring"
    ],
    default="Tier 4: Standard monitoring"
)

business_action_cols = []

for col in [
    "PATIENT",
    score_col,
    "risk_decile",
    "risk_action_tier",
    target_col,
    "future_12mo_cost",
    "expected_avoided_cost_proxy",
    "age",
    "GENDER",
    "RACE",
    "ETHNICITY",
    "prior_total_cost",
    "chronic_condition_burden"
]:
    if col is not None and col in business_action.columns:
        business_action_cols.append(col)

business_action[business_action_cols].to_csv(
    OUTPUTS / "01_care_management_action_table.csv",
    index=False
)

print("Saved: 01_care_management_action_table.csv")

# 6. Model validation checklist
validation_rows = [
    {
        "area": "Data quality foundation",
        "status": "Complete",
        "evidence": "File 00 creates data quality scorecards, column issue logs, readiness scoring, and Tableau-ready audit output."
    },
    {
        "area": "Target definition",
        "status": "Complete" if target_col is not None else "Needs review",
        "evidence": target_col if target_col is not None else "Target column was not found in scored patient table."
    },
    {
        "area": "Model comparison",
        "status": "Complete",
        "evidence": "File 01 compares candidate models and selects a best model."
    },
    {
        "area": "Decision threshold strategy",
        "status": "Complete",
        "evidence": "01_threshold_strategy_table.csv evaluates multiple outreach thresholds."
    },
    {
        "area": "Business prioritization",
        "status": "Complete",
        "evidence": "01_decile_lift_and_capture_table.csv and 01_care_management_action_table.csv translate predictions into action tiers."
    },
    {
        "area": "Interpretability",
        "status": "Complete" if new_feature_path.exists() else "Partial",
        "evidence": "01_feature_importance.csv" if new_feature_path.exists() else "Feature importance file was not found."
    },
    {
        "area": "Equity and governance",
        "status": "Planned in File 03",
        "evidence": "Fairness and group-level review should be handled in 03_equity_model_governance.py."
    },
    {
        "area": "Deployment readiness",
        "status": "Business-facing draft",
        "evidence": "Model artifact saved, scored patient table created, and governance outputs generated."
    }
]

model_validation_checklist = pd.DataFrame(validation_rows)

model_validation_checklist.to_csv(
    OUTPUTS / "01_model_validation_checklist.csv",
    index=False
)

print("Saved: 01_model_validation_checklist.csv")

# 7. Model card
top_decile_summary = decile_lift[decile_lift["risk_decile"] == decile_lift["risk_decile"].max()].copy()

model_card_lines = [
    "# File 01 Model Card: High-Cost Patient Risk Model",
    "",
    f"Generated: {datetime.now()}",
    "",
    "## Business Objective",
    "Predict which patients are most likely to become high-cost patients in the next 12 months so care management resources can be prioritized.",
    "",
    "## Model Output",
    f"Primary prediction column: `{score_col}`",
    "",
    "## Target",
    f"Target column: `{target_col if target_col else 'Not available'}`",
    "",
    "## Project Strength",
    "This file connects predictive modeling to business decision-making through risk deciles, threshold strategy, lift analysis, patient-level action tiers, and model governance outputs.",
    "",
    "## Key Outputs",
    "- `scored_patients.csv`",
    "- `01_feature_importance.csv`",
    "- `01_prediction_distribution_summary.csv`",
    "- `01_threshold_strategy_table.csv`",
    "- `01_decile_lift_and_capture_table.csv`",
    "- `01_care_management_action_table.csv`",
    "- `01_model_validation_checklist.csv`",
    "",
    "## Recommended Use",
    "Use the highest-risk deciles as the first review group for care management outreach. Thresholds should be selected based on available care management capacity, cost of outreach, and acceptable false-positive rate.",
    "",
    "## Governance Notes",
    "Predictions should not be used as the only basis for clinical decisions. The model should be reviewed for fairness, calibration, drift, and clinical reasonableness before production use.",
    "",
    "## Next Improvement",
    "Connect this model to File 03 equity governance and File 04 Tableau exports for executive-facing storytelling."
]

if len(top_decile_summary) > 0:
    model_card_lines.extend([
        "",
        "## Top Decile Snapshot",
        f"Patients in top decile: {int(top_decile_summary['patients'].iloc[0])}",
        f"Average predicted risk in top decile: {top_decile_summary['avg_predicted_risk'].iloc[0]:.4f}"
    ])

    if "actual_high_cost_rate" in top_decile_summary.columns:
        model_card_lines.append(
            f"Actual high-cost rate in top decile: {top_decile_summary['actual_high_cost_rate'].iloc[0]:.4f}"
        )

model_card_path = OUTPUTS / "01_MODEL_CARD.md"
model_card_path.write_text("\n".join(model_card_lines), encoding="utf-8")

print("Saved: 01_MODEL_CARD.md")

print("\nadvanced analytics File 01 governance outputs complete.")
# END FILE 01 GOVERNANCE UPGRADE


# %%
# Final advanced analytics File 01 upgrades:
# baseline comparison, calibration, confidence intervals, leakage sensitivity,
# patient risk drivers, executive model memo

print("\nStarting final advanced analytics File 01 validation upgrades...")

import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

try:
    OUTPUTS
except NameError:
    OUTPUTS = PROJECT_ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

scored_path = OUTPUTS / "scored_patients.csv"

if scored_path.exists():
    scored_for_validation = pd.read_csv(scored_path)
else:
    try:
        scored_for_validation = scored_patients.copy()
    except NameError:
        raise FileNotFoundError("Could not find scored_patients.csv or scored_patients in memory.")

target_col = "high_cost_next_12mo"
score_col = "predicted_high_cost_risk"

if target_col not in scored_for_validation.columns:
    raise ValueError("high_cost_next_12mo was not found in scored_patients.csv.")

if score_col not in scored_for_validation.columns:
    raise ValueError("predicted_high_cost_risk was not found in scored_patients.csv.")


# ------------------------------------------------------------
# 01.1 Baseline model comparison
# ------------------------------------------------------------

def top_decile_metrics(frame, score_column, target_column):
    temp = frame[[score_column, target_column]].dropna().copy()

    if len(temp) == 0:
        return {
            "patients_scored": 0,
            "top_decile_patients": 0,
            "top_decile_precision": np.nan,
            "top_decile_recall": np.nan,
            "capture_rate": np.nan,
            "lift_vs_population": np.nan
        }

    cutoff = temp[score_column].quantile(0.90)
    selected = temp[score_column] >= cutoff

    selected_count = int(selected.sum())
    positives = int(temp[target_column].sum())
    captured = int(temp.loc[selected, target_column].sum())

    precision = captured / selected_count if selected_count > 0 else np.nan
    recall = captured / positives if positives > 0 else np.nan
    population_rate = temp[target_column].mean()
    lift = precision / population_rate if population_rate > 0 else np.nan

    return {
        "patients_scored": len(temp),
        "top_decile_patients": selected_count,
        "top_decile_precision": precision,
        "top_decile_recall": recall,
        "capture_rate": recall,
        "lift_vs_population": lift
    }


baseline_rows = []

baseline_candidates = []

baseline_candidates.append({
    "approach": "Final model risk score",
    "score_column": score_col,
    "business_logic": "Select patients ranked highest by the trained ML model."
})

if "prior_total_cost" in scored_for_validation.columns:
    baseline_candidates.append({
        "approach": "Simple baseline: prior total cost",
        "score_column": "prior_total_cost",
        "business_logic": "Select patients with highest prior utilization cost."
    })

if "prior_procedure_cost" in scored_for_validation.columns:
    baseline_candidates.append({
        "approach": "Simple baseline: prior procedure cost",
        "score_column": "prior_procedure_cost",
        "business_logic": "Select patients with highest prior procedure cost."
    })

if "chronic_condition_burden" in scored_for_validation.columns:
    baseline_candidates.append({
        "approach": "Simple baseline: chronic condition burden",
        "score_column": "chronic_condition_burden",
        "business_logic": "Select patients with the highest chronic condition burden."
    })

random_validation = scored_for_validation.copy()
np.random.seed(42)
random_validation["random_score_baseline"] = np.random.random(len(random_validation))

baseline_candidates.append({
    "approach": "Naive baseline: random selection",
    "score_column": "random_score_baseline",
    "business_logic": "Randomly select patients without risk targeting."
})

for candidate in baseline_candidates:
    if candidate["score_column"] == "random_score_baseline":
        frame = random_validation
    else:
        frame = scored_for_validation

    metrics = top_decile_metrics(frame, candidate["score_column"], target_col)

    baseline_rows.append({
        "approach": candidate["approach"],
        "score_column": candidate["score_column"],
        "business_logic": candidate["business_logic"],
        **metrics
    })

baseline_comparison = pd.DataFrame(baseline_rows)

baseline_comparison.to_csv(
    OUTPUTS / "01_baseline_comparison.csv",
    index=False
)

print("Saved: 01_baseline_comparison.csv")


# ------------------------------------------------------------
# 01.2 Calibration table
# ------------------------------------------------------------

calibration_frame = scored_for_validation[[score_col, target_col]].dropna().copy()

calibration_frame["risk_bin"] = pd.qcut(
    calibration_frame[score_col].rank(method="first"),
    q=10,
    labels=False
) + 1

calibration_table = (
    calibration_frame
    .groupby("risk_bin")
    .agg(
        patients=(score_col, "count"),
        avg_predicted_risk=(score_col, "mean"),
        min_predicted_risk=(score_col, "min"),
        max_predicted_risk=(score_col, "max"),
        actual_high_cost_rate=(target_col, "mean"),
        actual_high_cost_patients=(target_col, "sum")
    )
    .reset_index()
)

calibration_table["absolute_calibration_error"] = (
    calibration_table["actual_high_cost_rate"] - calibration_table["avg_predicted_risk"]
).abs()

calibration_table.to_csv(
    OUTPUTS / "01_calibration_table.csv",
    index=False
)

print("Saved: 01_calibration_table.csv")


# ------------------------------------------------------------
# 01.3 Bootstrap confidence intervals for key model metrics
# ------------------------------------------------------------

metric_frame = scored_for_validation[[score_col, target_col]].dropna().copy()

rng = np.random.default_rng(42)
bootstrap_rows = []

n_bootstraps = 300

for i in range(n_bootstraps):
    sample_idx = rng.choice(metric_frame.index.to_numpy(), size=len(metric_frame), replace=True)
    sample = metric_frame.loc[sample_idx].copy()

    if sample[target_col].nunique() < 2:
        continue

    y_true = sample[target_col]
    y_score = sample[score_col]

    roc_auc = roc_auc_score(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)

    cutoff = y_score.quantile(0.90)
    selected = y_score >= cutoff

    selected_count = int(selected.sum())
    positives = int(y_true.sum())
    captured = int(y_true[selected].sum())

    top_decile_precision = captured / selected_count if selected_count > 0 else np.nan
    top_decile_recall = captured / positives if positives > 0 else np.nan

    bootstrap_rows.append({
        "bootstrap_iteration": i + 1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "top_decile_precision": top_decile_precision,
        "top_decile_recall": top_decile_recall
    })

bootstrap_metrics = pd.DataFrame(bootstrap_rows)

ci_rows = []

for metric in ["roc_auc", "pr_auc", "top_decile_precision", "top_decile_recall"]:
    ci_rows.append({
        "metric": metric,
        "mean": bootstrap_metrics[metric].mean(),
        "ci_lower_2_5": bootstrap_metrics[metric].quantile(0.025),
        "ci_upper_97_5": bootstrap_metrics[metric].quantile(0.975),
        "bootstrap_iterations_used": len(bootstrap_metrics)
    })

model_metric_confidence_intervals = pd.DataFrame(ci_rows)

model_metric_confidence_intervals.to_csv(
    OUTPUTS / "01_model_metric_confidence_intervals.csv",
    index=False
)

print("Saved: 01_model_metric_confidence_intervals.csv")


# ------------------------------------------------------------
# 01.4 Leakage sensitivity model scenarios
# ------------------------------------------------------------

processed_table_path = PROJECT_ROOT / "data" / "processed" / "patient_model_table.parquet"

if processed_table_path.exists():
    model_table_for_sensitivity = pd.read_parquet(processed_table_path)
else:
    model_table_for_sensitivity = scored_for_validation.copy()

if target_col not in model_table_for_sensitivity.columns:
    model_table_for_sensitivity[target_col] = scored_for_validation[target_col]

sensitivity_base = model_table_for_sensitivity.dropna(subset=[target_col]).copy()

def get_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def evaluate_scenario(scenario_name, excluded_keywords, included_keywords=None):
    exclude_always = [
        "patient", "future_12mo_cost", "high_cost_next_12mo",
        "predicted", "risk_decile", "expected_avoided", "selected"
    ]

    y = sensitivity_base[target_col].astype(int)

    candidate_features = []

    for col in sensitivity_base.columns:
        col_lower = col.lower()

        if col == target_col:
            continue

        if any(keyword in col_lower for keyword in exclude_always):
            continue

        if any(keyword in col_lower for keyword in excluded_keywords):
            continue

        if included_keywords is not None:
            if not any(keyword in col_lower for keyword in included_keywords):
                continue

        candidate_features.append(col)

    X = sensitivity_base[candidate_features].copy()

    if len(candidate_features) == 0:
        return {
            "scenario": scenario_name,
            "features_used": 0,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "top_decile_precision": np.nan,
            "top_decile_recall": np.nan,
            "notes": "No candidate features available after exclusions."
        }

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            ("categorical", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", get_ohe())
            ]), categorical_features)
        ],
        remainder="drop"
    )

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=10,
        random_state=42,
        class_weight="balanced_subsample"
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_score = pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_score)
    pr_auc = average_precision_score(y_test, y_score)

    cutoff = pd.Series(y_score).quantile(0.90)
    selected = y_score >= cutoff

    selected_count = int(selected.sum())
    positives = int(y_test.sum())
    captured = int(y_test[selected].sum())

    top_decile_precision = captured / selected_count if selected_count > 0 else np.nan
    top_decile_recall = captured / positives if positives > 0 else np.nan

    return {
        "scenario": scenario_name,
        "features_used": len(candidate_features),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "top_decile_precision": top_decile_precision,
        "top_decile_recall": top_decile_recall,
        "notes": "Sensitivity model trained on held-out split."
    }


sensitivity_results = pd.DataFrame([
    evaluate_scenario(
        "Approved feature set excluding explicit future/prediction fields",
        excluded_keywords=[]
    ),
    evaluate_scenario(
        "No direct cost, coverage, payer, claim, or charge features",
        excluded_keywords=["cost", "expense", "coverage", "payer", "claim", "charge", "paid", "payment"]
    ),
    evaluate_scenario(
        "Clinical utilization and demographic features only",
        excluded_keywords=[],
        included_keywords=[
            "age", "gender", "race", "ethnicity", "marital",
            "encounter", "condition", "disease", "flag", "burden",
            "medication", "procedure", "chronic"
        ]
    )
])

sensitivity_results.to_csv(
    OUTPUTS / "01_leakage_sensitivity_results.csv",
    index=False
)

print("Saved: 01_leakage_sensitivity_results.csv")


# ------------------------------------------------------------
# 01.5 Patient-level risk driver summary
# ------------------------------------------------------------

driver_candidates = [
    "prior_total_cost",
    "prior_procedure_cost",
    "prior_payer_coverage",
    "HEALTHCARE_COVERAGE",
    "HEALTHCARE_EXPENSES",
    "chronic_condition_burden",
    "condition_count",
    "medication_count",
    "procedure_count",
    "prior_encounters",
    "prior_emergency_encounters",
    "prior_inpatient_encounters",
    "prior_outpatient_encounters"
]

available_driver_cols = [
    col for col in driver_candidates
    if col in scored_for_validation.columns
]

driver_thresholds = {
    col: scored_for_validation[col].quantile(0.75)
    for col in available_driver_cols
    if pd.api.types.is_numeric_dtype(scored_for_validation[col])
}

def summarize_patient_drivers(row):
    reasons = []

    for col, threshold in driver_thresholds.items():
        value = row.get(col, np.nan)

        if pd.notna(value) and value >= threshold:
            clean_name = col.replace("_", " ")
            reasons.append(f"High {clean_name}")

    if len(reasons) == 0:
        return "No major driver above 75th percentile"

    return "; ".join(reasons[:4])


patient_risk_driver_summary = scored_for_validation.copy()

patient_risk_driver_summary["risk_driver_summary"] = patient_risk_driver_summary.apply(
    summarize_patient_drivers,
    axis=1
)

patient_driver_cols = []

for col in [
    "PATIENT",
    score_col,
    "risk_decile",
    target_col,
    "risk_driver_summary",
    "age",
    "GENDER",
    "RACE",
    "ETHNICITY",
    "prior_total_cost",
    "prior_procedure_cost",
    "chronic_condition_burden",
    "condition_count",
    "medication_count",
    "procedure_count"
]:
    if col in patient_risk_driver_summary.columns:
        patient_driver_cols.append(col)

patient_risk_driver_summary[patient_driver_cols].to_csv(
    OUTPUTS / "01_patient_risk_driver_summary.csv",
    index=False
)

print("Saved: 01_patient_risk_driver_summary.csv")


# ------------------------------------------------------------
# 01.6 Executive model memo
# ------------------------------------------------------------

best_baseline = baseline_comparison.sort_values(
    "top_decile_precision",
    ascending=False
).head(1)

model_row = baseline_comparison[
    baseline_comparison["approach"] == "Final model risk score"
]

if len(model_row) > 0:
    model_precision = model_row["top_decile_precision"].iloc[0]
    model_recall = model_row["top_decile_recall"].iloc[0]
    model_lift = model_row["lift_vs_population"].iloc[0]
else:
    model_precision = np.nan
    model_recall = np.nan
    model_lift = np.nan

calibration_mae = calibration_table["absolute_calibration_error"].mean()

memo_lines = [
    "# File 01 Executive Model Memo",
    "",
    f"Generated: {datetime.now()}",
    "",
    "## Business Objective",
    "Identify patients most likely to become high-cost in the next 12 months so care management resources can be prioritized toward the highest-risk groups.",
    "",
    "## Why This File Is More Than a Model",
    "This file compares predictive performance against simple baselines, checks calibration, estimates metric uncertainty, tests leakage sensitivity, and translates patient scores into action-oriented risk drivers.",
    "",
    "## Key Model Decision Evidence",
    f"- Top-decile precision for final model: {model_precision:.4f}",
    f"- Top-decile recall/capture rate for final model: {model_recall:.4f}",
    f"- Lift versus population in top decile: {model_lift:.4f}",
    f"- Mean absolute calibration error across risk bins: {calibration_mae:.4f}",
    "",
    "## New File 01 Outputs",
    "- `01_baseline_comparison.csv`",
    "- `01_calibration_table.csv`",
    "- `01_model_metric_confidence_intervals.csv`",
    "- `01_leakage_sensitivity_results.csv`",
    "- `01_patient_risk_driver_summary.csv`",
    "- `01_MODEL_EXECUTIVE_MEMO.md`",
    "",
    "## Recommended Business Use",
    "Use risk deciles and threshold strategy together. The highest-risk patients should be reviewed first, but final outreach decisions should consider capacity, care-management cost, clinical judgment, and equity review.",
    "",
    "## Governance Warning",
    "This model should not be used as the sole basis for clinical decisions. It should be monitored for calibration, fairness, drift, and false-positive burden before production use.",
    "",
    "## Project Framing",
    "This file connects model training, validation, and business decision support."
]

memo_path = OUTPUTS / "01_MODEL_EXECUTIVE_MEMO.md"
memo_path.write_text("\n".join(memo_lines), encoding="utf-8")

print("Saved: 01_MODEL_EXECUTIVE_MEMO.md")

print("Final advanced analytics File 01 validation upgrades complete.")
# END FILE 01 UPGRADE
