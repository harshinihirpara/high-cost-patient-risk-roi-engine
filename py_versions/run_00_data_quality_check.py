from pathlib import Path
import runpy

current_folder = Path(__file__).resolve().parent

if current_folder.name.lower() == "py_versions":
    project_root = current_folder.parent
else:
    project_root = current_folder

file00 = project_root / "py_versions" / "00_data_quality_check.py"

print("Project root:")
print(project_root)

print("\nRunning File 00:")
print(file00)

if not file00.exists():
    raise FileNotFoundError(f"Could not find: {file00}")

runpy.run_path(str(file00), run_name="__main__")

print("\nFile 00 finished.")

outputs = project_root / "outputs"

expected_files = [
    "01_project_file_inventory.csv",
    "01_data_quality_summary.csv",
    "01_column_profile.csv",
    "01_numeric_summary.csv",
    "01_executive_data_audit_summary.csv",
    "01_data_quality_scorecard.csv",
    "01_data_quality_issues.csv",
    "01_column_profile_advanced.csv",
    "01_column_quality_issues.csv",
    "01_numeric_profile_advanced.csv",
    "01_categorical_profile_advanced.csv",
    "01_date_profile_advanced.csv",
    "01_healthcare_modeling_readiness.csv",
    "01_tableau_data_quality_dashboard.csv",
    "01_DATA_AUDIT_README.md"
]

print("\nChecking File 00 output files:")

for file_name in expected_files:
    file_path = outputs / file_name

    if file_path.exists():
        print(f"FOUND: {file_name}")
    else:
        print(f"MISSING: {file_name}")
