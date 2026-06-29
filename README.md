# High-Cost Patient Risk and ROI Decision Engine



## Project Overview



This project builds an end-to-end healthcare analytics workflow for identifying patients at higher risk of becoming high-cost in the next 12 months, evaluating care-management ROI, and reviewing model governance and equity considerations before operational use.



The workflow includes data quality checks, machine learning risk modeling, ROI sensitivity analysis, fairness and governance review, and Tableau-ready dashboard exports.



## Business Problem



Healthcare organizations often need to decide which patients should receive proactive care-management outreach when staff capacity and intervention budgets are limited. A risk model alone is not enough. The organization also needs to understand expected value, threshold tradeoffs, fairness implications, and monitoring requirements.



This project answers five practical questions:



1\. Is the data reliable enough for modeling?

2\. Which patients are most likely to become high-cost?

3\. Which outreach threshold creates the strongest business value?

4\. Are model decisions consistent across demographic groups?

5\. What files should be used for executive dashboards?



## Project Workflow



| File | Purpose |

|---|---|

| `00\_data\_quality\_check.py` | Performs data quality validation, patient-grain checks, data dictionary creation, and leakage-risk review. |

| `01\_high\_cost\_risk\_model.py` | Builds and evaluates a high-cost patient risk model, including validation, calibration, lift, feature importance, and patient-level scoring. |

| `02\_roi\_sensitivity\_analysis.py` | Converts risk scores into ROI decision outputs, including threshold analysis, budget frontier, sensitivity testing, break-even analysis, and business decision memo. |

| `03\_equity\_model\_governance.py` | Reviews group-level performance, fairness metrics, threshold sensitivity, calibration by group, intersectional segments, risk register, and monitoring plan. |

| `04\_tableau\_exports.py` | Packages dashboard-ready Tableau files, executive KPI summary, data dictionary, dashboard blueprint, and Tableau README. |



## Key Outputs



### Data Quality and Readiness



\- `00\_data\_dictionary.csv`

\- `00\_dataset\_contract\_tests.csv`

\- `00\_patient\_grain\_validation.csv`

\- `00\_model\_leakage\_risk\_report.csv`

\- `00\_DATA\_QUALITY\_EXECUTIVE\_MEMO.md`



### Risk Modeling



\- `scored\_patients.csv`

\- `01\_feature\_importance.csv`

\- `01\_baseline\_comparison.csv`

\- `01\_calibration\_table.csv`

\- `01\_decile\_lift\_and\_capture\_table.csv`

\- `01\_threshold\_strategy\_table.csv`

\- `01\_MODEL\_CARD.md`

\- `01\_MODEL\_EXECUTIVE\_MEMO.md`



### ROI Decision Support



\- `02\_roi\_base\_case\_by\_threshold.csv`

\- `02\_roi\_sensitivity\_grid.csv`

\- `02\_roi\_break\_even\_analysis.csv`

\- `02\_capacity\_budget\_frontier.csv`

\- `02\_high\_value\_patient\_segments.csv`

\- `02\_tableau\_roi\_decision\_dashboard.csv`

\- `02\_ROI\_DECISION\_MEMO.md`



### Equity and Governance



\- `03\_fairness\_threshold\_sensitivity.csv`

\- `03\_group\_calibration\_summary.csv`

\- `03\_intersectional\_fairness\_segments.csv`

\- `03\_governance\_risk\_register.csv`

\- `03\_model\_monitoring\_plan.csv`

\- `03\_tableau\_equity\_governance\_dashboard.csv`

\- `03\_EQUITY\_GOVERNANCE\_MEMO.md`



### Tableau Package



Dashboard-ready files are stored in:



`outputs/tableau\_package/`



Important Tableau files include:



\- `executive\_kpi\_summary.csv`

\- `dashboard\_manifest.csv`

\- `dashboard\_blueprint.csv`

\- `tableau\_patient\_level\_equity.csv`

\- `tableau\_model\_performance\_summary.csv`

\- `tableau\_business\_value\_by\_threshold.csv`

\- `tableau\_fairness\_governance\_summary.csv`

\- `tableau\_data\_dictionary.csv`

\- `README\_TABLEAU\_PACKAGE.txt`



## Model Performance Summary



The model identifies a concentrated high-risk group for potential care-management outreach. The top risk decile captures a materially higher high-cost rate than the overall population, making it useful for prioritization and business planning.



Key model review areas include:



\- ROC AUC

\- PR AUC

\- Brier score

\- Top-decile precision

\- Top-decile recall

\- Lift by risk decile

\- Calibration by decile

\- Baseline comparison



## ROI and Business Decisioning



The ROI layer evaluates how risk scores translate into operational decisions. It compares patient selection thresholds, estimated savings, intervention cost assumptions, and budget or capacity constraints.



The analysis includes:



\- Base-case ROI by threshold

\- Conservative ROI scenarios

\- Break-even analysis

\- Budget frontier

\- Capacity frontier

\- Sensitivity testing

\- High-value patient segments



## Equity and Governance



The governance layer reviews whether model selection and error patterns differ across patient groups. It includes fairness screening, calibration review, intersectional segment checks, and a monitoring plan.



The analysis is intended as a governance screen and should be paired with human review before operational deployment.



## Tableau Dashboard Design



The Tableau package supports five dashboard views:



1\. Executive Overview

2\. Model Performance

3\. Care Management Strategy

4\. Fairness and Governance

5\. Patient-Level Drilldown



The `dashboard\_blueprint.csv` file maps each dashboard to its intended business question, recommended visuals, and source files.



## How to Run



Run the scripts in this order:



1\. `python .\\py\_versions\\run\_00\_data\_quality\_check.py`

2\. `python .\\py\_versions\\01\_high\_cost\_risk\_model.py`

3\. `python .\\py\_versions\\02\_roi\_sensitivity\_analysis.py`

4\. `python .\\py\_versions\\03\_equity\_model\_governance.py`

5\. `python .\\py\_versions\\04\_tableau\_exports.py`



## Tools Used



\- Python

\- pandas

\- NumPy

\- scikit-learn

\- Tableau-ready CSV exports

\- Markdown executive memos



## Project Notes



This project is designed as a decision-support analytics workflow. The model should not be used as the sole basis for patient care decisions. Outputs should be interpreted with operational, clinical, financial, and governance context.

