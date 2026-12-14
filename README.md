# Churn Intelligence

**End-to-end customer churn prediction and retention analytics**

A data science portfolio project that combines exploratory analysis, relational databases, supervised machine learning, explainable AI and business intelligence in an interactive Streamlit application. It helps a retention team identify customers for review, understand the model's predictions and explore potential retention actions.

`Python` · `Pandas` · `NumPy` · `MySQL` · `Scikit-learn` · `SHAP` · `Power BI` · `DAX` · `Streamlit` · `Plotly`

[Research notebook](Customers_Churn_Prediction.ipynb) · [Model results](#model-performance) · [Dashboard previews](#power-bi-dashboards) · [Run locally](#installation-and-usage)

## Project highlights

| Dataset | Test recall | Test ROC-AUC | Automated tests |
|---:|---:|---:|---:|
| 7,043 customers | 81.82% | 0.8423 | 16 passed locally |

The final Random Forest uses a 25% decision threshold selected on training-set cross-validation predictions to prioritize identifying potential churners rather than maximizing accuracy alone.

## Business problem

Customer retention teams have limited resources. A useful scoring system should identify customers who may leave, prioritize review and explain which factors influenced each prediction. This prototype focuses on recall while acknowledging the cost of false positives. Its recommendations are hypotheses for business validation, not proven interventions.

## Dataset and preprocessing

The project uses the [IBM Telco Customer Churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d), containing 7,043 customer records, 21 columns and a binary churn target. The data includes contract, billing, tenure, demographics and subscribed services.

- 1,869 churned customers (26.54%); 5,174 retained customers.
- Customer identifiers and target labels are excluded from the 19 model inputs.
- Eleven blank `TotalCharges` values correspond to zero-month tenure and are treated as zero in the ML workflow. The SQL layer retains those missing charges as NULL.
- Numerical features are scaled, binary input is passed through and categorical inputs are one-hot encoded inside the fitted preprocessing pipeline.
- The application applies the same zero-tenure correction and excludes other missing or invalid records with explicit reasons.

## Project architecture

```mermaid
flowchart TD
    A[IBM Telco sample data] --> B[Cleaning and exploratory analysis]
    A --> C[MySQL relational database]
    C --> D[SQL business analysis]
    B --> E[Training and cross-validation]
    E --> F[Random Forest and threshold selection]
    F --> G[Held-out evaluation]
    F --> H[Serialized preprocessing and model pipeline]
    G --> I[Historical evaluation CSVs]
    C --> J[Power BI dashboards]
    I --> J
    H --> K[Streamlit application]
    L[CSV or XLSX upload] --> M[Input validation]
    M --> K
    K --> N[Risk ranking and report exports]
    K --> O[Individual SHAP explanations]
    O --> P[Rule-based retention suggestions]
    J --> Q[Static dashboard previews in app]
```

## Exploratory analysis and SQL business analytics

A four-table relational schema (`customers`, `billing`, `services`, `contracts`) supports business queries using joins, aggregation, conditional calculations and common table expressions. The analysis covers churn by contract, tenure and customer segment, as well as monthly charges associated with churned customers.

| Segment | Observed churn rate |
|---|---:|
| Overall | 26.54% |
| Month-to-month contracts | 42.71% |
| One-year contracts | 11.27% |
| Two-year contracts | 2.83% |
| Month-to-month + fiber optic + electronic check | 60.37% |

The last segment contains 1,307 customers, including 789 churners. These historical associations suggest potential priorities for onboarding, service-quality reviews and contract offers; they do not establish causality. Monthly charges associated with churn are not a measured revenue loss.

See [database setup](01_database_setup.sql), [business analysis queries](02_business_analysis.sql) and the [research notebook](Customers_Churn_Prediction.ipynb).

## Machine learning and threshold optimization

- Stratified 80/20 train-test split, random seed 42: 5,634 training records and 1,409 held-out test records.
- Five-fold stratified cross-validation on the training set.
- Compared a Dummy Classifier, Logistic Regression, Decision Tree and Random Forest.
- Tuned tree and forest hyperparameters with `GridSearchCV`; preprocessing is fitted within the pipeline.
- Selected Random Forest with 100 trees, maximum depth 12 and minimum leaf size 10.
- Selected a decision threshold of approximately 0.25 using out-of-fold predictions, maximizing F1 among candidate thresholds satisfying a recall target of at least 80%.
- Fitted the final pipeline on the training partition and evaluated it on the held-out test set.

The saved pipeline and its schema, threshold and version metadata are available in [`models/`](models/).

## Model performance

| Metric | Training cross-validation (OOF) | Held-out test |
|---|---:|---:|
| Accuracy | 74.01% | 73.88% |
| Precision | 50.63% | 50.50% |
| Recall | 83.68% | **81.82%** |
| F1 score | 63.09% | 62.45% |
| ROC-AUC | 0.8469 | **0.8423** |

**Test confusion matrix at the selected threshold**

| Actual / Predicted | Below threshold | Flagged |
|---|---:|---:|
| No churn | 735 | 300 |
| Churn | 68 | 306 |

The model flagged 606 of 1,409 held-out customers and identified 306 of the 374 observed churners. About half of flagged customers actually churned in this test set. This is a deliberate recall–precision trade-off, not evidence of realized retention savings.

On training out-of-fold predictions, lowering the threshold from 0.50 to 0.25 reduced false negatives from 742 to 244. Hyperparameter and threshold selection reused training folds, so the cross-validation estimates may be optimistic; the held-out test provides a separate historical assessment.

[Evaluation exports](power_bi_data/model_performance.csv) · [Held-out predictions](power_bi_data/customer_predictions.csv)

## Explainable AI — SHAP

Tree SHAP explains the fitted Random Forest on the positive churn class. Encoded contributions are summed back to the original 19 features for customer-level interpretation. Additivity is checked against the model score before rounding.

Global analysis identifies contract type, tenure and internet service among the most influential grouped SHAP features. Local explanations show which factors increase or decrease an individual score. For example, the sample customer `1069-XAIEM` has a score of approximately 89.05%, with short tenure and a month-to-month contract among its largest positive contributions.

The notebook also compares SHAP importance with impurity-based forest importance. These measures have different meanings and scales. SHAP describes model behavior, not causal effects; the scores have not been independently calibrated.

## Power BI dashboards

### Customer Overview

Historical churn KPIs and segment analysis by contract, internet service, payment method and tenure.

![Customer overview dashboard](assets/customer_overview.png)

### Predictive Analytics

Held-out model performance, confusion matrix, feature importance and validation-versus-test comparison.

![Predictive analytics dashboard](assets/predictive_analytics.png)

[Download the Power BI report](Power_BI_Churn_Predictions.pbix). The application shows static previews, not a live embedded Power BI report. Power BI Desktop and configured source connections may be required to refresh the report.

## Interactive Streamlit application

The application provides five pages: Home, Upload & Predict, Customer Explanations, Power BI Dashboards and About the Project.

- Load the demonstration dataset or upload a schema-compatible CSV/XLSX file.
- Validate inputs, report corrected and excluded rows, and generate customer IDs if absent.
- Score and rank valid customers, filter results and export CSV or Excel reports.
- Explore individual SHAP contributions and rule-based retention opportunities.
- Review historical evaluation metrics and dashboard previews.

**Demo only:** use the sample data or synthetic records. Do not upload real customer information, confidential data or personally identifiable information. The full demonstration dataset contains both training and test records; its batch scores are not an independent evaluation. Flagged share is not the observed churn rate.

## Installation and usage

Use Python 3.13 (the model metadata records Python 3.13.18) and the pinned dependencies in [`requirements.txt`](requirements.txt). From the project root, create an isolated environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run the application:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Select **Upload & Predict → Load demonstration data → Run Prediction**. A successful demo validation includes 7,043 valid records and 11 corrected records. No MySQL or Power BI installation is required for the Streamlit demo.

### Reproduce the research

Open [`Customers_Churn_Prediction.ipynb`](Customers_Churn_Prediction.ipynb) in Google Colab or a compatible Jupyter environment. The notebook downloads the sample CSV from IBM and includes saved outputs, analysis, training, evaluation, SHAP and model export. Running it again retrains the model and may regenerate artifacts; preserve the validated deployed artifacts separately.

### Reproduce the SQL analysis

1. In a fresh MySQL 8 database environment, execute the first two statements of `01_database_setup.sql` to create and select `customer_churn`.
2. Use MySQL Workbench's Table Data Import Wizard to import `Telco-Customer-Churn.csv` into `customer_churn.raw_customers`. Preserve the original column names and import `TotalCharges` as text to allow blank values.
3. Execute the remaining statements of `01_database_setup.sql` (starting with `CREATE TABLE contracts`) to create and populate the four relational tables.
4. Execute `02_business_analysis.sql` to reproduce the five business queries.

The setup script is intended for a fresh schema, not repeated execution against existing populated tables. The Power BI report uses the SQL tables and historical CSV exports; update its data-source settings for your own environment if refreshing.

## Repository structure

```text
churn-intelligence/
├── app.py                         # Streamlit entry point
├── workspace.py                   # Upload and explanation workflows
├── validation.py                  # Input schema and row validation
├── inference.py                   # Model loading and scoring
├── explanations.py                # SHAP explanations
├── retention.py                   # Retention rules
├── reports.py                     # CSV / Excel exports
├── charts.py, ui.py                # Charts and shared interface
├── Customers_Churn_Prediction.ipynb
├── 01_database_setup.sql
├── 02_business_analysis.sql
├── Telco-Customer-Churn.csv
├── Power_BI_Churn_Predictions.pbix
├── models/                        # Saved pipeline and metadata
├── power_bi_data/                 # Historical evaluation exports
├── assets/                        # Power BI dashboard previews
├── tests/                         # Unit and app regression tests
├── .streamlit/config.toml
├── .gitignore
├── requirements.txt
└── README.md
```

## Automated testing

Run from the repository root:

```bash
python -m unittest discover -s tests -v
python -m pip check
```

The latest reported local run passed all 16 tests, with no broken requirements. Coverage includes CSV/XLSX parsing, schema and row validation, zero-tenure cleaning, prediction alignment, regression against all 1,409 historical test predictions, threshold classification, SHAP additivity, retention rules, export handling and Streamlit session navigation. Cloud deployment has not yet been verified.

## Limitations and future improvements

- Historical sample data from one telecom scenario does not establish performance on other businesses or future customers.
- Risk scores and additional operational risk bands are not independently calibrated.
- Retention suggestions are rule-based and require controlled experiments and cost-benefit analysis.
- Demographic variables are model inputs; fairness evaluation and governance are required before operational use.
- Future work includes external and temporal validation, probability calibration, drift monitoring, fairness assessment and secure production data handling.

## Data attribution and AI-assisted development

The sample data originates from IBM's [Telco Customer Churn project](https://github.com/IBM/telco-customer-churn-on-icp4d). Upstream data and third-party dependencies retain their respective terms; this README does not grant additional redistribution rights.

AI assistance was used throughout the project for analysis support, coding, application development, interface design, documentation and testing. The project author directed the workflow, studied the methodology, reviewed results and performed local validation.

## About the author

**Dov Bismuth** — B.Sc. Data Science student, Tel Aviv University.

[LinkedIn](https://www.linkedin.com/in/dov-bismuth) · [GitHub](https://github.com/bismuthdov)

## Live Demo

[Launch Churn Intelligence](https://churn-intelligence-bismuth.streamlit.app/)
