# Employee Resignation Prediction with Scikit-Learn Pipelines 🔍

**An end-to-end machine learning pipeline that predicts which employees are likely to leave a company, built so that every preprocessing step and the model train, evaluate, and score new data as a single reproducible object.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines-orange) ![pandas](https://img.shields.io/badge/pandas-2.x-lightgrey) ![Tests](https://github.com/mslawsky/dsnd-employee-pipelines/actions/workflows/tests.yml/badge.svg)

---

## Project Overview 📊

Employee turnover is expensive, and the earlier a company can see who might leave, the more options it has for keeping them. This project uses employee records (education, city, joining year, payment tier, age, gender, bench history, and domain experience) to predict the binary outcome `LeaveOrNot`.

The focus is less on squeezing out accuracy and more on **workflow design**: replacing a fragile, step-by-step preprocessing script with a scikit-learn `Pipeline` that guarantees the same transformations are learned from training data only and applied identically to test data and to new employees.

The work was done in two phases:

| Phase | Goal | Notebook |
|---|---|---|
| **1. Data cleaning & preprocessing** | Find missing values, build separate numerical and categorical pipelines, combine them with a `ColumnTransformer` | `notebooks/1_Preprocessing_Pipelines_Employees.ipynb` |
| **2. Machine learning pipeline** | Attach a Support Vector Machine classifier to the preprocessing pipeline and confirm it matches the manual workflow exactly | `notebooks/2_ML_Pipelines_Employees.ipynb` |

The notebook logic is also packaged as plain Python (`src/employee_pipeline.py`) with command-line scripts to train, evaluate, and score new data.

---

## Dataset 🗂️

- **Source:** Udacity Data Science Nanodegree (Course 4: Data Science Pipelines), based on the public Kaggle *Employee Future Prediction* dataset
- **Size:** 4,653 employees x 9 columns
- **Target:** `LeaveOrNot` (1 = left, 0 = stayed)
- **Features:** 4 numerical (`JoiningYear`, `PaymentTier`, `Age`, `ExperienceInCurrentDomain`) and 4 categorical (`Education`, `City`, `Gender`, `EverBenched`)

See `data/README.md` for the full data dictionary.

---

## Phase 1: Data Cleaning & Preprocessing 🧹

### Missing Values 🕳️

Seven of the eight features had gaps. They were small (at most 10 rows per column, about 0.2% of the data), so imputation was a better choice than dropping rows.

| Column | Missing | Strategy |
|---|---|---|
| JoiningYear | 10 | Mean |
| City | 10 | Most frequent |
| PaymentTier | 8 | Mean |
| Age | 8 | Mean |
| Gender | 3 | Most frequent |
| Education | 1 | Most frequent |
| EverBenched | 1 | Most frequent |
| ExperienceInCurrentDomain | 0 | (none needed) |

### What Correlates with Leaving 🔎

![Correlation Matrix](correlation-matrix.png)

With categorical columns ordinal-encoded, the features most linearly related to `LeaveOrNot` were:

- **City (+0.20)** and **JoiningYear (+0.18):** more recent hires and employees in certain locations left more often
- **Gender (-0.22)** and **PaymentTier (-0.20):** the strongest negative relationships in the data
- **Age, Experience, Education, EverBenched:** weak (|r| < 0.10)

> **Caveat:** For City, Education, and Gender, the sign of the correlation depends on the alphabetical order the ordinal encoder assigns, so read these as "this feature matters," not as a direction. The model itself uses one-hot encoding, which carries no implied order.

### The Preprocessing Pipeline ⚙️

The manual workflow required fitting and applying six separate transformers to train and test data by hand, a common source of data leakage. It was replaced with two sub-pipelines combined in a `ColumnTransformer`:

```
ColumnTransformer
├── num  →  SimpleImputer(mean)  →  MinMaxScaler
└── cat  →  OrdinalEncoder(unknown → -1)  →
