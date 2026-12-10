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
└── cat  →  OrdinalEncoder(unknown → -1)  →  SimpleImputer(most_frequent)  →  OneHotEncoder(ignore unknown)
```

The 8 raw features become **14 model-ready columns** (4 scaled numerical + 10 one-hot), with no missing values left. `np.allclose` checks confirmed the pipeline output is identical to the manual steps on both training and test sets.

**Why the extra OrdinalEncoder step?** `OrdinalEncoder` keeps missing values as `NaN` so the imputer can fill them, and maps categories never seen in training to `-1`, which the one-hot encoder then ignores. In production, a new office location won't crash the model.

---

## Phase 2: Machine Learning Pipeline 🤖

The preprocessing `ColumnTransformer` and a Support Vector Classifier were joined into one estimator:

```python
svm_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("classifier", SVC(random_state=42)),
])
svm_pipeline.fit(X_train, y_train)
```

One `.fit()` call now learns imputation values, scaling ranges, category encodings, and the SVM decision boundary from the training data only. One `.predict()` call applies all of it to new data.

SVMs suit this design because they rely on distances between points and need scaled features. The pipeline makes it impossible to forget that step.

### Results 📈

![Confusion Matrix](confusion-matrix.png)

| Metric | Value |
|---|---|
| Training / test split | 3,722 / 931 (80/20, `random_state=42`) |
| **Test accuracy (pipeline)** | **80.67%** |
| Test accuracy (manual workflow) | 80.67% |
| Parity check | ✅ Identical |

The pipeline reproduces the manual workflow's accuracy exactly, which shows the refactor changed how the code is organized without changing what it does.

Running `train.py` also prints precision, recall, and F1 for the "Leaves" class, the majority-class baseline, and writes everything to `metrics.json`.

---

## Key Takeaways 💡

- **Pipelines prevent leakage by design.** Transformers are fitted inside `.fit()` on training data only, so the test set can't influence preprocessing.
- **Fewer moving parts, fewer mistakes.** Six manual fit/transform calls per dataset became one object.
- **Ready for new data.** Missing values and unseen categories are handled inside the pipeline, so `predict.py` can score raw employee records directly.
- **Ready for tuning.** Because preprocessing and model live in one estimator, `GridSearchCV` can tune imputation strategy, scaler choice, and SVM hyperparameters together without leaking information across folds.

---

## Repository Structure 📁

```
├── README.md
├── correlation-matrix.png               # Generated by train.py
├── confusion-matrix.png                 # Generated by train.py
├── metrics.json                         # Generated by train.py
├── requirements.txt
├── train.py                             # Train, evaluate, run parity check, save model + charts
├── predict.py                           # Score new employee records with the saved model
├── .github
│   └── workflows
│       └── tests.yml                    # GitHub Action: runs pytest on push to main
├── data
│   ├── README.md                        # Data dictionary and setup notes
│   └── Employee.csv                     # Add this file (see data/README.md)
├── notebooks
│   ├── 1_Preprocessing_Pipelines_Employees.ipynb   # Phase 1: cleaning & preprocessing
│   └── 2_ML_Pipelines_Employees.ipynb              # Phase 2: SVM pipeline
├── src
│   ├── __init__.py
│   └── employee_pipeline.py             # Reusable pipeline builders
└── tests
    └── test_pipeline.py                 # pytest on synthetic data (no CSV needed)
```

---

## Installation & Usage 🛠️

**1. Clone the repository**
```bash
git clone https://github.com/mslawsky/dsnd-employee-pipelines.git
cd dsnd-employee-pipelines
```

**2. Create and activate a virtual environment**
```bash
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add the data**

Place `Employee.csv` in the `data/` folder.

**5. Train and evaluate**
```bash
python train.py
```
This prints the missing-value report, feature groups, pipeline vs. manual accuracy, and a classification report. It saves the fitted pipeline to `models/svm_pipeline.joblib` and writes `metrics.json`, `confusion-matrix.png`, and `correlation-matrix.png` to the repo root.

**6. Score new employees**
```bash
python predict.py --input new_employees.csv --output scored.csv
```
The input needs the same feature columns as `Employee.csv`. Blanks and new category values are fine.

**7. Run the tests**
```bash
pytest -q
```
The tests build a small synthetic dataset with the same schema, so they run without the real data (this is what the GitHub Action does).

**8. Explore the notebooks**
```bash
jupyter notebook notebooks/
```

---

## Future Work 🚀

- **Hyperparameter tuning:** `GridSearchCV` over SVM `kernel`, `C`, and `gamma`, plus preprocessing options such as `MinMaxScaler` vs. `StandardScaler`
- **Model comparison:** Random Forest and Gradient Boosting inside the same pipeline, compared using cross-validation
- **Better metrics for retention work:** Since missing a likely leaver usually costs more than a false alarm, report recall and precision for the "Leaves" class and tune the decision threshold using `predict_proba`
- **Fairness review:** Gender is one of the strongest predictors. Before any real HR use, test model performance across groups and consider whether protected attributes belong in the feature set at all
- **Custom transformers:** Engineer features such as tenure (`current year − JoiningYear`) as a reusable pipeline step

---

## Contact Information ✉️
- **LinkedIn:** [linkedin.com/in/melissaslawsky](https://www.linkedin.com/in/melissaslawsky)
- **Client Results:** [melissaslawsky.com/portfolio](https://melissaslawsky.com/portfolio)
- **Tableau Public:** [Tableau Public portfolio](<your-tableau-public-url>)
- **Email:** [melissa@melissaslawsky.com](mailto:melissa@melissaslawsky.com)

---

*This project was completed as part of the Udacity Data Science Nanodegree program. The dataset and starter notebooks were provided by Udacity.*

© 2026 Melissa Slawsky. All rights reserved.
