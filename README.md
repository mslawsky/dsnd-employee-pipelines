# Employee Resignation Prediction with Scikit-Learn Pipelines 🔍

**An end-to-end machine learning pipeline that predicts which employees are likely to leave a company. Every preprocessing step and the model train, tune, and score new data as a single reproducible object, and grid search raised test accuracy from 80.7% to 86.8%.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines-orange) ![pandas](https://img.shields.io/badge/pandas-2.x-lightgrey) ![Tests](https://img.shields.io/badge/tests-pytest-green)

---

## Project Overview 📊

Employee turnover is expensive, and the earlier a company can see who might leave, the more options it has for keeping them. This project uses employee records (education, city, joining year, payment tier, age, gender, bench history, and domain experience) to predict the binary outcome `LeaveOrNot`.

The focus is less on squeezing out accuracy and more on **workflow design**: replacing a fragile, step-by-step preprocessing script with a scikit-learn `Pipeline` that guarantees the same transformations are learned from training data only and applied identically to test data and to new employees.

The work was done in three phases:

| Phase | Goal | Notebook |
|---|---|---|
| **1. Data cleaning & preprocessing** | Find missing values, build separate numerical and categorical pipelines, combine them with a `ColumnTransformer` | `notebooks/1_Preprocessing_Pipelines_Employees.ipynb` |
| **2. Machine learning pipeline** | Attach a Support Vector Machine classifier to the preprocessing pipeline and confirm it matches the manual workflow exactly | `notebooks/2_ML_Pipelines_Employees.ipynb` |
| **3. Grid search & cross-validation** | Tune preprocessing and model settings together across 72 combinations with 5-fold cross-validation | `notebooks/3_Grid_Search_Employees.ipynb` |

The notebook logic is also packaged as plain Python (`src/employee_pipeline.py`) with command-line scripts to train, tune, evaluate, and score new data.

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

| Metric | Value |
|---|---|
| Training / test split | 3,722 / 931 (80/20, `random_state=42`) |
| **Test accuracy (pipeline)** | **80.67%** |
| Test accuracy (manual workflow) | 80.67% |
| Parity check | ✅ Identical |

The pipeline reproduces the manual workflow's accuracy exactly, which shows the refactor changed how the code is organized without changing what it does.

Running `train.py` also prints precision, recall, and F1 for the "Leaves" class, the majority-class baseline, and writes everything to `metrics.json`.

---

## Phase 3: Grid Search & Cross-Validation 🎯

The Phase 2 model used scikit-learn's default settings. Because preprocessing and the classifier now live in one pipeline, `GridSearchCV` can tune **both at once**. That means choices like imputation strategy and scaler type are tested alongside SVM hyperparameters, and each fold of the cross-validation refits the whole pipeline, so no information leaks from validation folds into preprocessing.

### Search space 🧭

| Pipeline step | Parameter | Values tried |
|---|---|---|
| Numerical imputer | `strategy` | mean, median |
| Numerical scaler | scaler type | `MinMaxScaler`, `StandardScaler` |
| SVM | `C` (regularization) | 0.1, 1, 10 |
| SVM | `kernel` | linear, rbf, poly |
| SVM | `gamma` | scale, auto |

That's **72 combinations x 5 folds = 360 model fits**, all run on the training set only. The test set stayed untouched until the final evaluation.

### Best configuration 🏆

| Parameter | Best value |
|---|---|
| Imputer strategy | mean |
| Scaler | `StandardScaler` |
| Kernel | rbf |
| C | 10 |
| Gamma | scale |

### Results 📈

| Model | Accuracy |
|---|---|
| Default SVM pipeline (Phase 2), test set | 80.67% |
| Best grid search model, 5-fold cross-validation | 84.23% |
| **Best grid search model, test set** | **86.79%** |

Tuning added **6.1 percentage points** of test accuracy without changing the data or the features.

Two settings drove most of the gain:

- **`StandardScaler` beat `MinMaxScaler`.** Centering features at zero with unit variance suits the RBF kernel, which measures similarity by distance.
- **A higher `C` (10) beat the default (1).** The model is penalized more for misclassifying training points, so it fits a more flexible decision boundary. Cross-validation confirmed the extra flexibility generalizes rather than overfits.

The test score (86.8%) is a little higher than the cross-validation average (84.2%). That's normal variation from evaluating on one 931-row split. The cross-validation figure is the more conservative estimate of how the model will perform on new employees.

---

## Key Takeaways 💡

- **Pipelines prevent leakage by design.** Transformers are fitted inside `.fit()` on training data only, so the test set can't influence preprocessing.
- **Fewer moving parts, fewer mistakes.** Six manual fit/transform calls per dataset became one object.
- **Ready for new data.** Missing values and unseen categories are handled inside the pipeline, so `predict.py` can score raw employee records directly.
- **Tuning the whole pipeline pays off.** Searching preprocessing and model settings together raised test accuracy from 80.7% to 86.8%, and the winning scaler (`StandardScaler`) was a preprocessing choice that tuning the SVM alone would have missed.

---

## Repository Structure 📁

```
├── README.md
├── correlation-matrix.png               # Generated by train.py
├── metrics.json                         # Generated by train.py
├── tuning_results.json                  # Generated by tune.py
├── requirements.txt
├── train.py                             # Train, evaluate, run parity check, save model + chart
├── tune.py                              # Grid search + 5-fold CV, compare with default, save tuned model
├── predict.py                           # Score new employee records with the saved model
├── data
│   ├── README.md                        # Data dictionary and setup notes
│   └── Employee.csv                     # Add this file (see data/README.md)
├── notebooks
│   ├── 1_Preprocessing_Pipelines_Employees.ipynb   # Phase 1: cleaning & preprocessing
│   ├── 2_ML_Pipelines_Employees.ipynb              # Phase 2: SVM pipeline
│   └── 3_Grid_Search_Employees.ipynb               # Phase 3: grid search & cross-validation
└── src
    ├── __init__.py
    └── employee_pipeline.py             # Reusable pipeline and grid search builders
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
This prints the missing-value report, feature groups, pipeline vs. manual accuracy, and a classification report. It saves the fitted pipeline to `models/svm_pipeline.joblib` and writes `metrics.json` and `correlation-matrix.png` to the repo root.

**6. Tune with grid search**
```bash
python tune.py
```
This runs 360 fits (72 combinations x 5 folds), prints the best parameters, compares default and tuned test accuracy, saves the tuned model to `models/svm_pipeline_tuned.joblib`, and writes `tuning_results.json`. It takes a few minutes, depending on your machine.

**7. Score new employees**
```bash
python predict.py --input new_employees.csv --output scored.csv
# or use the tuned model:
python predict.py --input new_employees.csv --model models/svm_pipeline_tuned.joblib
```
The input needs the same feature columns as `Employee.csv`. Blanks and new category values are fine.

**8. Explore the notebooks**
```bash
jupyter notebook notebooks/
```

---

## Future Work 🚀

- **Wider search:** The best `C` (10) sits at the edge of the grid, so higher values may help. `RandomizedSearchCV` could explore a wider range of `C` and `gamma` more efficiently
- **Model comparison:** Random Forest and Gradient Boosting inside the same pipeline, compared using cross-validation
- **Better metrics for retention work:** Since missing a likely leaver usually costs more than a false alarm, report recall and precision for the "Leaves" class and tune the decision threshold using `predict_proba`
- **Fairness review:** Gender is one of the strongest predictors. Before any real HR use, test model performance across groups and consider whether protected attributes belong in the feature set at all
- **Custom transformers:** Engineer features such as tenure (`current year − JoiningYear`) as a reusable pipeline step

---

## Contact Information ✉️
- **LinkedIn:** [linkedin.com/in/melissaslawsky](https://www.linkedin.com/in/melissaslawsky)
- **Client Results:** [melissaslawsky.com/portfolio](https://melissaslawsky.com/portfolio)
- **Tableau Public:** [Tableau Public portfolio](https://public.tableau.com/app/profile/melissa.slawsky1925/vizzes)
- **Email:** [melissa@melissaslawsky.com](mailto:melissa@melissaslawsky.com)

---

*This project was completed as part of the Udacity Data Science Nanodegree program. The dataset and starter notebooks were provided by Udacity.*

© 2026 Melissa Slawsky. All rights reserved.
