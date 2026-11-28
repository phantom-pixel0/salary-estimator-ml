# County Salary Estimator

A machine learning app that estimates a Montgomery County, MD government employee's **base salary** from their department, division and grade, with a typical range and a comparison to the grade median.

**Live app:**https://salary-estimator-ml-mcupsfmdukltooffee8ttw.streamlit.app/

![App screenshot](screenshot.png)

---

## Highlights

- Predicts base salary with an **R² of 0.86** and an **average error of about \$7.7k** on employees the model never saw during training.
- That is roughly **68% less error** than guessing the county average (\$23.7k).
- Takes only **three inputs a real user can provide**: department, division and grade.
- Shows an **80% range**, a comparison with the grade median, and where the estimate sits among real employees in the same grade.
- Built end to end: data cleaning, EDA, model comparison, tuning, cross-validation, a saved scikit-learn pipeline and a deployed Streamlit app.

## Dataset

- **Source:** Montgomery County, Maryland employee salaries, 2023 (county government payroll data, so this is public-sector pay, not private-sector or banking data).
- **Size:** 10,291 employees, 8 columns: Department, Department_Name, Division, Gender, Base_Salary, Overtime_Pay, Longevity_Pay, Grade.
- **Target:** `Base_Salary` (regression).

## Approach

| Step | What I did |
|---|---|
| Cleaning | Dropped `Department` (duplicate of `Department_Name`); filled 33 missing grades with an "Unknown" category because they were mostly senior roles, not random gaps. Kept outliers (real executive and management pay) and kept identical rows (the data has no employee ID, so they can be different people). |
| EDA | Salary distribution, box plots, grade-vs-salary analysis, feature-target checks. |
| Features | Department, Division and Grade, one-hot encoded. Categories with fewer than 3 employees are grouped together automatically (`min_frequency=3`), which also lets the app handle rare divisions safely. |
| Split | 80% train / 20% test, `random_state=42`. Encoding is fitted on training data only to avoid leakage. |
| Models compared | Linear Regression, Ridge, KNN, Random Forest. |
| Validation | 5-fold cross-validation inside a scikit-learn `Pipeline`. |
| Tuning | `GridSearchCV` over `min_samples_leaf` and the rare-category threshold. |
| Deployment | The full pipeline (encoder + model) is saved with `joblib` and loaded by the Streamlit app. |

## Results

Evaluated on the held-out test set (2,059 employees):

| Model | Test R² | Test MAE |
|---|---|---|
| Guess the average (baseline) | ~0.00 | \$23,692 |
| Grade-only lookup | 0.82 | \$9,457 |
| KNN | 0.71 | \$10,912 |
| Linear Regression | 0.85 | \$8,407 |
| **Random Forest (final)** | **0.86** | **\$7,673** |

- Random Forest beat Linear Regression in **all five** cross-validation folds (mean MAE \$7,987 vs \$8,651).
- About **80% of predictions land within roughly -\$13k to +\$11k** of the true salary, which is the range shown in the app.
- Grade accounts for about **88%** of the model's feature importance, with department and division refining the estimate.

## Design decisions

- **Gender is not a model input.** I tested it: once grade, department and division are known, it added no measurable accuracy. Leaving it out means two people in the same position receive the same estimate.
- **Overtime and longevity pay are not inputs.** Longevity pay improved accuracy, but a user would not know either figure before asking for an estimate, and both are pay components rather than job characteristics.
- **The app reports a range, not just one number**, because salaries inside a grade vary and the model should say so.

## Scope and limitations

- The data has **no years of service or hours worked**, so the model cannot explain pay differences *inside* a grade. That is the main source of the remaining error.
- It reflects **one county government's 2023 pay data**. It is not a model of private-sector or other regions' salaries.
- The displayed range uses one error width for every position; in practice some grades are tighter than others. Grade-specific ranges are a natural next improvement.
- It is an estimate, not an official pay scale.

## Run it locally

```bash
git clone https://github.com/phantom-pixel0/salary-estimator-ml
cd salary-estimator-ml
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model: `python train_model.py` (this regenerates `salary_model.joblib`).

## Project structure

```
├── app.py                  # Streamlit app
├── train_model.py          # Retrains and saves the model
├── salary_model.joblib     # Saved pipeline (encoder + Random Forest)
├── Employee_Salaries.csv   # Dataset
├── requirements.txt
├── .streamlit/config.toml  # App theme
└── Employee_Salary_ML.ipynb  # Full analysis notebook
```

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, joblib, Streamlit.

## Author

**FATIMA NUR** · [GitHub] (https://github.com/phantom-pixel0)
