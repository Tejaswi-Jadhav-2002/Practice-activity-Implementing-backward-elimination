# Feature Selection using Backward Elimination

## Overview

This project demonstrates how to perform **Backward Elimination**, a widely used feature selection technique in machine learning. The objective is to identify and retain only the most statistically significant features by iteratively removing irrelevant variables based on their **p-values**.

Using the **Statsmodels** library and **Ordinary Least Squares (OLS) Regression**, the project evaluates feature significance and builds a simplified, more interpretable predictive model.

---

## Objectives

* Implement Backward Elimination for feature selection.
* Fit an Ordinary Least Squares (OLS) regression model.
* Evaluate feature significance using p-values.
* Remove statistically insignificant features iteratively.
* Improve model simplicity and interpretability.
* Understand the impact of feature selection on model performance.

---

## Technologies Used

* Python
* Pandas
* Statsmodels
* Scikit-learn

---

## Project Structure

```text
Backward-Elimination-Feature-Selection/
│
├── backward_elimination.py
├── README.md
└── requirements.txt
```

---

## Dataset

The sample dataset contains information about students' study habits and previous exam performance.

| Study Hours | Previous Exam Score | Pass |
| ----------- | ------------------- | ---- |
| 1           | 30                  | 0    |
| 2           | 40                  | 0    |
| 3           | 45                  | 0    |
| 4           | 50                  | 0    |
| 5           | 60                  | 0    |
| 6           | 65                  | 1    |
| 7           | 70                  | 1    |
| 8           | 75                  | 1    |
| 9           | 80                  | 1    |
| 10          | 85                  | 1    |

### Features

* **StudyHours**
* **PrevExamScore**

### Target Variable

* **Pass**

  * 0 = Fail
  * 1 = Pass

---

## Project Workflow

### 1. Import Required Libraries

The project uses:

* Pandas for data manipulation
* Statsmodels for statistical modeling
* Scikit-learn for dataset preparation

---

### 2. Load Dataset

The sample dataset is loaded into a Pandas DataFrame and divided into:

* Feature Matrix (X)
* Target Variable (y)

```python
X = df[['StudyHours', 'PrevExamScore']]
y = df['Pass']
```

---

### 3. Add the Constant Term

Since Statsmodels does not automatically include an intercept, a constant column is added.

```python
X = sm.add_constant(X)
```

This represents the intercept (bias) term in the regression equation.

---

### 4. Fit the Initial Model

An Ordinary Least Squares (OLS) regression model is trained using all available features.

```python
model = sm.OLS(y, X).fit()
```

The model summary provides:

* Coefficients
* Standard Errors
* t-values
* p-values
* R-squared
* Adjusted R-squared

---

### 5. Perform Backward Elimination

The algorithm follows these steps:

1. Train the model using all features.
2. Identify the feature with the highest p-value.
3. Remove the feature if its p-value exceeds the significance threshold (0.05).
4. Retrain the model.
5. Repeat until all remaining features are statistically significant.

Example logic:

```python
while True:
    model = sm.OLS(y, X).fit()
    max_p = model.pvalues.max()

    if max_p > 0.05:
        feature = model.pvalues.idxmax()
        X = X.drop(columns=[feature])
    else:
        break
```

---

## Model Evaluation

Feature selection is based on **p-values** obtained from the OLS regression summary.

### Significance Level

The project uses:

```python
significance_level = 0.05
```

Decision rule:

* **p-value < 0.05** → Feature is statistically significant.
* **p-value > 0.05** → Feature is removed.

---

## Output

The final model summary includes:

* Remaining significant features
* Regression coefficients
* Updated p-values
* R-squared statistics
* Model diagnostics

Only statistically important variables remain in the final model.

---

## Benefits of Backward Elimination

* Removes irrelevant features
* Reduces model complexity
* Improves interpretability
* Helps prevent overfitting
* Enhances computational efficiency
* Produces a simpler and more reliable model

---

## Key Concepts

### Ordinary Least Squares (OLS)

OLS estimates the relationship between input features and the target variable by minimizing the sum of squared residuals.

---

### P-value

A p-value measures the statistical significance of a feature.

* Low p-value → Strong evidence that the feature contributes to the model.
* High p-value → Weak evidence; the feature may be removed.

---

### Feature Selection

Feature selection improves model quality by keeping only the most informative variables while eliminating redundant or irrelevant features.

---

## Sample Workflow

```text
Load Dataset
      │
      ▼
Select Features
      │
      ▼
Add Constant
      │
      ▼
Train OLS Model
      │
      ▼
Check p-values
      │
      ▼
Remove Highest p-value (>0.05)
      │
      ▼
Retrain Model
      │
      ▼
Repeat Until All Features Are Significant
      │
      ▼
Final Optimized Model
```

---

## Key Learning Outcomes

After completing this project, you will understand:

* Feature Selection Techniques
* Backward Elimination Process
* Ordinary Least Squares Regression
* Statistical Significance Testing
* Interpretation of p-values
* Model Simplification
* Reducing Overfitting
* Improving Model Interpretability

---

## Applications

Backward Elimination is commonly used in:

* Machine Learning Feature Engineering
* Predictive Analytics
* Financial Forecasting
* Healthcare Data Analysis
* Marketing Analytics
* Educational Performance Prediction
* Customer Behavior Analysis
* Research and Statistical Modeling

---

## Future Enhancements

* Apply Backward Elimination to larger real-world datasets.
* Compare with other feature selection methods such as:

  * Forward Selection
  * Recursive Feature Elimination (RFE)
  * LASSO Regression
  * Ridge Regression
* Evaluate the effect of feature selection on different machine learning models.
* Automate feature selection as part of an end-to-end ML pipeline.

---

## Conclusion

This project demonstrates the implementation of **Backward Elimination**, a statistical feature selection technique that iteratively removes insignificant features based on p-values. By simplifying the model and retaining only relevant predictors, Backward Elimination enhances model interpretability, reduces unnecessary complexity, and can improve generalization performance.

---

## Author

**Tejaswi**
Salesforce Developer | AI/ML Enthusiast | Aspiring Data Scientist

---

## License

This project is licensed under the MIT License.
