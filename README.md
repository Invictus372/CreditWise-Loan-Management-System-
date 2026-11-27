# CreditWise Loan Management System

## Overview
CreditWise is a machine-learning classification project that explores whether a loan application is likely to be approved. It uses applicant, financial, employment, and loan-related attributes to predict the `Loan_Approved` target.

## Project Workflow
1. Load and inspect the loan application dataset using Pandas.
2. Check missing values and impute numerical columns using the mean and categorical columns using the most frequent value.
3. Perform exploratory data analysis (EDA) with Matplotlib and Seaborn.
4. Remove the `Applicant_ID` column.
5. Encode categorical features using Label Encoding and One-Hot Encoding.
6. Examine feature correlations with the target.
7. Split the data into training and testing sets (80:20).
8. Scale features using `StandardScaler`.
9. Train and evaluate three classification models.

## Models
- Logistic Regression
- K-Nearest Neighbors (KNN, `n_neighbors=5`)
- Gaussian Naive Bayes

## Evaluation
The notebook reports precision and recall on the test set. The saved notebook outputs show:

| Model | Precision | Recall |
|---|---:|---:|
| Logistic Regression | 0.7833 | 0.7705 |
| K-Nearest Neighbors | 0.6275 | 0.5246 |
| Gaussian Naive Bayes | 0.8036 | 0.7377 |

These are the metrics recorded in the uploaded notebook. Results may change if the dataset or preprocessing workflow changes.

## Dataset
The notebook expects a CSV file named:

`loan_approval_data.csv`

**The dataset is intentionally not included in this repository.** Obtain the dataset separately and place it in the same directory as `CreditWise.ipynb`, or update the file path in the notebook.

## Requirements
Install the libraries used by the notebook:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to Run
1. Clone or download this repository.
2. Obtain `loan_approval_data.csv` separately.
3. Place the CSV beside `CreditWise.ipynb`.
4. Install the required packages.
5. Open and run the notebook in Jupyter Notebook, JupyterLab, or Google Colab.

## Important Note
In the current notebook, imputation and categorical encoding are fitted before the train-test split. This can cause data leakage because preprocessing learns information from the full dataset, including the test set. For a more reliable evaluation, fit preprocessing only on the training data, preferably using a scikit-learn `Pipeline` and `ColumnTransformer`, then evaluate the models again.
