# CreditWise: Loan Approval Prediction

CreditWise is a machine learning classification project that explores whether a loan application is likely to be approved based on applicant, financial, and loan-related information.

The project is implemented in a Google Colab/Jupyter Notebook using Python. It covers data cleaning, exploratory data analysis, categorical encoding, feature scaling, model training, and evaluation.

## Project Structure

The repository is organized as follows:

```text
CreditWise-Loan-Management-System/
│
├── dataset/
│   └── loan_approval_data.csv
│
├── .gitignore
├── CreditWise.ipynb
└── README.md
```

### Dataset Path

Keep `loan_approval_data.csv` inside the `dataset` folder in the project directory.

The notebook loads the dataset using the following relative path:

```python
df = pd.read_csv("dataset/loan_approval_data.csv")
```

## Dataset

The notebook works with a loan approval dataset containing applicant and loan attributes, including:

- Applicant income and co-applicant income
- Age and number of dependents
- Credit score and existing loans
- Debt-to-income (DTI) ratio
- Savings and collateral value
- Loan amount and loan term
- Employment status, marital status, education level, gender, and employer category
- Loan purpose and property area

`Loan_Approved` is the target variable. Rows with a missing target value are removed before preprocessing.

## Project Workflow

1. **Load the data** using Pandas.
2. **Clean the data**
   - Remove records where `Loan_Approved` is missing.
   - Fill missing numerical values using the mean.
   - Fill missing categorical values using the most frequent value.
3. **Exploratory data analysis**
   - Inspect the loan approval class distribution.
   - Examine gender distribution.
   - Use box plots to explore income, loan term, credit score, DTI ratio, and loan amount.
   - Compare credit score distributions across approval classes.
4. **Prepare features**
   - Remove `Applicant_ID`.
   - Encode `Education_Level` and `Loan_Approved` using `LabelEncoder`.
   - Apply one-hot encoding to the remaining categorical feature columns, using `drop='first'`.
5. **Explore correlations** between numeric features and the target.
6. **Split and scale the data**
   - 80% training data and 20% testing data.
   - `random_state=42`.
   - Standardize features using `StandardScaler`.
7. **Train and evaluate classification models**
   - Logistic Regression
   - K-Nearest Neighbors (KNN, `n_neighbors=5`)
   - Gaussian Naive Bayes

## Model Results

The following results are recorded in the updated notebook. Values are from its existing execution output.

| Model | Precision | Recall | Accuracy | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8727 | 0.7869 | **0.8947** | **0.8276** |
| K-Nearest Neighbors | 0.7333 | 0.5410 | 0.7895 | 0.6226 |
| Gaussian Naive Bayes | **0.8980** | 0.7213 | 0.8842 | 0.8000 |

### Result summary

- Logistic Regression has the highest accuracy and F1-score among the three models in the recorded results.
- Gaussian Naive Bayes has the highest precision.
- KNN has the lowest scores across the reported evaluation metrics.

These are results from the current notebook run, not a guarantee of performance on new or unseen real-world applications.

## Requirements

Install the main Python libraries with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

The notebook can also be opened and executed in Google Colab.

## How to Run

### Google Colab

1. Upload `CreditWise.ipynb` to Google Colab.
2. Upload `loan_approval_data.csv` to the Colab working directory, or mount Google Drive and update the CSV path accordingly.
3. Run the notebook cells from top to bottom.

### Local Jupyter

1. Clone or download this repository.
2. Install the requirements listed above.
3. Place `loan_approval_data.csv` beside the notebook.
4. Open the notebook in Jupyter and run all cells.

## Important Notes and Limitations

- The notebook currently performs imputation and one-hot encoding before the train-test split. This means preprocessing statistics and category information are learned using the full dataset, including the test portion. For a more reliable evaluation, preprocessing should be fitted only on the training data, ideally using a Scikit-learn `Pipeline` and `ColumnTransformer`.
- The reported metrics depend on the dataset and the particular train-test split. Further validation, cross-validation, and testing on independent data would be needed before considering real-world use.
- This is an educational machine learning project. It should not be used to make actual lending or credit decisions. Such decisions require careful validation, fairness assessment, explainability, privacy safeguards, and regulatory review.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab / Jupyter Notebook
