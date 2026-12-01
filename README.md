# Cost Lab — Medical Insurance Cost Prediction

Cost Lab is a machine learning project that estimates an individual's medical insurance charges from demographic and lifestyle-related information. It combines data exploration, preprocessing, feature engineering, regression model development, evaluation, and a Streamlit application for interactive predictions.

> **Disclaimer:** Predictions are estimates based on the dataset and selected features. They are not medical advice, a guaranteed insurance quote, or a substitute for an insurer's assessment.

## Problem Statement

Medical insurance charges can vary according to several personal factors. The goal of this project is to build a regression model that learns patterns from historical insurance data and predicts the expected charges for a new record.

## Dataset

The project uses an insurance dataset with the following fields:

| Column | Description |
|---|---|
| `age` | Individual's age |
| `sex` | Sex |
| `bmi` | Body Mass Index |
| `children` | Number of children/dependents |
| `smoker` | Smoking status |
| `region` | Residential region |
| `charges` | Medical insurance charges (prediction target) |

The application and notebook workflow expect the target column to be named `charges`.

## Exploratory Data Analysis (EDA)

The EDA workflow explores the dataset using summary statistics and visualizations. The analyses discussed in the project include:

- Distribution of numerical variables and insurance charges.
- Comparison of charges across smoking groups and regions.
- Investigation of the relationship between BMI and charges.
- Correlation analysis for numerical variables.
- Filtering the data by `region` and `smoker` to inspect selected subsets.

The correlation analysis is used to identify linear associations, not to prove causation. The project also investigates smoking and BMI together because the relationship between BMI and charges may differ across smoking groups.

## Data Preprocessing

The preprocessing notebook uses project helper functions:

- `src.data_loader.load_raw_data()` to load the raw dataset.
- `src.preprocessing.clean_data()` to apply the project's cleaning step.

The target is separated from the input features:

- `X`: all columns except `charges`.
- `y`: the `charges` column.

### Feature Engineering

Three additional features are created:

| Feature | Definition | Purpose |
|---|---|---|
| `bmi_obese` | `1` when `bmi >= 30`, otherwise `0` | Represents the BMI threshold used in the notebook |
| `smoker_obese` | `1` when `smoker == "yes"` and `bmi >= 30`, otherwise `0` | Represents the combination of smoking and BMI threshold |
| `age_sq` | `age ** 2` | Adds a squared age term to allow a nonlinear age pattern |

### Train/Test Split

The notebook splits the data into training and test sets using:

- `test_size=0.2`
- `random_state=42`
- `stratify=X["smoker"]`

Stratification preserves the smoking-category proportions more consistently across the two subsets.

### Encoding and Scaling

The notebook handles feature types separately:

- **Categorical features:** `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`.
- **Numerical features:** `StandardScaler`.
- **Binary engineered features:** retained as binary values and combined with the transformed features.

The encoder and scaler are fitted on the training data only, then applied to the test data. This avoids using test-set information when learning preprocessing parameters.

The transformed numerical, binary, and encoded categorical columns are concatenated to create `X_train_final` and `X_test_final`.

### Saved Preprocessing Artifacts

The notebook saves processed datasets under `data/processed/`:

- `X_train_final.pkl`
- `X_test_final.pkl`
- `y_train.pkl`
- `y_test.pkl`
- `X_train_raw.pkl`
- `X_test_raw.pkl`

It also saves reusable preprocessing objects and feature metadata under `models/`:

- `scaler.pkl`
- `encoder.pkl`
- `feature_config.pkl`

## Model Development and Evaluation

The project includes a model-development workflow and a Model Lab page for comparing regression models. The Streamlit application identifies **Ridge Regression** as the currently selected model.

The application displays regression evaluation measures including:

- **R²:** how much of the variation in the target is explained by the model.
- **RMSE:** the square root of the mean squared prediction error.
- **MAE:** the mean absolute prediction error.
- **Cross-validation:** used in the model-comparison workflow to assess performance across multiple folds.
- **Train/Test comparison:** helps inspect the generalization gap and possible overfitting.

Exact model-comparison tables, selected hyperparameters, and final evaluation values should be taken from the executed model-training notebook and saved reports. They are intentionally not hard-coded in this README.

## Streamlit Application

The Cost Lab application provides four main pages:

### 1. Home
A project overview with key dataset and model metrics, a summary of the workflow, and important findings.

### 2. Data Explorer
Allows users to explore the dataset through filters and visualizations, including distributions, smoking/BMI comparisons, and a correlation heatmap.

### 3. Model Lab
Presents model comparisons and evaluation information, including training/test metrics, tuning comparisons, and cross-validation results.

### 4. Predict
Supports prediction for:
- **One Person:** enter one person's feature values and estimate insurance charges.
- **Several People:** enter multiple records and predict charges for each row.
- **CSV Upload:** upload a CSV containing multiple records and receive predictions in an output file.

The main dataset is loaded by the application from the project's data files. The prediction CSV feature is separate: it allows users to submit records for batch prediction.

## Project Structure

The following is a conceptual structure based on the notebook and application workflow. Adjust file names to match the final repository:

```text
Cost-Lab/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── insurance.csv
│   └── processed/
│       ├── X_train_final.pkl
│       ├── X_test_final.pkl
│       ├── y_train.pkl
│       ├── y_test.pkl
│       ├── X_train_raw.pkl
│       └── X_test_raw.pkl
│
├── models/
│   ├── scaler.pkl
│   ├── encoder.pkl
│   └── feature_config.pkl
│
├── notebooks/
│   ├── EDA.ipynb
│   ├── Data_Preprocessing.ipynb
│   └── models.ipynb
│
├── src/
│   ├── data_loader.py
│   └── preprocessing.py
│
├── reports/
│
├── requirements.txt
└── README.md
```

This tree is illustrative; keep only paths and files that exist in the final repository.

## Installation

1. Clone or download the repository.
2. Create and activate a virtual environment.
3. Install the required packages:

```bash
pip install -r requirements.txt
```

If the repository does not yet include a `requirements.txt`, install the packages used by the project, including the versions needed for Streamlit, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, and joblib.

## Run the Application

Run the Streamlit app from the repository root, using the actual path to the application file:

```bash
streamlit run app/app.py
```

If your `app.py` is located elsewhere, update the command to match its location.

## Important Notes

- The prediction target is `charges`, so this is a **regression** task.
- The model is loaded from saved artifacts by the application; opening the app is not the same as retraining the model.
- The preprocessing objects used at prediction time must match those fitted during model development.
- The dataset contains a limited set of input variables and does not include a complete medical history.
- Correlation does not imply causation.
- Do not interpret model estimates as guaranteed real-world insurance prices.

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Future Improvements

- Add validation using newer or external insurance records.
- Monitor prediction errors on data that was not used during model development.
- Document the exact model comparison results and final hyperparameters.
- Add automated tests for input validation and prediction preprocessing.
