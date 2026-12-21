# Bank Term Deposit Subscription Prediction

## Project overview

This project develops and evaluates machine-learning models to predict whether a bank customer is likely to subscribe to a term deposit. It uses the **Bank Marketing** dataset from a Portuguese banking institution and treats subscription prediction as a binary classification problem.

The primary prediction scenario is **before the current marketing call**. The goal is to use information available before outreach to help prioritize potential customers.

## Objectives

- Explore and understand the Bank Marketing dataset.
- Examine class imbalance and relationships between predictors and subscription.
- Build a leakage-aware preprocessing workflow.
- Compare Logistic Regression, K-Nearest Neighbors (KNN), Decision Tree, and Random Forest.
- Tune model settings, class weights, and the classification threshold using validation data.
- Evaluate the selected model on a held-out test set.

## Dataset

- **Dataset:** Bank Marketing (`bank-full.csv`)
- **Observations:** 45,211
- **Original input features:** 16
- **Target:** `y` (`yes` / `no`)
- **Source:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **License:** CC BY 4.0 (as stated by the dataset source)

The notebook downloads the dataset from UCI, so the raw CSV does not need to be committed to this repository.

## Prediction-time feature selection

The primary scenario is prediction before the current marketing call. Therefore, variables that are only known during or after the current campaign contact are excluded from the primary model, including:

- `duration` — only known after the call;
- `campaign` — number of contacts during the current campaign;
- `contact`, `day`, and `month` — details of the current contact.

The notebook engineers `previously_contacted` from `pdays` and replaces the special `pdays = -1` code with zero. The indicator preserves the distinction between customers with no previous contact and customers who were previously contacted.

## Workflow

1. Dataset acquisition and loading.
2. Data understanding and exploratory data analysis.
3. Data-quality checks and investigation of unknown categories.
4. Feature selection and feature engineering.
5. Stratified train/test split, followed by a validation split from the training data.
6. Preprocessing with `StandardScaler` for numerical features and `OneHotEncoder` for categorical features.
7. Model training and validation comparison: Logistic Regression, KNN, Decision Tree, and Random Forest.
8. Hyperparameter tuning, class weighting, and threshold selection.
9. Final model refit on the complete training set and one final evaluation on the held-out test set.

Preprocessing is included in scikit-learn pipelines so that transformations are fitted on training data rather than using information from validation or test data.

## Final model

The selected model is a class-weighted Random Forest with:

- `n_estimators=100`
- `max_depth=20`
- `min_samples_leaf=10`
- `class_weight="balanced"`
- `random_state=42`
- Classification threshold: `0.61`

The threshold was selected using validation data to balance subscriber detection and false-positive predictions.

## Final test results

The selected model was refitted on 36,168 training observations and evaluated on 9,043 held-out test observations.

| Metric | Test result |
|---|---:|
| Accuracy | 86.79% |
| Precision (subscriber class) | 42.66% |
| Recall (subscriber class) | 37.62% |
| F1-score (subscriber class) | 40.00% |
| Balanced accuracy | 65.46% |
| ROC-AUC | 73.69% |
| Average Precision | 38.91% |

Confusion matrix (rows = actual class; columns = predicted class; class order = `no`, `yes`):

| | Predicted no | Predicted yes |
|---|---:|---:|
| Actual no | 7,450 | 535 |
| Actual yes | 660 | 398 |

## Interpretation and limitations

The target is imbalanced: approximately 88.3% of observations are non-subscribers and 11.7% are subscribers. Consequently, accuracy alone is not sufficient. A majority-class classifier that predicts `no` for every customer would achieve about 88.3% accuracy while identifying no subscribers.

The final model identifies 398 of the 1,058 actual subscribers in the test set, while missing 660. Its precision indicates that some customers flagged as potential subscribers will not subscribe. These results show a useful but imperfect ability to identify the minority class.

The data represents historical campaigns from a Portuguese banking institution. Results should not be assumed to generalize to current campaigns, other banks, or Pakistan without external validation and potentially retraining.

## How to run

### Google Colab

1. Open the notebook in this repository.
2. Select **Open in Colab** (or use the Colab link in the repository once available).
3. Run the cells from top to bottom.
4. The notebook downloads and extracts the dataset from UCI.

### Local environment

1. Clone this repository.
2. Install the dependencies listed in `requirements.txt`.
3. Open the notebook using Jupyter Notebook or JupyterLab.
4. Run the cells from top to bottom.

```bash
git clone https://github.com/Khadija-Tanveer/bank-term-deposit-prediction.git
cd bank-term-deposit-prediction
python -m pip install -r requirements.txt
jupyter notebook
```

## Repository contents

- `Bank_Term_Deposit_Prediction_Project.ipynb` — complete project notebook.
- `README.md` — project overview, methodology, results, and instructions.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes common temporary and local files.

## Acknowledgement

Dataset: Moro, S., Cortez, P., & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31. Dataset hosted by the UCI Machine Learning Repository.
