<div align="center">
<pre>
  ~^~^~^~
 /       \
/_________\
|  ___    |
| |_|_|   |
|         |
|  _      |
| | |   _*|
|_|_|__|_||
</pre>
  
# House Price Prediction using Regression Models

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Models: 5](https://img.shields.io/badge/Models-5-success.svg)
![Dataset](https://img.shields.io/badge/Dataset-Ames_Housing-orange.svg)

An industry-grade, end-to-end Machine Learning project to predict house prices using advanced regression techniques, featuring a FastAPI backend and a vintage-industrial themed Streamlit dashboard.

</div>

---

## 📖 Overview

This project demonstrates a complete machine learning lifecycle, from data generation and ingestion, through feature engineering and model training, to model serving and interactive visualization. It compares multiple regression models (Linear, Ridge, Lasso, Random Forest, XGBoost) and incorporates SHAP values for model interpretability.

### Problem Statement
Accurately predicting real estate values is crucial for buyers, sellers, and investors. This project aims to predict the final `SalePrice` of homes based on a rich set of features including living area, overall quality, year built, and neighborhood characteristics.

## 🏗️ Architecture

```text
[ Data Source ] --> [ data/generate_data.py ] --> (houses.parquet)
                                                       |
                                                       v
                                            [ src/features.py ]
                                            [ src/pipeline.py ]
                                                       |
                                                       v
[ CLI / Notebooks ] <---(Evaluation)-- [ src/train.py (Model Training) ]
                                                       |
                                                       v
                                           (models/*.joblib saved)
                                                       |
                                          +------------+-------------+
                                          |                          |
                                          v                          v
                              [ serving/app.py ]            [ dashboard.py ]
                              (FastAPI Backend)           (Streamlit Frontend)
                                          |                          |
                                          v                          v
                                    [ HTTP API ]               [ Web UI ]
```

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3.11 |
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **Modeling** | Scikit-learn, XGBoost, LightGBM |
| **Interpretability**| SHAP |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | Streamlit |
| **Visualization** | Plotly, Seaborn, Matplotlib |
| **Ops & Tooling** | Docker, Joblib, PyArrow |

## 📊 Dataset

The project is designed to work with the **Ames Housing Dataset** from Kaggle. By default, it includes a sophisticated synthetic data generator (`data/generate_data.py`) that creates 2,000 records with realistic statistical correlations to ensure the pipeline runs out-of-the-box.

## 🏆 Models & Results

*(Expected baseline performance on log-transformed data back-transformed to original scale)*

| Model | RMSE ($) | MAE ($) | R² Score |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | ~29,500 | ~20,000 | 0.88 |
| **Ridge** | ~29,200 | ~19,800 | 0.88 |
| **Lasso** | ~29,300 | ~19,900 | 0.88 |
| **Random Forest** | ~25,000 | ~17,500 | 0.91 |
| **XGBoost (Best)** | **~22,000** | **~15,500** | **0.93** |

## 🚀 How to Run

### Method 1: Command Line Interface (CLI)
1. Generate data: `python data/generate_data.py`
2. Train models: `python main.py --mode train`
3. Evaluate: `python main.py --mode evaluate`
4. Predict: 
   ```bash
   python main.py --mode predict --input '{"OverallQual": 7, "GrLivArea": 2000, "YearBuilt": 2010, "YearRemodAdd": 2010, "GarageCars": 2, "GarageArea": 500, "TotalBsmtSF": 1000, "FullBath": 2, "HalfBath": 1, "TotRmsAbvGrd": 8, "Neighborhood": "CollegeCr", "KitchenQual": "Gd"}'
   ```

### Method 2: Streamlit Dashboard
Launch the interactive visual analytics terminal:
```bash
python main.py --mode dashboard
```
*(Access at http://localhost:8501)*

### Method 3: FastAPI Backend
Start the REST API server:
```bash
python main.py --mode api
```
*(Access docs at http://localhost:8000/docs)*

## 📁 Project Structure

```text
House-Price-Prediction/
├── data/
│   └── generate_data.py          # Synthetic dataset generator
├── notebooks/
│   ├── 01_ingest.py
│   ├── 02_eda.py
│   └── 03_model_comparison.py
├── src/
│   ├── __init__.py
│   ├── features.py               # Feature engineering logic
│   ├── pipeline.py               # sklearn ColumnTransformer
│   ├── train.py                  # Training pipeline
│   ├── evaluate.py               # Evaluation metrics
│   └── predict.py                # Inference and SHAP logic
├── serving/
│   ├── app.py                    # FastAPI application
│   └── schemas.py                # Pydantic validation models
├── models/                       # Serialized .joblib models
├── outputs/                      # Saved EDA and evaluation plots
├── dashboard.py                  # Main Streamlit dashboard app
├── main.py                       # Unified CLI entrypoint
├── requirements.txt              # Pinned dependencies
├── Dockerfile                    # Containerization config
└── README.md                     # Project documentation
```

## 📸 Screenshots

*(Add screenshots here after running the dashboard)*
- [Dashboard Data Overview](images/screenshot1.png)
- [Feature Importance Lab](images/screenshot2.png)
- [What-If Simulator](images/screenshot3.png)

## 💡 Learning Outcomes

- Building a robust Scikit-learn `Pipeline` and `ColumnTransformer` to prevent data leakage.
- Implementing advanced gradient boosting (XGBoost) alongside traditional linear models.
- Handling skewed target variables using `log1p` and `expm1`.
- Explaining black-box models using `SHAP` (TreeExplainer and LinearExplainer).
- Deploying models via a high-performance ASGI framework (FastAPI).
- Creating professional, custom-styled data applications with Streamlit.

## 🗣️ Interview FAQ

**Q1: Why did you log-transform the target variable (SalePrice)?**
House prices typically follow a right-skewed log-normal distribution. Transforming it makes the target more normally distributed, which helps linear models perform better and stabilizes the variance of the residuals (homoscedasticity).

**Q2: How does your ColumnTransformer handle missing values?**
Numerical features use `SimpleImputer` with the median, followed by `PowerTransformer` (Yeo-Johnson) for normalization. Categorical features use `SimpleImputer` with the most frequent value, followed by `OneHotEncoder` ignoring unknown categories to handle unseen data in production gracefully.

**Q3: What is SHAP and why use it?**
SHAP (SHapley Additive exPlanations) is a game-theoretic approach to explain the output of any machine learning model. Unlike simple feature importance that only shows *magnitude*, SHAP shows the *direction* and *impact* of a feature on a specific prediction, building trust with end-users.

**Q4: How did you prevent data leakage?**
By using `sklearn.pipeline.Pipeline`. All transformations (imputation, scaling) are learned *only* on the training folds during cross-validation, and then applied to the validation folds. 

**Q5: Why choose FastAPI for serving?**
FastAPI is highly performant (ASGI based), provides automatic interactive documentation (Swagger UI), and uses Pydantic for strict data validation out-of-the-box, ensuring bad data is rejected before it hits the ML model.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome!

## 📄 License
This project is [MIT](LICENSE) licensed.
