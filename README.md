# 🚚 Freight Cost Prediction — ML Pipeline

A machine learning pipeline that predicts freight costs from vendor invoice data using Quantity and Dollar amount as features, trained across three regression models.

---

## 📁 Project Structure

```
aiml_vendor_project/
│
├── main.py                      # Entry point — runs EDA + model evaluation
├── freight_preprocessing.py     # Data loading, EDA, visualizations, feature engineering
├── freight_model_evaluation.py  # Model training, evaluation, and predictions
├── freight.ipynb                # Jupyter Notebook version of the pipeline
├── inventory.db                 # SQLite database (not included in repo — see note below)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 📊 Dataset

The data comes from a SQLite database (`inventory.db`) containing vendor invoice records with the following key columns:

| Column     | Description                        |
|------------|------------------------------------|
| `Quantity`  | Number of units ordered            |
| `Dollars`   | Total dollar value of the invoice  |
| `Freight`   | Freight/shipping cost (target)     |

> ⚠️ **Note:** `inventory.db` is not included in this repository due to its large file size (404 MB). Please add it manually to the project root before running.

---

## 🧠 Models Used

| Model               | Library       |
|--------------------|---------------|
| Linear Regression   | scikit-learn  |
| Decision Tree       | scikit-learn  |
| Random Forest       | scikit-learn  |

Each model is evaluated using:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score**

---

## ⚙️ Requirements

Python 3.x is required. Install dependencies with:

```bash
pip install -r requirements.txt
```

**Dependencies:**
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

---

## ▶️ How to Run

**Full pipeline (EDA + Model Evaluation):**
```bash
python3 main.py
```

**Only EDA & Visualizations:**
```bash
python3 freight_preprocessing.py
```

**Only Model Training & Evaluation:**
```bash
python3 freight_model_evaluation.py
```

> 📌 The script opens interactive charts. Close each chart window to allow the script to continue.

---

## 📈 What the Pipeline Does

1. **EDA (`freight_preprocessing.py`)**
   - Loads vendor invoice data from SQLite
   - Generates a correlation heatmap and scatter plots
   - Engineers a new feature: `freight_per_unit = Freight / Quantity`
   - Analyzes freight cost differences between low and high quantity orders

2. **Model Evaluation (`freight_model_evaluation.py`)**
   - Splits data into 80/20 train/test sets
   - Trains Linear Regression, Decision Tree, and Random Forest models
   - Prints MAE, RMSE, and R² for each model
   - Plots actual vs predicted freight values (Linear Regression)
   - Runs predictions on custom sample inputs

---

## 🎯 Goal

To improve **cost forecasting**, **budgeting**, and **vendor negotiation** by accurately predicting freight costs based on order size and value.
