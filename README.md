# Predicting Freight Cost

This project predicts the freight cost for a vendor invoice based on quantity and total dollars. It aims to improve cost forecasting, budgeting, and vendor negotiation.

## Project Structure

* **`main.py`**: The main entry point. Runs both data exploration and model evaluation.
* **`freight_preprocessing.py`**: Handles loading data from the SQLite database (`inventory.db`), data exploration (EDA), visualizations, and feature engineering (calculating `freight_per_unit`). 
* **`freight_model_evaluation.py`**: Uses the preprocessed data to train multiple Machine Learning models (Linear Regression, Decision Tree, Random Forest) and evaluates their performance (MAE, RMSE, R2 Score).
* **`inventory.db`**: SQLite database containing inventory, vendor invoices, and purchase records.

## Requirements

You need Python 3 installed. Install the required packages using:

```bash
pip install -r requirements.txt
```

## How to Run

To run the full pipeline (Data Exploration followed by Model Evaluation):

```bash
python3 main.py
```

*Note: The script will open interactive charts. You must close each chart window to allow the script to proceed.*

You can also run the components individually:
* `python3 freight_preprocessing.py` (For just EDA and Data Viz)
* `python3 freight_model_evaluation.py` (For just Model Training & Evaluation)
