import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from freight_preprocessing import get_preprocessed_data

def evaluate_model(model, X_test, Y_test, model_name):
    preds = model.predict(X_test)
    mae = mean_absolute_error(Y_test, preds)
    mse = mean_squared_error(Y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(Y_test, preds) * 100

    print(f"\n{model_name} Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.2f}%")

def run_evaluation():
    # Get preprocessed data from the preprocessing module
    X_train, X_test, Y_train, Y_test = get_preprocessed_data()
    
    print("X_train:")
    print(X_train)
    print("\nX_test:")
    print(X_test)

    # Initialize models
    model1 = LinearRegression()
    model2 = DecisionTreeRegressor(random_state=42)
    model3 = RandomForestRegressor(random_state=42)

    # Train models
    model1.fit(X_train, Y_train)
    model2.fit(X_train, Y_train)
    model3.fit(X_train, Y_train)

    # Evaluate models
    evaluate_model(model1, X_test, Y_test, 'Linear Regression')
    evaluate_model(model2, X_test, Y_test, 'Decision Tree')
    evaluate_model(model3, X_test, Y_test, 'Random Forest')

    # Plot Linear Regression results
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test['Dollars'], Y_test, color='#f57a55', alpha=0.5, label='Actual Data')
    plt.plot(X_test['Dollars'], model1.predict(X_test), color='#7f1e5a', label='Linear Model')
    plt.xlabel('Dollars')
    plt.ylabel('Freight Cost')
    plt.title('Actual vs Predicted Freight (Linear Regression)')
    plt.legend()
    plt.show()

    # Predict on custom input data
    input_data = {
        "Quantity": [1000, 1000],
        "Dollars": [18500, 9000]
    }
    df = pd.DataFrame(input_data)
    
    print("\nPredictions for custom input data:")
    print(df)
    print("\nPredicted Freight:")
    print(model1.predict(df))

if __name__ == "__main__":
    run_evaluation()
