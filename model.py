from __future__ import annotations
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from numpy.typing import ArrayLike
from joblib import dump


def train_regression_model(X_train: ArrayLike, y_train: ArrayLike) -> LinearRegression:
    """
    Train a linear regression model using the provided training data.

    Args:
        X_train (array-like): Training feature matrix.
        y_train (array-like): Target values for training.

    Returns:
        sklearn.linear_model.LinearRegression: Trained linear regression model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_all_models(X_train: ArrayLike, y_train: ArrayLike) -> dict:
    """
    Train several regression models for comparison.

    Args:
        X_train (array-like): Training feature matrix.
        y_train (array-like): Target values for training.

    Returns:
        dict: Mapping of model name -> trained model instance.
    """
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0),
        "DecisionTree": DecisionTreeRegressor(max_depth=4, random_state=42),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def save_regression_model(model, filename: str = "linear_regression_model.joblib"):
    """
    Serialize and save a regression model with Joblib.

    Args:
        model: Trained regression model to be saved.
        filename (str): Name of the file used to store the model.
    """
    dump(model, filename)


def evaluate_regression_model(model, X_test: ArrayLike, y_test: ArrayLike) -> dict:
    """
    Evaluate the performance of a regression model on test data.

    Calculates MSE, RMSE and R^2, prints them, and returns them as a dict.

    Args:
        model: Trained regression model to be evaluated.
        X_test (array-like): Test feature matrix.
        y_test (array-like): Test target values.

    Returns:
        dict: Metrics {'mse', 'rmse', 'r2'}.
    """
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error: {mse}")
    print(f"Root Mean Squared Error: {rmse}")
    print(f"R2 Score: {r2}")

    return {"mse": mse, "rmse": rmse, "r2": r2}


def save_initial_datasets(X: ArrayLike, y: ArrayLike):
    """
    Serialize and save the datasets with Joblib.

    Args:
        X (array-like): Feature matrix.
        y (array-like): Target values.
    """
    dump(X, "X.joblib")
    dump(y, "y.joblib")


if __name__ == '__main__':
    # Generate a dataset
    X, y = make_regression(n_samples=100, n_features=1, noise=20, random_state=42)

    # Scale feature X to range -3..3
    X = np.interp(X, (X.min(), X.max()), (-3, 3))

    # Split the dataset into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train the main linear regression model
    model = train_regression_model(X_train, y_train)

    # Evaluate the model
    evaluate_regression_model(model, X_test, y_test)

    # Save the model and datasets
    save_regression_model(model)
    save_initial_datasets(X, y)

    # --- Enhancement: train and save several models for comparison ---
    all_models = train_all_models(X_train, y_train)
    print("\nModel comparison on test set:")
    for name, m in all_models.items():
        metrics = evaluate_regression_model(m, X_test, y_test)
        save_regression_model(m, f"model_{name}.joblib")
        print(f"  {name}: R2={metrics['r2']:.3f}, RMSE={metrics['rmse']:.2f}\n")