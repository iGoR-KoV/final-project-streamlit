from __future__ import annotations
import os
import streamlit as st
from joblib import load
import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Enhancement: cache model / dataset loading so it doesn't reload every rerun
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model(filename: str = "linear_regression_model.joblib"):
    """Load and cache a serialized regression model."""
    return load(filename)


@st.cache_data
def get_datasets():
    """Load and cache the initial datasets (X, y)."""
    X = load("X.joblib")
    y = load("y.joblib")
    return X, y


def available_models() -> dict:
    """
    Discover which model files are available on disk.

    Returns:
        dict: Mapping of display name -> filename.
    """
    candidates = {
        "Linear Regression": "linear_regression_model.joblib",
        "Ridge": "model_Ridge.joblib",
        "Lasso": "model_Lasso.joblib",
        "Decision Tree": "model_DecisionTree.joblib",
    }
    return {name: fn for name, fn in candidates.items() if os.path.exists(fn)}


def load_and_predict(X: ArrayLike, filename: str = "linear_regression_model.joblib") -> ArrayLike:
    """
    Deserialize the regression model and use it to predict on user provided data.

    Args:
        X (array-like): User provided data used for prediction.
        filename (str): Name of the file that stores the model.

    Returns:
        np.ndarray: Predicted value(s).
    """
    model = get_model(filename)
    return model.predict(X)


def create_streamlit_app():
    """
    Creates a Streamlit web application for making predictions
    with a simple regression model.
    """
    st.title("Simple Regression model prediction")

    # --- Enhancement: graceful error handling if files are missing ---
    models = available_models()
    if not models:
        st.error(
            "No model file found. Please run `python model.py` first "
            "to train and save the model."
        )
        return

    if not (os.path.exists("X.joblib") and os.path.exists("y.joblib")):
        st.error("Dataset files (X.joblib / y.joblib) are missing. Run `python model.py` first.")
        return

    # --- Enhancement: model selector in the sidebar ---
    st.sidebar.header("⚙️ Settings")
    model_name = st.sidebar.selectbox("Choose a model", list(models.keys()))
    filename = models[model_name]
    model = get_model(filename)

    # --- Enhancement: show model info / metrics in the sidebar ---
    X_data, y_data = get_datasets()
    r2 = model.score(X_data, y_data)
    st.sidebar.metric("R² on full dataset", f"{r2:.3f}")
    if hasattr(model, "coef_"):
        st.sidebar.write(f"**Coefficient:** {float(np.ravel(model.coef_)[0]):.2f}")
    if hasattr(model, "intercept_"):
        st.sidebar.write(f"**Intercept:** {float(model.intercept_):.2f}")

    # Feature input slider
    input_feature = st.slider(
        "Input Feature for Prediction",
        min_value=-3.0,
        max_value=3.0,
        value=0.0,
        step=0.01,
    )

    # --- Enhancement: initialize prediction history in session state ---
    if "history" not in st.session_state:
        st.session_state.history = []

    if st.button("Predict value"):
        try:
            prediction = load_and_predict([[input_feature]], filename)
            prediction_value = float(np.asarray(prediction).flatten()[0])

            st.success(f"Prediction: {prediction_value:.2f}")

            # Save to history
            st.session_state.history.append(
                {
                    "Model": model_name,
                    "Feature": round(input_feature, 2),
                    "Prediction": round(prediction_value, 2),
                }
            )

            # Visualize
            visualize_difference(input_feature, prediction, model)

        except Exception as e:  # defensive: any unexpected failure
            st.error(f"Something went wrong during prediction: {e}")

    # --- Enhancement: show prediction history table ---
    if st.session_state.history:
        st.subheader("📜 Prediction history")
        st.dataframe(st.session_state.history, use_container_width=True)
        if st.button("Clear history"):
            st.session_state.history = []


def visualize_difference(input_feature: float, prediction: ArrayLike, model=None):
    """
    Load the initial datasets, find the actual target closest to the input feature,
    compute the difference vs. the model prediction, and visualize everything.

    Enhancements:
        * draws the regression line
        * cleaner annotation placement
        * frees the figure memory afterwards

    Args:
        input_feature (float): User provided feature value.
        prediction (array-like): Predicted value.
        model: Optional trained model, used to draw the regression line.
    """
    X, y = get_datasets()

    prediction_value = float(np.asarray(prediction).flatten()[0])
    actual_target = float(y[_index_of_closest(X, input_feature)])
    difference = actual_target - prediction_value

    fig, ax = plt.subplots(figsize=(6, 4))

    # Dataset
    ax.scatter(X, y, color="grey", alpha=0.7, label="Dataset")

    # --- Enhancement: regression / model line ---
    if model is not None:
        x_line = np.linspace(np.min(X), np.max(X), 200).reshape(-1, 1)
        y_line = model.predict(x_line)
        ax.plot(x_line, y_line, color="green", linewidth=2, label="Model Line")

    # Actual & predicted points
    ax.scatter(input_feature, actual_target, color="blue", label="Actual Target", zorder=5)
    ax.scatter(input_feature, prediction_value, color="red", label="Predicted Target", zorder=5)

    # Dashed difference line
    ax.plot(
        [input_feature, input_feature],
        [actual_target, prediction_value],
        "k--",
    )

    # Annotate difference
    mid_y = (actual_target + prediction_value) / 2
    ax.annotate(
        f"Difference = {difference:.2f}",
        xy=(input_feature, mid_y),
        xytext=(input_feature + 0.15, mid_y),
        fontsize=9,
    )

    ax.set_title("Prediction vs Actual Target")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Target")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)  # free memory


def _index_of_closest(X: ArrayLike, k: float) -> int:
    """
    Returns the index of the element in `X` that is closest to the value `k`.

    Args:
        X (ArrayLike): An array-like object containing numerical data.
        k (float): Target value.

    Returns:
        int: Index of the closest element.
    """
    X = np.asarray(X)
    idx = (np.abs(X - k)).argmin()
    return int(idx)


if __name__ == "__main__":
    create_streamlit_app()