from __future__ import annotations
import streamlit as st
from joblib import load
import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt


def load_and_predict(X: ArrayLike, filename: str = "linear_regression_model.joblib") -> ArrayLike:
    """
    Deserialize and load the regression model and use it to predict on user provided data.

    This function takes a file name 'filename' that has a default value.
    It uses Joblib 'load' to load the model using the provided file name.
    When the model is loaded, call its `predict` method on provided data.

    Args:
        X (array-like): User provided data used for prediction.
        filename (str): Name of the file that is used to store the model.

    Returns:
        np.ndarray: Predicted value.
    """
    model = load(filename)
    y = model.predict(X)
    return y


def create_streamlit_app():
    """
    Creates a Streamlit web application for making predictions with a simple regression model.
    """
    # Streamlit app title
    st.title("Simple Regression model prediction")

    # User input for new prediction using a slider
    input_feature = st.slider(
        "Input Feature for Prediction",
        min_value=-3.0,
        max_value=3.0,
        value=0.0,
        step=0.01
    )

    # Button to make a prediction
    if st.button("Predict value"):
        # 1. Call load_and_predict (convert input to a matrix first)
        prediction = load_and_predict([[input_feature]])

        # 2. Display the prediction
        prediction_value = float(np.asarray(prediction).flatten()[0])
        st.write(f"Prediction: {prediction_value:.2f}")

        # 3. Call visualize_difference to display the plot
        visualize_difference(input_feature, prediction)


def visualize_difference(input_feature: float, prediction: ArrayLike):
    """
    Deserialize and load the initial datasets. Calculate the difference between actual data
    in the 'y' dataset and the predicted value for a given 'input_feature'.

    Visualize the difference by plotting the entire 'X' & 'y' as a Scatter plot. Then add
    a blue dot for the actual target, a red dot for the predicted target, a dashed line
    connecting them, and annotate the difference.

    Args:
        input_feature (float): User provided data used for prediction.
        prediction (array-like): Predicted value.
    """
    # Load the X and y datasets
    X_filename = "X.joblib"
    y_filename = "y.joblib"

    X = load(X_filename)
    y = load(y_filename)

    # Convert prediction to a single float value
    prediction_value = float(np.asarray(prediction).flatten()[0])

    # Find the actual target value closest to the input feature
    actual_target = float(y[_index_of_closest(X, input_feature)])

    # Calculate difference
    difference = actual_target - prediction_value

    # Visualization
    fig = plt.figure(figsize=(6, 4))

    # Plot the entire dataset (X, y) as grey dots
    plt.scatter(X, y, color='grey', label='Dataset')

    # Plot the actual target value as a blue dot
    plt.scatter(input_feature, actual_target, color='blue', label='Actual Target', zorder=5)

    # Plot the predicted target value as a red dot
    plt.scatter(input_feature, prediction_value, color='red', label='Predicted Target', zorder=5)

    # Display a legend
    plt.legend()

    # Set the title and axis labels
    plt.title('Prediction vs Actual Target')
    plt.xlabel('Feature')
    plt.ylabel('Target')

    # Enable grid
    plt.grid(True)

    # Draw a dashed line between the actual and predicted values
    plt.plot([input_feature, input_feature],
             [actual_target, prediction_value],
             'k--')

    # Annotate the difference, positioned halfway between the points
    mid_y = (actual_target + prediction_value) / 2
    plt.annotate(f'Difference = {difference:.2f}',
                 xy=(input_feature, mid_y),
                 xytext=(input_feature + 0.1, mid_y))

    st.pyplot(fig)

    # Free the figure's memory to avoid accumulation across reruns
    plt.close(fig)


# This is a helper function. No need to edit it
def _index_of_closest(X: ArrayLike, k: float) -> int:
    """
    Returns the index of the element in `X` that is closest to the value `k`.

    Args:
        X (ArrayLike): An array-like object containing numerical data.
        k (float): The target value to which the closest element in `X` is sought.

    Returns:
        int: The index of the element in `X` that is closest to the value `k`.
    """
    X = np.asarray(X)
    idx = (np.abs(X - k)).argmin()
    return idx


if __name__ == '__main__':
    create_streamlit_app()