import os
import numpy as np
import pytest

from app import _index_of_closest, load_and_predict, available_models


def test_index_of_closest_basic():
    assert _index_of_closest([1, 5, 10], 4) == 1
    assert _index_of_closest([1, 5, 10], 9) == 2
    assert _index_of_closest([1, 5, 10], 0) == 0


def test_index_of_closest_returns_int():
    idx = _index_of_closest([0.1, 0.5, 2.3], 0.4)
    assert isinstance(idx, int)


@pytest.mark.skipif(
    not os.path.exists("linear_regression_model.joblib"),
    reason="Model file not present; run model.py first.",
)
def test_load_and_predict_shape():
    result = load_and_predict([[1.0]])
    result = np.asarray(result).flatten()
    assert result.shape == (1,)
    assert np.isfinite(result[0])


@pytest.mark.skipif(
    not os.path.exists("linear_regression_model.joblib"),
    reason="Model file not present; run model.py first.",
)
def test_prediction_is_reasonable():
    # For scaled feature ~1.0, prediction should be a real number
    pred = float(np.asarray(load_and_predict([[1.0]])).flatten()[0])
    assert -500 < pred < 500


def test_available_models_returns_dict():
    result = available_models()
    assert isinstance(result, dict)