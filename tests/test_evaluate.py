
import pytest

from src.evaluate import metrics

def test_mae():

    y_true = [1, 2, 3]
    y_pred = [2, 3, 4]

    results = metrics(y_true, y_pred)

    assert results["MAE"] == pytest.approx(1.0)

def test_rmse():

    y_true = [1, 2, 3]
    y_pred = [2, 3, 4]

    results = metrics(y_true, y_pred)

    assert results["RMSE"] == pytest.approx(1.0)

def test_perfect_predictions():

    y_true = [1, 2, 3]
    y_pred = [1, 2, 3]

    results = metrics(y_true, y_pred)

    assert results["MAE"] == pytest.approx(0.0)
    assert results["RMSE"] == pytest.approx(0.0)
    assert results["R2"] == pytest.approx(1.0)