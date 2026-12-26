import numpy as np
import pytest
import xarray as xr

from miniweather import metrics


def test_weight_lats():
    np.testing.assert_allclose(metrics.weight_lats([0, 60, 60]), [2 / 3, 1 / 6, 1 / 6])


@pytest.mark.parametrize("lats", [[-60, 0, 60], [0, 30, 60], [0, 0, 0]])
def test_weight_permutations(lats):
    w = metrics.weight_lats(lats)
    np.testing.assert_allclose(np.sum(w), 1.0)
    assert all(w >= 0)


@pytest.fixture
def truth():
    return xr.DataArray(
        [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
        dims=("time", "point"),
        coords={"lat": ("point", [0, 60, 60])},  # weights 2/3, 1/6, 1/6
    )


def test_rmse_perfect_forecast(truth):
    assert metrics.pred_rmse(truth, truth) == 0


@pytest.mark.parametrize("offset", [3, -3])
def test_rmse_constant_offset(truth, offset):
    np.testing.assert_allclose(metrics.pred_rmse(truth + offset, truth), 3)


def test_rmse_worked_example(truth):
    # weighted squared errors are 4 and 14, so the RMSE is sqrt(9)
    errors = np.array([[1, 2, 4], [4, 2, 4]])
    np.testing.assert_allclose(metrics.pred_rmse(truth + errors, truth), 3)


def test_acc_perfect_forecast(truth):
    clim = truth - np.array([2, -1, 1])
    np.testing.assert_allclose(metrics.pred_acc(truth, truth, clim), 1)


def test_acc_worked_example(truth):
    # anomalies are (2, -1, 1) for the truth and (1, -1, 0) for the forecast
    clim = truth - np.array([2, -1, 1])
    forecast = clim + np.array([1, -1, 0])
    np.testing.assert_allclose(
        metrics.pred_acc(forecast, truth, clim), 1.5 / np.sqrt(2.5)
    )


def test_acc_shuffled_forecast():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(1, 10_000))
    lats = np.linspace(-89, 89, 10_000)
    truth = xr.DataArray(
        values, dims=("time", "point"), coords={"lat": ("point", lats)}
    )
    forecast = truth.copy(data=rng.permutation(values, axis=1))
    clim = xr.zeros_like(truth)
    np.testing.assert_allclose(metrics.pred_acc(forecast, truth, clim), 0, atol=0.05)
