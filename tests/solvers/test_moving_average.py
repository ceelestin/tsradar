"""Tests for the MovingAverage baseline."""

import numpy as np

from benchmark_utils.adapters import ForecastResidualAdapter
from benchmark_utils.inputs import ForecastInput
from solvers.moving_average import Solver, _MovingAverageForecaster


def _point(series, cutoff, window, prediction_length=3):
    series = np.asarray(series, dtype=np.float64)
    if series.ndim == 1:
        series = series[:, None]
    forecaster = _MovingAverageForecaster(prediction_length, window)
    out = forecaster.predict(ForecastInput(x=[series], cutoff_indexes=[[cutoff]]))
    assert out.quantile_levels == (0.5,)
    return out.point[0][0]  # (H, C)


def test_flat_forecast_at_the_mean_of_the_window():
    np.testing.assert_allclose(_point(np.arange(10.0), 10, window=4), 7.5)


def test_reads_only_the_history():
    x = np.arange(10.0)
    other_future = x.copy()
    other_future[6:] = 100.0
    np.testing.assert_array_equal(
        _point(x, 6, window=3), _point(other_future, 6, window=3)
    )


def test_window_longer_than_the_history():
    np.testing.assert_allclose(_point([1.0, 3.0], 2, window=32), 2.0)


def test_channels_are_averaged_separately():
    x = np.column_stack([np.arange(6.0), np.full(6, 9.0)])
    np.testing.assert_allclose(_point(x, 6, window=2), [[4.5, 9.0]] * 3)


def test_missing_values_are_skipped():
    x = [1.0, 2.0, np.nan, 4.0, np.nan, np.nan]
    np.testing.assert_allclose(_point(x, 4, window=3), 3.0)  # mean(2, 4)
    # A window with nothing observed falls back to the whole history.
    np.testing.assert_allclose(_point(x, 6, window=2), 7 / 3)
    np.testing.assert_allclose(_point([np.nan, np.nan], 2, window=2), 0.0)


def test_infinite_values_are_skipped():
    np.testing.assert_allclose(_point([1.0, np.inf, 3.0], 3, window=3), 2.0)
    np.testing.assert_allclose(_point([5.0, -np.inf, np.inf], 3, window=2), 5.0)


def test_prediction_length_override():
    forecaster = _MovingAverageForecaster(prediction_length=3, window=2)
    out = forecaster.predict(
        ForecastInput(x=[np.arange(4.0)[:, None]], cutoff_indexes=[[4]]),
        prediction_length=5,
    )
    assert out.point[0].shape == (1, 5, 1)


def _run(task, **meta):
    solver = Solver.get_instance(window=32)
    solver.set_objective([np.zeros((10, 1))], None, task, **meta)
    solver.run(None)
    return solver.get_result()["model"]


def test_anomaly_detection_scores_distance_to_the_recent_level():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 0.1, (2000, 1))
    x[1500] += 5.0
    adapter = _run("anomaly_detection")
    assert isinstance(adapter, ForecastResidualAdapter)
    scores = adapter.predict(x)
    assert scores.shape == (2000,)
    assert int(np.argmax(scores)) == 1500
    assert np.median(scores[100:]) < 0.2


def test_forecasting_uses_the_dataset_horizon():
    forecaster = _run("forecasting", prediction_length=7)
    assert isinstance(forecaster, _MovingAverageForecaster)
    assert forecaster.prediction_length == 7
