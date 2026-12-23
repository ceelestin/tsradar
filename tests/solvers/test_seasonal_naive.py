"""Tests for the SeasonalNaive quantile fan (statsforecast-native intervals),
its period estimation and its anomaly detection."""

import numpy as np
from scipy.stats import norm

from benchmark_utils.adapters import ForecastResidualAdapter
from benchmark_utils.inputs import ForecastInput
from solvers.seasonal_naive import (
    QUANTILE_LEVELS,
    Solver,
    _SeasonalNaiveForecaster,
    estimate_period,
)


def _fan(hist, prediction_length, season_length, cutoffs=None):
    hist = np.asarray(hist, dtype=np.float64)
    if hist.ndim == 1:
        hist = hist[:, None]
    cutoff_indexes = [[hist.shape[0]]] if cutoffs is None else [list(cutoffs)]
    adapter = _SeasonalNaiveForecaster(
        prediction_length=prediction_length, season_length=season_length
    )
    out = adapter.predict(ForecastInput(x=[hist], cutoff_indexes=cutoff_indexes))
    assert out.quantile_levels == QUANTILE_LEVELS
    return out.quantiles[0]  # (n_cutoffs, H, C, Q)


Q_LO, Q_05, Q_HI = 0, 4, 8

# hist: [0, 1, 2, 3] with m=2 -> last season [2, 3], repeated over H=3
_HIST = [0.0, 1.0, 2.0, 3.0]
Z10 = norm.ppf(0.9)  # half-width of the 80% interval


def test_median_is_point_forecast():
    fan = _fan(_HIST, prediction_length=3, season_length=2)
    np.testing.assert_allclose(fan[0, :, 0, Q_05], [2.0, 3.0, 2.0])


def test_sigma_is_rms_seasonal_diff():
    # diffs at lag 2: (2-0)^2, (3-1)^2 -> sigma = sqrt(8/2) = 2
    # cycles over H=3: k = floor([0,1,2]/2) = [0,0,1] -> sigma_h = [2, 2, 2*sqrt(2)]
    fan = _fan(_HIST, prediction_length=3, season_length=2)
    np.testing.assert_allclose(
        fan[0, :, 0, Q_LO],
        [2.0 - Z10 * 2, 3.0 - Z10 * 2, 2.0 - Z10 * 2 * np.sqrt(2)],
    )


def test_fan_levels_nested_around_point():
    fan = _fan(_HIST, prediction_length=3, season_length=2)
    # lo(0.1) and hi(0.9) are symmetric around the point
    np.testing.assert_allclose(
        (fan[0, :, 0, Q_LO] + fan[0, :, 0, Q_HI]) / 2, fan[0, :, 0, Q_05]
    )
    widths = fan[0, 0, 0, :] - fan[0, 0, 0, Q_05]
    assert np.all(np.diff(widths[:5]) > 0)  # lo side grows towards 0.5
    assert np.all(np.diff(widths[5:]) > 0)  # hi side grows after 0.5


def test_short_context_degenerates_to_point():
    # history shorter than the season: no seasonal diff at all -> sigma 0
    fan = _fan([1.0, 2.0], prediction_length=3, season_length=12)
    np.testing.assert_allclose(fan[..., Q_LO], fan[..., Q_05])
    np.testing.assert_allclose(fan[..., Q_HI], fan[..., Q_05])
    np.testing.assert_allclose(fan[0, :, 0, Q_05], [1.0, 2.0, 1.0])


def test_constant_channel_has_zero_sigma():
    hist = np.column_stack([np.arange(4.0), np.array([9.0, 9.0, 9.0, 9.0])])
    fan = _fan(hist, prediction_length=2, season_length=2)
    np.testing.assert_allclose(fan[0, :, 1, Q_HI], [9.0, 9.0])
    # channel 0: sigma = 2 -> 0.9 = point + z(0.9) * 2
    np.testing.assert_allclose(fan[0, :, 0, Q_HI], [2.0 + Z10 * 2, 3.0 + Z10 * 2])


def test_season_length_1_spread_grows_with_step():
    # [0, 1, 2, 3], m=1: sigma = sqrt(3/3) = 1, sigma_h = 1*sqrt(1..H)
    fan = _fan([0.0, 1.0, 2.0, 3.0], prediction_length=3, season_length=1)
    np.testing.assert_allclose(fan[0, :, 0, Q_05], [3.0, 3.0, 3.0])
    np.testing.assert_allclose(fan[0, :, 0, Q_HI], 3.0 + Z10 * np.sqrt([1.0, 2.0, 3.0]))


def test_two_cutoffs_scored_separately():
    # cutoff 2: sigma 1, point 1 ; cutoff 4: sigma 1, point 3, spread
    # sqrt([1, 2]) over the two steps
    fan = _fan(_HIST, prediction_length=2, season_length=1, cutoffs=[2, 4])
    np.testing.assert_allclose(fan[0, 0, 0, Q_HI], 1.0 + Z10)
    np.testing.assert_allclose(fan[1, 0, 0, Q_HI], 3.0 + Z10)
    np.testing.assert_allclose(fan[1, 1, 0, Q_HI], 3.0 + Z10 * np.sqrt(2))


def test_context_length_keeps_last_steps():
    # Only the last 4 steps enter the spread: their seasonal diffs are 0.
    hist = np.array([[0.0], [9.0], [1.0], [1.0], [1.0], [1.0]])
    adapter = _SeasonalNaiveForecaster(
        prediction_length=1, season_length=1, context_length=4
    )
    out = adapter.predict(ForecastInput(x=[hist], cutoff_indexes=[[6]]))
    np.testing.assert_allclose(out.quantiles[0][0, 0, 0], 1.0)


# --- Period estimation and anomaly detection --------------------------------


def _periodic(n, period, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / period) + 0.05 * rng.standard_normal(n))[:, None]


def test_estimate_period_finds_short_and_long_periods():
    # Exact for short periods; long ones, seen over only about two cycles in
    # the 2048-step window, are found within 2%.
    for period in (5, 25, 100, 288, 900):
        found = estimate_period(_periodic(3000, period))
        assert abs(found - period) <= max(0, period // 50), (period, found)


def test_estimate_period_is_1_without_period():
    rng = np.random.default_rng(0)
    t = np.arange(3000.0)[:, None]
    assert estimate_period(rng.standard_normal((3000, 1))) == 1
    assert estimate_period(np.ones((3000, 1))) == 1
    assert estimate_period(0.01 * t) == 1  # trend
    assert estimate_period(np.cumsum(rng.standard_normal((3000, 1)), 0)) == 1
    assert estimate_period(_periodic(6, 3)) == 1  # too short to tell


def test_estimated_period_reads_only_the_history():
    x = _periodic(600, 25)
    other_future = x.copy()
    other_future[500:] = 100.0
    forecaster = _SeasonalNaiveForecaster(prediction_length=30, season_length=None)
    a, b = (
        forecaster.predict(ForecastInput(x=[s], cutoff_indexes=[[500]])).point[0]
        for s in (x, other_future)
    )
    np.testing.assert_array_equal(a, b)
    # The last period, repeated over the horizon.
    np.testing.assert_allclose(a[0, :, 0], np.tile(x[475:500, 0], 2)[:30])


def test_prediction_length_override():
    forecaster = _SeasonalNaiveForecaster(prediction_length=3, season_length=2)
    out = forecaster.predict(
        ForecastInput(x=[np.asarray(_HIST)[:, None]], cutoff_indexes=[[4]]),
        prediction_length=5,
    )
    np.testing.assert_allclose(out.point[0][0, :, 0], [2.0, 3.0, 2.0, 3.0, 2.0])


def _run(task, X_train, **meta):
    solver = Solver.get_instance(season_length="auto")
    solver.set_objective(X_train, None, task, **meta)
    solver.run(None)
    return solver.get_result()["model"]


def test_anomaly_detection_scores_forecast_errors():
    x = _periodic(3000, 25)
    x[2000] += 5.0
    adapter = _run("anomaly_detection", [x[:300]])
    assert isinstance(adapter, ForecastResidualAdapter)
    scores = adapter.predict(x)
    assert scores.shape == (3000,)
    # The spike is scored by its size. Seasonal naive may also replay it one
    # period later in the same forecast window, so it need not be the top one.
    assert scores[2000] > 4
    # Away from the spike, the estimated period forecasts the signal well.
    assert np.median(scores[200:]) < 0.2


def test_forecasting_keeps_the_dataset_seasonality():
    forecaster = _run("forecasting", [np.zeros((10, 1))], seasonality=7)
    assert isinstance(forecaster, _SeasonalNaiveForecaster)
    assert forecaster.season_length == 7
    assert forecaster.context_length is None
    # Without one, forecasting stays last-value persistence.
    assert _run("forecasting", [np.zeros((10, 1))]).season_length == 1
