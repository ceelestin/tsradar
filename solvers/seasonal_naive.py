"""Seasonal-naive forecasting baseline.

The forecast at horizon ``h`` is the value observed ``season_length`` steps
ago: for forecast index ``i`` (0-based within the horizon), the prediction
is ``hist[-season_length + (i mod season_length)]``. When the available
history is shorter than ``season_length``, the pattern falls back to
whatever history exists.

A common, calibrated baseline for any dataset with a known seasonal
period. With ``season_length=1`` it collapses to last-value persistence.
When the dataset gives no period (the anomaly detection ones), it is
estimated at each forecast from the history alone, see ``estimate_period``.

Anomaly detection scores each step by the error of this forecast, through
the same ``ForecastResidualAdapter`` as the foundation models: it is the
floor a model must beat.

Besides the 0.5 (median = point forecast), the adapter emits a 9-level
quantile fan (0.1 to 0.9) replicating the native prediction intervals of
``statsforecast.SeasonalNaive`` (the GIFT-Eval official baseline): per
channel, ``sigma`` is the RMS of the in-sample one-step seasonal
differences ``y[t] - y[t - season_length]``, the spread at step ``i``
(0-based forecast index) is ``sigma_h = sigma * sqrt(k + 1)`` with
``k = floor(i / season_length)`` repeated cycles, and level ``q`` sits
at ``mean +/- norm.ppf(max(q, 1 - q)) * sigma_h``. The level 0.5 matches
the native ``lo-0``/``hi-0`` columns, i.e. the point itself.
"""

import numpy as np
from benchopt import BaseSolver
from scipy.stats import norm

from benchmark_utils.adapters import ForecastResidualAdapter
from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.inputs import ForecastInput
from benchmark_utils.outputs import ForecastOutput

SUPPORTED_TASKS = {"forecasting", "anomaly_detection"}

# Period estimation when the dataset gives none, on the last PERIOD_WINDOW
# steps: the highest autocorrelation after it first falls below zero, up to
# half the window, if it is above MIN_AUTOCORR. A series whose
# autocorrelation never falls below zero (trend, random walk) has no period.
# Without a period, the forecast is the last value.
PERIOD_WINDOW = 2048
MIN_AUTOCORR = 0.1

# GIFT-Eval leaderboard distributional metrics (gluonts
# MeanWeightedSumQuantileLoss) use a 0.1..0.9 fan.
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def estimate_period(hist):
    """Dominant period of a ``(T, C)`` history, 1 if it has none.

    Reads only ``hist``, so it cannot leak the forecast window. The
    autocorrelation is averaged over channels, as one period serves them all.
    """
    hist = np.asarray(hist, dtype=np.float64)[-PERIOD_WINDOW:]
    n = hist.shape[0]
    if n < 8:
        return 1
    centered = np.nan_to_num(hist - np.nanmean(hist, axis=0))
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spectrum = np.fft.rfft(centered, nfft, axis=0)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), nfft, axis=0)[: n // 2 + 1]
    var = acf[0]
    keep = var > 0  # constant channels have no period
    if not keep.any():
        return 1
    acf = (acf[:, keep] / var[keep]).mean(axis=1)
    below = np.flatnonzero(acf < 0)
    if below.size == 0:
        return 1
    start = max(int(below[0]), 2)
    if start >= acf.size:
        return 1
    lag = start + int(np.argmax(acf[start:]))
    return lag if acf[lag] > MIN_AUTOCORR else 1


class _SeasonalNaiveForecaster(BaseTSFMAdapter):
    """Repeat the last ``season_length`` observations to fill the horizon
    with a normal-quantile fan around each point."""

    def __init__(
        self,
        prediction_length: int,
        season_length: int | None,
        context_length: int | None = None,
    ):
        # season_length None: estimated from each history (estimate_period).
        if season_length is not None and season_length < 1:
            raise ValueError(f"season_length must be >= 1, got {season_length}")
        self.prediction_length = prediction_length
        self.season_length = season_length
        self.context_length = context_length
        levels = np.asarray(QUANTILE_LEVELS)
        # statsforecast native CI half-width: the interval of width
        # round(200 * (max(q, 1-q) - 0.5)) percent around the mean is the
        # normal quantile at max(q, 1-q); quantiles below 0.5 take the lo
        # side, above 0.5 the hi side.
        self._z = norm.ppf(np.maximum(levels, 1 - levels))  # (Q,)
        self._sign = np.where(levels < 0.5, -1.0, 1.0)[None, None, :]  # (1,1,Q)

    def predict(
        self, x: ForecastInput, prediction_length: int | None = None
    ) -> ForecastOutput:
        # ForecastResidualAdapter asks for its own horizon at each cutoff.
        horizon = prediction_length or self.prediction_length
        quantiles = []
        for series, cutoffs in zip(x.x, x.cutoff_indexes):
            series = np.asarray(series)
            C = series.shape[1] if series.ndim == 2 else 1
            fan = np.empty((len(cutoffs), horizon, C, len(QUANTILE_LEVELS)))
            for k, cutoff in enumerate(cutoffs):
                hist = series[:cutoff]
                if self.context_length is not None:
                    hist = hist[-self.context_length :]
                n = hist.shape[0]
                m = self.season_length or estimate_period(hist)
                season = min(m, n)
                pattern = hist[-season:]
                reps = int(np.ceil(horizon / season))
                point = np.tile(pattern, (reps, 1))[:horizon]
                if n > m:
                    resid = hist[m:] - hist[: n - m]
                    sigma = np.sqrt(np.nansum(resid * resid, axis=0) / (n - m))
                else:
                    sigma = np.zeros(C)
                k_cycle = np.floor(np.arange(horizon) / m)
                sigma_h = sigma[None, :] * np.sqrt(k_cycle + 1)[:, None]  # (H, C)
                fan[k] = (
                    point[:, :, None]
                    + self._sign * self._z[None, None, :] * sigma_h[:, :, None]
                )
            quantiles.append(fan)
        return ForecastOutput(quantiles=quantiles, quantile_levels=QUANTILE_LEVELS)


class Solver(BaseSolver):
    """Seasonal-naive baseline.

    Parameters
    ----------
    season_length : int or "auto"
        Number of past steps to repeat. ``1`` recovers last-value
        persistence. ``"auto"`` (the default) uses
        ``meta["baseline_seasonality"]`` and ``meta["baseline_context_length"]``,
        else the dataset's seasonality and the full history. A dataset that
        gives no seasonality (anomaly detection) gets a period estimated from
        the history at each forecast.
    """

    name = "SeasonalNaive"
    tags = ["baseline"]

    requirements = []

    parameters = {
        "season_length": ["auto"],
    }

    def skip(self):
        reason = None
        if self.dataset_.task not in SUPPORTED_TASKS:
            reason = f"SeasonalNaive does not support task={self.dataset_.task!r}"
        return reason

    def set_objective(self, X_train, y_train, task, **meta):
        self.task = task
        self.X_train = X_train
        self.y_train = y_train
        self.meta = meta

    def run(self, _):
        season_length = self.season_length
        context_length = None
        is_ad = self.task == "anomaly_detection"
        if season_length == "auto":
            # AD datasets give no seasonality: estimate it (None). A
            # forecasting dataset without one keeps last-value persistence.
            season_length = self.meta.get(
                "baseline_seasonality",
                self.meta.get("seasonality", None if is_ad else 1),
            )
            context_length = self.meta.get("baseline_context_length")
        if is_ad and context_length is None:
            # Only the point forecast is scored. Without this bound, the
            # spread of the fan reads the whole history at every cutoff,
            # quadratic in the length of the long ECG/SVDB records.
            context_length = max(PERIOD_WINDOW, 2 * (season_length or 0))
        forecaster = _SeasonalNaiveForecaster(
            prediction_length=self.meta.get("prediction_length", 1),
            season_length=season_length,
            context_length=context_length,
        )
        if is_ad:
            self._adapter = ForecastResidualAdapter(forecaster)
        else:
            self._adapter = forecaster

    def get_result(self):
        return {"model": self._adapter}
