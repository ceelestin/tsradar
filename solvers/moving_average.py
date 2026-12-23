"""Moving-average forecasting baseline.

The forecast is flat: the mean of the last ``window`` observed values, per
channel, at every step of the horizon. On a history shorter than the window,
it is the mean of the whole history, which lags behind a trend (e.g. on
yearly series). Missing and infinite values are skipped; a window with none
observed falls back to the mean of the whole history, then to 0.

Anomaly detection scores each step by the error of this forecast, through
the same ``ForecastResidualAdapter`` as the foundation models: a step far
from the recent level scores high. It is a floor a model must beat.
"""

import warnings

import numpy as np
from benchopt import BaseSolver

from benchmark_utils.adapters import ForecastResidualAdapter
from benchmark_utils.adapters.base import BaseTSFMAdapter
from benchmark_utils.inputs import ForecastInput
from benchmark_utils.outputs import ForecastOutput

SUPPORTED_TASKS = {"forecasting", "anomaly_detection"}


def _level(hist, window):
    """Mean of the last ``window`` steps of a ``(T, C)`` history, per channel."""
    hist = np.where(np.isfinite(hist), hist, np.nan)
    with warnings.catch_warnings():
        # All-NaN slices are handled below.
        warnings.simplefilter("ignore", RuntimeWarning)
        level = np.nanmean(hist[-window:], axis=0)
        missing = np.isnan(level)
        if missing.any():
            level[missing] = np.nanmean(hist[:, missing], axis=0)
    return np.nan_to_num(level)


class _MovingAverageForecaster(BaseTSFMAdapter):
    """Flat forecast at the mean of the last ``window`` steps."""

    def __init__(self, prediction_length: int, window: int):
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.prediction_length = prediction_length
        self.window = window

    def predict(
        self, x: ForecastInput, prediction_length: int | None = None
    ) -> ForecastOutput:
        # ForecastResidualAdapter asks for its own horizon at each cutoff.
        horizon = prediction_length or self.prediction_length
        quantiles = []
        for series, cutoffs in zip(x.x, x.cutoff_indexes):
            series = np.asarray(series, dtype=np.float64)
            if series.ndim == 1:
                series = series[:, None]
            preds = np.empty((len(cutoffs), horizon, series.shape[1]))
            for k, cutoff in enumerate(cutoffs):
                preds[k] = _level(series[:cutoff], self.window)[None, :]
            quantiles.append(preds[..., None].astype(np.float32))
        return ForecastOutput(quantiles=quantiles, quantile_levels=(0.5,))


class Solver(BaseSolver):
    """Moving-average baseline.

    Parameters
    ----------
    window : int
        Number of past steps averaged into the forecast, or the whole history
        when it is shorter. Fixed beforehand, not tuned on the benchmark's
        datasets.
    """

    name = "MovingAverage"
    tags = ["baseline"]

    requirements = []

    parameters = {
        "window": [32],
    }

    def skip(self):
        reason = None
        if self.dataset_.task not in SUPPORTED_TASKS:
            reason = f"MovingAverage does not support task={self.dataset_.task!r}"
        return reason

    def set_objective(self, X_train, y_train, task, **meta):
        self.task = task
        self.X_train = X_train
        self.y_train = y_train
        self.meta = meta

    def run(self, _):
        forecaster = _MovingAverageForecaster(
            prediction_length=self.meta.get("prediction_length", 1),
            window=self.window,
        )
        if self.task == "anomaly_detection":
            self._adapter = ForecastResidualAdapter(forecaster)
        else:
            self._adapter = forecaster

    def get_result(self):
        return {"model": self._adapter}
