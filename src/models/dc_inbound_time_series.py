"""Leakage-safe univariate time-series candidates for DC inbound forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd

TIME_SERIES_CANDIDATES = ("SeasonalNaive", "HoltWinters", "SARIMAX", "Prophet")
ORIGIN_COLUMNS = ("dc_id", "category_id", "forecast_date", "prediction_at", "forecast_horizon")


def load_daily_actuals(raw_dir: Path) -> pd.DataFrame:
    path = Path(raw_dir) / "daily_inbound_actuals.csv"
    actuals = pd.read_csv(
        path,
        usecols=["dc_id", "category_id", "calendar_date", "received_cases"],
        parse_dates=["calendar_date"],
    )
    if actuals[["dc_id", "category_id", "calendar_date", "received_cases"]].isna().any().any():
        raise ValueError(f"{path.name} contains missing identifiers, dates, or receipt quantities.")
    if actuals.duplicated(["dc_id", "category_id", "calendar_date"]).any():
        raise ValueError(f"{path.name} contains duplicate DC/category/date rows.")
    if actuals.received_cases.lt(0).any():
        raise ValueError(f"{path.name} contains negative receipt quantities.")
    return actuals


def _holt_winters(history: pd.Series, steps: int) -> float:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    fitted = ExponentialSmoothing(
        history.astype(float),
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    ).fit(
        optimized=False,
        smoothing_level=.2,
        smoothing_trend=.05,
        smoothing_seasonal=.1,
        damping_trend=.98,
    )
    return float(fitted.forecast(steps).iloc[-1])


def _sarimax(history: pd.Series, steps: int) -> float:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    fitted = SARIMAX(
        history.astype(float),
        order=(1, 0, 0),
        seasonal_order=(1, 0, 0, 7),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=50)
    return float(fitted.forecast(steps).iloc[-1])


def _prophet(history: pd.Series, steps: int) -> float:
    from prophet import Prophet

    training = history.rename("y").rename_axis("ds").reset_index()
    model = Prophet(
        growth="linear",
        weekly_seasonality=True,
        yearly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="additive",
        uncertainty_samples=0,
    )
    model.fit(training)
    future_dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
    forecast = model.predict(pd.DataFrame({"ds": future_dates}))
    return float(forecast.yhat.iloc[-1])


def _forecast_one(name: str, series: pd.Series, target_date: pd.Timestamp,
                  prediction_at: pd.Timestamp, horizon: int) -> float:
    if (target_date - prediction_at.normalize()).days != horizon:
        raise ValueError("Time-series forecast horizon does not match the T-1/T-7 prediction cutoff.")
    history_end = prediction_at.normalize() - pd.Timedelta(days=1)
    history = series.loc[:history_end].asfreq("D")
    if history.empty or history.index[-1] != history_end:
        raise ValueError(
            f"Daily actual history for {name} must be complete through {history_end.date()}."
        )
    if len(history) < 28 or history.isna().any():
        raise ValueError(f"Time-series candidates need at least 28 complete daily observations ({name}).")
    steps = (target_date - history_end).days
    if steps != horizon + 1:
        raise ValueError("Time-series models must forecast from the last completed day to the same target date.")

    if name == "SeasonalNaive":
        prior_same_weekday = target_date - pd.Timedelta(days=7 * ((horizon + 7) // 7))
        value = float(history.loc[prior_same_weekday])
    elif name == "HoltWinters":
        value = _holt_winters(history, steps)
    elif name == "SARIMAX":
        value = _sarimax(history, steps)
    elif name == "Prophet":
        value = _prophet(history, steps)
    else:
        raise ValueError(f"Unknown time-series candidate: {name}")
    if not np.isfinite(value):
        raise ValueError(f"{name} produced a non-finite forecast.")
    return max(0.0, value)


def predict_time_series_candidates(
    examples: pd.DataFrame,
    daily_actuals: pd.DataFrame,
    candidates: tuple[str, ...] = TIME_SERIES_CANDIDATES,
) -> dict[str, pd.Series]:
    required = set(ORIGIN_COLUMNS)
    if not required.issubset(examples.columns):
        raise ValueError(f"Forecast examples are missing: {', '.join(sorted(required - set(examples.columns)))}")
    if not set(candidates).issubset(TIME_SERIES_CANDIDATES):
        raise ValueError("Unknown time-series candidate requested.")
    if examples.empty:
        return {name: pd.Series(dtype=float, index=examples.index) for name in candidates}

    actuals = daily_actuals.copy()
    actuals["calendar_date"] = pd.to_datetime(actuals.calendar_date, format="ISO8601")
    actuals["dc_id"] = actuals.dc_id.astype(str)
    actuals["category_id"] = actuals.category_id.astype(str)
    series_by_key = {
        (dc_id, category_id): rows.set_index("calendar_date").received_cases.sort_index().astype(float)
        for (dc_id, category_id), rows in actuals.groupby(["dc_id", "category_id"], sort=False)
    }
    origins = examples.copy()
    origins["dc_id"] = origins.dc_id.astype(str)
    origins["category_id"] = origins.category_id.astype(str)
    origins["forecast_date"] = pd.to_datetime(origins.forecast_date, format="ISO8601")
    origins["prediction_at"] = pd.to_datetime(origins.prediction_at, format="ISO8601")
    positions = origins.groupby(list(ORIGIN_COLUMNS), sort=False, dropna=False).indices
    predictions = {name: np.empty(len(examples), dtype=float) for name in candidates}

    for key, row_positions in positions.items():
        dc_id, category_id, forecast_date, prediction_at, horizon = key
        series = series_by_key.get((dc_id, category_id))
        if series is None:
            raise ValueError(f"No daily receipt history for DC {dc_id}, category {category_id}.")
        target_date = pd.Timestamp(forecast_date).normalize()
        cutoff = pd.Timestamp(prediction_at)
        for name in candidates:
            try:
                value = _forecast_one(name, series, target_date, cutoff, int(horizon))
            except (KeyError, RuntimeError, ValueError) as error:
                raise ValueError(
                    f"{name} failed for DC {dc_id}, category {category_id}, "
                    f"target {target_date.date()}, horizon T-{int(horizon)}: {error}"
                ) from error
            predictions[name][row_positions] = value

    return {
        name: pd.Series(values, index=examples.index, name=name)
        for name, values in predictions.items()
    }
