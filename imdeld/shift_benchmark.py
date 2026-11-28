"""Setup-only machine power by local weekday and clock hour for the IMDELD comparison."""
import numpy as np
import pandas as pd


def fit_shift_benchmark(machine_watts, mains_observed):
    """Both series must already share the verified local, timezone-aware 1 Hz grid."""
    if machine_watts.index.tz is None or not machine_watts.index.equals(mains_observed.index):
        raise ValueError("Expected aligned timestamps in factory local time")
    watts = machine_watts.where(mains_observed).dropna()
    if watts.empty:
        raise ValueError("No matched commissioning readings")
    return (watts.groupby([watts.index.dayofweek, watts.index.hour]).mean(),
            watts.groupby(watts.index.hour).mean(), watts.mean())


def predict_shift_benchmark(summary, index):
    cells, hours, fallback = summary
    pairs = pd.MultiIndex.from_arrays([index.dayofweek, index.hour])
    values = cells.reindex(pairs).to_numpy()
    by_hour = hours.reindex(index.hour).to_numpy()
    return np.where(np.isfinite(values), values, np.where(np.isfinite(by_hour), by_hour, fallback))


def normalized_daily_error(observed_kwh, predicted_kwh):
    """Daily energies must be on identical matched support, with missing estimates accounted for upstream."""
    obs, pred = map(np.asarray, (observed_kwh, predicted_kwh))
    if obs.shape != pred.shape or not np.isfinite(obs).all() or not np.isfinite(pred).all():
        raise ValueError("Invalid daily energy pair")
    return np.abs(pred - obs).sum() / obs.sum() if obs.sum() > 0 else np.nan
