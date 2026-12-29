"""Direct horizon-specific ridge regression; no use of post-origin demand."""

import numpy as np


LOOKBACK = 28
MIN_SAMPLES = 28
RIDGE = 4.0


def features(y, days, origin, target):
    """All demand values consumed end at origin (inclusive); promos are planned."""
    if not (LOOKBACK - 1 <= origin < target < len(days)) or origin >= len(y):
        raise ValueError("invalid origin, history, or calendar")
    ref = origin - (days[origin].date.weekday() - days[target].date.weekday()) % 7
    same_day = [y[ref - i * 7] for i in range(4)]
    return [np.mean(y[origin-6:origin+1]), np.mean(y[origin-27:origin+1]),
            y[origin], np.mean(same_day), y[ref], days[ref].promo, days[target].promo,
            *[int(days[target].date.weekday() == w) for w in range(1, 7)]]


def fit_predict(history, future):
    """Forecast each future date directly. Labels available to fit stop at origin."""
    from .data import validate_calendar

    y, past = history.units, history.calendar
    days = past + tuple(future)
    validate_calendar(days)
    horizon = len(future)
    if not horizon or len(y) < LOOKBACK + horizon + MIN_SAMPLES - 1:
        raise ValueError("not enough history or empty forecast horizon")
    end = len(y) - 1
    forecasts = []
    for h in range(1, horizon + 1):
        # t+h <= end: prevent training labels from crossing the issue date.
        origins = range(LOOKBACK - 1, end - h + 1)
        X = np.asarray([features(y, days, t, t+h) for t in origins], dtype=float)
        labels = np.asarray([y[t+h] for t in origins], dtype=float)
        mean, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd < 1e-10] = 1.0
        z = (X - mean) / sd
        bias = labels.mean()
        beta = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]), z.T @ (labels - bias))
        x = (features(y, days, end, end+h) - mean) / sd
        forecasts.append(max(0.0, float(bias + x @ beta)))
    return forecasts


def seasonal_naive(history, horizon):
    if len(history.units) < 7 or horizon < 1:
        raise ValueError("need a week of history and a positive horizon")
    # Repeat last observed week, not the actual previous week from the test window.
    return [float(history.units[-7 + k % 7]) for k in range(horizon)]
