"""Rolling blocks with non-overlapping targets and point-forecast metrics."""

from math import sqrt
from statistics import mean

from .data import History
from .model import LOOKBACK, MIN_SAMPLES, fit_predict, seasonal_naive


def metrics(actual, predicted):
    if len(actual) != len(predicted) or not actual:
        raise ValueError("need matched non-empty vectors")
    differences = [abs(a-p) for a, p in zip(actual, predicted)]
    smape = [200*d/(abs(a)+abs(p)) if a or p else 0
             for (a, p), d in zip(zip(actual, predicted), differences)]
    return {"mae": mean(differences), "rmse": sqrt(mean(d*d for d in differences)),
            "smape_pct": mean(smape)}


def backtest(history, horizon=14, folds=6):
    n = len(history.units)
    if horizon <= 0 or folds <= 0 or n-folds*horizon < LOOKBACK+horizon+MIN_SAMPLES-1:
        raise ValueError("insufficient history for requested folds and horizon")
    rows = []
    for k in range(folds):
        cut = n-(folds-k)*horizon
        past = History(history.calendar[:cut], history.units[:cut])
        future = history.calendar[cut:cut+horizon]
        predictions = fit_predict(past, future)
        naive = seasonal_naive(past, horizon)
        for j, (day, ml, base) in enumerate(zip(future, predictions, naive)):
            rows.append({"fold": k+1, "origin": past.calendar[-1].date.isoformat(),
                         "date": day.date.isoformat(), "lead": j+1, "promo": day.promo,
                         "actual": history.units[cut+j], "ridge": ml, "naive": base})
    return rows


def summary(rows):
    def score(sub):
        return {m: metrics([r["actual"] for r in sub], [r[m] for r in sub])
                for m in ("ridge", "naive")}
    return {"overall": score(rows),
            "by_fold": {str(k): score([r for r in rows if r["fold"] == k])
                        for k in sorted({r["fold"] for r in rows})},
            "by_promo": {str(k): score([r for r in rows if r["promo"] == k])
                         for k in sorted({r["promo"] for r in rows})},
            "by_lead": {str(k): score([r for r in rows if r["lead"] == k])
                        for k in sorted({r["lead"] for r in rows})}}
