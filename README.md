# Demand Forecast Lab

**Can a small shop forecast the next two weeks better than “repeat last week”?** This Python lab compares a learned ridge model with a weekly baseline for one fictional homewares item. It gives both models the same historical orders, and gives the ridge model one extra input a planner could realistically know: the promotion schedule.

![Actual orders, ridge forecasts and last-week baseline across six held-out blocks](examples/holdout.svg)

### Reproduce it

Python 3.12 and NumPy 2.3.5. No dataset downloads, credentials, API calls or GPU.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m demandlab demo
```

Open `output/holdout.svg` for the plot, `holdout.csv` for every forecast and origin, and `metrics.json` for scores overall and by fold, forecast lead and promo flag. The demo also exports a history and a planned calendar. To issue forecasts for dates with **no known demand**:

```bash
python -m demandlab predict --history output/history.csv --calendar output/next_calendar.csv --out output/future
```

Try your own history: `python -m demandlab backtest --history daily_orders.csv --horizon 7 --folds 4`. Expect one complete row per day; headers in exact order: `date,promo,units` (non-negative daily units; promo = 0 or 1). The planned calendar contains only `date,promo` and starts the day after the last observation. Choose a fresh output directory to keep previous results. Example output: [14-day forecast](examples/forecast.csv).

### Results, not promises

Seed 41; 392 generated daily observations; final 84 dates scored once each (2024-11-04 through 2025-01-26). Six expanding-window origins spaced 14 days apart. First fit sees 308 days, final fit sees 378. Numbers below are from the checked-in [out-of-sample predictions](examples/holdout.csv) and [metric report](examples/metrics.json).

| Model | MAE, units/day | RMSE, units/day | sMAPE |
|---|---:|---:|---:|
| Last observed week | 9.893 | 13.523 | 17.69% |
| Direct ridge, planned promotions | 4.969 | 6.372 | 9.44% |

Ridge cut mean absolute error by 49.8% **on this generated series**. On the 15 promotion dates, MAE was 6.44 rather than 17.73 units; on the other 69 dates, 4.65 rather than 8.19. The advantage was small in fold 2 (6.93 vs. 7.36). The simulator makes promotions predictable, so this is not evidence that the same model would save inventory costs at a retailer.

![MAE by forecast lead for both models](examples/lead-mae.svg)

Each pair of bars covers only six predictions, one per fold; small differences between leads are noisy.

### How it works

1. **Inputs** — [data.py](demandlab/data.py) generates weekly effects, slow drift, short-lived noise and planned campaigns. Separate seeded streams generate campaign timing and demand noise. The calendar is assumed fixed before the issue date; no historical calendar revisions are simulated.
2. **Point-in-time features** — [model.py](demandlab/model.py) uses the last available observation, 7/28-day means, the four most recent observed matching weekdays, target weekday and promo flags. For target day 10, it never looks at observed days 1–9 after the origin.
3. **Fit** — one ridge regression per lead; features standardised using that model's training rows only. Fixed penalty λ = 4; unpenalised intercept; negative predictions clipped to zero. At an issue date `T`, training pairs obey `origin + lead <= T`. The seasonal naïve comparator repeats the last **observed** seven days, including for leads 8–14.
4. **Backtest** — [evaluate.py](demandlab/evaluate.py) passes a sliced history and a future **calendar without units** to the predictor. Only after forecasting are predictions paired with actuals. Each fold retrains, eventually learning from earlier test blocks, just as a live system would.
5. **Scoring** — MAE is average absolute error; RMSE penalises large misses; sMAPE is the mean of `200 × |y − ŷ| / (|y| + |ŷ|)`, counting zero/zero as zero. These are point estimates, not probability intervals.

### Boundaries

- One series, dense daily observations, no stockouts, substitutions or supply constraints. Observed orders are not the same as unconstrained demand. No automatic filling of missing dates.
- The model sees promotions and the weekly comparator does not. This comparison evaluates an entire method and its information set, not the isolated causal effect of ridge or promotions.
- No uncertainty bands: calibration under changing promotions would need additional past forecast residuals and coverage checks. No feature or hyperparameter search against the reported tail.
- A real trial should use versioned promotion plans as known at each origin, data available at the time, a separate tuning period and a final untouched test window. Forecast error is not inventory or profit impact.

[Русский путеводитель: запуск, разбор и задания для собеседования](docs/LEARN_RU.md).

**Provenance.** All bundled observations, dates and forecasts represent generated examples; no customer records or external dataset are included. This is an AI-assisted educational portfolio prototype, not a production deployment or a claim of commercial forecasting experience.
