from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np

from demandlab.data import Day, History, read_csv, synthetic, validate_calendar
from demandlab.evaluate import backtest, metrics, summary
from demandlab.model import features, fit_predict, seasonal_naive


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = synthetic(170)

    def test_feature_future_demand_never_read(self):
        y, cal = self.h.units, self.h.calendar
        origin, target = 42, 57
        a = features(y, cal, origin, target)
        np.testing.assert_array_equal(a, features(y[:origin+1], cal, origin, target))
        np.testing.assert_array_equal(a, features(y[:origin+1]+(99999,)*90, cal, origin, target))

    def test_calendar_target_day_and_same_weekday_anchor(self):
        cal, y = self.h.calendar, tuple(range(170))
        for lead in (1, 7, 8, 14, 20):
            origin = 60
            target = origin + lead
            x = features(y, cal, origin, target)
            anchor = x[4]
            self.assertLessEqual(anchor, origin)
            self.assertEqual(cal[anchor].date.weekday(), cal[target].date.weekday())
            self.assertEqual(x[6], cal[target].promo)
            self.assertEqual(x[3], anchor - 10.5)

    def test_perturb_holdout_no_effect_on_same_fold(self):
        y, cal = self.h.units, self.h.calendar
        cut = len(y)-14
        a = backtest(self.h,horizon=7,folds=2)
        b = backtest(History(cal, y[:cut]+tuple(v+1000 for v in y[cut:])),horizon=7,folds=2)
        for i in range(7):
            self.assertEqual(a[i]["ridge"], b[i]["ridge"])
            self.assertEqual(a[i]["naive"], b[i]["naive"])
            self.assertNotEqual(a[i]["actual"], b[i]["actual"])

    def test_nonoverlap_and_origin(self):
        from datetime import date
        rows = backtest(self.h,horizon=8,folds=3)
        self.assertEqual(len({r['date'] for r in rows}), 24)
        for row in rows:
            self.assertEqual((date.fromisoformat(row["date"])-date.fromisoformat(row["origin"])).days,row["lead"])
        self.assertEqual(set(summary(rows)["by_lead"]), {str(i) for i in range(1,9)})

    def test_repeat_last_week(self):
        hist = History(self.h.calendar[:20], tuple(range(20)))
        self.assertEqual(seasonal_naive(hist,17),list(range(13,20))*2+[13,14,15])

    def test_constant_signal(self):
        hist = History(self.h.calendar[:-5], (12.0,)*165)
        np.testing.assert_allclose(fit_predict(hist,self.h.calendar[-5:]), [12]*5)

    def test_learning_known_promo_signal(self):
        h = History(self.h.calendar[:150],tuple(10.+30*d.promo for d in self.h.calendar[:150]))
        day = self.h.calendar[150]
        a = fit_predict(h,[replace(day,promo=0)])[0]
        b = fit_predict(h,[replace(day,promo=1)])[0]
        self.assertGreater(b-a,20)

    def test_metrics_and_zeros(self):
        m = metrics([0,2,4],[0,4,0])
        self.assertAlmostEqual(m["mae"],2.)
        self.assertAlmostEqual(m["rmse"],(20/3)**.5)
        self.assertAlmostEqual(m["smape_pct"],(200/3+200)/3)
        self.assertEqual(metrics([0],[0])["smape_pct"],0.)

    def test_bad_inputs(self):
        day = self.h.calendar[0]
        for c in ([day,day],[day,Day(day.date+timedelta(days=2),0)],[replace(day,promo=2)]):
            with self.assertRaises(ValueError):
                validate_calendar(c)
        with self.assertRaises(ValueError):
            History((day,), (float('nan'),))
        with self.assertRaises(ValueError):
            fit_predict(self.h,[day])
        with self.assertRaises(ValueError):
            backtest(self.h,horizon=20,folds=8)

    def test_csv_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"hist.csv"
            for bad in ["date,units\n2024-01-01,3\n", "date,promo,units\n2024-01-01,0,-1\n",
                        "date,promo,units\n2024-01-01,0,1,extra\n"]:
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    read_csv(p,True)

    def test_synthetic_prefix_and_reproducibility(self):
        self.assertEqual(synthetic(60,1).units,synthetic(100,1).units[:60])
        self.assertNotEqual(synthetic(60,1).units,synthetic(60,2).units)

