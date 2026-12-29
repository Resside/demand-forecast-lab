"""Round-trip acceptance test for the public entry points."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "demandlab", *map(str, args)],
                          text=True, capture_output=True)


class EntryPointTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as work:
            demo, future, custom = (Path(work)/name for name in ("demo","future","custom"))
            result = run_cli("demo","--out",demo,"--horizon",3,"--folds",2)
            self.assertEqual(result.returncode,0,result.stderr)
            for filename in ("holdout.svg","lead-mae.svg"):
                ElementTree.parse(demo/filename)
            result = run_cli("backtest","--history",demo/"history.csv","--horizon",3,
                             "--folds",2, "--out",custom)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads((demo/"metrics.json").read_text()),
                             json.loads((custom/"metrics.json").read_text()))
            result = run_cli("predict","--history",demo/"history.csv",
                             "--calendar",demo/"next_calendar.csv","--out",future)
            self.assertEqual(result.returncode,0,result.stderr)
            with (future/"forecast.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),3)
            self.assertEqual(list(rows[0]),["date","promo","ridge","naive"])
            self.assertTrue(all(float(row["ridge"])>=0 for row in rows))

    def test_calendar_cannot_contain_future_units(self):
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            p = work/"history.csv"
            p.write_text("date,promo,units\n2024-01-01,0,1\n")
            result = run_cli("predict","--history",p,"--calendar",p,"--out",work/"out")
            self.assertEqual(result.returncode,2)
            self.assertIn("expected columns date,promo",result.stderr)
            self.assertFalse((work/"out").exists())
