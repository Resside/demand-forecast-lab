"""Command-line entry point. Try: python -m demandlab demo"""
import argparse
import json
from pathlib import Path

from .data import read_csv, synthetic, write_csv
from .evaluate import backtest, summary
from .model import fit_predict, seasonal_naive
from .report import render, render_leads


def main():
    parser = argparse.ArgumentParser(description="Evaluate daily demand forecasts without future demand observations.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "backtest", "predict"):
        p = commands.add_parser(name)
        p.add_argument("--out", type=Path, default=Path("output"))
        if name != "demo":
            p.add_argument("--history", required=True, type=Path)
        if name == "predict":
            p.add_argument("--calendar", required=True, type=Path, help="known future dates and planned promo flags")
        else:
            p.add_argument("--horizon", type=int, default=14)
            p.add_argument("--folds", type=int, default=6)
        if name == "demo":
            p.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    try:
        history = synthetic(seed=args.seed) if args.command == "demo" else read_csv(args.history, True)
        if args.command == "predict":
            days = read_csv(args.calendar, False)
            point = fit_predict(history, days)
            naive = seasonal_naive(history, len(days))
            args.out.mkdir(parents=True, exist_ok=True)
            out = args.out / "forecast.csv"
            write_csv(out, ["date","promo","ridge","naive"],
                      ((d.date, d.promo, f"{p:.6f}", f"{b:.6f}") for d,p,b in zip(days,point,naive)))
            print(f"Wrote {len(days)} future forecasts to {out}")
            return
        rows = backtest(history, args.horizon, args.folds)
        scores = summary(rows)
        args.out.mkdir(parents=True, exist_ok=True)
        if args.command == "demo":
            write_csv(args.out/"history.csv", ["date","promo","units"],
                      ((d.date, d.promo, y) for d,y in zip(history.calendar,history.units)))
            next_days = synthetic(n=len(history.units)+args.horizon,seed=args.seed).calendar[len(history.units):]
            write_csv(args.out/"next_calendar.csv", ["date","promo"], ((d.date,d.promo) for d in next_days))
        write_csv(args.out/"holdout.csv", list(rows[0]), (r.values() for r in rows))
        (args.out/"metrics.json").write_text(json.dumps(scores,indent=2)+"\n", encoding="utf-8")
        (args.out/"holdout.svg").write_text(render(rows)+"\n", encoding="utf-8")
        (args.out/"lead-mae.svg").write_text(render_leads(scores)+"\n", encoding="utf-8")
        for model, m in scores["overall"].items():
            print(f"{model:<8} MAE {m['mae']:.3f}   RMSE {m['rmse']:.3f}   sMAPE {m['smape_pct']:.2f}%")
        print(f"{len(rows)} out-of-sample days | {args.out}")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
