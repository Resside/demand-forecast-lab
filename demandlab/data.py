"""Single-series daily observations and planned promotions. No external data."""

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from math import cos, isfinite, pi
from pathlib import Path
from random import Random


@dataclass(frozen=True)
class Day:
    date: date
    promo: int


@dataclass(frozen=True)
class History:
    calendar: tuple[Day, ...]
    units: tuple[float, ...]

    def __post_init__(self):
        validate_calendar(self.calendar)
        if len(self.units) != len(self.calendar):
            raise ValueError("one observation required for each day")
        if not all(isfinite(x) and x >= 0 for x in self.units):
            raise ValueError("units must be finite and non-negative")


def validate_calendar(days):
    if not days:
        raise ValueError("calendar is empty")
    if any(d.promo not in (0, 1) for d in days):
        raise ValueError("promo must be 0 or 1")
    if any(b.date - a.date != timedelta(days=1) for a, b in zip(days, days[1:])):
        raise ValueError("dates must be unique, sorted and consecutive")


def synthetic(n=392, seed=41):
    """Fictional homewares store: daily units ordered of a single item."""
    if n < 1:
        raise ValueError("n must be positive")
    schedule = Random(seed)
    noise = Random(seed + 1009)
    start = date(2024, 1, 1)
    days, units = [], []
    drift = 0.0
    promo_left = 0
    for i in range(n):
        if promo_left == 0 and schedule.random() < 0.065:
            promo_left = schedule.randrange(2, 5)
        promo = int(promo_left > 0)
        promo_left = max(0, promo_left - 1)
        today = start + timedelta(days=i)
        drift = .72 * drift + noise.gauss(0, 2.8)
        level = 36 + .035 * i + 4 * cos(2 * pi * i / 113)
        weekly = (0, -3, -2, 0, 3, 10, 7)[today.weekday()]
        demand = max(0, round(level + weekly + 19 * promo + drift + noise.gauss(0, 3.4)))
        days.append(Day(today, promo))
        units.append(demand)
    return History(tuple(days), tuple(units))


def read_csv(path: Path, with_units: bool):
    expected = ["date", "promo"] + (["units"] if with_units else [])
    days, units = [], []
    with path.open(newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: expected columns {','.join(expected)}")
        for i, row in enumerate(reader, 2):
            try:
                if None in row:
                    raise ValueError("unexpected extra column")
                days.append(Day(date.fromisoformat(row["date"]), int(row["promo"])))
                if with_units:
                    units.append(float(row["units"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
    validate_calendar(days)
    return History(tuple(days), tuple(units)) if with_units else tuple(days)


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)
