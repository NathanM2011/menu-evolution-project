#!/usr/bin/env python3
"""Compare coffee and tea menu shares using annual and five-year views."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from verify_1900_shift import RAW, ROOT, load_menus


OUT = ROOT / "menu-evolution-project" / "processed" / "coffee_tea"
NAMES = ["Coffee", "Tea"]
INK, MUTED, GRID = "#233b50", "#526677", "#dce4e8"


def fonts():
    return [ImageFont.load_default(size=s) for s in (27, 17, 14)]


def color(year, first, last):
    t = (year - first) / max(1, last - first)
    a, b = np.array([35, 105, 160]), np.array([195, 77, 50])
    return tuple((a * (1 - t) + b * t).astype(int))


def scatter(shares, totals, path):
    selected = shares[totals >= 30]
    image = Image.new("RGB", (1100, 810), "white")
    d = ImageDraw.Draw(image)
    title, body, small = fonts()
    d.text((100, 22), "Coffee and tea by year", font=title, fill=INK)
    r = selected.Coffee.corr(selected.Tea)
    d.text((100, 62), f"Annual menu shares, at least 30 menus per year  |  Pearson r = {r:.3f}",
           font=body, fill=MUTED)
    left, right, top, bottom = 100, 880, 110, 690
    def xx(v):
        return left + v / 100 * (right - left)
    def yy(v):
        return bottom - v / 100 * (bottom - top)
    for v in range(0, 101, 20):
        d.line((xx(v), top, xx(v), bottom), fill=GRID)
        d.line((left, yy(v), right, yy(v)), fill=GRID)
        d.text((xx(v), bottom + 10), str(v), font=small, fill=MUTED, anchor="mt")
        d.text((left - 12, yy(v)), str(v), font=small, fill=MUTED, anchor="rm")
    d.line((left, bottom, right, top), fill="#a9b5bc", width=2)
    first, last = selected.index.min(), selected.index.max()
    for year, row in selected.iterrows():
        x, y = xx(row.Coffee), yy(row.Tea)
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color(year, first, last))
    d.line((left, top, left, bottom, right, bottom), fill=INK, width=2)
    d.text((left, top - 23), "Tea share (%)", font=small, fill=INK)
    d.text(((left + right) / 2, bottom + 38), "Coffee share (%)",
           font=body, fill=INK, anchor="mt")
    for j in range(150):
        year = first + (last - first) * j / 149
        d.line((940, bottom - j * 3, 960, bottom - j * 3), fill=color(year, first, last))
    d.text((930, bottom - 460), str(last), font=small, fill=INK)
    d.text((930, bottom + 8), str(first), font=small, fill=INK)
    d.text((930, bottom - 485), "Year", font=small, fill=INK)
    d.text((100, 775), "Diagonal indicates equal shares. Each dot represents one year.",
           font=small, fill=MUTED)
    image.save(path)


def timeline(rolling, path):
    image = Image.new("RGB", (1200, 650), "white")
    d = ImageDraw.Draw(image)
    title, body, small = fonts()
    d.text((95, 20), "Coffee and tea over time", font=title, fill=INK)
    d.text((95, 60), "Trailing five-year shares, shown where the window has at least 100 menus",
           font=body, fill=MUTED)
    colors = ["#2369a0", "#c34d32"]
    for i, name in enumerate(NAMES):
        x = 95 + i * 150
        d.line((x, 103, x + 24, 103), fill=colors[i], width=3)
        d.text((x + 30, 94), name, font=small, fill=INK)
    left, right, top, bottom = 95, 1150, 145, 550
    first, last = rolling.index.min(), rolling.index.max()
    def xx(y):
        return left + (y - first) / max(1, last - first) * (right - left)
    def yy(v):
        return bottom - v / 100 * (bottom - top)
    for v in range(0, 101, 20):
        d.line((left, yy(v), right, yy(v)), fill=GRID)
        d.text((left - 12, yy(v)), str(v), font=small, fill=MUTED, anchor="rm")
    for year in range(1860, int(last) + 1, 20):
        d.line((xx(year), top, xx(year), bottom), fill=GRID)
        d.text((xx(year), bottom + 10), str(year), font=small, fill=MUTED, anchor="mt")
    for name, col in zip(NAMES, colors):
        prev = None
        for year, value in rolling[name].items():
            if pd.isna(value):
                prev = None
                continue
            point = (xx(year), yy(value))
            if prev:
                d.line((prev, point), fill=col, width=3)
            prev = point
    d.line((left, top, left, bottom, right, bottom), fill=INK, width=2)
    d.text((left, top - 22), "Share of cataloged menus (%)", font=small, fill=INK)
    d.text((95, 610), "Window ends in the year shown. Shares use distinct menus.",
           font=small, fill=MUTED)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    menus = load_menus(args.input)
    menus = menus[menus.year.between(1800, 2100)].copy()
    menus["year"] = menus.year.astype(int)
    counts = menus.groupby("year")[NAMES].sum()
    totals = menus.groupby("year").size().rename("menus")
    annual = counts.div(totals, axis=0) * 100
    annual.join(totals).to_csv(args.output / "annual_shares.csv")
    scatter(annual, totals, args.output / "coffee_tea_scatter.png")
    years = pd.RangeIndex(int(counts.index.min()), int(counts.index.max()) + 1, name="year")
    roll_counts = counts.reindex(years, fill_value=0).rolling(5, min_periods=5).sum()
    roll_totals = totals.reindex(years, fill_value=0).rolling(5, min_periods=5).sum()
    rolling = roll_counts.div(roll_totals, axis=0) * 100
    rolling.loc[roll_totals < 100] = np.nan
    rolling.join(roll_totals.rename("menus")).to_csv(args.output / "rolling_shares.csv")
    timeline(rolling, args.output / "coffee_tea_timeline.png")
    print(f"Annual share correlation, all observed years: {annual.Coffee.corr(annual.Tea):.3f}")
    subset = annual[totals >= 30]
    print(f"Annual share correlation, >=30 menus: {subset.Coffee.corr(subset.Tea):.3f}")
    print(f"Menu-level correlation: {menus.Coffee.corr(menus.Tea):.3f}")
    print(pd.crosstab(menus.Coffee, menus.Tea))


if __name__ == "__main__":
    main()
