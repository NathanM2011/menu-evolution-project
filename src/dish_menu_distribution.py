#!/usr/bin/env python3
"""Plot exact-name frequencies of distinct menus per dish. Requires pandas and Pillow."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "menu-evolution-data" / "data" / "raw:"
OUT = ROOT / "menu-evolution-project" / "processed" / "dish_menu_distribution"


def distribution(raw):
    # Preserve names literally, including strings such as "NA".
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"],
                         keep_default_na=False)
    menus = pd.read_csv(raw / "menu.csv", usecols=["id"])
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    valid = items.merge(pages, left_on="menu_page_id", right_on="id",
                        how="inner", validate="many_to_one").drop(columns="id")
    valid = valid[valid.menu_id.isin(menus.id)]
    valid = valid.merge(dishes, left_on="dish_id", right_on="id",
                        how="inner", validate="many_to_one")
    valid = valid[valid.name != ""]
    # A name can occur under multiple dish IDs or multiple times on one menu.
    counts = valid[["name", "menu_id"]].drop_duplicates().groupby("name").size()
    names = pd.Index(dishes.loc[dishes.name != "", "name"].unique(), name="name")
    return counts.reindex(names, fill_value=0).rename("menu_count").reset_index()


def fit_log_line(freq):
    """Unweighted OLS on occupied positive integer bins in log10 space."""
    x = np.log10(freq.index.to_numpy(dtype=float))
    y = np.log10(freq.to_numpy(dtype=float))
    if len(x) < 2:
        raise ValueError("At least two positive menu-count bins are needed.")
    slope, intercept = np.polyfit(x, y, 1)
    predicted = intercept + slope * x
    total = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - np.sum((y - predicted) ** 2) / total if total else None
    return {"slope": float(slope), "intercept_log10": float(intercept),
            "r_squared_log10": float(r_squared) if r_squared is not None else None,
            "occupied_bins": len(x)}


def plot(freq, path, zero_names, fit=None):
    width, height = 1100, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        regular = ImageFont.truetype("DejaVuSans.ttf", 17)
        title = ImageFont.truetype("DejaVuSans-Bold.ttf", 27)
        small = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        regular = ImageFont.load_default(size=17)
        title = ImageFont.load_default(size=27)
        small = ImageFont.load_default(size=14)
    left, top, right, bottom = 115, 100, 1040, 650
    ink, muted = "#233b50", "#526677"
    draw.text((left, 20), "Menus per dish name", font=title, fill=ink)
    draw.text((left, 58), "Frequency of exact menu counts on logarithmic axes",
              font=regular, fill=muted)
    xmax = max(1, int(freq.index.max()))
    ymax = max(1, int(freq.max()))
    xpower = max(1, math.ceil(math.log10(xmax)))
    ypower = max(1, math.ceil(math.log10(ymax)))

    def xcoord(x):
        return left + math.log10(x) / xpower * (right - left)

    def ycoord(y):
        return bottom - math.log10(y) / ypower * (bottom - top)

    for p in range(xpower + 1):
        x = xcoord(10 ** p)
        draw.line((x, top, x, bottom), fill="#e1e7eb")
        draw.text((x, bottom + 10), f"{10 ** p:,}", font=small, fill=ink, anchor="mt")
    for p in range(ypower + 1):
        y = ycoord(10 ** p)
        draw.line((left, y, right, y), fill="#e1e7eb")
        draw.text((left - 12, y), f"{10 ** p:,}", font=small, fill=ink, anchor="rm")
    draw.line((left, top, left, bottom, right, bottom), fill=ink, width=2)
    if fit:
        slope = fit["slope"]
        intercept = fit["intercept_log10"]
        # Clip the fitted line to the visible log-log plotting area.
        xs = np.linspace(0, xpower, 1000)
        ys = intercept + slope * xs
        visible = (ys >= 0) & (ys <= ypower)
        points = [(left + float(x) / xpower * (right - left),
                   bottom - float(y) / ypower * (bottom - top))
                  for x, y in zip(xs[visible], ys[visible])]
        if len(points) >= 2:
            draw.line((points[0], points[-1]), fill="#c34d32", width=3)
        draw.text((right - 15, top + 15),
                  f"y = 10^{intercept:.3f} x^{slope:.3f}",
                  font=regular, fill="#c34d32", anchor="rt")
        if fit["r_squared_log10"] is not None:
            draw.text((right - 15, top + 42),
                      f"Log-space R^2 = {fit['r_squared_log10']:.3f}",
                      font=small, fill=muted, anchor="rt")
    for n, frequency in freq.items():
        x, y = xcoord(n), ycoord(frequency)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#336b87")
    draw.text(((left + right) / 2, bottom + 38), "Distinct menus per dish name",
              font=regular, fill=ink, anchor="mt")
    draw.text((left, 78), "Number of dish names", font=small, fill=ink)
    draw.text((left, 730), f"{zero_names:,} names with zero matching menus are omitted from log axes.",
              font=small, fill=muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    counts = distribution(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    counts.to_csv(args.output / "menus_per_name.csv", index=False)
    freq = counts.menu_count.value_counts().sort_index()
    freq.rename_axis("menu_count").rename("dish_names").to_csv(
        args.output / "frequency.csv")
    positive = freq[freq.index > 0]
    if positive.empty:
        raise SystemExit("No names have matching menus.")
    print(counts.menu_count.describe().to_string())
    print(f"Zero-menu names: {(counts.menu_count == 0).sum():,}")
    print(f"One-menu names: {(counts.menu_count == 1).sum():,}")
    plot(positive, args.output / "menus_per_name_loglog.png",
         int((counts.menu_count == 0).sum()))
    fit = fit_log_line(positive)
    (args.output / "log_log_fit.json").write_text(
        json.dumps(fit, indent=2) + "\n", encoding="utf-8")
    plot(positive, args.output / "menus_per_name_loglog_fit.png",
         int((counts.menu_count == 0).sum()), fit)
    print(json.dumps(fit, indent=2))


if __name__ == "__main__":
    main()
