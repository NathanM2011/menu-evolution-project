#!/usr/bin/env python3
"""Plot each protein's share of all dated menu-item records, 1800–2009."""

import argparse
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dish_menu_distribution import RAW, ROOT
from implicit_proteins import infer
from postwar_proteins import classify
from protein_trends import PROTEINS

OUT = ROOT / "menu-evolution-project" / "processed" / "protein_share_decade_filtered"


def calculate(raw, min_menus):
    menus = pd.read_csv(raw / "menu.csv", usecols=["id", "date"])
    menus["year"] = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    menus = menus[menus.year.between(1800, 2009)].copy()
    menus["year"] = menus.year.astype(int)
    coverage = menus.groupby("year").size().rename("cataloged_menus").to_frame()
    coverage["decade"] = coverage.index // 10 * 10
    decade_counts = coverage.groupby("decade").cataloged_menus.sum()
    coverage["included"] = coverage.decade.map(decade_counts) >= min_menus
    menus = menus[menus.year.isin(coverage.index[coverage.included])]
    if menus.empty:
        raise ValueError("No decades meet the minimum menu count.")
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"], keep_default_na=False)
    linked = items.merge(pages, left_on="menu_page_id", right_on="id",
                         validate="many_to_one").drop(columns="id")
    linked = linked.merge(menus[["id", "year"]], left_on="menu_id", right_on="id",
                          validate="many_to_one").drop(columns="id")
    # Keep all linked item rows in the denominator, including unknown dish names.
    totals = linked.groupby("year").size().rename("total_dishes")
    linked = linked.merge(dishes, left_on="dish_id", right_on="id", how="left",
                          validate="many_to_one")
    linked["name"] = linked.name.fillna("")
    frequencies = linked.groupby(["year", "name"], dropna=False).size().rename("n").reset_index()
    tags = {}
    for name in frequencies.name.unique():
        direct = classify(name)
        tags[name] = direct if direct else [p for p, _, _ in infer(name)]
    frequencies["protein"] = frequencies.name.map(tags)
    hits = frequencies.explode("protein").dropna(subset=["protein"])
    counts = hits.groupby(["year", "protein"]).n.sum().unstack(fill_value=0)
    counts = counts.reindex(index=totals.index, columns=PROTEINS, fill_value=0)
    return counts, totals, coverage


def summarize(counts, totals, decade):
    if decade:
        groups = counts.index // 10 * 10
        counts = counts.groupby(groups).sum()
        totals = totals.groupby(groups).sum()
    return counts, totals, counts.div(totals, axis=0) * 100


def axis_bounds(values):
    """Choose padded, readable percentage ticks for one protein."""
    low, high = float(values.min()), float(values.max())
    padding = max((high - low) * 0.15, 0.1)
    low, high = max(0, low - padding), high + padding
    rough_step = (high - low) / 4
    power = 10 ** math.floor(math.log10(rough_step))
    step = next(n * power for n in (1, 2, 2.5, 5, 10) if n * power >= rough_step)
    return math.floor(low / step) * step, math.ceil(high / step) * step, step


def plot(shares, totals, path, min_menus):
    image = Image.new("RGB", (1440, 1150), "white")
    d = ImageDraw.Draw(image)
    title, body, small, tiny = [ImageFont.load_default(size=s) for s in (32, 19, 15, 13)]
    ink, muted, grid = "#233b50", "#526677", "#dce4e8"
    d.text((55, 20), "Protein share of all cataloged dishes", font=title, fill=ink)
    d.text((55, 64), "Dish-item records containing each protein / all dish-item records by decade (%)",
           font=body, fill=muted)
    d.text((55, 92), f"Decades with fewer than {min_menus} menus excluded. Each protein has its own y-axis scale.",
           font=small, fill=muted)
    years = list(shares.index)
    first, last = min(years), max(years)
    colors = ["#2369a0", "#a05c43", "#397a51", "#8956a3", "#a06a20", "#536e93",
              "#a84672", "#517d80", "#79674c", "#287d99", "#9b5348"]
    for k, name in enumerate(PROTEINS + ["Dish coverage"]):
        col, row = k % 3, k // 3
        x0, y0 = 55 + col * 465, 132 + row * 248
        left, right, top, bottom = x0 + 48, x0 + 423, y0 + 36, y0 + 188
        def xx(year):
            return left + (year - first) / max(1, last - first) * (right - left)
        d.text((x0, y0), name, font=body, fill=ink)
        if name == "Dish coverage":
            ceiling = max(1, math.ceil(math.log10(max(totals.max(), 1))))
            def cy(n):
                return bottom - math.log10(max(1, n)) / ceiling * (bottom - top)
            for p in range(ceiling + 1):
                y = cy(10 ** p)
                d.line((left, y, right, y), fill=grid)
                d.text((left - 5, y), f"{10 ** p:,}", font=tiny, fill=muted, anchor="rm")
            for year, n in totals.items():
                d.line((xx(year), bottom, xx(year), cy(n)), fill="#66869a", width=2)
            d.text((left + 4, top - 14), "Dishes, log scale", font=tiny, fill=muted)
        else:
            ymin, ymax, step = axis_bounds(shares[name])
            def yy(value):
                return bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
            tick_count = round((ymax - ymin) / step)
            for j in range(tick_count + 1):
                value = ymin + step * j
                d.line((left, yy(value), right, yy(value)), fill=grid)
                d.text((left - 7, yy(value)), f"{value:.4g}", font=tiny, fill=muted, anchor="rm")
            points = [(xx(year), yy(shares.loc[year, name])) for year in years]
            for i in range(1, len(points)):
                if years[i] - years[i - 1] == 10:
                    d.line((points[i - 1], points[i]), fill=colors[k], width=2)
            for year, (x, y) in zip(years, points):
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colors[k])
        d.line((left, top, left, bottom, right, bottom), fill=ink, width=1)
        for year in range(math.ceil(first / 20) * 20, last + 1, 20):
            if first <= year <= last:
                d.text((xx(year), bottom + 8), str(year), font=tiny, fill=muted, anchor="mt")
    d.text((55, 1120), "A dish may count toward multiple proteins. Drinks and unclassified dishes remain in the denominator.",
           font=small, fill=muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--min-menus", type=int, default=30, help="Minimum cataloged menus per decade")
    args = parser.parse_args()
    if args.min_menus < 1:
        parser.error("--min-menus must be at least 1")
    args.output.mkdir(parents=True, exist_ok=True)
    annual, annual_totals, coverage = calculate(args.input, args.min_menus)
    coverage.to_csv(args.output / "year_coverage.csv")
    decade_coverage = coverage.groupby("decade").agg(
        cataloged_menus=("cataloged_menus", "sum"), included=("included", "first"))
    decade_coverage.to_csv(args.output / "decade_coverage.csv")
    for decade in (False, True):
        counts, totals, shares = summarize(annual, annual_totals, decade)
        label = "decades" if decade else "annual"
        rows = [{"period": period, "protein": p, "total_dishes": totals.loc[period],
                 "dishes_with_protein": counts.loc[period, p], "share_pct": shares.loc[period, p]}
                for period in shares.index for p in PROTEINS]
        pd.DataFrame(rows).to_csv(args.output / f"protein_share_{label}.csv", index=False)
        if decade:
            plot(shares, totals, args.output / "protein_share_by_decade.png", args.min_menus)
    print(f"{coverage.included.sum()} years retained; {annual_totals.sum():,} dish records.")
    print(f"Results in {args.output}")


if __name__ == "__main__":
    main()
