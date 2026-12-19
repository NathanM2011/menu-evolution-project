#!/usr/bin/env python3
"""Plot unadjusted protein prevalence across the full dated menu collection."""

import argparse
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dish_menu_distribution import RAW, ROOT
from implicit_proteins import infer
from postwar_proteins import classify
from protein_trends import PROTEINS

OUT = ROOT / "menu-evolution-project" / "processed" / "all_years_proteins"


def calculate(raw):
    menus = pd.read_csv(raw / "menu.csv", usecols=["id", "date"])
    menus["year"] = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    menus = menus[menus.year.between(1800, 2100)].copy()
    menus["year"] = menus.year.astype(int)
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"], keep_default_na=False)
    pairs = items.merge(pages, left_on="menu_page_id", right_on="id",
                        validate="many_to_one")
    pairs = pairs[pairs.menu_id.isin(menus.id)].merge(
        dishes, left_on="dish_id", right_on="id", suffixes=("_page", "_dish"),
        validate="many_to_one")[["menu_id", "name"]].drop_duplicates()
    tags = []
    for name in pairs.name.unique():
        direct = classify(name)
        proteins = direct if direct else [p for p, _, _ in infer(name)]
        tags.extend({"name": name, "protein": p} for p in set(proteins))
    hits = pairs.merge(pd.DataFrame(tags), on="name").merge(
        menus[["id", "year"]], left_on="menu_id", right_on="id",
        validate="many_to_one")[["menu_id", "year", "protein"]].drop_duplicates()
    return menus, hits


def summarize(menus, hits, decade=False):
    menus, hits = menus.copy(), hits.copy()
    if decade:
        menus["period"] = menus.year // 10 * 10
        hits["period"] = hits.year // 10 * 10
    else:
        menus["period"], hits["period"] = menus.year, hits.year
    totals = menus.groupby("period").size().sort_index()
    counts = hits.groupby(["period", "protein"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=totals.index, columns=PROTEINS, fill_value=0)
    return counts, totals, counts.div(totals, axis=0) * 100


def plot(shares, totals, path, decade):
    image = Image.new("RGB", (1440, 1150), "white")
    d = ImageDraw.Draw(image)
    title, body, small, tiny = [ImageFont.load_default(size=s) for s in (32, 19, 15, 13)]
    ink, muted, grid = "#233b50", "#526677", "#dce4e8"
    view = "decade" if decade else "year"
    d.text((55, 20), "Protein trends across the full collection", font=title, fill=ink)
    d.text((55, 64), f"Unadjusted share of cataloged menus by {view} (%)",
           font=body, fill=muted)
    d.text((55, 92), "Hollow markers indicate fewer than 30 menus. Lines break across missing periods.",
           font=small, fill=muted)
    years = list(shares.index)
    first, last = min(years), max(years)
    colors = ["#2369a0", "#a05c43", "#397a51", "#8956a3", "#a06a20", "#536e93",
              "#a84672", "#517d80", "#79674c", "#287d99", "#9b5348"]
    for k, name in enumerate(PROTEINS + ["Catalog coverage"]):
        col, row = k % 3, k // 3
        x0, y0 = 55 + col * 465, 132 + row * 248
        left, right, top, bottom = x0 + 48, x0 + 423, y0 + 36, y0 + 188
        def xx(year):
            return left + (year - first) / max(1, last - first) * (right - left)
        def yy(value):
            return bottom - value / 100 * (bottom - top)
        d.text((x0, y0), name, font=body, fill=ink)
        if name == "Catalog coverage":
            ceiling = max(1, math.ceil(math.log10(max(totals.max(), 1))))
            def cy(n):
                return bottom - math.log10(max(1, n)) / ceiling * (bottom - top)
            for p in range(ceiling + 1):
                y = cy(10 ** p)
                d.line((left, y, right, y), fill=grid)
                d.text((left - 5, y), f"{10 ** p:,}", font=tiny, fill=muted, anchor="rm")
            for year, n in totals.items():
                d.line((xx(year), bottom, xx(year), cy(n)), fill="#66869a", width=2)
            d.text((left + 4, top - 14), "Menus, log scale", font=tiny, fill=muted)
        else:
            for value in range(0, 101, 20):
                d.line((left, yy(value), right, yy(value)), fill=grid)
                d.text((left - 7, yy(value)), str(value), font=tiny, fill=muted, anchor="rm")
            previous = None
            for year, value in shares[name].items():
                point = (xx(year), yy(value))
                if previous and year - previous[0] == (10 if decade else 1):
                    d.line((previous[1], point), fill=colors[k], width=2)
                x, y = point
                r = 3 if decade else 2
                fill = colors[k] if totals.loc[year] >= 30 else "white"
                d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=colors[k])
                previous = (year, point)
        d.line((left, top, left, bottom, right, bottom), fill=ink, width=1)
        for year in sorted(set(range(1860, last + 1, 40)) | {2010}):
            if first <= year <= last:
                d.text((xx(year), bottom + 8), str(year), font=tiny, fill=muted, anchor="mt")
    d.text((55, 1120), "A menu can contain multiple proteins. Shares use all dated cataloged menus.",
           font=small, fill=muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    menus, hits = calculate(args.input)
    for decade in (False, True):
        label = "decades" if decade else "annual"
        counts, totals, shares = summarize(menus, hits, decade)
        rows = [{"period": period, "protein": protein, "cataloged_menus": totals.loc[period],
                 "menus_with_protein": counts.loc[period, protein],
                 "share_pct": shares.loc[period, protein]}
                for period in shares.index for protein in PROTEINS]
        pd.DataFrame(rows).to_csv(args.output / f"protein_{label}.csv", index=False)
        plot(shares, totals, args.output / f"protein_{label}.png", decade)
    print(f"{len(menus):,} dated menus, {menus.year.min()}–{menus.year.max()}")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
