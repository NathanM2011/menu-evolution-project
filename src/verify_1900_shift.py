#!/usr/bin/env python3
"""Examine dish-name shares around 1900 using linked menu records."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dish_menu_distribution import RAW, ROOT


OUT = ROOT / "menu-evolution-project" / "processed" / "shift_1900"
NAMES = ["Coffee", "Tea", "Radishes", "Olives", "Celery"]
COLORS = ["#2369a0", "#8956a3", "#a06a20", "#c34d32", "#397a51"]
WINDOWS = [(1895, 1899), (1900, 1901), (1905, 1909)]


def load_menus(raw):
    menus = pd.read_csv(raw / "menu.csv")
    menus["year"] = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"],
                         keep_default_na=False)
    dishes = dishes[dishes.name.isin(NAMES)]
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    links = items[items.dish_id.isin(dishes.id)].merge(
        dishes, left_on="dish_id", right_on="id", validate="many_to_one")
    links = links.merge(pages, left_on="menu_page_id", right_on="id",
                        suffixes=("_dish", "_page"), validate="many_to_one")
    flags = pd.crosstab(links.menu_id, links.name).reindex(
        columns=NAMES, fill_value=0).gt(0).astype(int)
    menus = menus.join(flags, on="id")
    menus[NAMES] = menus[NAMES].fillna(0).astype(int)
    return menus


def compare(menus):
    rows = []
    pre = menus[menus.year.between(*WINDOWS[0])]
    post = menus[menus.year.between(*WINDOWS[1])]
    for start, end in WINDOWS:
        subset = menus[menus.year.between(start, end)]
        for name in NAMES:
            rows.append({"period": f"{start}–{end}", "name": name,
                         "menus": len(subset), "containing": int(subset[name].sum()),
                         "share_pct": 100 * subset[name].mean()})
    tests = []
    for name in NAMES:
        p = (pre[name].sum() + post[name].sum()) / (len(pre) + len(post))
        se = math.sqrt(p * (1 - p) * (1 / len(pre) + 1 / len(post)))
        z = (post[name].mean() - pre[name].mean()) / se if se else float("nan")
        tests.append({"name": name, "change_pp": 100 * (post[name].mean() - pre[name].mean()),
                      "naive_z": z, "naive_two_sided_p": math.erfc(abs(z) / math.sqrt(2))})
    # Compare within shared strata, weighting each stratum by its smaller sample.
    strata = []
    for field in ["sponsor", "location", "venue", "event"]:
        a = pre.dropna(subset=[field]).groupby(field)[NAMES].agg(["mean", "size"])
        b = post.dropna(subset=[field]).groupby(field)[NAMES].agg(["mean", "size"])
        common = a.index.intersection(b.index)
        if common.empty:
            continue
        weights = np.minimum(a.loc[common, (NAMES[0], "size")],
                             b.loc[common, (NAMES[0], "size")])
        for name in NAMES:
            delta = b.loc[common, (name, "mean")] - a.loc[common, (name, "mean")]
            strata.append({"stratifier": field, "name": name, "common_strata": len(common),
                           "pre_menus": int(a.loc[common, (name, "size")].sum()),
                           "post_menus": int(b.loc[common, (name, "size")].sum()),
                           "weighted_change_pp": 100 * np.average(delta, weights=weights)})
    return pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(strata)


def zoom_plot(menus, output):
    subset = menus[menus.year.between(1890, 1910)]
    annual = subset.groupby("year")[NAMES].sum()
    totals = subset.groupby("year").size()
    shares = annual.div(totals, axis=0) * 100
    pd.concat([annual.add_suffix("_count"), shares.add_suffix("_pct"),
               totals.rename("cataloged_menus")], axis=1).to_csv(output / "annual_zoom.csv")
    image = Image.new("RGB", (1200, 850), "white")
    d = ImageDraw.Draw(image)
    title, body, small = (ImageFont.load_default(size=s) for s in (27, 17, 14))
    ink, muted = "#233b50", "#526677"
    d.text((95, 20), "Dish shares around 1900", font=title, fill=ink)
    d.text((95, 58), "Each share uses all cataloged menus in that year as its denominator",
           font=body, fill=muted)
    for i, name in enumerate(NAMES):
        x = 95 + i * 210
        d.line((x, 103, x + 24, 103), fill=COLORS[i], width=3)
        d.text((x + 30, 94), name, font=small, fill=ink)
    left, right = 95, 1150
    def xx(year):
        return left + (year - 1890) / 20 * (right - left)
    for top, bottom, ymax, label in [(155, 490, 100, "Share of menus (%)"),
                                     (565, 765, 0, "Cataloged menus")]:
        if not ymax:
            ymax = math.ceil(int(totals.max()) / 500) * 500
        def yy(value):
            return bottom - value / ymax * (bottom - top)
        d.rectangle((xx(1899.5), top, xx(1901.5), bottom), fill="#f1f5f7")
        d.text((left, top - 24), label, font=small, fill=ink)
        for j in range(6):
            value = ymax * j / 5
            d.line((left, yy(value), right, yy(value)), fill="#dce4e8")
            d.text((left - 10, yy(value)), f"{value:,.0f}", font=small, fill=muted, anchor="rm")
        for year in range(1890, 1911, 2):
            d.text((xx(year), bottom + 8), str(year), font=small, fill=muted, anchor="mt")
        if top == 155:
            for i, name in enumerate(NAMES):
                prev = None
                for year, value in shares[name].items():
                    point = (xx(year), yy(value))
                    if prev and year == prev[0] + 1:
                        d.line((prev[1], point), fill=COLORS[i], width=3)
                    x, y = point
                    d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=COLORS[i])
                    prev = (year, point)
        else:
            for year, count in totals.items():
                x = xx(year)
                d.rectangle((x - 13, yy(count), x + 13, bottom), fill="#66869a")
        d.line((left, top, left, bottom, right, bottom), fill=ink, width=2)
    d.text((95, 820), "Shading marks 1900-1901. Years without menus are omitted.",
           font=small, fill=muted)
    image.save(output / "zoom_1900.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    menus = load_menus(args.input)
    periods, tests, strata = compare(menus)
    periods.to_csv(args.output / "period_shares.csv", index=False)
    tests.to_csv(args.output / "naive_tests.csv", index=False)
    strata.to_csv(args.output / "stratified_changes.csv", index=False)
    zoom_plot(menus, args.output)
    print(periods.to_string(index=False))
    print("\n", tests.to_string(index=False))
    print("\n", strata.to_string(index=False))


if __name__ == "__main__":
    main()
