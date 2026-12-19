#!/usr/bin/env python3
"""Plot postwar protein prevalence in cataloged menus by decade."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dish_menu_distribution import RAW, ROOT
from implicit_proteins import infer
from postwar_proteins import classify

OUT = ROOT / "menu-evolution-project" / "processed" / "protein_trends"
PROTEINS = ["Beef", "Pork", "Chicken", "Turkey", "Lamb/mutton", "Veal",
            "Duck", "Goose", "Game/other meat", "Fish", "Shellfish/other seafood"]


def calculate(raw):
    menus = pd.read_csv(raw / "menu.csv", usecols=["id", "date"])
    menus["year"] = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    menus = menus[menus.year.between(1946, 2100)].copy()
    menus["decade"] = menus.year.astype(int) // 10 * 10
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
    tags = pd.DataFrame(tags)
    hits = pairs.merge(tags, on="name").merge(
        menus[["id", "decade"]], left_on="menu_id", right_on="id",
        validate="many_to_one")[["menu_id", "decade", "protein"]].drop_duplicates()
    counts = hits.groupby(["decade", "protein"]).size().unstack(fill_value=0)
    totals = menus.groupby("decade").size().sort_index()
    counts = counts.reindex(index=totals.index, columns=PROTEINS, fill_value=0)
    shares = counts.div(totals, axis=0) * 100
    return counts, totals, shares


def plot(shares, totals, path):
    image = Image.new("RGB", (1440, 1150), "white")
    d = ImageDraw.Draw(image)
    title, body, small, tiny = [ImageFont.load_default(size=s) for s in (32, 19, 15, 13)]
    ink, muted, grid = "#233b50", "#526677", "#dce4e8"
    d.text((55, 20), "Protein trends after World War II", font=title, fill=ink)
    d.text((55, 64), "Share of cataloged menus mentioning each protein, by decade",
           font=body, fill=muted)
    d.text((55, 92), "All panels use the same percentage scale. The 1940s begin in 1946.",
           font=small, fill=muted)
    decades = list(shares.index)
    ymax = max(20, int(shares.to_numpy().max() // 20 + 1) * 20)
    colors = ["#2369a0", "#a05c43", "#397a51", "#8956a3", "#a06a20", "#536e93",
              "#a84672", "#517d80", "#79674c", "#287d99", "#9b5348"]
    for k, name in enumerate(PROTEINS + ["Catalog coverage"]):
        col, row = k % 3, k // 3
        x0, y0 = 55 + col * 465, 132 + row * 248
        left, right, top, bottom = x0 + 43, x0 + 423, y0 + 36, y0 + 188
        d.text((x0, y0), name, font=body, fill=ink)
        def xx(i):
            return left + i / max(1, len(decades) - 1) * (right - left)
        if name == "Catalog coverage":
            scale = max(totals.max(), 1)
            for i, decade in enumerate(decades):
                y = bottom - totals.loc[decade] / scale * (bottom - top)
                d.rectangle((xx(i) - 12, y, xx(i) + 12, bottom), fill="#66869a")
            d.text((left, top - 2), f"Max {scale:,} menus", font=tiny, fill=muted)
        else:
            def yy(v):
                return bottom - v / ymax * (bottom - top)
            for v in range(0, ymax + 1, 20):
                d.line((left, yy(v), right, yy(v)), fill=grid)
                d.text((left - 7, yy(v)), str(v), font=tiny, fill=muted, anchor="rm")
            points = [(xx(i), yy(shares.loc[decade, name]))
                      for i, decade in enumerate(decades)]
            if len(points) > 1:
                d.line(points, fill=colors[k], width=3)
            for x, y in points:
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colors[k])
        d.line((left, top, left, bottom, right, bottom), fill=ink, width=1)
        for i, decade in enumerate(decades):
            d.text((xx(i), bottom + 8), f"{decade % 100:02d}s",
                   font=tiny, fill=muted, anchor="mt")
    d.text((55, 1120), "A menu can count toward multiple proteins. Later decades have fewer cataloged menus.",
           font=small, fill=muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    counts, totals, shares = calculate(args.input)
    rows = []
    for decade in shares.index:
        for protein in PROTEINS:
            rows.append({"decade": decade, "protein": protein,
                         "cataloged_menus": totals.loc[decade],
                         "menus_with_protein": counts.loc[decade, protein],
                         "share_pct": shares.loc[decade, protein]})
    pd.DataFrame(rows).to_csv(args.output / "protein_trends.csv", index=False)
    plot(shares, totals, args.output / "protein_trends.png")
    print("Cataloged menus by decade")
    print(totals.to_string())
    print("\nProtein shares (%)")
    print(shares.round(1).to_string())


if __name__ == "__main__":
    main()
