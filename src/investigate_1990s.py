#!/usr/bin/env python3
"""Compare 1980s and 1990s protein shares after reweighting menu length."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dish_menu_distribution import RAW, ROOT
from implicit_proteins import infer
from postwar_proteins import classify
from protein_trends import PROTEINS

OUT = ROOT / "menu-evolution-project" / "processed" / "investigate_1990s"


def plot_comparison(comparison, path):
    image = Image.new("RGB", (1400, 940), "white")
    d = ImageDraw.Draw(image)
    title, body, small = [ImageFont.load_default(size=s) for s in (30, 19, 15)]
    ink, muted, grid = "#233b50", "#526677", "#e1e7eb"
    colors = ["#8294a1", "#2369a0", "#c34d32"]
    columns = ["share_1980s", "1980s_at_1990s_lengths", "share_1990s"]
    labels = ["1980s actual", "1980s adjusted", "1990s actual"]
    d.text((42, 20), "Protein shares after adjusting for menu length", font=title, fill=ink)
    d.text((42, 62), "Share of cataloged menus containing each protein (%)",
           font=body, fill=muted)
    for i, label in enumerate(labels):
        x = 42 + i * 255
        d.ellipse((x, 104, x + 12, 116), fill=colors[i])
        d.text((x + 20, 99), label, font=small, fill=ink)
    left, right, top, bottom = 285, 910, 162, 824
    def xx(v):
        return left + v / 100 * (right - left)
    for v in range(0, 101, 20):
        d.line((xx(v), top, xx(v), bottom), fill=grid)
        d.text((xx(v), bottom + 10), str(v), font=small, fill=muted, anchor="mt")
    for i, label in enumerate(labels):
        d.text((1000 + i * 132, top - 29), label, font=small, fill=ink, anchor="mm")
    for row, (protein, values) in enumerate(comparison.iterrows()):
        y = top + 30 + row * 57
        d.text((left - 20, y), protein, font=body, fill=ink, anchor="rm")
        points = [(xx(values[col]), y + (i - 1) * 8) for i, col in enumerate(columns)]
        d.line((points[0], points[1]), fill="#aebbc3", width=2)
        d.line((points[1], points[2]), fill="#8499a7", width=2)
        for i, (x, py) in enumerate(points):
            d.ellipse((x - 5, py - 5, x + 5, py + 5), fill=colors[i])
            d.text((1000 + i * 132, y), f"{values[columns[i]]:.1f}",
                   font=body, fill=colors[i], anchor="mm")
    d.text((42, 880), "Adjusted shares reweight 1980s menus to the 1990s distribution of linked item counts.",
           font=small, fill=muted)
    d.text((42, 903), "Catalog coverage: 291 menus in the 1980s and 80 in the 1990s.",
           font=small, fill=muted)
    image.save(path)


def analyze(raw):
    menus = pd.read_csv(raw / "menu.csv")
    menus["year"] = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    menus = menus[menus.year.between(1980, 1999)].copy().set_index("id")
    menus["decade"] = menus.year.astype(int) // 10 * 10
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"], keep_default_na=False)
    linked = items.merge(pages, left_on="menu_page_id", right_on="id",
                         validate="many_to_one")
    linked = linked[linked.menu_id.isin(menus.index)].merge(
        dishes, left_on="dish_id", right_on="id", suffixes=("_page", "_dish"),
        validate="many_to_one")
    menus["linked_items"] = linked.groupby("menu_id").size().reindex(
        menus.index, fill_value=0)
    tags = {}
    for name in linked.name.unique():
        tags[name] = classify(name) or [p for p, _, _ in infer(name)]
    hits = linked[["menu_id", "name"]].drop_duplicates()
    hits["protein"] = hits.name.map(tags)
    hits = hits.explode("protein").dropna(subset=["protein"]).drop_duplicates(
        ["menu_id", "protein"])
    flags = pd.crosstab(hits.menu_id, hits.protein).gt(0).reindex(
        index=menus.index, columns=PROTEINS, fill_value=False).fillna(False).astype(int)
    menus = menus.join(flags)
    menus["length_bin"] = pd.cut(menus.linked_items, [-1, 10, 20, 40, 80, float("inf")])
    old, new = menus[menus.decade == 1980], menus[menus.decade == 1990]
    weights = new.length_bin.value_counts(normalize=True, sort=False)
    expected = old.groupby("length_bin", observed=True)[PROTEINS].mean().mul(
        weights, axis=0).sum()
    comparison = pd.DataFrame({"share_1980s": 100 * old[PROTEINS].mean(),
                               "share_1990s": 100 * new[PROTEINS].mean(),
                               "1980s_at_1990s_lengths": 100 * expected})
    return menus, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    menus, comparison = analyze(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output / "length_adjusted_shares.csv")
    plot_comparison(comparison, args.output / "length_adjusted_comparison.png")
    menus.groupby("decade").agg(
        menus=("linked_items", "size"), median_items=("linked_items", "median"),
        mean_items=("linked_items", "mean")).to_csv(args.output / "menu_lengths.csv")
    print(comparison.round(1).to_string())


if __name__ == "__main__":
    main()
