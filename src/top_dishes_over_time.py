#!/usr/bin/env python3
"""Rank exact dish names and plot annual menu frequencies for the top five."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from dish_menu_distribution import RAW, ROOT, distribution


OUT = ROOT / "menu-evolution-project" / "processed" / "top_dishes"
COLORS = ["#2369a0", "#c34d32", "#397a51", "#8956a3", "#a06a20"]


def make_series(raw, names):
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"],
                         keep_default_na=False)
    dishes = dishes[dishes.name.isin(names)]
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    menus = pd.read_csv(raw / "menu.csv", usecols=["id", "date"])
    years = menus.date.astype("string").str.extract(r"^\s*(\d{4})", expand=False)
    menus["year"] = pd.to_numeric(years, errors="coerce")
    # Exclude implausible years from the time series only.
    dated = menus[menus.year.between(1800, 2100)].copy()
    dated["year"] = dated.year.astype(int)
    linked = items[items.dish_id.isin(dishes.id)].merge(
        dishes, left_on="dish_id", right_on="id", validate="many_to_one")
    linked = linked.merge(pages, left_on="menu_page_id", right_on="id",
                          validate="many_to_one", suffixes=("_dish", "_page"))
    linked = linked.merge(dated[["id", "year"]], left_on="menu_id", right_on="id",
                          validate="many_to_one")
    annual = linked[["name", "menu_id", "year"]].drop_duplicates().groupby(
        ["year", "name"]).size().unstack(fill_value=0)
    totals = dated.groupby("year").size().rename("cataloged_menus")
    annual = annual.reindex(index=totals.index, columns=names, fill_value=0).fillna(0)
    annual = annual.astype(int)
    annual.index.name = "year"
    return annual, totals, len(menus) - len(dated)


def draw_plot(annual, totals, path):
    image = Image.new("RGB", (1260, 880), "white")
    draw = ImageDraw.Draw(image)
    large = ImageFont.load_default(size=28)
    regular = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    ink, muted = "#233b50", "#526677"
    draw.text((95, 22), "Top five dish names over time", font=large, fill=ink)
    draw.text((95, 62), "Distinct cataloged menus containing each exact name, by year",
              font=regular, fill=muted)
    names = list(annual.columns)
    for i, name in enumerate(names):
        x = 95 + (i % 3) * 380
        y = 98 + (i // 3) * 26
        draw.line((x, y + 8, x + 22, y + 8), fill=COLORS[i], width=3)
        label = name if len(name) < 40 else name[:37] + "..."
        draw.text((x + 29, y), label, font=small, fill=ink)
    first, last = int(annual.index.min()), int(annual.index.max())
    span = max(1, last - first)
    shares = annual.div(totals, axis=0) * 100
    for panel, (data, top, bottom, caption) in enumerate([
        (annual, 175, 440, "Menus per year"),
        (shares, 510, 775, "Share of cataloged menus (%)"),
    ]):
        left, right = 95, 1210
        ymax = max(float(data.to_numpy().max()), 1.0)
        ymax = (int(ymax / 5) + 1) * 5 if panel else (int(ymax / 20) + 1) * 20
        def xx(year):
            return left + (year - first) / span * (right - left)
        def yy(value):
            return bottom - value / ymax * (bottom - top)
        draw.text((left, top - 23), caption, font=small, fill=ink)
        for j in range(6):
            value = ymax * j / 5
            y = yy(value)
            draw.line((left, y, right, y), fill="#e1e7eb")
            draw.text((left - 10, y), f"{value:g}", font=small, fill=muted, anchor="rm")
        tick_step = 20 if span > 100 else 10
        for year in range(((first + tick_step - 1) // tick_step) * tick_step,
                          last + 1, tick_step):
            x = xx(year)
            draw.line((x, top, x, bottom), fill="#edf1f3")
            draw.text((x, bottom + 8), str(year), font=small, fill=muted, anchor="mt")
        draw.line((left, top, left, bottom, right, bottom), fill=ink, width=2)
        for i, name in enumerate(names):
            previous = None
            for year, value in data[name].items():
                point = (xx(year), yy(value))
                if previous is not None and year == previous[0] + 1:
                    draw.line((previous[1], point), fill=COLORS[i], width=2)
                x, y = point
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=COLORS[i])
                previous = (year, point)
    draw.text((95, 835), "Years without cataloged menus are omitted. Shares account for changing catalog coverage.",
              font=small, fill=muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    counts = distribution(args.input).sort_values(
        ["menu_count", "name"], ascending=[False, True]).head(100).reset_index(drop=True)
    counts.insert(0, "rank", range(1, len(counts) + 1))
    counts.to_csv(args.output / "top_100.csv", index=False)
    lines = ["# Top 100 dish names", "", "Frequency is the number of distinct cataloged menus.", "",
             "| Rank | Dish name | Menus |", "| ---: | --- | ---: |"]
    for row in counts.itertuples(index=False):
        name = row.name.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {row.rank} | {name} | {row.menu_count:,} |")
    (args.output / "top_100.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    names = counts.name.head(5).tolist()
    annual, totals, excluded = make_series(args.input, names)
    annual.join(totals).to_csv(args.output / "top_5_annual.csv")
    draw_plot(annual, totals, args.output / "top_5_over_time.png")
    print(counts.head(5).to_string(index=False))
    print(f"Time series excludes {excluded:,} menus with missing or out-of-range years.")


if __name__ == "__main__":
    main()
