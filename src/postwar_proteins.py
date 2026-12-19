#!/usr/bin/env python3
"""Count explicitly named meats and seafood on menus dated 1946 onward."""

import argparse
import re
from pathlib import Path

import pandas as pd

from dish_menu_distribution import RAW, ROOT


OUT = ROOT / "menu-evolution-project" / "processed" / "postwar_proteins"
PATTERNS = {
    "Beef": r"\b(beef|hamburgers?|cheeseburgers?|sirloin|ribeye|rib.eye|porterhouse|brisket|filet mignon|corned beef|pastrami)\b",
    "Pork": r"\b(pork|ham|bacon|prosciutto|pancetta|gammon|pepperoni|salami)\b",
    "Chicken": r"\b(chicken|hen|capons?)\b",
    "Turkey": r"\bturkeys?\b",
    "Lamb/mutton": r"\b(lamb|mutton)\b",
    "Veal": r"\bveal\b",
    "Duck": r"\bducks?\b",
    "Goose": r"\b(goose|geese)\b",
    "Game/other meat": r"\b(venison|deer|rabbit|hare|pheasant|quail|bison|goat)\b",
    "Fish": r"\b(fish|salmon|tuna|cod|haddock|halibut|trout|sole|bass|perch|swordfish|snapper|sardines?|anchov(?:y|ies)|mackerel|herring|whitefish|flounder|pollock|catfish|bluefish|grouper|tilapia|smelt|mahi.mahi)\b",
    "Shellfish/other seafood": r"\b(shrimps?|prawns?|lobsters?|crabs?|clams?|oysters?|scallops?|mussels?|crawfish|crayfish|squid|calamari|octopus|shellfish)\b",
}
COMPILED = {key: re.compile(pattern, re.I) for key, pattern in PATTERNS.items()}
SUBSTITUTE = re.compile(r"\b(vegan|vegetarian|plant[ -]based|meatless|imitation|mock|seitan|tofu)\b", re.I)
CHICKEN_FRIED = re.compile(r"\bchicken[ -]fried\s+steak\b", re.I)
NON_MEAT_GAME = re.compile(
    r"\b(goat(?:['’]s|s)?\s+(?:feta|cheese|milk|yogurt)|quail\s+eggs?|"
    r"lamb['’]s\s+lettuce|rabbit\s+ridge)\b", re.I)


def classify(name):
    if SUBSTITUTE.search(name):
        return []
    name = NON_MEAT_GAME.sub(" ", name)
    result = []
    for category, pattern in COMPILED.items():
        text = CHICKEN_FRIED.sub("beef steak", name) if category == "Chicken" else name
        if pattern.search(text):
            result.append(category)
    if CHICKEN_FRIED.search(name) and "Beef" not in result:
        result.append("Beef")
    return result


def analyze(raw):
    menus = pd.read_csv(raw / "menu.csv", usecols=["id", "date"])
    menus["year"] = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    menus = menus[menus.year.between(1946, 2100)]
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"], keep_default_na=False)
    linked = items.merge(pages, left_on="menu_page_id", right_on="id",
                         validate="many_to_one").drop(columns="id")
    linked = linked[linked.menu_id.isin(menus.id)].merge(
        dishes, left_on="dish_id", right_on="id", validate="many_to_one")
    pairs = linked[["name", "menu_id"]].drop_duplicates()
    pairs = pairs[pairs.name != ""]
    names = pd.DataFrame({"name": pairs.name.unique()})
    names["protein"] = names.name.map(classify)
    tags = names.explode("protein").dropna(subset=["protein"])
    counts = tags.groupby("protein").name.nunique().rename("distinct_names")
    appearances = pairs.merge(tags, on="name").groupby("protein").size().rename(
        "menu_name_pairs")
    summary = pd.concat([counts, appearances], axis=1).sort_values(
        "distinct_names", ascending=False)
    return summary, tags, len(menus), pairs.name.nunique()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    summary, tags, menus, names = analyze(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "protein_counts.csv")
    tags.to_csv(args.output / "classified_names.csv", index=False)
    print(f"{menus:,} dated menus; {names:,} distinct names")
    print(summary.to_string())
    for protein, group in tags.groupby("protein"):
        print(protein, "|", "; ".join(group.name.head(5)))


if __name__ == "__main__":
    main()
