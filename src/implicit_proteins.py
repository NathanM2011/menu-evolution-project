#!/usr/bin/env python3
"""Find additional postwar protein names using translations and classic dishes."""

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

from dish_menu_distribution import RAW, ROOT
from postwar_proteins import classify


OUT = ROOT / "menu-evolution-project" / "processed" / "implicit_proteins"

# Translations identify the animal directly. Patterns use accent-free text.
TRANSLATIONS = {
    "Beef": r"\b(boeuf|bovino|manzo|rindfleisch|rinderfilet|rinderschmorbraten|carne de res|carne vacuna|bresaola)\b",
    "Pork": r"\b(jambon|porc|schinken|schweinefleisch|cerdo|puerco|maiale|suino|porchetta|mortadella|lardons)\b",
    "Chicken": r"\b(poulet|pollo|gallina|huhn|huhner|huhnes|kip|poulets)\b",
    "Turkey": r"\b(dinde|dindon|pavo|tacchino|truthahn|puten|kalkoen)\b",
    "Lamb/mutton": r"\b(agneau|mouton|cordero|cordeiro|agnello|lamm|schaffleisch)\b",
    "Veal": r"\b(veau|kalb|kalbs|kalbfleisch|vitello)\b",
    "Duck": r"\b(canard|anatra|pato|eend|entenbraten)\b",
    "Goose": r"\b(oie|gans|oca)\b",
    "Game/other meat": r"\b(lapin|lievre|gibier|hirsch|kaninchen|fasan|coniglio|conejo|venado|quaglia)\b",
    "Fish": r"\b(saumon|thon|cabillaud|morue|truite|merlu|lachs|forelle|kabeljau|thunfisch|salmone|tonno|merluzzo|atun|bacalao|trucha|pescado|poisson|salmones)\b",
    "Shellfish/other seafood": r"\b(crevettes?|homard|langouste|langoustines?|moules|huitres?|gambas|camarones|mejillones|gamberetti|gamberi|muscheln|austern|krabben|scampi)\b",
}

# These are customary recipes and can have substitutions. Keep them separate.
CLASSICS = [
    (r"\bcoq au vin\b", ["Chicken"]),
    (r"\bwiener schnitzel\b", ["Veal"]),
    (r"\b(osso buco|ossobuco)\b", ["Veal"]),
    (r"\bsaltimbocca alla romana\b", ["Veal", "Pork"]),
    (r"\bcarbonara\b", ["Pork"]),
    (r"\bbolognese\b", ["Beef", "Pork"]),
    (r"\bsteak tartare\b", ["Beef"]),
    (r"\bbouillabaisse\b", ["Fish"]),
]
SUBSTITUTES = re.compile(r"\b(vegan|vegetarian|vegetarisch|veggie|mock|faux|soy|tofu|seitan|plant based)\b")
TRANSLATION_RULES = {p: re.compile(r) for p, r in TRANSLATIONS.items()}
CLASSIC_RULES = [(re.compile(r), proteins) for r, proteins in CLASSICS]


def normalize(name):
    name = name.casefold().replace("œ", "oe").replace("æ", "ae")
    return "".join(c for c in unicodedata.normalize("NFKD", name)
                   if not unicodedata.combining(c))


def infer(name):
    # Restrict the analysis to names missed by the previous English-keyword pass.
    if classify(name):
        return []
    text = normalize(name)
    if SUBSTITUTES.search(text):
        return []
    if "goldener hirsch" in text or "mouton rothschild" in text:
        return []
    translated = [p for p, pattern in TRANSLATION_RULES.items() if pattern.search(text)]
    if re.search(r"\b(jambon de canard|jambon de dinde)\b", text):
        translated = [p for p in translated if p != "Pork"]
    if translated:
        return [(p, "translation", "Translated ingredient name") for p in translated]
    results = set()
    if re.search(r"\b(vegetables?|mushrooms?|lentils?|soy|tofu)\b", text):
        return []
    for pattern, proteins in CLASSIC_RULES:
        match = pattern.search(text)
        if match:
            results.update((p, "traditional recipe", match.group()) for p in proteins)
    return sorted(results)


def analyze(raw):
    menus = pd.read_csv(raw / "menu.csv", usecols=["id", "date"])
    year = pd.to_numeric(menus.date.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce")
    menus = menus[year.between(1946, 2100)]
    pages = pd.read_csv(raw / "menupage.csv", usecols=["id", "menu_id"])
    items = pd.read_csv(raw / "menuitem.csv", usecols=["dish_id", "menu_page_id"])
    dishes = pd.read_csv(raw / "dish.csv", usecols=["id", "name"], keep_default_na=False)
    pairs = items.merge(pages, left_on="menu_page_id", right_on="id",
                        validate="many_to_one")
    pairs = pairs[pairs.menu_id.isin(menus.id)].merge(
        dishes, left_on="dish_id", right_on="id", validate="many_to_one")
    pairs = pairs[["name", "menu_id"]].drop_duplicates()
    pairs = pairs[pairs.name != ""]
    records = []
    for name in pairs.name.unique():
        for protein, method, rule in infer(name):
            records.append({"name": name, "protein": protein, "method": method, "rule": rule})
    tags = pd.DataFrame(records, columns=["name", "protein", "method", "rule"])
    summary = tags.groupby(["protein", "method"]).name.nunique().rename("distinct_names").to_frame()
    appearances = pairs.merge(tags, on="name").groupby(["protein", "method"]).size()
    summary["menu_name_pairs"] = appearances
    return summary.reset_index(), tags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    summary, tags = analyze(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "additional_counts.csv", index=False)
    tags.to_csv(args.output / "classified_names.csv", index=False)
    combined = tags.groupby("protein").name.nunique().sort_values(ascending=False)
    combined.rename("distinct_names").to_csv(args.output / "combined_counts.csv")
    print(combined.to_string())
    print(f"Additional unique names: {tags.name.nunique():,}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
