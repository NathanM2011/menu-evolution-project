#!/usr/bin/env python3
"""Describe the menu evolution CSVs. Requires pandas and numpy.

Run from any directory with python3 data_desc.py. Outputs go to
menu-evolution-project/processed/descriptive by default.
"""

import argparse
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "menu-evolution-data" / "data" / "raw:"
DEFAULT_OUTPUT = ROOT / "menu-evolution-project" / "processed" / "descriptive"

# Identifiers are keys, so their numeric magnitudes are not plotted.
KEYS = {
    "dish": {"id"},
    "menu": {"id"},
    "menupage": {"id", "menu_id", "image_id", "uuid"},
    "menuitem": {"id", "menu_page_id", "dish_id"},
}
MEASURES = {
    "dish": ["menus_appeared", "times_appeared", "lowest_price", "highest_price"],
    "menu": ["page_count", "dish_count"],
    "menupage": ["page_number", "full_height", "full_width"],
    "menuitem": ["price", "high_price", "xpos", "ypos"],
}
CATEGORIES = {
    "menu": ["event", "venue", "occasion", "currency", "status"],
}
YEAR_COLUMNS = {
    "dish": ["first_appeared", "last_appeared"],
    "menu": ["date"],
    "menuitem": ["created_at", "updated_at"],
}


def chart(path, title, labels, counts, subtitle):
    """Write a self-contained, accessible horizontal bar chart as SVG."""
    width = 900
    label_width = 280
    row_height = 27
    height = 112 + row_height * len(labels)
    plot_width = width - label_width - 90
    maximum = max(counts, default=1) or 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="Arial, sans-serif" fill="#233b50">',
        f'<text x="22" y="32" font-size="21" font-weight="bold">{escape(title)}</text>',
        f'<text x="22" y="55" font-size="13" fill="#526677">{escape(subtitle)}</text>',
    ]
    for i, (label, count) in enumerate(zip(labels, counts)):
        y = 78 + i * row_height
        bar = plot_width * count / maximum
        label = str(label)
        short = label if len(label) <= 34 else label[:31] + "..."
        parts.extend([
            f'<text x="{label_width - 12}" y="{y + 15}" text-anchor="end" '
            f'font-size="13"><title>{escape(label)}</title>{escape(short)}</text>',
            f'<rect x="{label_width}" y="{y}" width="{bar:.2f}" height="19" '
            'rx="2" fill="#336b87"/>',
            f'<text x="{label_width + bar + 7:.2f}" y="{y + 15}" '
            f'font-size="12">{int(count):,}</text>',
        ])
    parts.append("</g></svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def histogram(series, path, title):
    """Plot nonmissing finite values, with a separate upper-tail bin if needed."""
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return False
    cutoff = float(np.quantile(values, 0.99))
    core = values[values <= cutoff]
    tail = int(np.count_nonzero(values > cutoff))
    if core.min() == core.max():
        labels, counts = [f"{core[0]:.4g}"], [len(core)]
    else:
        counts, edges = np.histogram(core, bins=16)
        labels = [
            f"{edges[i]:.4g} – {edges[i + 1]:.4g}"
            for i in range(len(counts))
        ]
        counts = counts.tolist()
    if tail:
        labels.append(f"> {cutoff:.6g}")
        counts.append(tail)
    chart(path, title, labels, counts,
          "Counts by value range. Values above the 99th percentile are grouped.")
    return True


def year_counts(series, column):
    if column in {"first_appeared", "last_appeared"}:
        return pd.to_numeric(series, errors="coerce").dropna().astype(int)
    # Read the leading year only. Historical dates can exceed pandas' timestamp range.
    return pd.to_numeric(series.astype("string").str.extract(
        r"^\s*(\d{4})", expand=False), errors="coerce").dropna().astype(int)


def analyze(input_dir, output_dir):
    files = sorted(input_dir.rglob("*.csv"))
    # Generated tables are CSVs too. Never read the output directory as input.
    output_resolved = output_dir.resolve()
    files = [p for p in files if output_resolved not in p.resolve().parents]
    if not files:
        raise SystemExit(f"No CSV files found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = output_dir / "plots"
    plots.mkdir(exist_ok=True)
    profiles, statistics, objects, categories, keys = [], [], [], [], {}
    for path in files:
        name = path.stem
        df = pd.read_csv(path, low_memory=False)
        objects.append({"object": name, "rows": len(df), "columns": len(df.columns),
                        "duplicate_rows": int(df.duplicated().sum())})
        for col in KEYS.get(name, set()) | {
            "menu_id", "menu_page_id", "dish_id"
        }:
            if col in df and col in {"id", "menu_id", "menu_page_id", "dish_id"}:
                keys[(name, col)] = set(df[col].dropna().unique())
        for col in df:
            s = df[col]
            profiles.append({
                "object": name, "column": col, "dtype": str(s.dtype),
                "nonmissing": int(s.notna().sum()), "missing": int(s.isna().sum()),
                "missing_pct": round(100 * s.isna().mean(), 3) if len(s) else 0,
                "distinct_nonmissing": int(s.nunique()),
            })
            if pd.api.types.is_numeric_dtype(s) and s.notna().any():
                stats = s.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99])
                statistics.append({"object": name, "column": col,
                                   "is_key": col in KEYS.get(name, set()),
                                   **stats.to_dict()})
        for col in MEASURES.get(name, []):
            if col in df:
                histogram(df[col], plots / f"{name}_{col}.svg", f"{name} · {col}")
        for col in CATEGORIES.get(name, []):
            if col not in df:
                continue
            counts = df[col].dropna().astype(str).value_counts().head(15)
            if counts.empty:
                continue
            for value, count in counts.items():
                categories.append({"object": name, "column": col,
                                   "value": value, "count": int(count)})
            chart(plots / f"{name}_{col}.svg", f"{name} · {col}",
                  counts.index.tolist(), counts.tolist(),
                  "Top 15 nonmissing values by frequency.")
        for col in YEAR_COLUMNS.get(name, []):
            if col not in df:
                continue
            years = year_counts(df[col], col)
            # Keep the historical display readable and report excluded years.
            valid = years[years.between(1800, 2100)]
            if valid.empty:
                continue
            decades = (valid // 10 * 10).value_counts().sort_index()
            chart(plots / f"{name}_{col}_decades.svg", f"{name} · {col} by decade",
                  [f"{int(y)}s" for y in decades.index], decades.tolist(),
                  f"Years 1800–2100 only. {len(years) - len(valid):,} parsed years outside range.")
        del df

    links = []
    for child, foreign, parent in [
        ("menupage", "menu_id", "menu"),
        ("menuitem", "menu_page_id", "menupage"),
        ("menuitem", "dish_id", "dish"),
    ]:
        if (child, foreign) in keys and (parent, "id") in keys:
            observed = keys[(child, foreign)]
            missing = observed - keys[(parent, "id")]
            links.append({"child": child, "foreign_key": foreign, "parent": parent,
                          "distinct_referenced_ids": len(observed),
                          "unmatched_distinct_ids": len(missing)})
    for filename, rows in [("objects", objects), ("columns", profiles),
                           ("numeric_stats", statistics), ("top_categories", categories),
                           ("relationships", links)]:
        pd.DataFrame(rows).to_csv(output_dir / f"{filename}.csv", index=False)
    lines = ["# Menu evolution descriptive analysis", "",
             "## Objects", "", "| Object | Rows | Columns | Duplicate rows |",
             "| --- | ---: | ---: | ---: |"]
    for obj in objects:
        lines.append(f"| {obj['object']} | {obj['rows']:,} | {obj['columns']} | "
                     f"{obj['duplicate_rows']:,} |")
    lines += ["", "## Selected numeric summaries", "",
              "| Object | Measure | Observed | Mean | Median | Min | Max |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in statistics:
        if row["column"] not in MEASURES.get(row["object"], []):
            continue
        lines.append(f"| {row['object']} | {row['column']} | {row['count']:,.0f} | "
                     f"{row['mean']:,.3g} | {row['50%']:,.3g} | "
                     f"{row['min']:,.3g} | {row['max']:,.3g} |")
    lines += ["", "## Structure", "",
              "Menus contain event and venue metadata. Menu pages reference menus. "
              "Menu items reference pages and dishes. Dishes describe named dishes "
              "and their recorded appearances.", "",
              "See columns.csv for types, missingness and distinct counts, "
              "numeric_stats.csv for means, standard deviations and quantiles, "
              "and relationships.csv for unmatched distinct foreign keys.", "",
              "## Distribution plots", "",
              "Plots are in plots/. Numeric plots exclude missing values and group "
              "the upper 1% when present. Category plots show the most frequent "
              "nonmissing values. Decade plots display years 1800–2100.", "",
              "Prices are as recorded. Currency may vary by menu, and missing prices "
              "are excluded from numeric summaries. Identifier fields are not plotted."]
    if links:
        lines += ["", "## References", "",
                  "| Child | Foreign key | Parent | Unmatched distinct IDs |",
                  "| --- | --- | --- | ---: |"]
        for link in links:
            lines.append(f"| {link['child']} | {link['foreign_key']} | "
                         f"{link['parent']} | {link['unmatched_distinct_ids']:,} |")
    lines += ["", "## Plot files", ""]
    for plot in sorted(plots.glob("*.svg")):
        lines.append(f"- [{plot.stem}](plots/{plot.name})")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pd.DataFrame(objects).to_string(index=False))
    print(f"\nResults written to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    analyze(args.input, args.output)


if __name__ == "__main__":
    main()
