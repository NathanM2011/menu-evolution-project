# Menu Evolution Project

Python analyses live in `src/`. Generated tables, reports, and plots live in
`processed/`, grouped by analysis. The scripts read the source CSVs from the
neighboring `menu-evolution-data/data/raw:/` directory.

Install the Python dependencies with `python3 -m pip install pandas numpy Pillow`.
From the workspace directory, run for example

```sh
python3 menu-evolution-project/src/data_desc.py
python3 menu-evolution-project/src/protein_share_of_dishes.py
```

The scripts use project-relative defaults. Most also accept `--input` and
`--output` to override the source and destination. The protein share analysis
retains decades with at least 30 cataloged menus by default. Use
`--min-menus` to change that threshold.
