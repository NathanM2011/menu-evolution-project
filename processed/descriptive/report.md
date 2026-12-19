# Menu evolution descriptive analysis

## Objects

| Object | Rows | Columns | Duplicate rows |
| --- | ---: | ---: | ---: |
| dish | 426,740 | 9 | 0 |
| menu | 17,545 | 20 | 0 |
| menuitem | 1,334,410 | 9 | 0 |
| menupage | 66,937 | 7 | 0 |

## Selected numeric summaries

| Object | Measure | Observed | Mean | Median | Min | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| dish | menus_appeared | 426,740 | 3.05 | 1 | 0 | 7.75e+03 |
| dish | times_appeared | 426,740 | 3.13 | 1 | -6 | 8.5e+03 |
| dish | lowest_price | 397,639 | 0.957 | 0 | 0 | 1.04e+03 |
| dish | highest_price | 397,639 | 1.59 | 0 | 0 | 3.05e+03 |
| menu | page_count | 17,545 | 3.48 | 2 | 1 | 74 |
| menu | dish_count | 17,545 | 75.7 | 35 | 0 | 4.05e+03 |
| menuitem | price | 888,271 | 12.8 | 0.4 | 0 | 1.8e+05 |
| menuitem | high_price | 91,992 | 8.09 | 1.25 | 0 | 7.8e+03 |
| menuitem | xpos | 1,334,410 | 0.389 | 0.377 | 0 | 0.985 |
| menuitem | ypos | 1,334,410 | 0.55 | 0.567 | 0 | 0.998 |
| menupage | page_number | 65,735 | 3.76 | 2 | 1 | 74 |
| menupage | full_height | 66,608 | 3.86e+03 | 3.63e+03 | 616 | 1.2e+04 |
| menupage | full_width | 66,608 | 2.78e+03 | 2.53e+03 | 558 | 9.18e+03 |

## Structure

Menus contain event and venue metadata. Menu pages reference menus. Menu items reference pages and dishes. Dishes describe named dishes and their recorded appearances.

See columns.csv for types, missingness and distinct counts, numeric_stats.csv for means, standard deviations and quantiles, and relationships.csv for unmatched distinct foreign keys.

## Distribution plots

Plots are in plots/. Numeric plots exclude missing values and group the upper 1% when present. Category plots show the most frequent nonmissing values. Decade plots display years 1800–2100.

Prices are as recorded. Currency may vary by menu, and missing prices are excluded from numeric summaries. Identifier fields are not plotted.

## References

| Child | Foreign key | Parent | Unmatched distinct IDs |
| --- | --- | --- | ---: |
| menupage | menu_id | menu | 2,271 |
| menuitem | menu_page_id | menupage | 0 |
| menuitem | dish_id | dish | 3 |

## Plot files

- [dish_first_appeared_decades](plots/dish_first_appeared_decades.svg)
- [dish_highest_price](plots/dish_highest_price.svg)
- [dish_last_appeared_decades](plots/dish_last_appeared_decades.svg)
- [dish_lowest_price](plots/dish_lowest_price.svg)
- [dish_menus_appeared](plots/dish_menus_appeared.svg)
- [dish_times_appeared](plots/dish_times_appeared.svg)
- [menu_currency](plots/menu_currency.svg)
- [menu_date_decades](plots/menu_date_decades.svg)
- [menu_dish_count](plots/menu_dish_count.svg)
- [menu_event](plots/menu_event.svg)
- [menu_occasion](plots/menu_occasion.svg)
- [menu_page_count](plots/menu_page_count.svg)
- [menu_status](plots/menu_status.svg)
- [menu_venue](plots/menu_venue.svg)
- [menuitem_created_at_decades](plots/menuitem_created_at_decades.svg)
- [menuitem_high_price](plots/menuitem_high_price.svg)
- [menuitem_price](plots/menuitem_price.svg)
- [menuitem_updated_at_decades](plots/menuitem_updated_at_decades.svg)
- [menuitem_xpos](plots/menuitem_xpos.svg)
- [menuitem_ypos](plots/menuitem_ypos.svg)
- [menupage_full_height](plots/menupage_full_height.svg)
- [menupage_full_width](plots/menupage_full_width.svg)
- [menupage_page_number](plots/menupage_page_number.svg)
