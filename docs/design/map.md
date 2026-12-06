# Map and visuals

Rules for the map, its basemap, the lines a person can restyle, and the charts that sit under it. Everything here is proposed; none of it is built yet.

## Layers, bottom to top

1. Basemap ground (`basemap-ground`)
2. Basemap water, then roads (`basemap-water`, `basemap-road-minor`, `basemap-road-major`)
3. The fill: districts, results, demographics, compactness or population deviation
4. Precinct lines, then city (or county) lines
5. District borders; where one runs along a city line, the city line is drawn again down its middle, narrower than the border, so the edge reads as both
6. The state outline
7. County layers: Excess splits or County rule (see below)
8. Basemap place names, then district labels
9. The county layers' legend

Borders and labels always sit above the fill so a district is readable with or without the basemap.

## Basemap

The basemap is OpenFreeMap. It serves vector tiles only, with no ready-made images, so Mosaic draws a reduced set of layers itself: water, major roads, minor roads when zoomed in, and place names. It does not reproduce a full OpenFreeMap style.

- The basemap is a toggle in the map toolbar, next to the other overlays.
- It is on by default for the Districts fill and off by default for Results, Demographics, Compactness and Population deviation, because a translucent fill makes those colour scales harder to read. A person can turn it on for any fill.
- With the basemap on, the fill draws at the Fill opacity set in Map style (45% by default). With it off, the fill is opaque.
- Tiles are fetched when a map loads and kept on disk, so panning, zooming and later runs do not fetch again. With no connection, the map draws without a basemap and says so in the status line.
- The attribution line "Basemap: OpenFreeMap © OpenMapTiles, data from OpenStreetMap" is always shown under the map and included in exported images when the basemap is on.

## Map style

People can change how the lines draw. Map style sits under the map in two rows and applies to the screen and to exports.

| Control | Default | Range |
|---|---|---|
| District borders: width | 2.5px | 0.25 to 8px |
| District borders: colour | `map-district-line` | any |
| City lines: width | 1.5px | 0.25 to 8px |
| City lines: colour | `map-place-line` | any |
| Precinct lines: width | 0.5px | 0.25 to 8px |
| Precinct lines: colour | `map-precinct-line` | any |
| State outline: width | 2.5px | 0 to 8px |
| State outline: colour | `map-district-line` | any |
| Fill opacity | 45% with basemap, 100% without | 0 to 100% |

Each line has one checkbox that hides it: District lines, Counties (or Cities) or Splits, and Precincts. The Map style row offers a line's width and colour only while that line is on, so it lists only what is drawn. The state outline has no checkbox, so its width is always offered, and a width of 0 hides it.

A line is drawn centred on the boundary and antialiased, with the same weight at every angle: a 2px line is 2px of ink whether the border runs straight or on a diagonal. Exports widen every line by half the export's scale (a 3x PNG draws lines at 2x), continuously, so a larger export never has lighter lines. Choices are saved with the app's settings, not with a score preset. "City lines" takes the name of whatever unit the place column holds.

## County layers

Two checkboxes beside Splits, shown only when the map has a County column. Both are line overlays, so either can be on with any fill and with the other overlays. Neither changes a run: they are counted on the interface's side when the map refreshes, from a county x district tally that is advanced from the last plan it saw.

- **Excess splits** outlines each county that touches more districts than it needs: excess = max(0, touching - ceil(county population / ideal)), the count Classic Splitting scores.
- **County rule** checks the plan against the Texas House county rule (definitions and legal basis in `mosaic/county_rule.py`), whether or not the run enforces it, and with any fill. Each county with violations is outlined. The pieces that would have to move are hatched in the county's colour and given a thin outline of their own; they get no solid fill, so the district colours stay readable. In a small county those pieces are every piece but the largest; in an exact-fit county every piece of a crossing district; in a surplus county every crossing piece but the largest. Clicking a bar of the County Rule Status histogram turns the layer on for that bar's counties only, until the layer is switched off. This layer covers excess splits, so with both on only County rule is drawn, and the legend says so.

Outlines are one fixed width (2.5px on screen) whatever the zoom or count. Only the colour changes: light red for 1, medium red for 2 and deep red for 3 or more, from one constant (`EXCESS_BINS` in `mosaic/excess_splits.py`). Lines are opaque. A legend in the bottom-left corner of the map shows the swatches, the hatch ("piece to move") for County rule, and the total (V for County rule), on an opaque box.

The hatching is drawn into the map's image, like everything else on the map, so light rendering costs no more for it than normal rendering. A single tinted layer was measured as the alternative: about 60 ms per refresh on a 1100x600 North Carolina map, the same as hatching, so hatching is used in both modes.

Views > Excess Splits lists each county with excess (county, population, allowed, touching, excess), with the most excess first, then the largest population. Views > County Rule lists each county with violations: population, r, class (Exact fit, Small, Surplus), entitled or N, inside, touching, crossing, violations, and the pieces to move as "district N (population)", with total V at the top. It also shows the rule's phase and cap when the option is on. In both views, clicking a county zooms the map to it. In County Rule, clicking a piece outlines its district in cyan, and clicking it again clears the outline. Both views refresh on District Info's schedule.

## Visuals

Visuals are charts built from the plan on screen or from a batch of runs. A person adds one from "Add visual…" and removes it with its close button; each is a card with a title, one line saying what it shows, and the chart.

**Placement.** A new visual docks in a row at the bottom, under the run controls. From there a person can:

- **Move it** by dragging the grip at the left of its title, to another slot in the row or out of the row to float anywhere in the window, including over the map.
- **Resize it** by dragging its bottom-right corner. The chart redraws to fit; the minimum size is 180 by 140px.
- **Pin it** with the pin button. A pinned visual keeps its place and size when the window is resized or other visuals are added, and cannot be dragged until unpinned. An unpinned floating visual returns to the row when dragged back over it.

A docked card uses `window-bg` with `radius-sm`. A floating card uses `popup-bg`, a 1px `border` and `radius-lg`, so it reads as sitting above the screen. The pin is `check-mark` when on and `muted` when off. Positions, sizes and pins are saved with the app's settings and restored on the next launch.

Available from what Mosaic already computes:

| Visual | Source | Shows |
|---|---|---|
| Likely seats | Win Chance probabilities for the current plan | The chance of each Democratic seat count, as a histogram |
| Districts by party share | Partisanship view | Districts ordered by Democratic two-party share, with a 50% line |
| Win chance | Win Chance view | Modeled Democratic win probability per district |
| Score | Score history | The weighted total over the run |
| What is driving the score | Score Contributors | Each goal's share of the total beside its set strength |
| Temperature, Entropy | Run history | Annealing temperature and the rolling acceptance rate |
| Comet plot | Comet Plot view | Two chosen measures traced against each other |
| District table | District Info view | Population, deviation, shares and compactness per district |
| Batch histogram | Batch Runs | Any summary metric across all runs, with the median marked |
| Batch scatterplot | Batch Runs | Two summary metrics across runs |

Rules:

- A visual never changes the search. Showing one does not switch a score on.
- Party visuals use `dem`, `gop` and the `partisan-*` ramp. Every other series uses `slider-grab` on `plot-bg`, with `plot-axis-grid` and `plot-axis-text`.
- A visual that needs data the map lacks is listed in "Add visual…" with what it needs, and cannot be added.
- Charts redraw on the map's render interval, not every iteration.
