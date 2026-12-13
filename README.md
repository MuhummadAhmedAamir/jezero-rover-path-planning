# Mars Rover Path Planning: Jezero Crater Map

This repository holds the terrain layer: the true map built from NASA elevation data, the coarse orbital map derived
from it, and the interface search algorithms use to interact with them.
Search algorithms are added on top of this interface, in `planners/`.

## Structure

```
mars_map/
  terrain_map.py   RoverTerrainMap + TerrainConfig: the interface for search algorithms
  world.py         World: true map, hidden hazards, coarse orbital map
  preview.py       optional check: build from a DEM, print a summary, save an image
data/
  JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif   source elevation raster
requirements.txt
planners/
  search.py        single-search algorithms
  compare.py       run both on one start and goal
  rover.py         rover simulation: global only, local only and hybrid
  experiments.py   compare the strategies over random trials
  gui.py           Tkinter viewer
```

## Data

- Source: USGS Astrogeology, Mars 2020 Jezero crater landing site products,
  CTX DTM mosaic `JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif`
  (20 m per pixel, 1512 x 1596, about 9 MB). It is committed at `data/` so everyone builds
  the same maps; the original is on the USGS Astrogeology page "Mars 2020 Jezero crater
  landing site products".
- **True map:** a 1000 x 1000 crop (row offset 128, column offset 149) at native
  resolution, which covers 20 km x 20 km around the rim-to-delta area.
- **Hazards:** about 2% of free true-map cells (fixed seed) are small hidden obstacles
  (rocks). They exist only on the true map.
- **Orbital map:** the true elevation averaged over 10 x 10 blocks (100 x 100 cells of
  200 m). It has no hazards and smoother slopes, so it misses fine detail. A coarse cell
  is also blocked when at least 30% of its true cells are blocked.
- **Terrain rules:** a cell is impassable above a 15 degree slope. Cell cost is
  `1 + 5 * (slope / 15)^2`. Moves are 8-connected, diagonal steps are sqrt(2) cells long,
  and a step costs its length in cells times the mean cost of the two cells.

## Setup

```
pip install -r requirements.txt
python -m mars_map.preview --dem data/JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif
```

The preview prints the map summary and saves `world_preview.png`.

## Using the maps

```python
from mars_map import World

world = World.from_geotiff("data/JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif")
true_map = world.terrain       # 1000 x 1000, full detail
orbital = world.orbital        # 100 x 100, coarse (Earth's view)

for (row, col), cost in orbital.neighbors(50, 50):
    ...
```

`world.hazards` and `world.is_true_blocked` are ground truth. Planners that model Earth's
knowledge must plan on `world.orbital` or `world.terrain`, never on the hazard layer.
Orbital costs are in coarse-cell units (one step is 200 m), so do not compare them
directly with true-map costs.

## Interface (`RoverTerrainMap`)

| Method / attribute                       | Purpose                                                    |
| ---------------------------------------- | ---------------------------------------------------------- |
| `shape`, `rows`, `cols`, `cell_size_m`   | Grid size and resolution                                   |
| `in_bounds(r, c)`                        | Inside the grid                                            |
| `is_passable(r, c)` / `is_blocked(r, c)` | Goal and move legality                                     |
| `get_elevation`, `get_slope`, `get_cost` | Per-cell values                                            |
| `neighbors(r, c)`                        | Passable neighbours as `((row, col), step_cost)`           |
| `step_cost(r1, c1, r2, c2)`              | Cost of one move (`inf` if blocked)                        |
| `step_distance_m(r1, c1, r2, c2)`        | Metric length of one move                                  |
| `heuristic(r1, c1, r2, c2, mode)`        | `octile` (default), `euclidean` or `manhattan`; admissible |
| `path_cost(path)`, `path_summary(path)`  | Evaluate a path: steps, distance, cost, max slope          |
| `sample_valid_cell(rng)`                 | Random passable cell, for start and goal sampling          |
| `submap(row, col, height, width)`        | Cropped copy for fast prototyping                          |
| `update_config(config)`                  | Change the slope limit or cost weights and recompute       |

`World` adds `to_orbital(r, c)`, `to_true(R, C)`, `is_true_blocked(r, c)` and `summary()`.
Coordinates are always `(row, col)`.

## Search algorithms

`planners/search.py` holds A*, Dijkstra, Greedy best-first and RTAA*. All four are in the viewer's
Single search tab. Greedy best-first and RTAA* are not guaranteed to find the cheapest route.

```
python -m planners.compare              # orbital map
python -m planners.compare --map true   # full-resolution map, hidden rocks ignored
```

## Rover strategies

| Strategy    | Earth                                              | Rover                                   |
| ----------- | -------------------------------------------------- | --------------------------------------- |
| Global only | A* on the orbital map, then A* at 20 m for commands | Follows commands, calls when blocked    |
| Local only  | Never contacted                                    | RTAA* towards the goal                  |
| Hybrid      | A* on the orbital map for waypoints                | RTAA* between waypoints, calls if stuck |

The rover senses blocked cells within `radius` cells. `memory` limits the items it stores
(obstacles and learned estimates); `peak_memory` also counts the current search or command list.
Earth has no memory limit. `total cost = path cost + penalty x contacts` (the first call counts).
Path cost is measured on the true map. A drive fails if it gets stuck or passes its move limit.

```
In the viewer's Rover tab the rover can drive on either map. On the Orbital (200 m) map it drives on a
200 m world with its own hidden rocks (sensor radius is then in 200 m cells). "Show searched cells" shades
every cell the rover and Earth searched, early to late as in Single search (one colour per strategy in Compare all).

python -m planners.gui
python -m planners.experiments --trials 20     # prints a table and saves results.csv
```