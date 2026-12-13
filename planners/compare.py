"""Run Dijkstra and A* on the same start and goal and print the results.

    python -m planners.compare [--map orbital|true] [--start ROW COL --goal ROW COL]
"""
from __future__ import annotations

import argparse

from mars_map import World

from .search import astar, dijkstra

DEM = "data/JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", choices=["orbital", "true"], default="orbital")
    parser.add_argument("--start", type=int, nargs=2, metavar=("ROW", "COL"))
    parser.add_argument("--goal", type=int, nargs=2, metavar=("ROW", "COL"))
    parser.add_argument("--dem", default=DEM)
    args = parser.parse_args()

    world = World.from_geotiff(args.dem)
    terrain = world.orbital if args.map == "orbital" else world.terrain
    # Defaults: two cells near opposite corners.
    size = terrain.rows
    start = tuple(args.start) if args.start else (size * 9 // 10, size * 9 // 10)
    goal = tuple(args.goal) if args.goal else (size // 10, size // 2)

    print(f"{args.map} map, start {start}, goal {goal}")
    for name, planner in (("Dijkstra", dijkstra), ("A*", astar)):
        result = planner(terrain, start, goal)
        if not result.found:
            print(f"{name:9} no path (expanded {result.expanded})")
            continue
        info = terrain.path_summary(result.path)
        print(f"{name:9} cost {result.cost:.2f}, {info['distance_m'] / 1000:.2f} km, "
              f"expanded {result.expanded}, {result.runtime_s:.3f} s")


if __name__ == "__main__":
    main()
