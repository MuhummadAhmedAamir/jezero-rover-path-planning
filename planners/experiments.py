"""Compare the rover strategies on many random start and goal pairs.

    python -m planners.experiments [--trials 20] [--radius 10] [--memory 3000]
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from mars_map import World

from .rover import STRATEGIES, RoverConfig, octile, simulate
from .search import astar

DEM = "data/JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif"


class TruthMap:
    """The true map including rocks, used only to make fair trials."""

    def __init__(self, world):
        self.world, self.config = world, world.terrain.config

    def is_passable(self, r, c):
        return not self.world.is_true_blocked(r, c)

    def neighbors(self, r, c):
        return [(cell, cost) for cell, cost in self.world.terrain.neighbors(r, c)
                if not self.world.true_blocked[cell]]

    def heuristic(self, *args, **kwargs):
        return self.world.terrain.heuristic(*args, **kwargs)


def make_pairs(world, trials, seed=1, shortest=100, longest=400):
    """Random solvable pairs, with the best possible cost of each."""
    rng = np.random.default_rng(seed)
    truth = TruthMap(world)
    free = np.argwhere(~world.true_blocked)
    pairs = []
    while len(pairs) < trials:
        start, goal = (tuple(int(v) for v in free[i]) for i in rng.integers(len(free), size=2))
        if not shortest <= octile(start, goal) <= longest:
            continue
        best = astar(truth, start, goal)
        if best.found:
            pairs.append((start, goal, best.cost))
    return pairs


def run_trials(world, trials, config, seed=1, progress=None):
    rows = []
    for number, (start, goal, best) in enumerate(make_pairs(world, trials, seed), 1):
        for strategy in STRATEGIES:
            r = simulate(world, start, goal, strategy, config)
            rows.append({
                "trial": number, "strategy": strategy, "start": start, "goal": goal,
                "success": r.success, "path_cost": r.path_cost, "total_cost": r.total_cost,
                "cost_vs_best": r.path_cost / best if r.success else None,
                "rover_expanded": r.rover_expanded, "earth_expanded": r.earth_expanded,
                "peak_memory": r.peak_memory, "contacts": len(r.contacts), "reason": r.reason,
            })
        if progress:
            progress(number)
    return rows


def averages(rows):
    """Per strategy. Costs use only trials that every strategy completed, so they compare fairly."""
    trials = {row["trial"] for row in rows}
    common = {t for t in trials if all(r["success"] for r in rows if r["trial"] == t)}
    table = []
    for strategy in STRATEGIES:
        mine = [r for r in rows if r["strategy"] == strategy]
        shared = [r for r in mine if r["trial"] in common]

        def mean(key, data):
            return float(np.mean([r[key] for r in data])) if data else float("nan")

        table.append({
            "strategy": strategy,
            "success_%": 100 * mean("success", mine),
            "path_cost": mean("path_cost", shared),
            "total_cost": mean("total_cost", shared),
            "cost_vs_best": mean("cost_vs_best", shared),
            "rover_expanded": mean("rover_expanded", shared),
            "earth_expanded": mean("earth_expanded", shared),
            "peak_memory": mean("peak_memory", shared),
            "contacts": mean("contacts", shared),
        })
    return table, len(common)


def format_table(table, common, trials):
    lines = [f"{'':16}" + "".join(f"{row['strategy']:>13}" for row in table)]
    for key, label, digits in (
            ("success_%", "success %", 0), ("path_cost", "path cost", 1),
            ("total_cost", "with delays", 1), ("cost_vs_best", "x best path", 2),
            ("rover_expanded", "rover nodes", 0), ("earth_expanded", "Earth nodes", 0),
            ("peak_memory", "peak memory", 0), ("contacts", "contacts", 1)):
        lines.append(f"{label:16}" + "".join(f"{row[key]:13.{digits}f}" for row in table))
    lines.append(f"averages over the {common} of {trials} trials all strategies completed")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--radius", type=int, default=10)
    parser.add_argument("--memory", type=int, default=3000)
    parser.add_argument("--penalty", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="results.csv")
    parser.add_argument("--dem", default=DEM)
    args = parser.parse_args()

    world = World.from_geotiff(args.dem)
    config = RoverConfig(radius=args.radius, memory=args.memory, contact_penalty=args.penalty)
    rows = run_trials(world, args.trials, config, args.seed,
                      progress=lambda n: print(f"trial {n}/{args.trials} done", flush=True))
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table, common = averages(rows)
    print(format_table(table, common, args.trials))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()