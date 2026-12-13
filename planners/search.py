"""Single searches on a RoverTerrainMap: the whole map is known in advance.

All use only the map's public methods: is_passable, neighbors and heuristic.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

from mars_map import Coord, RoverTerrainMap


@dataclass
class SearchResult:
    path: List[Coord]   # start to goal inclusive; empty if there is no route
    cost: float         # total path cost; inf if there is no route
    expanded: int       # cells whose neighbours were explored
    runtime_s: float

    @property
    def found(self) -> bool:
        return bool(self.path)


def _best_first(terrain: RoverTerrainMap, start: Coord, goal: Coord,
                heuristic: Callable[[Coord], float]) -> SearchResult:
    began = time.perf_counter()
    for name, cell in (("start", start), ("goal", goal)):
        if not terrain.is_passable(*cell):
            raise ValueError(f"The {name} cell {cell} is blocked or outside the map.")

    best: Dict[Coord, float] = {start: 0.0}
    parent: Dict[Coord, Coord] = {}
    closed = set()
    # Entries are (priority, heuristic, cell): ties go to the cell nearer the goal.
    queue = [(heuristic(start), heuristic(start), start)]
    expanded = 0

    while queue:
        _, _, cell = heapq.heappop(queue)
        if cell in closed:
            continue  # outdated queue entry
        if cell == goal:
            path = [cell]
            while cell != start:
                cell = parent[cell]
                path.append(cell)
            path.reverse()
            return SearchResult(path, best[goal], expanded, time.perf_counter() - began)
        closed.add(cell)
        expanded += 1

        for neighbor, step in terrain.neighbors(*cell):
            new_cost = best[cell] + step
            if neighbor not in closed and new_cost < best.get(neighbor, math.inf):
                best[neighbor] = new_cost
                parent[neighbor] = cell
                h = heuristic(neighbor)
                heapq.heappush(queue, (new_cost + h, h, neighbor))

    return SearchResult([], math.inf, expanded, time.perf_counter() - began)


def dijkstra(terrain: RoverTerrainMap, start: Coord, goal: Coord) -> SearchResult:
    """Cheapest path, exploring outwards by cost with no sense of direction."""
    return _best_first(terrain, start, goal, lambda cell: 0.0)


def astar(terrain: RoverTerrainMap, start: Coord, goal: Coord) -> SearchResult:
    """Cheapest path, steered towards the goal by a distance estimate."""
    # Octile never overestimates with 8 directions; with 4, Manhattan is the tight choice.
    mode = "octile" if terrain.config.eight_connected else "manhattan"
    return _best_first(terrain, start, goal,
                       lambda cell: terrain.heuristic(*cell, *goal, mode=mode))


# ------------------------------------------------------------------ helpers

def _check(terrain, start, goal):
    for name, cell in (("start", start), ("goal", goal)):
        if not terrain.is_passable(*cell):
            raise ValueError(f"The {name} cell {cell} is blocked or outside the map.")


def _trace(parent, cell):
    path = [cell]
    while parent[cell] is not None:
        cell = parent[cell]
        path.append(cell)
    return path[::-1]


def _result(terrain, path, expanded, began):
    cost = terrain.path_cost(path) if path else math.inf
    return SearchResult(path, cost, expanded, time.perf_counter() - began)


# ---------------------------------------------------------- greedy best-first

def greedy_best_first(terrain, start, goal) -> SearchResult:
    """Always expands the cell that looks closest to the goal. Remembers visited cells."""
    began = time.perf_counter()
    _check(terrain, start, goal)
    parent = {start: None}
    queue = [(terrain.heuristic(*start, *goal), start)]
    expanded = 0
    while queue:
        _, cell = heapq.heappop(queue)
        if cell == goal:
            return _result(terrain, _trace(parent, cell), expanded, began)
        expanded += 1
        for neighbor, _ in terrain.neighbors(*cell):
            if neighbor not in parent:
                parent[neighbor] = cell
                heapq.heappush(queue, (terrain.heuristic(*neighbor, *goal), neighbor))
    return _result(terrain, [], expanded, began)


# --------------------------------------------------------- move as you search

def rtaa_star(terrain, start, goal, lookahead: int = 200,
              max_moves: int = 200_000) -> SearchResult:
    """RTAA*: search a few cells, learn better estimates, move, repeat."""
    began = time.perf_counter()
    _check(terrain, start, goal)
    learned = {}

    def h(cell):
        return learned.get(cell) or terrain.heuristic(*cell, *goal)

    path, position, expanded = [start], start, 0
    while position != goal and len(path) <= max_moves:
        g, parent, closed = {position: 0.0}, {position: None}, []
        queue = [(h(position), h(position), position)]
        target = None
        while queue:
            f, _, cell = heapq.heappop(queue)
            if cell in closed:
                continue
            if cell == goal or len(closed) >= lookahead:
                target = (cell, f)
                break
            closed.append(cell)
            for neighbor, step in terrain.neighbors(*cell):
                cost = g[cell] + step
                if cost < g.get(neighbor, math.inf):
                    g[neighbor], parent[neighbor] = cost, cell
                    heapq.heappush(queue, (cost + h(neighbor), h(neighbor), neighbor))
        expanded += len(closed)
        if target is None:
            break
        for cell in closed:
            learned[cell] = target[1] - g[cell]
        moves = _trace(parent, target[0])[1:]
        path.extend(moves)
        position = target[0]
    return _result(terrain, path if position == goal else [], expanded, began)


ALGORITHMS = {
    "A*": astar,
    "Dijkstra": dijkstra,
    "Greedy best-first": greedy_best_first,
    "RTAA*": rtaa_star,
}