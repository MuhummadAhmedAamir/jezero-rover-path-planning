"""Rover simulation and the strategies: global only, local only, hybrid and greedy.

The rover drives on the true map. It sees blocked cells (slopes and rocks) only
within its sensing radius and remembers a limited number of things. Earth has the
orbital map plus whatever the rover reports when it makes contact.
"""
from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from dataclasses import dataclass, field

from mars_map import RoverTerrainMap, World

from .search import astar

STRATEGIES = ("Global only", "Local only", "Hybrid", "Greedy")
DIRS = RoverTerrainMap.DIRS_8
CORRIDOR = 1          # orbital cells either side of Earth's route
WAYPOINT_AHEAD = 3    # how many orbital cells ahead the hybrid rover aims
MOVES_PER_PLAN = 5    # rover moves between local searches
REVISIT_PENALTY = 2.0 # greedy: how much further a cell looks each time it is driven over


@dataclass
class RoverConfig:
    radius: int = 10              # sensing radius in true cells (20 m each)
    memory: int = 3000            # items the rover can hold
    lookahead: int = 200          # cells the rover may expand per local search
    contact_penalty: float = 50.0 # cost added for each Earth contact (delay)
    patience: int = 150           # hybrid: moves without progress before calling Earth


@dataclass
class DriveResult:
    strategy: str
    success: bool = False
    reason: str = ""
    path: list = field(default_factory=list)      # every cell the rover visited
    contacts: list = field(default_factory=list)  # index in path of each Earth contact
    path_cost: float = 0.0
    total_cost: float = 0.0       # path cost + contact penalties
    rover_expanded: int = 0
    earth_expanded: int = 0
    peak_memory: int = 0
    # Every search made, when recording: (index in path, level, cells expanded in order).
    # level is "true" (the rover's own grid) or "orbital" (Earth's coarser grid).
    searched: list = field(default_factory=list)


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc)


class Memory:
    """Bounded store; the least recently used item is forgotten first."""

    def __init__(self, limit):
        self.limit, self.items, self.peak = limit, OrderedDict(), 0

    def put(self, key, value):
        self.items[key] = value
        self.items.move_to_end(key)
        if len(self.items) > self.limit:
            self.items.popitem(last=False)
        self.peak = max(self.peak, len(self.items))

    def get(self, key, default=None):
        return self.items.get(key, default)


class _Plan:
    """A map for A*: an arbitrary passability rule with unit terrain cost."""

    def __init__(self, passable, log=None):
        self.passable = passable
        self.log = log        # if a list, every expanded cell is appended to it
        self.config = type("Config", (), {"eight_connected": True})

    def is_passable(self, r, c):
        return self.passable(r, c)

    def neighbors(self, r, c):
        if self.log is not None:
            self.log.append((r, c))
        return [((r + dr, c + dc), math.sqrt(2.0) if dr and dc else 1.0)
                for dr, dc in DIRS if self.passable(r + dr, c + dc)]

    def heuristic(self, r1, c1, r2, c2, mode="octile"):
        return octile((r1, c1), (r2, c2))


class Simulation:
    def __init__(self, world: World, start, goal, config: RoverConfig, strategy: str,
                 record: bool = False):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy!r}")
        for name, cell in (("start", start), ("goal", goal)):
            if world.is_true_blocked(*cell):
                raise ValueError(f"The {name} cell {cell} is blocked.")
        self.world, self.config, self.goal = world, config, tuple(goal)
        self.record = record      # keep every searched cell in result.searched
        self.position = tuple(start)
        self.memory = Memory(config.memory)
        self.result = DriveResult(strategy, path=[self.position])
        self.reported = set()     # blocked true cells Earth knows about
        self.seen = set()         # blocked cells in view right now
        self.avoid = set()        # orbital cells the hybrid rover got stuck on
        self.max_moves = int(20 * octile(start, goal)) + 500

    # ----------------------------------------------------------------- rover

    def blocked(self, cell):
        return self.world.is_true_blocked(*cell)

    def sense(self):
        r0, c0 = self.position
        k = self.config.radius
        self.seen = set()
        for r in range(r0 - k, r0 + k + 1):
            for c in range(c0 - k, c0 + k + 1):
                if (r - r0) ** 2 + (c - c0) ** 2 <= k * k and self.blocked((r, c)):
                    self.seen.add((r, c))
        for cell in self.seen:
            self.memory.put(("blocked", cell), True)

    def known_free(self, cell):
        """What the rover believes: unknown cells are assumed free."""
        return (self.world.terrain.in_bounds(*cell) and cell not in self.seen
                and ("blocked", cell) not in self.memory.items)

    def note_search(self, level, cells):
        if self.record and cells:
            self.result.searched.append((len(self.result.path) - 1, level, list(cells)))

    def note_memory(self, extra):
        self.result.peak_memory = max(self.result.peak_memory, len(self.memory.items) + extra)

    def move(self, cell):
        self.result.path_cost += self.world.terrain.step_cost(*self.position, *cell)
        self.position = cell
        self.result.path.append(cell)
        self.sense()

    def local_search(self, target, slack):
        """One RTAA* step: a limited A* towards target. Returns the moves to make
        (empty if every way is shut). slack = how close counts as arriving."""
        def estimate(cell):
            return max(octile(cell, target), self.memory.get(("h", target, cell), 0.0))

        start = self.position
        g, parent, closed = {start: 0.0}, {}, []
        done = set()
        queue = [(estimate(start), estimate(start), start)]
        best = None
        while queue:
            f, _, cell = heapq.heappop(queue)
            if cell in done:
                continue
            arrived = max(abs(cell[0] - target[0]), abs(cell[1] - target[1])) <= slack
            if arrived or len(closed) >= self.config.lookahead:
                best = (cell, f)
                break
            done.add(cell)
            closed.append(cell)
            for dr, dc in DIRS:
                nxt = (cell[0] + dr, cell[1] + dc)
                if nxt in done or not self.known_free(nxt):
                    continue
                cost = g[cell] + (math.sqrt(2.0) if dr and dc else 1.0)
                if cost < g.get(nxt, math.inf):
                    g[nxt], parent[nxt] = cost, cell
                    h = estimate(nxt)
                    heapq.heappush(queue, (cost + h, h, nxt))
        self.result.rover_expanded += len(closed)
        self.note_search("true", closed)
        self.note_memory(len(g))
        if best is None:
            return []
        cell, f = best
        for seen_cell in closed:   # learn: these cells are further away than they looked
            self.memory.put(("h", target, seen_cell), f - g[seen_cell])
        moves = []
        while cell != start:
            moves.append(cell)
            cell = parent[cell]
        return moves[::-1]

    def greedy_search(self):
        """Greedy best-first: a limited search ordered only by how close each cell looks
        to the goal. Remembered visits make old ground look further, to break loops."""
        def estimate(cell):
            return octile(cell, self.goal) + REVISIT_PENALTY * self.memory.get(("visits", cell), 0)

        start = self.position
        parent, expanded, closed = {start: None}, 0, []
        queue = [(estimate(start), start)]
        best = None
        while queue:
            _, cell = heapq.heappop(queue)
            if cell == self.goal or expanded >= self.config.lookahead:
                best = cell
                break
            expanded += 1
            closed.append(cell)
            for dr, dc in DIRS:
                nxt = (cell[0] + dr, cell[1] + dc)
                if nxt not in parent and self.known_free(nxt):
                    parent[nxt] = cell
                    heapq.heappush(queue, (estimate(nxt), nxt))
        self.result.rover_expanded += expanded
        self.note_search("true", closed)
        self.note_memory(len(parent))
        moves = []
        while best is not None and best != start:
            moves.append(best)
            best = parent[best]
        return moves[::-1]

    # ----------------------------------------------------------------- earth

    def contact(self):
        self.result.contacts.append(len(self.result.path) - 1)
        self.reported.update(self.seen)
        self.reported.update(key[1] for key in self.memory.items if key[0] == "blocked")

    def orbital_route(self):
        """Earth's A* on the orbital map, from the rover to the goal."""
        orbital = self.world.orbital
        start = self.world.to_orbital(*self.position)
        goal = self.world.to_orbital(*self.goal)

        def passable(r, c):
            return (r, c) in (start, goal) or (orbital.is_passable(r, c) and (r, c) not in self.avoid)

        class Coarse(_Plan):
            def neighbors(_, r, c):
                if _.log is not None:
                    _.log.append((r, c))
                result = []
                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if not passable(nr, nc):
                        continue
                    cost = sum(orbital.get_cost(*x) if orbital.is_passable(*x) else 6.0
                               for x in ((r, c), (nr, nc))) / 2
                    result.append(((nr, nc), cost * (math.sqrt(2.0) if dr and dc else 1.0)))
                return result

        log = [] if self.record else None
        found = astar(Coarse(passable, log), start, goal)
        self.result.earth_expanded += found.expanded
        self.note_search("orbital", log)
        return found.path

    def drive_commands(self):
        """Earth's 20 m route: inside the orbital corridor first, anywhere if that fails."""
        coarse = self.orbital_route()
        near = {(r + dr, c + dc) for r, c in coarse
                for dr in range(-CORRIDOR, CORRIDOR + 1)
                for dc in range(-CORRIDOR, CORRIDOR + 1)}
        terrain = self.world.terrain

        def free(r, c):
            return terrain.in_bounds(r, c) and (r, c) not in self.reported

        rules = [lambda r, c: free(r, c) and self.world.to_orbital(r, c) in near, free]
        for rule in rules if near else rules[1:]:
            log = [] if self.record else None
            found = astar(_Plan(rule, log), self.position, self.goal)
            self.result.earth_expanded += found.expanded
            self.note_search("true", log)
            if found.found:
                return found.path[1:]
        return []

    # ------------------------------------------------------------ strategies

    def global_only(self):
        commands = []
        while self.position != self.goal and len(self.result.path) <= self.max_moves:
            if not commands or any(cell in self.seen for cell in commands):
                self.contact()
                commands = self.drive_commands()
                if not commands:
                    return "Earth found no route"
                commands = commands[:self.config.memory]   # only what fits on board
                self.note_memory(len(commands))
            self.move(commands.pop(0))
        return ""

    def follow(self, target, slack):
        moves = self.local_search(target, slack)
        for cell in moves[:MOVES_PER_PLAN]:
            if cell in self.seen:
                break
            self.move(cell)
        return bool(moves)

    def local_only(self):
        while self.position != self.goal and len(self.result.path) <= self.max_moves:
            if not self.follow(self.goal, 0):
                return "boxed in"
        return ""

    def greedy(self):
        while self.position != self.goal and len(self.result.path) <= self.max_moves:
            moves = self.greedy_search()
            if not moves:
                return "boxed in"
            for cell in moves[:MOVES_PER_PLAN]:
                if cell in self.seen:
                    break
                key = ("visits", self.position)
                self.memory.put(key, self.memory.get(key, 0) + 1)
                self.move(cell)
        return ""

    def hybrid(self):
        route, index, best, since = [], 0, math.inf, 0
        need_plan = True
        calls_without_gain = 0
        while self.position != self.goal and len(self.result.path) <= self.max_moves:
            if need_plan:
                self.contact()
                route = self.orbital_route()
                if not route and self.avoid:      # Earth gave up too much: start again
                    self.avoid.clear()
                    route = self.orbital_route()
                if not route:
                    return "Earth found no route"
                self.note_memory(len(route))
                index, best, since, need_plan = 0, math.inf, 0, False

            here = self.world.to_orbital(*self.position)
            for i in range(index, min(index + 2 * WAYPOINT_AHEAD, len(route))):
                if max(abs(route[i][0] - here[0]), abs(route[i][1] - here[1])) <= 1:
                    index = i
            ahead = index + WAYPOINT_AHEAD
            if ahead >= len(route) - 1:
                target, slack = self.goal, 0
            else:
                target, slack = self.world.to_true(*route[ahead]), self.world.coarse // 2

            moves_before = len(self.result.path)
            moved = self.follow(target, slack)
            # progress = closer to the goal end of Earth's route
            score = (len(route) - index) * 100 + octile(self.position, target)
            if score < best - 1:
                best, since, calls_without_gain = score, 0, 0
            else:
                since += len(self.result.path) - moves_before
            if not moved or since > self.config.patience:
                calls_without_gain += 1
                if calls_without_gain > 20:
                    return "stuck"
                if ahead < len(route) - 1:
                    self.avoid.add(route[ahead])
                need_plan = True
        return ""

    def run(self) -> DriveResult:
        self.sense()
        run = {"Global only": self.global_only, "Local only": self.local_only,
               "Hybrid": self.hybrid, "Greedy": self.greedy}[self.result.strategy]
        reason = "" if self.position == self.goal else run()
        result = self.result
        result.success = self.position == self.goal
        result.reason = "" if result.success else (reason or "move limit reached")
        result.total_cost = result.path_cost + self.config.contact_penalty * len(result.contacts)
        return result


def simulate(world, start, goal, strategy, config=None, record=False) -> DriveResult:
    return Simulation(world, start, goal, config or RoverConfig(), strategy, record).run()