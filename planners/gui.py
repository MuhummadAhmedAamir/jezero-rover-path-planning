"""Tkinter viewer: run single searches, or drive the rover and compare strategies.

    python -m planners.gui
"""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import numpy as np

from mars_map import World

from .experiments import averages, run_trials
from .rover import STRATEGIES, RoverConfig, simulate
from .search import ALGORITHMS

DEM = (Path(__file__).resolve().parent.parent / "data" /
       "JEZ_ctx_B_soc_008_DTM_MOLAtopography_DeltaGeoid_20m_Eqc_latTs0_lon0.tif")

VIEW = 700                      # canvas width and height in pixels
BG, PANEL, TEXT, MUTED = "#171412", "#221d1a", "#f1e6da", "#a8998b"
ACCENT = "#c8643c"
ROUTE, RUNNER = "#3fd0e0", "#ffffff"
# Elevation colours, low to high
RAMP = np.array([(74, 44, 38), (130, 70, 48), (181, 108, 66), (214, 156, 105), (243, 222, 190)])
BLOCKED = np.array((28, 22, 22))
HAZARD = np.array((225, 40, 60))
HEAT_EARLY, HEAT_LATE = np.array((255, 224, 138)), np.array((140, 80, 200))


TRAILS = {"Global only": "#ffd23f", "Local only": "#7ee04a", "Hybrid": "#3fd0e0",
          "Greedy": "#e86bd0"}
USES = {"Global only": "A*", "Local only": "RTAA*", "Hybrid": "A* + RTAA*",
        "Greedy": "Greedy"}
SHORT = {"Global only": "Global", "Local only": "Local", "Hybrid": "Hybrid", "Greedy": "Greedy"}


class Cancelled(Exception):
    pass


class Recorder:
    """Passes calls to a map and notes the order in which cells are expanded."""

    def __init__(self, terrain):
        self.terrain = terrain
        self.order = []

    def neighbors(self, r, c):
        self.order.append((r, c))
        return self.terrain.neighbors(r, c)

    def __getattr__(self, name):
        return getattr(self.terrain, name)


def shade(terrain):
    """RGB image of a map, one pixel per cell: elevation colours, hill shading, blocked cells."""
    z = np.where(terrain.valid_mask, terrain.elevation, np.nanmin(terrain.elevation))
    level = (z - z.min()) / max(float(np.ptp(z)), 1e-9)
    stops = np.linspace(0, 1, len(RAMP))
    rgb = np.stack([np.interp(level, stops, RAMP[:, i]) for i in range(3)], axis=-1)
    dy, dx = np.gradient(z, terrain.cell_size_m)
    rgb *= np.clip(1.0 + 1.4 * (dx + dy), 0.65, 1.3)[..., None]
    rgb = np.clip(rgb, 0, 255)
    rgb[terrain.blocked] = BLOCKED
    return rgb.astype(np.uint8)


class App:
    def __init__(self, root, world):
        self.root, self.world = root, world
        root.title("Jezero Rover Path Planner")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.map_name = tk.StringVar(value="orbital")
        self.algorithm = tk.StringVar(value="A*")
        self.show_rocks = tk.BooleanVar(value=False)
        self.show_search = tk.BooleanVar(value=True)   # rover tab: shade searched cells
        self.layers = []             # searched cells of the finished drives
        self._coarse_world = None
        self.status = tk.StringVar()
        self.generation = 0          # bumped to cancel a running search or animation
        self.busy = False
        self.strategy = tk.StringVar(value="Hybrid")
        self.radius = tk.StringVar(value="10")
        self.memory = tk.StringVar(value="3000")
        self.penalty = tk.StringVar(value="50")
        self.trials = tk.StringVar(value="10")
        self.drives = []             # finished rover drives shown on the map
        self.click_sets = tk.StringVar(value="start")

        self.canvas = tk.Canvas(root, width=VIEW, height=VIEW, bg=BG,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", padx=10, pady=10)
        self._build_panel()
        self._bind()
        self.change_map()

    # ------------------------------------------------------------------ layout

    def _build_panel(self):
        panel = tk.Frame(self.root, bg=PANEL, width=270)
        panel.pack(side="right", fill="y", padx=(0, 10), pady=10)

        def label(text, color=TEXT, font=("Helvetica", 10), top=2):
            tk.Label(panel, text=text, bg=PANEL, fg=color, font=font, justify="left",
                     anchor="w").pack(fill="x", padx=14, pady=(top, 0))

        def radios(variable, options, command=None):
            for text, value in options:
                tk.Radiobutton(panel, text=text, value=value, variable=variable,
                               command=command, bg=PANEL, fg=TEXT, selectcolor=BG,
                               activebackground=PANEL, activeforeground=TEXT,
                               highlightthickness=0, anchor="w").pack(fill="x", padx=14)

        label("JEZERO CRATER", ACCENT, ("Helvetica", 15, "bold"), 14)
        label("Rover path planner", MUTED)
        label("MAP", MUTED, ("Helvetica", 9, "bold"), 14)
        radios(self.map_name, [("Orbital (200 m cells)", "orbital"),
                               ("True (20 m cells)", "true")], self.change_map)
        tk.Checkbutton(panel, text="Show hidden rocks (true map)", variable=self.show_rocks,
                       command=self.change_rocks, bg=PANEL, fg=TEXT, selectcolor=BG,
                       activebackground=PANEL, activeforeground=TEXT,
                       highlightthickness=0, anchor="w").pack(fill="x", padx=14)
        tabs = ttk.Notebook(panel)
        tabs.pack(fill="x", padx=10, pady=(10, 0))
        search_tab, rover_tab = tk.Frame(tabs, bg=PANEL), tk.Frame(tabs, bg=PANEL)
        tabs.add(rover_tab, text="Rover")
        tabs.add(search_tab, text="Single search")

        def buttons(parent, items):
            for text, command in items:
                tk.Button(parent, text=text, command=command, pady=0).pack(
                    fill="x", padx=6, pady=(4, 0))

        def choices(parent, variable, values):
            for value in values:
                row = tk.Frame(parent, bg=PANEL)
                row.pack(fill="x", padx=6)
                tk.Radiobutton(row, text=value, value=value, variable=variable, bg=PANEL,
                               fg=TEXT, selectcolor=BG, activebackground=PANEL,
                               activeforeground=TEXT, highlightthickness=0).pack(side="left")
                if value in TRAILS:
                    tk.Frame(row, bg=TRAILS[value], width=24, height=4).pack(side="right")
                    tk.Label(row, text=USES[value], bg=PANEL, fg=MUTED,
                             font=("Helvetica", 8)).pack(side="left")

        choices(search_tab, self.algorithm, tuple(ALGORITHMS))
        buttons(search_tab, (("Find path", self.run),))

        choices(rover_tab, self.strategy, STRATEGIES)
        for text, variable, low, high, step in (
                ("Sensor radius (cells)", self.radius, 2, 40, 1),
                ("Memory (items)", self.memory, 100, 20000, 100),
                ("Delay per contact", self.penalty, 0, 1000, 10),
                ("Trials", self.trials, 1, 200, 1)):
            row = tk.Frame(rover_tab, bg=PANEL)
            row.pack(fill="x", padx=6, pady=1)
            tk.Label(row, text=text, bg=PANEL, fg=TEXT).pack(side="left")
            box = tk.Spinbox(row, from_=low, to=high, increment=step, width=6)
            box.configure(textvariable=variable)   # set after the range to keep the default
            box.pack(side="right")
        tk.Checkbutton(rover_tab, text="Show searched cells", variable=self.show_search,
                       command=self.render, bg=PANEL, fg=TEXT, selectcolor=BG,
                       activebackground=PANEL, activeforeground=TEXT,
                       highlightthickness=0, anchor="w").pack(fill="x", padx=6)
        buttons(rover_tab, (("Drive rover", self.drive_one), ("Compare all", self.compare),
                            ("Run random trials", self.run_experiment)))
        buttons(panel, (("Clear", self.clear), ("Reset view", self.reset_view)))

        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x", padx=14, pady=(8, 0))
        tk.Label(row, text="Click sets:", bg=PANEL, fg=TEXT).pack(side="left")
        for text, value in (("Start", "start"), ("Goal", "goal")):
            tk.Radiobutton(row, text=text, value=value, variable=self.click_sets, bg=PANEL,
                           fg=TEXT, selectcolor=BG, activebackground=PANEL,
                           activeforeground=TEXT, highlightthickness=0).pack(side="left")
        label("Right click: always sets goal\nDrag: move   Wheel: zoom\n"
              "Space: skip animation", MUTED, top=8)
        tk.Label(panel, textvariable=self.status, bg=PANEL, fg=TEXT, font=("Courier", 10),
                 justify="left", anchor="nw", width=36, wraplength=300).pack(
            fill="both", expand=True, padx=14, pady=6)

    def _bind(self):
        cv = self.canvas
        cv.bind("<ButtonPress-1>", self.press)
        cv.bind("<B1-Motion>", self.drag)
        cv.bind("<ButtonRelease-1>", self.release)
        for button in ("<Button-2>", "<Button-3>"):   # right click differs on macOS
            cv.bind(button, lambda e: self.pick("goal", e))
        cv.bind("<MouseWheel>", lambda e: self.zoom(e, 0.8 if e.delta > 0 else 1.25))
        cv.bind("<Button-4>", lambda e: self.zoom(e, 0.8))       # Linux wheel
        cv.bind("<Button-5>", lambda e: self.zoom(e, 1.25))
        self.root.bind("<space>", lambda e: setattr(self, "skip", True))

    # ------------------------------------------------------------------- state

    def change_map(self):
        self.terrain = (self.world.orbital if self.map_name.get() == "orbital"
                        else self.world.terrain)
        size = self.terrain.rows
        self.start = (size * 9 // 10, size * 9 // 10)
        self.goal = (size // 10, size // 2)
        self.radius.set("10" if self.map_name.get() == "true" else "2")   # cells of this map
        self.base = shade(self.terrain)
        self.clear()
        self.reset_view()

    def rover_world(self):
        """The world the rover drives in: the true map, or on the orbital map a world
        whose ground is the 200 m map (with its own hidden rocks and a coarser Earth map)."""
        if self.map_name.get() == "true":
            return self.world
        if self._coarse_world is None:
            self._coarse_world = World(self.world.orbital, coarse=2)
        return self._coarse_world

    def change_rocks(self):
        self.render()

    def clear(self):
        self.generation += 1
        self.busy = False
        self.skip = False
        self.paint = self.base.copy()
        self.path = []
        self.drives = []
        self.layers = []
        self.runner_at = None
        self.status.set("Ready.")
        if hasattr(self, "span"):
            self.render()

    def reset_view(self):
        self.top, self.left, self.span = 0.0, 0.0, float(self.terrain.rows)
        self.render()

    # ----------------------------------------------------------------- drawing

    def render(self):
        """Draw the visible part of the map, then the route and markers on top."""
        offsets = (np.arange(VIEW) + 0.5) * self.span / VIEW
        rows = np.clip((self.top + offsets).astype(int), 0, self.terrain.rows - 1)
        cols = np.clip((self.left + offsets).astype(int), 0, self.terrain.cols - 1)
        image = self.paint[np.ix_(rows, cols)]
        if self.show_search.get():
            for layer in self.layers:
                seen = layer["when"][np.ix_(rows, cols)] <= layer["upto"]
                if not seen.any():
                    continue
                if layer["color"] is None:      # heat: early to late, as in Single search
                    t = layer["order"][np.ix_(rows, cols)][seen] / layer["last"]
                    tint, alpha = HEAT_EARLY + (HEAT_LATE - HEAT_EARLY) * t[:, None], 0.6
                else:
                    tint, alpha = layer["color"], 0.22
                image[seen] = (image[seen] * (1 - alpha) + tint * alpha).astype(np.uint8)
        if self.show_rocks.get():
            image[self.rover_world().hazards[np.ix_(rows, cols)]] = HAZARD
        header = f"P6 {VIEW} {VIEW} 255\n".encode()
        self.photo = tk.PhotoImage(data=header + image.tobytes(), format="PPM")
        cv = self.canvas
        cv.delete("all")
        cv.create_image(0, 0, image=self.photo, anchor="nw")
        if len(self.path) > 1:
            points = [v for cell in self.path for v in self.screen(cell)]
            cv.create_line(*points, fill=ROUTE, width=3, capstyle="round", joinstyle="round")
        for strategy, cells, contacts in self.drives:
            if len(cells) > 1:
                points = [v for cell in cells for v in self.screen(cell)]
                cv.create_line(*points, fill=TRAILS[strategy], width=2)
            for index in contacts:       # white squares: calls to Earth
                x, y = self.screen(cells[index])
                cv.create_rectangle(x - 3, y - 3, x + 3, y + 3, fill="white", outline="black")
        for cell, text, color in ((self.start, "S", "#3fa34d"), (self.goal, "G", "#e0a526")):
            x, y = self.screen(cell)
            cv.create_oval(x - 9, y - 9, x + 9, y + 9, fill=color, outline="white", width=2)
            cv.create_text(x, y, text=text, fill="white", font=("Helvetica", 9, "bold"))
        if self.runner_at is not None:
            x, y = self.screen(self.runner_at)
            if self.drives:              # the rover's sensing range
                reach = self.sensor * VIEW / self.span
                cv.create_oval(x - reach, y - reach, x + reach, y + reach, outline="white")
            cv.create_oval(x - 6, y - 6, x + 6, y + 6, fill=RUNNER, outline=ACCENT, width=3)

    def screen(self, cell):
        scale = VIEW / self.span
        return ((cell[1] + 0.5 - self.left) * scale, (cell[0] + 0.5 - self.top) * scale)

    # ------------------------------------------------------------------- mouse

    def cell_at(self, event):
        r = int(self.top + event.y * self.span / VIEW)
        c = int(self.left + event.x * self.span / VIEW)
        return (r, c)

    def press(self, event):
        self.pressed = (event.x, event.y, self.top, self.left)
        self.dragged = False

    def drag(self, event):
        x, y, top, left = self.pressed
        if not self.dragged and abs(event.x - x) + abs(event.y - y) < 5:
            return
        self.dragged = True
        self.move_view(top - (event.y - y) * self.span / VIEW,
                       left - (event.x - x) * self.span / VIEW)

    def release(self, event):
        if not self.dragged:
            self.pick(self.click_sets.get(), event)

    def pick(self, which, event):
        cell = self.cell_at(event)
        if not self.terrain.is_passable(*cell):
            self.status.set(f"{cell} is blocked. Pick another spot.")
            return
        self.clear()
        setattr(self, which, cell)
        self.status.set(f"{which.title()} set to {cell}.")
        self.render()

    def zoom(self, event, factor):
        span = min(max(self.span * factor, 20.0), float(self.terrain.rows))
        shift = (self.span - span) / VIEW         # keep the cell under the pointer still
        top, left = self.top + event.y * shift, self.left + event.x * shift
        self.span = span
        self.move_view(top, left)

    def move_view(self, top, left):
        self.top = min(max(top, 0.0), self.terrain.rows - self.span)
        self.left = min(max(left, 0.0), self.terrain.cols - self.span)
        self.render()

    # ------------------------------------------------------------------ search

    def run(self):
        if self.busy:
            return
        self.clear()
        self.busy = True
        generation = self.generation
        name = self.algorithm.get()
        search = ALGORITHMS[name]
        recorder = Recorder(self.terrain)
        start, goal = self.start, self.goal
        box = {}

        def work():
            try:
                box["result"] = search(recorder, start, goal)
            except ValueError as error:      # a blocked start or goal
                box["error"] = str(error)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.status.set(f"Searching with {name}...")

        def wait():
            if generation != self.generation:
                return
            if thread.is_alive():
                self.root.after(100, wait)
            elif "result" not in box:
                self.busy = False
                self.status.set(box.get("error", "The search failed. See the terminal."))
            else:
                self.animate(generation, name, box["result"], recorder.order)

        wait()

    def animate(self, generation, name, result, order):
        cells = np.array(order, dtype=int).reshape(-1, 2)
        heat = HEAT_EARLY + (HEAT_LATE - HEAT_EARLY) * np.linspace(0, 1, len(cells))[:, None]
        batch = max(1, len(cells) // 120)

        def explore(done):
            if generation != self.generation:
                return
            end = len(cells) if self.skip else min(len(cells), done + batch)
            r, c = cells[done:end, 0], cells[done:end, 1]
            self.paint[r, c] = (0.4 * self.base[r, c] + 0.6 * heat[done:end]).astype(np.uint8)
            self.status.set(f"{name} exploring...\nexpanded {end:,}")
            self.render()
            if end < len(cells):
                self.root.after(16, explore, end)
            else:
                self.skip = False
                self.finish(generation, name, result)

        explore(0)

    def finish(self, generation, name, result):
        if not result.found:
            self.busy = False
            self.status.set(f"{name}: no route found.\nexpanded {result.expanded:,}")
            return
        self.path = result.path
        info = self.terrain.path_summary(result.path)
        lines = [f"{name}: route found", "",
                 f"cost      {result.cost:,.2f}",
                 f"distance  {info['distance_m'] / 1000:.2f} km",
                 f"max slope {info['max_slope_deg']:.1f} deg",
                 f"expanded  {result.expanded:,}",
                 f"search    {result.runtime_s:.2f} s"]
        if self.map_name.get() == "true":
            rocks = sum(bool(self.world.hazards[cell]) for cell in result.path)
            lines.append(f"rocks on route {rocks}")
        self.status.set("\n".join(lines))
        step = max(1, len(self.path) // 150)

        def drive(i):
            if generation != self.generation:
                return
            i = len(self.path) - 1 if self.skip else min(i, len(self.path) - 1)
            self.runner_at = self.path[i]
            self.render()
            if i < len(self.path) - 1:
                self.root.after(30, drive, i + step)
            else:
                self.busy = False
                self.skip = False

        drive(0)

    # ------------------------------------------------------------------- rover

    def settings(self):
        """Read the rover boxes; returns None (with a message) if one is invalid."""
        try:
            config = RoverConfig(radius=int(self.radius.get()), memory=int(self.memory.get()),
                                 contact_penalty=float(self.penalty.get()))
            trials = int(self.trials.get())
            if not (1 <= config.radius <= 60 and config.memory >= 10
                    and config.contact_penalty >= 0 and 1 <= trials <= 500):
                raise ValueError
        except ValueError:
            self.status.set("Check the boxes: radius 1-60, memory 10+,\ndelay 0+, trials 1-500.")
            return None
        return config, trials

    def search_layer(self, result, color=None):
        """Grids of when (path index) and in what order each cell was first searched."""
        world = self.rover_world()
        rows, cols = self.terrain.shape
        offsets = np.array([(a, b) for a in range(world.coarse) for b in range(world.coarse)])
        found = []
        for index, level, cells in result.searched:
            cell = np.asarray(cells, dtype=int).reshape(-1, 2)
            if level == "orbital":      # one coarse cell covers a block of cells
                cell = (cell[:, None, :] * world.coarse + offsets[None]).reshape(-1, 2)
            found.append((cell, index))
        if not found:
            return None
        cell = np.concatenate([c for c, _ in found])
        when = np.concatenate([np.full(len(c), i) for c, i in found])
        flat = np.clip(cell[:, 0], 0, rows - 1) * cols + np.clip(cell[:, 1], 0, cols - 1)
        unique, first = np.unique(flat, return_index=True)   # first search of each cell
        never = np.iinfo(np.int32).max
        grid_when = np.full(rows * cols, never, dtype=np.int64)
        grid_order = np.zeros(rows * cols, dtype=np.int64)
        grid_when[unique], grid_order[unique] = when[first], first
        return {"when": grid_when.reshape(rows, cols), "order": grid_order.reshape(rows, cols),
                "last": max(len(flat) - 1, 1), "color": color, "upto": never}

    def background(self, message, work, done):
        """Run work(check) off the interface thread, then done(value)."""
        self.clear()
        self.busy = True
        generation = self.generation
        box = {}

        def check(note=None):
            if generation != self.generation:
                raise Cancelled
            box["note"] = note

        def target():
            try:
                box["value"] = work(check)
            except Cancelled:
                pass
            except Exception as error:     # shown in the panel
                box["error"] = error

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        self.status.set(message)

        def wait():
            if generation != self.generation:
                return
            if thread.is_alive():
                if box.get("note"):
                    self.status.set(f"{message}\n{box['note']}")
                self.root.after(100, wait)
            elif "error" in box:
                self.busy = False
                self.status.set(str(box["error"]))
            else:
                done(box["value"])

        wait()

    def drive(self, strategies, done):
        settings = self.settings()
        if self.busy or settings is None:
            return
        config = settings[0]
        world = self.rover_world()
        start, goal = self.start, self.goal

        def work(check):
            results = []
            for strategy in strategies:
                check(f"{strategy}...")
                results.append(simulate(world, start, goal, strategy, config, record=True))
            return results

        def show(results):
            self.sensor = config.radius
            done(results)

        self.background("Driving the rover...", work, show)

    def drive_one(self):
        self.drive((self.strategy.get(),), lambda results: self.replay(results[0]))

    def replay(self, result):
        """Animate one finished drive."""
        generation = self.generation
        step = max(1, len(result.path) // 200)
        layer = self.search_layer(result)
        self.layers = [layer] if layer else []

        def frame(i):
            if generation != self.generation:
                return
            last = len(result.path) - 1
            i = last if self.skip else min(i, last)
            calls = [c for c in result.contacts if c <= i]
            if layer:
                layer["upto"] = i      # show the searches made so far
            self.drives = [(result.strategy, result.path[:i + 1], calls)]
            self.runner_at = result.path[i]
            self.render()
            self.status.set(f"{result.strategy}: driving\nsteps    {i:,}\ncontacts {len(calls)}")
            if i < last:
                self.root.after(30, frame, i + step)
                return
            self.busy = self.skip = False
            if layer:
                layer["upto"] = last
            outcome = "reached the goal" if result.success else f"FAILED: {result.reason}"
            self.status.set("\n".join([
                f"{result.strategy}: {outcome}",
                f"path cost    {result.path_cost:,.1f}",
                f"with delays  {result.total_cost:,.1f}",
                f"contacts     {len(result.contacts)}",
                f"rover nodes  {result.rover_expanded:,}",
                f"Earth nodes  {result.earth_expanded:,}",
                f"peak memory  {result.peak_memory:,}"]))

        frame(0)

    def compare(self):
        def show(results):
            self.drives = [(r.strategy, r.path, r.contacts) for r in results]
            layers = (self.search_layer(r, np.array([int(TRAILS[r.strategy][k:k + 2], 16)
                                                      for k in (1, 3, 5)])) for r in results)
            self.layers = [layer for layer in layers if layer]
            self.busy = False
            self.render()

            def count(n):
                return f"{n / 1000:.0f}k" if n >= 10000 else str(n)

            def row(label, values):
                return f"{label:8}" + "".join(f"{v:>7}" for v in values)

            lines = [row("", [SHORT[r.strategy] for r in results]),
                     row("success", ["yes" if r.success else "NO" for r in results]),
                     row("path", [f"{r.path_cost:.0f}" for r in results]),
                     row("w/delay", [f"{r.total_cost:.0f}" for r in results]),
                     row("contacts", [len(r.contacts) for r in results]),
                     row("rover n.", [count(r.rover_expanded) for r in results]),
                     row("Earth n.", [count(r.earth_expanded) for r in results]),
                     row("memory", [r.peak_memory for r in results])]
            if not all(r.success for r in results):
                lines.append("A failed drive's cost is partial.")
            self.status.set("\n".join(lines))

        self.drive(STRATEGIES, show)

    def run_experiment(self):
        settings = self.settings()
        if self.busy or settings is None:
            return
        config, trials = settings

        def work(check):
            check(f"trial 1/{trials}")
            return run_trials(self.world, trials, config,
                              progress=lambda n: check(f"trial {min(n + 1, trials)}/{trials}"))

        def show(rows):
            self.busy = False
            table, common = averages(rows)

            def row(label, key, digits=0):
                cells = (f"{t[key]:.{digits}f}" if not t[key] >= 10000
                         else f"{t[key] / 1000:.0f}k" for t in table)
                return f"{label:8}" + "".join(f"{v:>7}" for v in cells)

            self.status.set("\n".join([
                f"{'':8}" + "".join(f"{SHORT[t['strategy']]:>7}" for t in table),
                row("success%", "success_%"), row("path", "path_cost"),
                row("w/delay", "total_cost"), row("x best", "cost_vs_best", 2),
                row("contacts", "contacts", 1), row("rover n.", "rover_expanded"),
                row("Earth n.", "earth_expanded"), row("memory", "peak_memory"),
                f"{common}/{trials} trials completed by all"]))

        self.background("Running trials...", work, show)


def main():
    print("Loading the map...")
    world = World.from_geotiff(str(DEM))
    root = tk.Tk()
    App(root, world)
    root.mainloop()


if __name__ == "__main__":
    main()