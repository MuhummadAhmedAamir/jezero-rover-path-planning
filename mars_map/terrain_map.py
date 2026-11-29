"""Grid model of an elevation map: slope, blocked cells and traversal costs.

RoverTerrainMap is the interface search algorithms use to interact with a map.
Algorithms never touch the raw arrays; they only call the methods below.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

Coord = Tuple[int, int]  # (row, col)


@dataclass
class TerrainConfig:
    """Terrain rules shared by every planner."""

    max_slope_deg: float = 15.0        # cells steeper than this are impassable
    slope_penalty_weight: float = 5.0  # how strongly slope increases traversal cost
    eight_connected: bool = True       # 8 neighbours if True, else 4


class RoverTerrainMap:
    """Elevation grid with derived slope, blocked mask and per-cell traversal cost."""

    DIRS_4: List[Coord] = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    DIRS_8: List[Coord] = DIRS_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    def __init__(
        self,
        elevation: np.ndarray,
        cell_size_m: float = 20.0,
        valid_mask: Optional[np.ndarray] = None,
        config: Optional[TerrainConfig] = None,
        crs: Optional[str] = None,
    ) -> None:
        self.elevation = np.asarray(elevation, dtype=np.float64)
        if self.elevation.ndim != 2:
            raise ValueError("elevation must be a 2D array (rows, cols).")
        self.cell_size_m = float(cell_size_m)
        self.config = config if config is not None else TerrainConfig()
        self.crs = crs

        finite = np.isfinite(self.elevation)
        if valid_mask is None:
            self.valid_mask = finite
        else:
            self.valid_mask = np.asarray(valid_mask, dtype=bool) & finite

        self._recompute_terrain_layers()

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_geotiff(
        cls,
        path: str,
        row_off: int = 0,
        col_off: int = 0,
        height: Optional[int] = None,
        width: Optional[int] = None,
        config: Optional[TerrainConfig] = None,
    ) -> "RoverTerrainMap":
        """Load a full or cropped GeoTIFF elevation raster."""
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(path) as src:
            cell_size = float(abs(src.transform.a))
            crs = src.crs.to_string() if src.crs else None
            nodata = src.nodata
            win_h = src.height - row_off if height is None else height
            win_w = src.width - col_off if width is None else width
            if row_off < 0 or col_off < 0 or win_h <= 0 or win_w <= 0:
                raise ValueError("Invalid crop window offset or dimensions.")
            if row_off + win_h > src.height or col_off + win_w > src.width:
                raise ValueError("Crop window exceeds raster bounds.")
            window = Window(col_off=col_off, row_off=row_off, width=win_w, height=win_h)
            elevation = src.read(1, window=window).astype(np.float64)

        valid = np.ones_like(elevation, dtype=bool)
        if nodata is not None:
            valid &= ~np.isnan(elevation) if np.isnan(nodata) else ~np.isclose(elevation, nodata)
        return cls(elevation, cell_size, valid, config, crs)

    # ----------------------------------------------------------- derived layers

    def _recompute_terrain_layers(self) -> None:
        """Compute slope (degrees), blocked mask and per-cell cost from elevation and config."""
        elevation = self.elevation.copy()
        if not np.all(self.valid_mask):
            fill = float(np.mean(elevation[self.valid_mask])) if self.valid_mask.any() else 0.0
            elevation[~self.valid_mask] = fill

        dz_dy, dz_dx = np.gradient(elevation, self.cell_size_m, self.cell_size_m)
        self.slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
        self.blocked = (~self.valid_mask) | (self.slope_deg > self.config.max_slope_deg)

        normalized = np.clip(self.slope_deg / self.config.max_slope_deg, 0.0, 1.0)
        base_cost = 1.0 + self.config.slope_penalty_weight * normalized ** 2
        self.cost_grid = np.where(self.blocked, np.inf, base_cost)

    def update_config(self, config: TerrainConfig) -> None:
        """Change terrain rules (e.g. slope limit) and recompute the derived layers."""
        self.config = config
        self._recompute_terrain_layers()

    # -------------------------------------------------------------- grid queries

    @property
    def shape(self) -> Tuple[int, int]:
        return self.elevation.shape

    @property
    def rows(self) -> int:
        return self.elevation.shape[0]

    @property
    def cols(self) -> int:
        return self.elevation.shape[1]

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_blocked(self, r: int, c: int) -> bool:
        """True if out of bounds, invalid, or steeper than the slope limit."""
        return (not self.in_bounds(r, c)) or bool(self.blocked[r, c])

    def is_passable(self, r: int, c: int) -> bool:
        return not self.is_blocked(r, c)

    def get_elevation(self, r: int, c: int) -> float:
        return float(self.elevation[r, c])

    def get_slope(self, r: int, c: int) -> float:
        return float(self.slope_deg[r, c])

    def get_cost(self, r: int, c: int) -> float:
        """Per-cell traversal cost multiplier (inf if blocked)."""
        return float(self.cost_grid[r, c])

    # ------------------------------------------------- transitions and heuristic

    def step_distance_m(self, r1: int, c1: int, r2: int, c2: int) -> float:
        """Metric length of a move between adjacent cells."""
        if abs(r2 - r1) == 1 and abs(c2 - c1) == 1:
            return self.cell_size_m * math.sqrt(2.0)
        return self.cell_size_m

    def step_cost(self, r1: int, c1: int, r2: int, c2: int) -> float:
        """Cost of moving to an adjacent cell: step length in cells times mean cell cost.
        Returns inf if either cell is blocked."""
        if not (self.is_passable(r1, c1) and self.is_passable(r2, c2)):
            return math.inf
        step_scale = self.step_distance_m(r1, c1, r2, c2) / self.cell_size_m
        return step_scale * 0.5 * (float(self.cost_grid[r1, c1]) + float(self.cost_grid[r2, c2]))

    def neighbors(self, r: int, c: int) -> List[Tuple[Coord, float]]:
        """Passable neighbours of (r, c) as ((row, col), step_cost) pairs."""
        directions = self.DIRS_8 if self.config.eight_connected else self.DIRS_4
        result: List[Tuple[Coord, float]] = []
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if self.is_passable(nr, nc):
                result.append(((nr, nc), self.step_cost(r, c, nr, nc)))
        return result

    def heuristic(self, r1: int, c1: int, r2: int, c2: int, mode: str = "octile") -> float:
        """Estimated cost from (r1, c1) to (r2, c2) in grid steps.
        Admissible because every step costs at least 1 per cell moved.
        mode: 'octile' (tightest for 8-connected grids), 'euclidean' or 'manhattan'."""
        dr, dc = abs(r2 - r1), abs(c2 - c1)
        if mode == "octile":
            return float(max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc))
        if mode == "euclidean":
            return math.hypot(dr, dc)
        if mode == "manhattan":
            return float(dr + dc)
        raise ValueError(f"Unknown heuristic mode: {mode!r}")

    # ---------------------------------------------------- sampling and submaps

    def sample_valid_cell(self, rng: Optional[np.random.Generator] = None) -> Coord:
        """Pick a random passable (row, col) cell."""
        rng = rng if rng is not None else np.random.default_rng()
        free = np.argwhere(~self.blocked)
        if free.size == 0:
            raise RuntimeError("No passable cells on this map.")
        r, c = free[int(rng.integers(0, len(free)))]
        return (int(r), int(c))

    def submap(self, row_off: int, col_off: int, height: int, width: int) -> "RoverTerrainMap":
        """Cropped copy of the map, for fast prototyping on a small area."""
        if (row_off < 0 or col_off < 0 or height <= 0 or width <= 0
                or row_off + height > self.rows or col_off + width > self.cols):
            raise ValueError("Submap window out of bounds.")
        rows = slice(row_off, row_off + height)
        cols = slice(col_off, col_off + width)
        return RoverTerrainMap(
            self.elevation[rows, cols], self.cell_size_m,
            self.valid_mask[rows, cols], self.config, self.crs,
        )

    # --------------------------------------------------------------- evaluation

    def path_cost(self, path: List[Coord]) -> float:
        """Total traversal cost of a path (inf if it crosses a blocked cell)."""
        return float(sum(self.step_cost(*a, *b) for a, b in zip(path[:-1], path[1:])))

    def path_summary(self, path: List[Coord]) -> Dict[str, float]:
        """Metrics for comparing algorithms: steps, distance, cost, max slope, elevation change."""
        if not path:
            return {"steps": 0.0, "distance_m": 0.0, "total_cost": math.inf,
                    "max_slope_deg": 0.0, "net_elevation_change_m": 0.0}
        distance = sum(self.step_distance_m(*a, *b) for a, b in zip(path[:-1], path[1:]))
        return {
            "steps": float(len(path) - 1),
            "distance_m": distance,
            "total_cost": self.path_cost(path),
            "max_slope_deg": max(self.get_slope(r, c) for r, c in path),
            "net_elevation_change_m": self.get_elevation(*path[-1]) - self.get_elevation(*path[0]),
        }