"""The world: a full-resolution true map and the coarse orbital map derived from it."""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from .terrain_map import Coord, RoverTerrainMap, TerrainConfig


class OrbitalTerrainMap(RoverTerrainMap):
    """Coarse map. Besides its own slope, it blocks coarse cells that are mostly
    blocked at full resolution, because averaging hides narrow steep features."""

    def __init__(self, *args, extra_blocked: Optional[np.ndarray] = None, **kwargs) -> None:
        self._extra_blocked = extra_blocked
        super().__init__(*args, **kwargs)

    def _recompute_terrain_layers(self) -> None:
        super()._recompute_terrain_layers()
        if self._extra_blocked is not None:
            self.blocked = self.blocked | self._extra_blocked
            self.cost_grid = np.where(self.blocked, np.inf, self.cost_grid)


class World:
    """Both views of one terrain.

    terrain       full-resolution map (the true map); slope-blocked cells only
    hazards       boolean grid of small hidden obstacles; exist on the true map only
    true_blocked  terrain.blocked | hazards (ground truth)
    orbital       coarse map (block average of the true elevation); no hazards
    """

    def __init__(
        self,
        terrain: RoverTerrainMap,
        coarse: int = 10,
        hazard_rate: float = 0.02,
        seed: int = 42,
        orbital_block_fraction: float = 0.3,
    ) -> None:
        self.terrain = terrain
        self.coarse = coarse
        self.orbital_block_fraction = orbital_block_fraction

        rng = np.random.default_rng(seed)
        self.hazards = (rng.random(terrain.shape) < hazard_rate) & ~terrain.blocked
        self.true_blocked = terrain.blocked | self.hazards
        self.orbital = self._build_orbital()

    @classmethod
    def from_geotiff(
        cls,
        path: str,
        row_off: int = 128,
        col_off: int = 149,
        size: int = 1000,
        config: Optional[TerrainConfig] = None,
        **kwargs,
    ) -> "World":
        """Build the world from a DEM GeoTIFF. The default crop is a size x size window
        at native resolution (1000 x 1000 cells at 20 m = 20 km x 20 km)."""
        terrain = RoverTerrainMap.from_geotiff(path, row_off, col_off, size, size, config)
        return cls(terrain, **kwargs)

    def _build_orbital(self) -> OrbitalTerrainMap:
        """Block-average the true elevation by `coarse` in each direction."""
        f, t = self.coarse, self.terrain
        rows, cols = t.rows // f, t.cols // f
        elevation = np.where(t.valid_mask, t.elevation, np.nan)[: rows * f, : cols * f]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
            coarse_elevation = np.nanmean(elevation.reshape(rows, f, cols, f), axis=(1, 3))
        blocked_share = t.blocked[: rows * f, : cols * f].reshape(rows, f, cols, f).mean(axis=(1, 3))
        return OrbitalTerrainMap(
            coarse_elevation,
            cell_size_m=t.cell_size_m * f,
            config=t.config,
            crs=t.crs,
            extra_blocked=blocked_share >= self.orbital_block_fraction,
        )

    # ------------------------------------------------------- coordinate mapping

    def to_orbital(self, r: int, c: int) -> Coord:
        """Orbital cell that contains true-map cell (r, c)."""
        return (min(r // self.coarse, self.orbital.rows - 1),
                min(c // self.coarse, self.orbital.cols - 1))

    def to_true(self, orbital_r: int, orbital_c: int) -> Coord:
        """Centre true-map cell of orbital cell (orbital_r, orbital_c)."""
        half = self.coarse // 2
        return (orbital_r * self.coarse + half, orbital_c * self.coarse + half)

    def is_true_blocked(self, r: int, c: int) -> bool:
        """Ground truth: steep, invalid, out of bounds, or hazard."""
        return (not self.terrain.in_bounds(r, c)) or bool(self.true_blocked[r, c])

    def summary(self) -> str:
        t, o = self.terrain, self.orbital
        return (
            f"True map    {t.shape}, cell {t.cell_size_m:.0f} m, "
            f"slope limit {t.config.max_slope_deg:.0f} deg, "
            f"steep-blocked {t.blocked.mean():.2%}, hazards {self.hazards.mean():.2%}\n"
            f"Orbital map {o.shape}, cell {o.cell_size_m:.0f} m, blocked {o.blocked.mean():.2%}"
        )