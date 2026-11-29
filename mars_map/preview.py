"""Check the maps: build the world from a DEM, print a summary and save a preview image.

    python -m mars_map.preview --dem path/to/dem.tif [--out world_preview.png]
"""
from __future__ import annotations

import argparse

import numpy as np

from .terrain_map import TerrainConfig
from .world import World


def save_preview(world: World, out_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    views = [
        (world.terrain, "True map (blocked = black, hazards = red)", world.hazards),
        (world.orbital, "Orbital map (blocked = black)", None),
    ]
    for ax, (terrain, title, hazards) in zip(axes, views):
        ax.imshow(terrain.elevation, cmap="terrain")
        ax.imshow(np.ma.masked_where(~terrain.blocked, terrain.blocked),
                  cmap="gray_r", vmin=0, vmax=1, alpha=0.85)
        if hazards is not None:
            rows, cols = np.nonzero(hazards)
            ax.scatter(cols, rows, s=0.3, c="red", alpha=0.25)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dem", required=True, help="path to the elevation GeoTIFF")
    parser.add_argument("--row-off", type=int, default=128)
    parser.add_argument("--col-off", type=int, default=149)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--slope-max", type=float, default=15.0)
    parser.add_argument("--out", default="world_preview.png")
    args = parser.parse_args()

    world = World.from_geotiff(args.dem, args.row_off, args.col_off, args.size,
                               TerrainConfig(max_slope_deg=args.slope_max))
    print(world.summary())
    save_preview(world, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()