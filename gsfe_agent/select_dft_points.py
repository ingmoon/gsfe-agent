from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class GridPoint:
    ix: int
    iy: int
    alpha: float
    beta: float
    dx: float
    dy: float
    dz: float
    energy_eV: float
    gamma_ev_a2: float
    gamma_j_m2: float
    tags: list[str] = field(default_factory=list)

    @property
    def dirname(self) -> str:
        return f"{self.ix:03d}_{self.iy:03d}"


def load_gamma_surface(path: str | Path) -> tuple[dict[str, str], list[GridPoint]]:
    meta: dict[str, str] = {}
    points: list[GridPoint] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                body = s[1:].strip()
                if "=" in body:
                    key, value = body.split("=", 1)
                    meta[key.strip()] = value.strip()
                continue
            parts = s.split()
            if len(parts) < 10:
                continue
            points.append(
                GridPoint(
                    ix=int(parts[0]),
                    iy=int(parts[1]),
                    alpha=float(parts[2]),
                    beta=float(parts[3]),
                    dx=float(parts[4]),
                    dy=float(parts[5]),
                    dz=float(parts[6]),
                    energy_eV=float(parts[7]),
                    gamma_ev_a2=float(parts[8]),
                    gamma_j_m2=float(parts[9]),
                )
            )
    if not points:
        raise RuntimeError(f"no gamma-surface points found in {path}")
    return meta, points


def make_grid(points: list[GridPoint]) -> tuple[np.ndarray, dict[tuple[int, int], GridPoint]]:
    by_index = {(p.ix, p.iy): p for p in points}
    nx = max(p.ix for p in points) + 1
    ny = max(p.iy for p in points) + 1
    grid = np.full((nx, ny), np.nan, dtype=float)
    for p in points:
        grid[p.ix, p.iy] = p.gamma_j_m2
    if np.isnan(grid).any():
        raise RuntimeError("gamma surface is incomplete; select DFT points after all grid points finish")
    return grid, by_index


def periodic_distance(a: GridPoint, b: GridPoint) -> float:
    da = abs(a.alpha - b.alpha)
    db = abs(a.beta - b.beta)
    da = min(da, 1.0 - da)
    db = min(db, 1.0 - db)
    return math.hypot(da, db)


def add_candidate(
    candidates: dict[tuple[int, int], GridPoint],
    point: GridPoint,
    tag: str,
) -> None:
    key = (point.ix, point.iy)
    if key not in candidates:
        candidates[key] = point
    if tag not in candidates[key].tags:
        candidates[key].tags.append(tag)


def local_extrema(grid: np.ndarray, by_index: dict[tuple[int, int], GridPoint]):
    nx, ny = grid.shape
    minima = []
    maxima = []
    for ix in range(nx):
        for iy in range(ny):
            val = grid[ix, iy]
            neigh = [
                grid[(ix - 1) % nx, iy],
                grid[(ix + 1) % nx, iy],
                grid[ix, (iy - 1) % ny],
                grid[ix, (iy + 1) % ny],
            ]
            if val <= min(neigh):
                minima.append(by_index[(ix, iy)])
            if val >= max(neigh):
                maxima.append(by_index[(ix, iy)])
    minima.sort(key=lambda p: p.gamma_j_m2)
    maxima.sort(key=lambda p: p.gamma_j_m2, reverse=True)
    return minima, maxima


def high_curvature_points(grid: np.ndarray, by_index: dict[tuple[int, int], GridPoint]):
    nx, ny = grid.shape
    scored = []
    for ix in range(nx):
        for iy in range(ny):
            lap = (
                grid[(ix - 1) % nx, iy]
                + grid[(ix + 1) % nx, iy]
                + grid[ix, (iy - 1) % ny]
                + grid[ix, (iy + 1) % ny]
                - 4.0 * grid[ix, iy]
            )
            scored.append((abs(float(lap)), by_index[(ix, iy)]))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in scored]


def select_points(
    points: list[GridPoint],
    n_points: int = 10,
    min_distance: float = 0.13,
) -> list[GridPoint]:
    grid, by_index = make_grid(points)
    candidates: dict[tuple[int, int], GridPoint] = {}

    ordered = sorted(points, key=lambda p: p.gamma_j_m2)
    add_candidate(candidates, ordered[0], "global_min/reference")
    add_candidate(candidates, ordered[-1], "global_max/barrier")

    minima, maxima = local_extrema(grid, by_index)
    for p in minima[:4]:
        add_candidate(candidates, p, "local_min")
    for p in maxima[:4]:
        add_candidate(candidates, p, "local_max")

    for p in high_curvature_points(grid, by_index)[:8]:
        add_candidate(candidates, p, "high_curvature")

    for label, subset in (
        ("alpha_path_beta0", [p for p in points if p.iy == 0]),
        ("beta_path_alpha0", [p for p in points if p.ix == 0]),
    ):
        subset = sorted(subset, key=lambda p: p.gamma_j_m2, reverse=True)
        for p in subset[:2]:
            add_candidate(candidates, p, label)

    pool = sorted(
        candidates.values(),
        key=lambda p: (len(p.tags), p.gamma_j_m2),
        reverse=True,
    )

    selected: list[GridPoint] = []
    for p in pool:
        if len(selected) >= n_points:
            break
        if not selected or min(periodic_distance(p, q) for q in selected) >= min_distance:
            selected.append(p)

    if len(selected) < n_points:
        for p in sorted(points, key=lambda p: p.gamma_j_m2, reverse=True):
            if len(selected) >= n_points:
                break
            if p in selected:
                continue
            if min(periodic_distance(p, q) for q in selected) >= min_distance:
                p.tags.append("diverse_high_energy")
                selected.append(p)

    selected.sort(key=lambda p: (p.ix, p.iy))
    return selected


def write_selection(
    selected: list[GridPoint],
    outfile: str | Path,
    structure_root: str | Path | None = None,
) -> None:
    root = Path(structure_root).resolve() if structure_root else None
    with Path(outfile).open("w", encoding="utf-8") as f:
        f.write("# ix iy alpha beta gamma_Jm2 E_eV dirname tags")
        if root is not None:
            f.write(" structure_dir")
        f.write("\n")
        for p in selected:
            fields = [
                f"{p.ix:4d}",
                f"{p.iy:4d}",
                f"{p.alpha:12.8f}",
                f"{p.beta:12.8f}",
                f"{p.gamma_j_m2:14.8f}",
                f"{p.energy_eV:16.8f}",
                p.dirname,
                ",".join(p.tags),
            ]
            if root is not None:
                fields.append(str(root / p.dirname))
            f.write(" ".join(fields) + "\n")


def run_select_dft_points(
    surface: str | Path,
    outfile: str | Path,
    n_points: int = 10,
    min_distance: float = 0.13,
    structure_root: str | Path | None = None,
) -> list[GridPoint]:
    _, points = load_gamma_surface(surface)
    selected = select_points(points, n_points=n_points, min_distance=min_distance)
    write_selection(selected, outfile=outfile, structure_root=structure_root)
    return selected


def main():
    ap = argparse.ArgumentParser(description="Select representative DFT calibration points from a 2D GSFE surface.")
    ap.add_argument("--surface", required=True, help="gamma_surface*.dat from post-grid")
    ap.add_argument("--outfile", required=True, help="output selection table")
    ap.add_argument("--n-points", type=int, default=10, help="number of DFT points to select")
    ap.add_argument("--min-distance", type=float, default=0.13, help="minimum periodic alpha/beta distance")
    ap.add_argument("--structure-root", default=None, help="optional grid structure root for structure_dir column")
    args = ap.parse_args()

    selected = run_select_dft_points(
        surface=args.surface,
        outfile=args.outfile,
        n_points=args.n_points,
        min_distance=args.min_distance,
        structure_root=args.structure_root,
    )

    print(f"[OK] selected {len(selected)} DFT calibration points")
    print(f"[OK] wrote: {Path(args.outfile).resolve()}")
    for p in selected:
        print(
            f"{p.dirname} alpha={p.alpha:.4f} beta={p.beta:.4f} "
            f"gamma={p.gamma_j_m2:.6f} J/m^2 tags={','.join(p.tags)}"
        )


if __name__ == "__main__":
    main()
