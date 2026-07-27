from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, gcd
from pathlib import Path

import numpy as np


@dataclass
class AutoSizeResult:
    uvw2: list[int]
    slab_normal_uvw: list[int]
    slab_repeat: list[int]
    slab_normal_repeat: int
    d1_length_A: float
    d2_length_A: float
    slab_normal_projection_A: float
    final_d1_length_A: float
    final_d2_length_A: float
    target_inplane_A: float
    target_slab_A: float
    estimated_atoms: int
    transform_determinant: int

    def to_dict(self) -> dict:
        return asdict(self)


def _reduce_direction(values: list[int] | tuple[int, int, int]) -> np.ndarray:
    row = np.asarray(values, dtype=int)
    divisor = 0
    for value in row:
        divisor = gcd(divisor, abs(int(value)))
    if divisor == 0:
        raise ValueError("direction cannot be [0, 0, 0]")
    return row // divisor


def _canonical_direction(row: np.ndarray) -> tuple[int, int, int]:
    row = _reduce_direction(row.tolist())
    first = next(int(value) for value in row if value != 0)
    if first < 0:
        row = -row
    return tuple(int(value) for value in row)


def _lattice_vector(cell: np.ndarray, row: np.ndarray) -> np.ndarray:
    return row @ cell


def _is_in_plane(vector: np.ndarray, normal: np.ndarray, tol: float) -> bool:
    length = float(np.linalg.norm(vector))
    return length > 1e-12 and abs(float(vector @ normal)) / length <= tol


def find_shortest_auxiliary_direction(
    cell: np.ndarray,
    hkl: list[int],
    uvw: list[int],
    *,
    search: int = 4,
    dir_tol: float = 1e-6,
) -> list[int]:
    from .generator import get_plane_normal_old

    normal = get_plane_normal_old(cell, tuple(hkl))
    row1 = _reduce_direction(uvw)
    vector1 = _lattice_vector(cell, row1)
    candidates: dict[tuple[int, int, int], tuple[float, float, np.ndarray]] = {}

    for u in range(-search, search + 1):
        for v in range(-search, search + 1):
            for w in range(-search, search + 1):
                if u == v == w == 0:
                    continue
                row = np.asarray([u, v, w], dtype=int)
                key = _canonical_direction(row)
                if key in candidates:
                    continue
                row = np.asarray(key, dtype=int)
                vector = _lattice_vector(cell, row)
                if not _is_in_plane(vector, normal, dir_tol):
                    continue
                area = float(np.linalg.norm(np.cross(vector1, vector)))
                denom = float(np.linalg.norm(vector1) * np.linalg.norm(vector))
                if denom < 1e-12 or area / denom < 1e-4:
                    continue
                candidates[key] = (float(np.linalg.norm(vector)), -area, row)

    if not candidates:
        raise ValueError(
            "failed to find an auxiliary in-plane lattice direction; provide --uvw2 explicitly"
        )
    best = min(candidates.values(), key=lambda item: (item[0], item[1]))
    return [int(value) for value in best[2]]


def recommend_slab_size(
    infile: str | Path,
    hkl: list[int],
    uvw: list[int],
    uvw2: list[int] | None = None,
    *,
    target_inplane_A: float = 12.0,
    target_slab_A: float = 18.0,
    max_atoms: int = 2500,
    dir_tol: float = 1e-6,
) -> AutoSizeResult:
    from ase.io import read

    from .generator import find_integer_slab_normal_row, get_plane_normal_old

    if target_inplane_A <= 0 or target_slab_A <= 0:
        raise ValueError("automatic sizing targets must be positive")
    if max_atoms < 1:
        raise ValueError("max_atoms must be positive")

    atoms = read(infile)
    cell = np.asarray(atoms.cell.array, dtype=float)
    normal = get_plane_normal_old(cell, tuple(hkl))
    row1 = _reduce_direction(uvw)
    if uvw2 is None:
        uvw2 = find_shortest_auxiliary_direction(
            cell, hkl, uvw, dir_tol=dir_tol
        )
    row2 = _reduce_direction(uvw2)

    vector1 = _lattice_vector(cell, row1)
    vector2 = _lattice_vector(cell, row2)
    for name, vector in (("uvw", vector1), ("uvw2", vector2)):
        if not _is_in_plane(vector, normal, dir_tol):
            raise ValueError(f"{name} is not in the requested slip plane")
    if np.linalg.norm(np.cross(vector1, vector2)) < 1e-8:
        raise ValueError("uvw and uvw2 are parallel")

    d1 = float(np.linalg.norm(vector1))
    d2 = float(np.linalg.norm(vector2))
    n1 = max(1, int(ceil(target_inplane_A / d1)))
    n2 = max(1, int(ceil(target_inplane_A / d2)))

    normal_row = find_integer_slab_normal_row(cell, tuple(hkl), row1, row2)
    normal_vector = _lattice_vector(cell, normal_row)
    if float(normal_vector @ normal) < 0:
        normal_row = -normal_row
        normal_vector = -normal_vector
    normal_projection = abs(float(normal_vector @ normal))
    if normal_projection < 1e-8:
        raise ValueError("automatic slab-normal direction has negligible normal projection")
    n3 = max(2, int(ceil(target_slab_A / normal_projection)))

    transform = np.vstack([n1 * row1, n2 * row2, n3 * normal_row]).astype(int)
    determinant = abs(int(round(np.linalg.det(transform))))
    if determinant < 1:
        raise ValueError("automatic slab transform is singular")
    estimated_atoms = len(atoms) * determinant
    if estimated_atoms > max_atoms:
        raise ValueError(
            f"automatic slab would contain about {estimated_atoms} atoms, exceeding "
            f"--max-atoms={max_atoms}; lower the size targets or provide slab repeats"
        )

    return AutoSizeResult(
        uvw2=[int(value) for value in row2],
        slab_normal_uvw=[int(value) for value in normal_row],
        slab_repeat=[n1, n2],
        slab_normal_repeat=n3,
        d1_length_A=d1,
        d2_length_A=d2,
        slab_normal_projection_A=normal_projection,
        final_d1_length_A=n1 * d1,
        final_d2_length_A=n2 * d2,
        target_inplane_A=float(target_inplane_A),
        target_slab_A=float(target_slab_A),
        estimated_atoms=estimated_atoms,
        transform_determinant=determinant,
    )
