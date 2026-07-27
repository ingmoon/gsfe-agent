from __future__ import annotations

from typing import Any

import numpy as np
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list


DEFAULT_WARNING_RATIO = 0.75
DEFAULT_EXTREME_RATIO = 0.55


def _atomic_covalent_radii(atoms) -> np.ndarray:
    radii = np.asarray(covalent_radii[atoms.numbers], dtype=float)
    return np.where(np.isfinite(radii) & (radii > 0.0), radii, 1.0)


def inspect_close_contacts(
    atoms,
    *,
    top_mask: np.ndarray | None = None,
    warning_ratio: float = DEFAULT_WARNING_RATIO,
    extreme_ratio: float = DEFAULT_EXTREME_RATIO,
    max_pairs: int = 20,
) -> dict[str, Any]:
    """Find unusually short pairs using d/(r_cov,i + r_cov,j).

    The radius-normalized criterion behaves more consistently across metallic,
    covalent, and mixed-element systems than a single distance cutoff.
    """
    if not 0.0 < extreme_ratio < warning_ratio:
        raise ValueError("contact thresholds must satisfy 0 < extreme_ratio < warning_ratio")

    radii = _atomic_covalent_radii(atoms)
    cutoffs = warning_ratio * radii
    i_idx, j_idx, distances = neighbor_list("ijd", atoms, cutoffs)
    symbols = atoms.get_chemical_symbols()
    top = None if top_mask is None else np.asarray(top_mask, dtype=bool)

    pairs = []
    for i, j, distance in zip(i_idx, j_idx, distances):
        i = int(i)
        j = int(j)
        if i >= j:
            continue
        radius_sum = float(radii[i] + radii[j])
        ratio = float(distance) / radius_sum
        is_interface = bool(top[i] != top[j]) if top is not None else None
        pairs.append(
            {
                "i": i,
                "j": j,
                "symbols": f"{symbols[i]}-{symbols[j]}",
                "distance_A": float(distance),
                "covalent_radius_sum_A": radius_sum,
                "radius_ratio": ratio,
                "interface_pair": is_interface,
                "risk": "EXTREME" if ratio < extreme_ratio else "SHORT",
            }
        )

    pairs.sort(key=lambda item: item["radius_ratio"])
    worst_ratio = pairs[0]["radius_ratio"] if pairs else None
    interface_pairs = [item for item in pairs if item["interface_pair"]]
    worst_interface_ratio = interface_pairs[0]["radius_ratio"] if interface_pairs else None
    severity = "PASS"
    if pairs:
        severity = "WARNING"

    return {
        "severity": severity,
        "warning_ratio": warning_ratio,
        "extreme_ratio": extreme_ratio,
        "minimum_radius_ratio": worst_ratio,
        "minimum_interface_radius_ratio": worst_interface_ratio,
        "n_risky_pairs": len(pairs),
        "n_extreme_pairs": sum(item["risk"] == "EXTREME" for item in pairs),
        "n_risky_interface_pairs": len(interface_pairs),
        "pairs": pairs[:max_pairs],
    }
