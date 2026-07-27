from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .parser import EV_PER_A2_TO_J_PER_M2, load_meta, load_path_points
from .quality import inspect_mace_results


def _within_tolerance(value: float, reference: float, abs_tol: float, rel_tol: float) -> bool:
    delta = abs(value - reference)
    scale = max(abs(reference), 1.0e-12)
    return delta <= abs_tol or delta / scale <= rel_tol


def _path_metrics(root: Path, isf_u: float) -> dict[str, Any]:
    report = inspect_mace_results(root, mode="path")
    if report["grade"] == "FAIL":
        raise ValueError(f"{root}: quality grade is FAIL")

    points = load_path_points(root / "path_points.dat")
    records = report["records"]
    if len(points) != len(records):
        raise ValueError(f"{root}: incomplete path records")

    meta = load_meta(root)
    area = float(meta["fault_area_A2"])
    n_fault = int(meta["n_fault"])
    reference_energy = float(records[0]["energy_eV"])
    curve = []
    for point, record in zip(points, records):
        gamma = (
            (float(record["energy_eV"]) - reference_energy)
            / (area * n_fault)
            * EV_PER_A2_TO_J_PER_M2
        )
        curve.append((float(point[1]), gamma))

    isf_point = min(curve, key=lambda item: abs(item[0] - isf_u))
    u_spacing = min(
        (abs(curve[i + 1][0] - curve[i][0]) for i in range(len(curve) - 1)),
        default=1.0,
    )
    if abs(isf_point[0] - isf_u) > 0.51 * u_spacing:
        raise ValueError(f"{root}: no sampled point close to isf_u={isf_u}")

    usf_u, usf = max(curve, key=lambda item: item[1])
    return {
        "root": str(root),
        "label": root.name,
        "grade": report["grade"],
        "natoms": records[0].get("natoms"),
        "vacuum_A": meta.get("vacuum_A"),
        "slab_repeat": meta.get("slab_repeat"),
        "slab_normal_repeat": meta.get("slab_normal_repeat"),
        "hkl": meta.get("hkl"),
        "uvw": meta.get("uvw"),
        "npoints": len(curve),
        "usf_j_m2": usf,
        "usf_u": usf_u,
        "isf_j_m2": isf_point[1],
        "isf_u": isf_point[0],
    }


def compare_convergence(
    roots: list[str | Path],
    *,
    isf_u: float = 1.0,
    abs_tolerance_j_m2: float = 0.01,
    relative_tolerance: float = 0.05,
) -> dict[str, Any]:
    if len(roots) < 2:
        raise ValueError("convergence comparison requires at least two result directories")
    if abs_tolerance_j_m2 <= 0 or relative_tolerance <= 0:
        raise ValueError("convergence tolerances must be positive")

    cases = [_path_metrics(Path(root).resolve(), isf_u) for root in roots]
    reference = cases[-1]
    compatibility_errors = []
    for field in ("hkl", "uvw"):
        values = {json.dumps(case[field], sort_keys=True) for case in cases}
        if len(values) > 1:
            compatibility_errors.append(f"inconsistent {field} across cases")

    for case in cases:
        case["delta_usf_j_m2"] = case["usf_j_m2"] - reference["usf_j_m2"]
        case["delta_isf_j_m2"] = case["isf_j_m2"] - reference["isf_j_m2"]
        case["converged_to_reference"] = (
            _within_tolerance(
                case["usf_j_m2"], reference["usf_j_m2"], abs_tolerance_j_m2, relative_tolerance
            )
            and _within_tolerance(
                case["isf_j_m2"], reference["isf_j_m2"], abs_tolerance_j_m2, relative_tolerance
            )
        )

    return {
        "status": "FAIL" if compatibility_errors else "PASS",
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reference_root": reference["root"],
        "isf_target_u": isf_u,
        "absolute_tolerance_j_m2": abs_tolerance_j_m2,
        "relative_tolerance": relative_tolerance,
        "compatibility_errors": compatibility_errors,
        "cases": cases,
    }


def write_convergence_report(report: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "convergence_report.json"
    csv_path = output_dir / "convergence_report.csv"
    markdown_path = output_dir / "convergence_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fields = [
        "label", "root", "grade", "natoms", "vacuum_A", "slab_repeat",
        "slab_normal_repeat", "npoints", "usf_j_m2", "usf_u", "isf_j_m2",
        "isf_u", "delta_usf_j_m2", "delta_isf_j_m2", "converged_to_reference",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["cases"])

    lines = [
        "# GSFE convergence report", "",
        f"- Status: {report['status']}",
        f"- Reference: {report['reference_root']}",
        f"- Tolerance: {report['absolute_tolerance_j_m2']:.6f} J/m^2 or "
        f"{100.0 * report['relative_tolerance']:.2f}%", "",
        "| Case | Quality | Atoms | USF (J/m^2) | ISF (J/m^2) | dUSF | dISF | Converged |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in report["cases"]:
        lines.append(
            f"| {case['label']} | {case['grade']} | {case['natoms']} | "
            f"{case['usf_j_m2']:.6f} | {case['isf_j_m2']:.6f} | "
            f"{case['delta_usf_j_m2']:+.6f} | {case['delta_isf_j_m2']:+.6f} | "
            f"{'yes' if case['converged_to_reference'] else 'no'} |"
        )
    if report["compatibility_errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {item}" for item in report["compatibility_errors"])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": markdown_path}
