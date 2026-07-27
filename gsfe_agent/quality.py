from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

from .parser import EV_PER_A2_TO_J_PER_M2, detect_mode, load_grid_points, load_meta, load_path_points


def _expected_directories(root: Path, mode: str) -> list[Path]:
    if mode == "path":
        return [root / f"{row[0]:03d}" for row in load_path_points(root / "path_points.dat")]
    return [
        root / f"{row[0]:03d}_{row[1]:03d}"
        for row in load_grid_points(root / "grid_points.dat")
    ]


def _load_result(path: Path) -> tuple[dict | None, str | None]:
    if not path.exists():
        return None, "missing result file"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"invalid JSON: {exc}"
    return payload, None


def _reinspect_generated_contacts(expected: list[Path], meta: dict) -> dict | None:
    """Reinspect legacy outputs that predate contact_report.json."""
    try:
        import numpy as np
        from ase.io import read

        from .contacts import inspect_close_contacts
    except ImportError:
        return None

    split_cut_z = meta.get("split_cut_z_A")
    summaries = []
    for directory in expected:
        poscar = directory / "POSCAR"
        if not poscar.exists():
            return None
        atoms = read(poscar)
        top_mask = None
        if split_cut_z is not None:
            top_mask = np.asarray(atoms.positions[:, 2] > float(split_cut_z), dtype=bool)
        summary = inspect_close_contacts(atoms, top_mask=top_mask, max_pairs=1)
        summary["directory"] = directory.name
        summaries.append(summary)

    grade = "PASS"
    if any(item["severity"] == "WARNING" for item in summaries):
        grade = "WARNING"
    return {
        "grade": grade,
        "n_warning_points": sum(item["severity"] == "WARNING" for item in summaries),
        "n_extreme_points": sum(item["n_extreme_pairs"] > 0 for item in summaries),
        "source": "reinspected_POSCAR",
        "points": summaries,
    }


def inspect_mace_results(
    root: str | Path,
    *,
    mode: str = "auto",
    closure_tolerance_j_m2: float = 0.05,
) -> dict:
    root = Path(root).resolve()
    if mode == "auto":
        mode = detect_mode(root)
    meta = load_meta(root)
    expected = _expected_directories(root, mode)
    errors: list[str] = []
    warnings: list[str] = []
    physical_failures: list[str] = []
    records: list[dict] = []

    for directory in expected:
        payload, load_error = _load_result(directory / "mace_energy.json")
        if load_error:
            errors.append(f"{directory.name}: {load_error}")
            continue
        assert payload is not None
        if payload.get("ok") is not True:
            errors.append(
                f"{directory.name}: MACE status is not OK ({payload.get('status')})"
            )
            continue
        try:
            energy = float(payload["energy_eV"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{directory.name}: invalid energy_eV")
            continue
        if not math.isfinite(energy):
            errors.append(f"{directory.name}: non-finite energy_eV")
            continue
        if payload.get("relax") is True and payload.get("converged") is not True:
            errors.append(f"{directory.name}: constrained relaxation did not converge")
            continue
        records.append(
            {
                "directory": directory.name,
                "energy_eV": energy,
                "natoms": payload.get("natoms"),
                "formula": payload.get("formula"),
                "constraint_interpretation": payload.get("constraint_interpretation"),
                "constraint_mode": payload.get("constraint_mode"),
                "converged": payload.get("converged"),
                "nsteps": payload.get("nsteps"),
                "max_force_eV_A": payload.get("max_force_eV_A"),
            }
        )

    for field in ("natoms", "formula", "constraint_interpretation", "constraint_mode"):
        values = {record.get(field) for record in records}
        if len(values) > 1:
            errors.append(f"inconsistent {field} across points: {sorted(str(v) for v in values)}")

    closure_j_m2 = None
    if mode == "path" and len(records) == len(expected) and len(records) >= 2:
        points = load_path_points(root / "path_points.dat")
        if abs(points[0][1]) < 1e-8 and abs(points[-1][1] - 1.0) < 1e-8:
            area = meta.get("fault_area_A2")
            n_fault = meta.get("n_fault")
            if area and n_fault:
                closure_j_m2 = (
                    (records[-1]["energy_eV"] - records[0]["energy_eV"])
                    / (float(area) * int(n_fault))
                    * EV_PER_A2_TO_J_PER_M2
                )
                if abs(closure_j_m2) > closure_tolerance_j_m2:
                    warnings.append(
                        f"periodic endpoint mismatch is {closure_j_m2:.6f} J/m^2 "
                        f"(tolerance {closure_tolerance_j_m2:.6f})"
                    )

    contact_grade = None
    contact_summary = None
    contact_report_path = root / "contact_report.json"
    if contact_report_path.exists():
        try:
            contact_report = json.loads(contact_report_path.read_text(encoding="utf-8"))
            contact_summary = contact_report
            contact_grade = contact_report.get("grade")
            n_warning = int(contact_report.get("n_warning_points", 0))
            if contact_grade == "FAIL":
                # Reports written by the earlier policy used distance alone as
                # a hard failure. Reclassify them under the current policy.
                n_extreme = int(
                    contact_report.get("n_extreme_points", contact_report.get("n_fail_points", 0))
                )
                contact_grade = "WARNING"
                warnings.append(
                    "legacy contact FAIL reclassified as WARNING; "
                    f"{n_extreme} point(s) have extreme short-distance indicators"
                )
            elif contact_grade == "WARNING":
                warnings.append(
                    f"generated structures contain short contacts at {n_warning} point(s)"
                )
        except Exception as exc:
            errors.append(f"invalid contact_report.json: {exc}")
    else:
        contact_summary = _reinspect_generated_contacts(expected, meta)
        if contact_summary is not None:
            contact_grade = contact_summary["grade"]
            if contact_grade == "WARNING":
                warnings.append(
                    "legacy structures have short contacts at "
                    f"{contact_summary['n_warning_points']} point(s); "
                    f"{contact_summary['n_extreme_points']} are marked extreme"
                )
        else:
            close_contacts = root / "close_contact_warnings.txt"
            if close_contacts.exists() and close_contacts.stat().st_size > 0:
                warnings.append("generated structures contain legacy close-contact warnings")

    interface_clearance = meta.get("interface_clearance_A")
    if interface_clearance is not None:
        clearance = float(interface_clearance)
        if clearance < 0.75:
            warnings.append(
                f"selected interface clearance is only {clearance:.3f} A; "
                "the requested plane is dense rather than a natural interlayer gap"
            )

    gamma_summary = None
    area = meta.get("fault_area_A2")
    n_fault = meta.get("n_fault")
    if records and area and n_fault:
        reference = records[0]["energy_eV"]
        gamma_values = [
            (record["energy_eV"] - reference)
            / (float(area) * int(n_fault))
            * EV_PER_A2_TO_J_PER_M2
            for record in records
        ]
        peak_index = max(range(len(gamma_values)), key=gamma_values.__getitem__)
        minimum_index = min(range(len(gamma_values)), key=gamma_values.__getitem__)
        gamma_summary = {
            "minimum_j_m2": gamma_values[minimum_index],
            "minimum_directory": records[minimum_index]["directory"],
            "maximum_j_m2": gamma_values[peak_index],
            "maximum_directory": records[peak_index]["directory"],
        }

    grade = "FAIL" if errors or physical_failures else ("WARNING" if warnings else "PASS")
    report = {
        "status": "complete" if not errors else "incomplete",
        "grade": grade,
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(root),
        "mode": mode,
        "expected_points": len(expected),
        "valid_points": len(records),
        "errors": errors,
        "warnings": warnings,
        "physical_failures": physical_failures,
        "contact_grade": contact_grade,
        "contact_summary": contact_summary,
        "endpoint_closure_j_m2": closure_j_m2,
        "fault_area_A2": meta.get("fault_area_A2"),
        "n_fault": meta.get("n_fault"),
        "interface_clearance_A": interface_clearance,
        "gamma_summary": gamma_summary,
        "records": records,
    }
    return report


def write_quality_report(report: dict, root: str | Path) -> tuple[Path, Path]:
    root = Path(root).resolve()
    json_path = root / "quality_report.json"
    markdown_path = root / "quality_report.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# GSFE quality report",
        "",
        f"- Status: {report['status']}",
        f"- Grade: {report['grade']}",
        f"- Mode: {report['mode']}",
        f"- Valid points: {report['valid_points']} / {report['expected_points']}",
        f"- Fault area: {report.get('fault_area_A2')} A^2",
        f"- Number of faults: {report.get('n_fault')}",
    ]
    closure = report.get("endpoint_closure_j_m2")
    if closure is not None:
        lines.append(f"- Endpoint closure: {closure:.6f} J/m^2")
    gamma_summary = report.get("gamma_summary")
    if gamma_summary:
        lines.append(
            f"- Maximum GSFE: {gamma_summary['maximum_j_m2']:.6f} J/m^2 "
            f"at {gamma_summary['maximum_directory']}"
        )
        lines.append(
            f"- Minimum GSFE: {gamma_summary['minimum_j_m2']:.6f} J/m^2 "
            f"at {gamma_summary['minimum_directory']}"
        )
    if report["errors"]:
        lines.extend(["", "## Errors", ""] + [f"- {item}" for item in report["errors"]])
    if report["physical_failures"]:
        lines.extend(
            ["", "## Physical failures", ""]
            + [f"- {item}" for item in report["physical_failures"]]
        )
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""] + [f"- {item}" for item in report["warnings"]])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def validate_mace_results(
    root: str | Path,
    *,
    mode: str = "auto",
    closure_tolerance_j_m2: float = 0.05,
) -> dict:
    report = inspect_mace_results(
        root, mode=mode, closure_tolerance_j_m2=closure_tolerance_j_m2
    )
    write_quality_report(report, root)
    if report["grade"] == "FAIL":
        problems = report["errors"] + report["physical_failures"]
        preview = "; ".join(problems[:5])
        raise RuntimeError(
            f"MACE-GSFE quality grade is FAIL: {preview}. See quality_report.md"
        )
    return report
