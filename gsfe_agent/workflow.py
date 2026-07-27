from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any
import json

import yaml
import numpy as np

from .config import GSFEConfig


def _clean_for_yaml(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if v is not None}


def build_mace_gsfe_config(
    *,
    infile: str,
    outdir: str,
    hkl: list[int],
    uvw: list[int],
    uvw2: list[int] | None = None,
    repeat: list[int] | None = None,
    slab_repeat: list[int] | None = None,
    slab_normal_repeat: int = 2,
    slab_normal_uvw: list[int] | None = None,
    disp_mode: str = "path",
    npoints: int = 17,
    grid_nx: int = 16,
    grid_ny: int = 16,
    include_endpoint: bool = False,
    vacuum: float = 20.0,
    cut_rank: int = 1,
    cut_mode: str = "distinct",
    period: str = "primitive",
    relax_mode: str = "normal",
    model_path: str | None = None,
    device: str = "cpu",
    devices: list[str] | None = None,
    num_workers: int = 1,
    default_dtype: str = "float32",
    fmax: float = 0.05,
    steps: int = 1000,
    optimizer: str = "FIRE",
    job_name: str | None = None,
) -> GSFEConfig:
    out = Path(outdir).resolve()
    return GSFEConfig(
        job_name=job_name or out.name,
        infile=str(Path(infile).resolve()),
        outdir=str(out),
        repeat=repeat or [4, 4, 1],
        slab_repeat=slab_repeat,
        slab_normal_repeat=slab_normal_repeat,
        slab_normal_uvw=slab_normal_uvw,
        hkl=hkl,
        uvw=uvw,
        uvw2=uvw2,
        disp_mode=disp_mode,  # type: ignore[arg-type]
        npoints=npoints,
        grid_nx=grid_nx,
        grid_ny=grid_ny,
        include_endpoint=include_endpoint,
        vacuum=vacuum,
        relax_mode=relax_mode,  # type: ignore[arg-type]
        period=period,  # type: ignore[arg-type]
        cut_rank=cut_rank,
        cut_mode=cut_mode,  # type: ignore[arg-type]
        geometry_mode="slab_single_fault",
        slab_split_mode="selected_gap",
        n_fault_override=1,
        calculator_backend="mace-omat",
        mace_model_path=str(Path(model_path).resolve()) if model_path else None,
        mace_device=device,
        mace_devices=devices,
        mace_num_workers=num_workers,
        mace_default_dtype=default_dtype,
        mace_result_filename="mace_energy.json",
        mace_relax=True,
        mace_fmax=fmax,
        mace_steps=steps,
        mace_optimizer=optimizer,
        mace_relaxed_filename="CONTCAR.mace",
        mace_constraint_interpretation="cartesian",
    )


def write_generated_config(cfg: GSFEConfig, path: str | Path) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_clean_for_yaml(asdict(cfg)), f, sort_keys=False, allow_unicode=True)
    return path


def _parse_meta(path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    if not path.exists():
        raise FileNotFoundError(f"missing meta file: {path}")
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("#") or "=" not in line:
            continue
        key, value = line[1:].split("=", 1)
        meta[key.strip()] = value.strip()
    return meta


def _validate_int3(name: str, values: list[int]) -> None:
    if len(values) != 3:
        raise ValueError(f"{name} must contain exactly 3 integers, got {values}")
    if all(int(x) == 0 for x in values):
        raise ValueError(f"{name} cannot be [0, 0, 0]")


def _validate_slab_repeat(
    slab_repeat: list[int],
    uvw2: list[int] | None,
) -> list[str]:
    warnings: list[str] = []
    if len(slab_repeat) != 2 or any(int(x) < 1 for x in slab_repeat):
        raise ValueError(f"slab_repeat must be two positive integers, got {slab_repeat}")
    if uvw2 is None:
        raise ValueError("slab_repeat requires uvw2 so the two slab in-plane repeats are well-defined")
    warnings.append(
        f"slab_repeat={slab_repeat} will build an integer slab cell with a1=N1*uvw and a2=N2*uvw2."
    )
    return warnings


def resolve_effective_repeat(cfg: GSFEConfig) -> tuple[list[int], list[str]]:
    slab_repeat = getattr(cfg, "slab_repeat", None)
    if slab_repeat is None:
        return [int(x) for x in cfg.repeat], []
    return [int(x) for x in cfg.repeat], _validate_slab_repeat(slab_repeat, cfg.uvw2)


def validate_mace_gsfe_inputs(cfg: GSFEConfig, *, generate_only: bool = False) -> list[str]:
    from ase.io import read

    from .generator import get_plane_normal_old

    warnings: list[str] = []

    infile = Path(cfg.infile)
    if not infile.exists():
        raise FileNotFoundError(f"input structure does not exist: {infile}")

    _validate_int3("hkl", cfg.hkl)
    _validate_int3("uvw", cfg.uvw)
    if cfg.uvw2 is not None:
        _validate_int3("uvw2", cfg.uvw2)
    if getattr(cfg, "slab_normal_uvw", None) is not None:
        _validate_int3("slab_normal_uvw", cfg.slab_normal_uvw)

    effective_repeat, repeat_warnings = resolve_effective_repeat(cfg)
    warnings.extend(repeat_warnings)

    if len(effective_repeat) != 3 or any(int(x) < 1 for x in effective_repeat):
        raise ValueError(f"repeat must be three positive integers, got {effective_repeat}")
    if getattr(cfg, "slab_normal_repeat", 1) < 1:
        raise ValueError("slab_normal_repeat must be >= 1")
    if cfg.disp_mode == "path" and cfg.npoints < 2:
        raise ValueError("path mode requires npoints >= 2")
    if cfg.disp_mode == "grid":
        if cfg.grid_nx < 1 or cfg.grid_ny < 1:
            raise ValueError("grid mode requires grid_nx >= 1 and grid_ny >= 1")
        if cfg.uvw2 is None:
            warnings.append("grid mode has no uvw2; the generator will try to choose an auxiliary in-plane direction.")
    if cfg.vacuum <= 0:
        raise ValueError("vacuum must be positive for slab MACE-GSFE")
    if cfg.cut_rank < 1:
        raise ValueError("cut_rank must be >= 1")
    if cfg.mace_fmax <= 0:
        raise ValueError("mace_fmax must be positive")
    if cfg.mace_steps < 1:
        raise ValueError("mace_steps must be >= 1")
    if cfg.mace_num_workers < 1:
        raise ValueError("mace_num_workers must be >= 1")
    if not generate_only:
        if not cfg.mace_model_path:
            raise ValueError("missing MACE model path; use --model-path or --generate-only")
        if not Path(cfg.mace_model_path).exists():
            raise FileNotFoundError(f"MACE model does not exist: {cfg.mace_model_path}")

    atoms = read(infile)
    if len(atoms) == 0:
        raise ValueError(f"input structure has no atoms: {infile}")
    cell = atoms.cell.array
    if abs(float(atoms.cell.volume)) < 1e-8:
        raise ValueError("input structure cell volume is too small or undefined")

    normal = get_plane_normal_old(cell, tuple(cfg.hkl))

    def check_inplane(name: str, uvw: list[int]) -> None:
        direction = uvw[0] * cell[0] + uvw[1] * cell[1] + uvw[2] * cell[2]
        norm = float((direction @ direction) ** 0.5)
        if norm < 1e-12:
            raise ValueError(f"{name} gives a near-zero direction vector")
        ratio = abs(float(direction @ normal)) / norm
        if ratio > cfg.dir_tol:
            raise ValueError(
                f"{name}={uvw} is not in the ({cfg.hkl}) plane: "
                f"normal component ratio={ratio:.3e} > dir_tol={cfg.dir_tol:.3e}"
            )

    check_inplane("uvw", cfg.uvw)
    if cfg.uvw2 is not None:
        check_inplane("uvw2", cfg.uvw2)
        d1 = cfg.uvw[0] * cell[0] + cfg.uvw[1] * cell[1] + cfg.uvw[2] * cell[2]
        d2 = cfg.uvw2[0] * cell[0] + cfg.uvw2[1] * cell[1] + cfg.uvw2[2] * cell[2]
        cross_norm = float(((np.cross(d1, d2) @ np.cross(d1, d2)) ** 0.5))
        denom = float(((d1 @ d1) ** 0.5) * ((d2 @ d2) ** 0.5))
        if denom < 1e-12 or cross_norm / denom < 1e-4:
            raise ValueError(f"uvw2={cfg.uvw2} is nearly parallel to uvw={cfg.uvw}")

    return warnings


def validate_generated_mace_gsfe(outdir: Path) -> list[str]:
    warnings: list[str] = []
    meta = _parse_meta(outdir / "meta.txt")

    expected = {
        "geometry_mode": "slab_single_fault",
        "split_mode": "selected_gap",
        "n_fault": "1",
        "fault_area_source": "slab_a1_cross_a2",
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"generated meta mismatch: expected {key}={value}, got {meta.get(key)}")

    area = float(meta.get("fault_area_A2", "nan"))
    if not area > 0:
        raise ValueError(f"invalid fault_area_A2 in meta.txt: {meta.get('fault_area_A2')}")

    clearance = float(meta.get("interface_clearance_A", "nan"))
    if np.isfinite(clearance):
        if clearance < 0.75:
            warnings.append(
                f"selected interface clearance is only {clearance:.3f} A; "
                "this plane is dense rather than a natural interlayer gap"
            )

    top_fixed = meta.get("top_atoms")
    if top_fixed is None:
        warnings.append("meta.txt does not contain top_atoms/fixed_atoms summary")

    contact_report_path = outdir / "contact_report.json"
    if not contact_report_path.exists():
        raise ValueError("generated geometry is missing contact_report.json")
    try:
        contact_report = json.loads(contact_report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid contact_report.json: {exc}") from exc
    contact_grade = contact_report.get("grade")
    if contact_grade == "FAIL":
        warnings.append(
            "legacy contact FAIL is treated as WARNING because distance alone is not "
            f"proof of an invalid GSFE point; see {contact_report_path}"
        )
    if contact_grade == "WARNING":
        warnings.append(
            "generated geometry has radius-normalized close-contact warnings; "
            f"see {contact_report_path}"
        )
    if contact_grade not in ("PASS", "WARNING", "FAIL"):
        raise ValueError(f"invalid contact grade: {contact_grade}")

    return warnings


def run_mace_gsfe_workflow(
    cfg: GSFEConfig,
    *,
    generate_only: bool = False,
    overwrite: bool = False,
    skip_checks: bool = False,
) -> dict[str, Path | None]:
    from .generator import run_from_config
    from .mace_eval import evaluate_mace_energies
    from .parser import run_parse_results
    from .postprocess_grid import run_postprocess_grid
    from .quality import validate_mace_results

    outdir = Path(cfg.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    config_path = write_generated_config(cfg, outdir / "config.generated.yaml")

    if not skip_checks:
        print("[check] Validate MACE-GSFE inputs")
        for warning in validate_mace_gsfe_inputs(cfg, generate_only=generate_only):
            print(f"[WARN] {warning}")

    print("[1/4] Generate GSFE structures")
    run_from_config(cfg)

    if not skip_checks:
        print("[check] Validate generated slab metadata")
        for warning in validate_generated_mace_gsfe(outdir):
            print(f"[WARN] {warning}")

    if generate_only:
        print("[DONE] generate-only mode")
        return {
            "outdir": outdir,
            "config": config_path,
            "data": None,
            "figure": None,
            "quality": None,
        }

    if not cfg.mace_model_path:
        raise ValueError("缺少 MACE 模型路径。请用 --model-path 指定。")

    print("[2/4] Run constrained MACE relaxation")
    results = evaluate_mace_energies(
        root=outdir,
        model_path=cfg.mace_model_path,
        device=cfg.mace_device,
        devices=cfg.mace_devices,
        num_workers=cfg.mace_num_workers,
        default_dtype=cfg.mace_default_dtype,
        output_name=cfg.mace_result_filename,
        relax=cfg.mace_relax,
        fmax=cfg.mace_fmax,
        steps=cfg.mace_steps,
        optimizer=cfg.mace_optimizer,
        relaxed_filename=cfg.mace_relaxed_filename,
        constraint_interpretation=cfg.mace_constraint_interpretation,
        overwrite=overwrite,
    )

    failed = [result for result in results if not result.ok]
    if failed:
        # Write the full quality report before stopping so cluster failures are diagnosable.
        try:
            validate_mace_results(outdir, mode=cfg.disp_mode)
        except RuntimeError:
            pass
        names = ", ".join(result.path.name for result in failed[:8])
        raise RuntimeError(
            f"{len(failed)} MACE point(s) failed or did not converge: {names}. "
            "See quality_report.md"
        )

    print("[check] Validate complete MACE result set")
    quality_report = validate_mace_results(outdir, mode=cfg.disp_mode)
    for warning in quality_report["warnings"]:
        print(f"[WARN] {warning}")

    print("[3/4] Parse MACE energies")
    if cfg.disp_mode == "grid":
        run_parse_results(
            root=outdir,
            mode="grid",
            eref_dir="000_000",
            outfile="grid_energies.dat",
            png="grid_energy_preview.png",
        )
        print("[4/4] Build gamma surface")
        run_postprocess_grid(
            root=outdir,
            eref_dir="000_000",
            outfile="gamma_surface.dat",
            png="gamma_surface.png",
        )
        data = outdir / "gamma_surface.dat"
        fig = outdir / "gamma_surface.png"
    else:
        run_parse_results(
            root=outdir,
            mode="path",
            eref_dir="000",
            outfile="mace_gsfe.dat",
            png="mace_gsfe.png",
        )
        print("[4/4] Path figure ready")
        data = outdir / "mace_gsfe.dat"
        fig = outdir / "mace_gsfe.png"

    return {
        "outdir": outdir,
        "config": config_path,
        "data": data,
        "figure": fig,
        "quality": outdir / "quality_report.md",
    }
