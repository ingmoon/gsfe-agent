from __future__ import annotations

import json
import hashlib
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .writer import find_structure_dirs


@dataclass
class MaceEvalResult:
    path: Path
    ok: bool
    status: str
    msg: str


def has_usable_existing_result(
    structure_dir: Path,
    output_name: str,
    relax: bool,
    relaxed_filename: str,
    constraint_interpretation: str = "poscar",
    model_path: str | Path | None = None,
    default_dtype: str | None = None,
) -> bool:
    out = structure_dir / output_name
    if not out.exists():
        return False

    try:
        payload = json.loads(out.read_text(encoding="utf-8"))
    except Exception:
        return False

    try:
        float(payload["energy_eV"])
    except (KeyError, TypeError, ValueError):
        return False

    if payload.get("relax") is not relax:
        return False

    poscar = structure_dir / "POSCAR"
    if not poscar.exists():
        return False
    current_input_hash = hashlib.sha256(poscar.read_bytes()).hexdigest()
    if payload.get("input_sha256") != current_input_hash:
        return False

    if model_path is not None:
        model = Path(model_path).resolve()
        try:
            model_stat = model.stat()
        except OSError:
            return False
        if payload.get("model_path") != str(model):
            return False
        if payload.get("model_size_bytes") != model_stat.st_size:
            return False
        if payload.get("model_mtime_ns") != model_stat.st_mtime_ns:
            return False
    if default_dtype is not None and payload.get("default_dtype") != default_dtype:
        return False

    if relax:
        if payload.get("constraint_interpretation") != constraint_interpretation:
            return False
        if payload.get("converged") is not True:
            return False
        if not (structure_dir / relaxed_filename).exists():
            return False

    return True


def parse_mace_devices(device: str | None = None, devices: list[str] | None = None) -> list[str]:
    if devices:
        return [d.strip() for d in devices if d and d.strip()]
    if device and "," in device:
        parsed = [d.strip() for d in device.split(",") if d.strip()]
        if parsed:
            return parsed
    return [device or "cpu"]


def load_mace_calculator(model_path: str | Path, device: str = "cpu", default_dtype: str = "float32"):
    try:
        from mace.calculators import MACECalculator
    except ImportError as exc:
        raise ImportError(
            "未找到 mace.calculators。请先在运行环境中安装 MACE，并确认 MACE-OMAT 模型可用。"
        ) from exc

    return MACECalculator(
        model_paths=str(Path(model_path).resolve()),
        device=device,
        default_dtype=default_dtype,
    )


def write_mace_result(
    structure_dir: Path,
    output_name: str,
    energy_eV: float,
    natoms: int,
    formula: str,
    model_path: str | Path,
    device: str,
    default_dtype: str,
    relax: bool,
    fmax: float,
    steps: int,
    optimizer: str,
    constraint_interpretation: str,
    constraint_mode: str,
    n_constraints: int,
    constraint_types: list[str],
    max_force_eV_A: float,
    relaxed_structure: str | None = None,
    converged: bool | None = None,
    nsteps: int | None = None,
) -> Path:
    out = structure_dir / output_name
    result_ok = not relax or converged is True
    model = Path(model_path).resolve()
    model_stat = model.stat()
    input_sha256 = hashlib.sha256((structure_dir / "POSCAR").read_bytes()).hexdigest()
    payload = {
        "ok": result_ok,
        "status": "relaxed" if result_ok and relax else ("computed" if result_ok else "not_converged"),
        "calculator": "mace-omat",
        "energy_eV": float(energy_eV),
        "natoms": natoms,
        "formula": formula,
        "model_path": str(model),
        "model_size_bytes": model_stat.st_size,
        "model_mtime_ns": model_stat.st_mtime_ns,
        "device": device,
        "default_dtype": default_dtype,
        "relax": relax,
        "fmax": fmax,
        "steps": steps,
        "optimizer": optimizer,
        "constraint_interpretation": constraint_interpretation,
        "constraint_mode": constraint_mode,
        "n_constraints": n_constraints,
        "constraint_types": constraint_types,
        "max_force_eV_A": float(max_force_eV_A),
        "input_structure": "POSCAR",
        "input_sha256": input_sha256,
        "relaxed_structure": relaxed_structure,
        "converged": converged,
        "nsteps": nsteps,
        "computed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out


def write_mace_failure(
    structure_dir: Path,
    output_name: str,
    model_path: str | Path,
    device: str,
    default_dtype: str,
    relax: bool,
    fmax: float,
    steps: int,
    optimizer: str,
    exc: Exception,
    constraint_interpretation: str,
    constraint_mode: str | None = None,
    natoms: int | None = None,
    formula: str | None = None,
    n_constraints: int | None = None,
    constraint_types: list[str] | None = None,
) -> Path:
    out = structure_dir / output_name
    payload = {
        "ok": False,
        "status": "failed",
        "calculator": "mace-omat",
        "model_path": str(Path(model_path).resolve()),
        "device": device,
        "default_dtype": default_dtype,
        "relax": relax,
        "fmax": fmax,
        "steps": steps,
        "optimizer": optimizer,
        "constraint_interpretation": constraint_interpretation,
        "constraint_mode": constraint_mode,
        "input_structure": "POSCAR",
        "natoms": natoms,
        "formula": formula,
        "n_constraints": n_constraints,
        "constraint_types": constraint_types,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
        "computed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return out


def get_optimizer_cls(name: str):
    if name == "FIRE":
        from ase.optimize import FIRE

        return FIRE
    if name == "BFGS":
        from ase.optimize import BFGS

        return BFGS
    if name == "LBFGS":
        from ase.optimize import LBFGS

        return LBFGS
    raise ValueError(f"未知 optimizer: {name}")


def read_selective_flags(poscar: Path):
    lines = [line.rstrip() for line in poscar.read_text(errors="ignore").splitlines()]
    if len(lines) < 9 or not lines[7].strip().lower().startswith("s"):
        return None, None
    mode = lines[8].strip().lower()
    counts = [int(x) for x in lines[6].split()]
    natoms = sum(counts)
    flags = []
    for line in lines[9 : 9 + natoms]:
        parts = line.split()
        if len(parts) < 6:
            return mode, None
        flags.append(tuple(part.upper().startswith("F") for part in parts[3:6]))
    return mode, flags


def apply_vasp_selective_constraints(atoms, poscar: Path, interpretation: str):
    mode, flags = read_selective_flags(poscar)
    if flags is None:
        atoms.set_constraint()
        return "none"

    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    if interpretation == "vasp-direct":
        constraint_mode = "vasp_direct_scaled"
    elif interpretation == "cartesian":
        constraint_mode = "forced_cartesian"
    else:
        constraint_mode = "cartesian" if mode.startswith(("c", "k")) else "scaled"

    fixed_all = []
    constraints = []
    for idx, mask in enumerate(flags):
        if all(mask):
            fixed_all.append(idx)
        elif any(mask):
            if constraint_mode in ("cartesian", "forced_cartesian"):
                constraints.append(FixCartesian([idx], mask=mask))
            else:
                constraints.append(FixScaled([idx], mask=mask, cell=atoms.cell))
    if fixed_all:
        constraints.append(FixAtoms(fixed_all))
    atoms.set_constraint(constraints)
    return constraint_mode


def _evaluate_chunk(
    structure_dirs: list[str],
    model_path: str,
    device: str,
    default_dtype: str,
    output_name: str,
    relax: bool,
    fmax: float,
    steps: int,
    optimizer: str,
    relaxed_filename: str,
    constraint_interpretation: str,
) -> list[MaceEvalResult]:
    try:
        from ase.io import read, write
    except ImportError as exc:
        raise ImportError("运行 MACE 评估需要 ASE，请先在当前环境中安装 ase。") from exc

    optimizer_cls = get_optimizer_cls(optimizer)
    calc = load_mace_calculator(
        model_path=model_path,
        device=device,
        default_dtype=default_dtype,
    )

    results: list[MaceEvalResult] = []
    for item in structure_dirs:
        d = Path(item)
        natoms = None
        formula = None
        n_constraints = None
        constraint_types = None
        constraint_mode = None
        try:
            poscar = d / "POSCAR"
            atoms = read(poscar)
            constraint_mode = apply_vasp_selective_constraints(
                atoms, poscar, constraint_interpretation
            )
            natoms = len(atoms)
            formula = atoms.get_chemical_formula()
            n_constraints = len(atoms.constraints)
            constraint_types = [type(c).__name__ for c in atoms.constraints]
            atoms.calc = calc
            converged = None
            nsteps = None
            relaxed_structure = None

            if relax:
                dyn = optimizer_cls(atoms, logfile=None)
                converged = bool(dyn.run(fmax=fmax, steps=steps))
                nsteps = getattr(dyn, "nsteps", None)
                write(d / relaxed_filename, atoms, format="vasp", direct=False, vasp5=True)
                relaxed_structure = relaxed_filename

            energy_eV = atoms.get_potential_energy()
            forces = atoms.get_forces()
            max_force_eV_A = max((force @ force) ** 0.5 for force in forces) if len(forces) else 0.0
            write_mace_result(
                structure_dir=d,
                output_name=output_name,
                energy_eV=energy_eV,
                natoms=natoms,
                formula=formula,
                model_path=model_path,
                device=device,
                default_dtype=default_dtype,
                relax=relax,
                fmax=fmax,
                steps=steps,
                optimizer=optimizer,
                constraint_interpretation=constraint_interpretation,
                constraint_mode=constraint_mode,
                n_constraints=n_constraints,
                constraint_types=constraint_types,
                max_force_eV_A=max_force_eV_A,
                relaxed_structure=relaxed_structure,
                converged=converged,
                nsteps=nsteps,
            )
            result_ok = not relax or converged is True
            status = "relaxed" if result_ok and relax else ("computed" if result_ok else "not_converged")
            extra = f", max|F|={max_force_eV_A:.6f} eV/A"
            if relax:
                extra += f", converged={converged}, nsteps={nsteps}"
            results.append(
                MaceEvalResult(
                    path=d,
                    ok=result_ok,
                    status=status,
                    msg=f"device={device}, energy = {energy_eV:.8f} eV{extra}",
                )
            )
        except Exception as exc:
            write_mace_failure(
                structure_dir=d,
                output_name=output_name,
                model_path=model_path,
                device=device,
                default_dtype=default_dtype,
                relax=relax,
                fmax=fmax,
                steps=steps,
                optimizer=optimizer,
                exc=exc,
                constraint_interpretation=constraint_interpretation,
                constraint_mode=constraint_mode,
                natoms=natoms,
                formula=formula,
                n_constraints=n_constraints,
                constraint_types=constraint_types,
            )
            results.append(
                MaceEvalResult(
                    path=d,
                    ok=False,
                    status="failed",
                    msg=f"device={device}, {type(exc).__name__}: {exc}",
                )
            )
    return results


def _chunk_round_robin(items: list[Path], n_chunks: int) -> list[list[Path]]:
    buckets: list[list[Path]] = [[] for _ in range(n_chunks)]
    for i, item in enumerate(items):
        buckets[i % n_chunks].append(item)
    return [bucket for bucket in buckets if bucket]


def evaluate_mace_energies(
    root: str | Path,
    model_path: str | Path,
    device: str = "cpu",
    devices: list[str] | None = None,
    num_workers: int = 1,
    default_dtype: str = "float32",
    output_name: str = "mace_energy.json",
    relax: bool = True,
    fmax: float = 0.05,
    steps: int = 200,
    optimizer: str = "FIRE",
    relaxed_filename: str = "CONTCAR.mace",
    constraint_interpretation: str = "poscar",
    overwrite: bool = False,
) -> list[MaceEvalResult]:
    root = Path(root).resolve()
    model_path = Path(model_path).resolve()

    if not root.exists():
        raise FileNotFoundError(f"root 不存在: {root}")
    if not model_path.exists():
        raise FileNotFoundError(f"MACE 模型文件不存在: {model_path}")
    if num_workers < 1:
        raise ValueError("num_workers 必须 >= 1")

    structure_dirs = find_structure_dirs(root)
    if not structure_dirs:
        raise RuntimeError(f"在 {root} 下没有找到任何包含 POSCAR 的结构目录")

    selected_devices = parse_mace_devices(device=device, devices=devices)
    n_workers = max(num_workers, len(selected_devices))

    results: list[MaceEvalResult] = []
    pending_dirs: list[Path] = []
    for d in structure_dirs:
        if has_usable_existing_result(
            structure_dir=d,
            output_name=output_name,
            relax=relax,
            relaxed_filename=relaxed_filename,
            constraint_interpretation=constraint_interpretation,
            model_path=model_path,
            default_dtype=default_dtype,
        ) and not overwrite:
            results.append(
                MaceEvalResult(
                    path=d,
                    ok=True,
                    status="skipped_existing",
                    msg=f"已存在可用结果 {output_name}，跳过",
                )
            )
            continue
        pending_dirs.append(d)

    if not pending_dirs:
        return sorted(results, key=lambda r: str(r.path))

    if n_workers == 1:
        results.extend(
            _evaluate_chunk(
                structure_dirs=[str(d) for d in pending_dirs],
                model_path=str(model_path),
                device=selected_devices[0],
                default_dtype=default_dtype,
                output_name=output_name,
                relax=relax,
                fmax=fmax,
                steps=steps,
                optimizer=optimizer,
                relaxed_filename=relaxed_filename,
                constraint_interpretation=constraint_interpretation,
            )
        )
        return sorted(results, key=lambda r: str(r.path))

    chunks = _chunk_round_robin(pending_dirs, min(n_workers, len(pending_dirs)))
    chunk_devices = [selected_devices[i % len(selected_devices)] for i in range(len(chunks))]

    with ProcessPoolExecutor(max_workers=len(chunks)) as executor:
        futures = []
        for chunk, chunk_device in zip(chunks, chunk_devices):
            futures.append(
                executor.submit(
                    _evaluate_chunk,
                    [str(d) for d in chunk],
                    str(model_path),
                    chunk_device,
                    default_dtype,
                    output_name,
                    relax,
                    fmax,
                    steps,
                    optimizer,
                    relaxed_filename,
                    constraint_interpretation,
                )
            )
        for future in futures:
            results.extend(future.result())

    return sorted(results, key=lambda r: str(r.path))
