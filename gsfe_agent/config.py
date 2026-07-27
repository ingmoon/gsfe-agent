# gsfe_agent/config.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Literal, Any, Dict
import yaml


DispMode = Literal["path", "grid"]
RelaxMode = Literal["normal", "full"]
PeriodMode = Literal["commensurate", "primitive"]
CutMode = Literal["all", "distinct"]
GeometryMode = Literal["bulk_pbc_split", "slab_single_fault"]
SlabSplitMode = Literal["normal_z_half", "selected_gap"]
CalculatorBackend = Literal["vasp", "mace-omat"]
ConstraintInterpretation = Literal["poscar", "cartesian", "vasp-direct"]


@dataclass
class GSFEConfig:
    infile: str
    outdir: str

    repeat: list[int] = field(default_factory=lambda: [4, 4, 1])
    slab_repeat: Optional[list[int]] = None
    slab_normal_repeat: int = 2
    slab_normal_uvw: Optional[list[int]] = None
    hkl: list[int] = field(default_factory=lambda: [1, -1, 0])
    uvw: list[int] = field(default_factory=lambda: [1, 1, 0])
    uvw2: Optional[list[int]] = None

    disp_mode: DispMode = "path"
    npoints: int = 17
    path_u_start: float = 0.0
    path_u_stop: float = 1.0
    grid_nx: int = 16
    grid_ny: int = 16
    include_endpoint: bool = False

    vacuum: float = 20.0
    relax_mode: RelaxMode = "normal"
    period: PeriodMode = "commensurate"
    cut_rank: int = 1
    cut_mode: CutMode = "distinct"
    gap_tol: float = 1e-8
    dir_tol: float = 1e-6

    geometry_mode: GeometryMode = "bulk_pbc_split"
    slab_split_mode: SlabSplitMode = "normal_z_half"
    n_fault_override: Optional[int] = None

    calculator_backend: CalculatorBackend = "vasp"
    mace_model_path: Optional[str] = None
    mace_device: str = "cpu"
    mace_devices: Optional[list[str]] = None
    mace_num_workers: int = 1
    mace_default_dtype: str = "float32"
    mace_result_filename: str = "mace_energy.json"
    mace_relax: bool = True
    mace_fmax: float = 0.05
    mace_steps: int = 200
    mace_optimizer: str = "FIRE"
    mace_relaxed_filename: str = "CONTCAR.mace"
    mace_constraint_interpretation: ConstraintInterpretation = "poscar"

    job_name: Optional[str] = None


def _resolve_path(path_str: str, config_path: Path) -> str:
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    return str((config_path.parent / p).resolve())


def load_config(config_path: str | Path) -> GSFEConfig:
    config_path = Path(config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f)

    if data is None:
        raise ValueError("配置文件为空")

    if "infile" not in data:
        raise ValueError("配置文件缺少 infile")
    if "outdir" not in data:
        raise ValueError("配置文件缺少 outdir")

    cfg = GSFEConfig(
        infile=_resolve_path(data["infile"], config_path),
        outdir=_resolve_path(data["outdir"], config_path),

        repeat=data.get("repeat", [4, 4, 1]),
        slab_repeat=data.get("slab_repeat"),
        slab_normal_repeat=int(data.get("slab_normal_repeat", 2)),
        slab_normal_uvw=data.get("slab_normal_uvw"),
        hkl=data.get("hkl", [1, -1, 0]),
        uvw=data.get("uvw", [1, 1, 0]),
        uvw2=data.get("uvw2"),

        disp_mode=data.get("disp_mode", "path"),
        npoints=int(data.get("npoints", 17)),
        path_u_start=float(data.get("path_u_start", 0.0)),
        path_u_stop=float(data.get("path_u_stop", 1.0)),
        grid_nx=int(data.get("grid_nx", 16)),
        grid_ny=int(data.get("grid_ny", 16)),
        include_endpoint=bool(data.get("include_endpoint", False)),

        vacuum=float(data.get("vacuum", 20.0)),
        relax_mode=data.get("relax_mode", "normal"),
        period=data.get("period", "commensurate"),
        cut_rank=int(data.get("cut_rank", 1)),
        cut_mode=data.get("cut_mode", "distinct"),
        gap_tol=float(data.get("gap_tol", 1e-8)),
        dir_tol=float(data.get("dir_tol", 1e-6)),

        geometry_mode=data.get("geometry_mode", "bulk_pbc_split"),
        slab_split_mode=data.get("slab_split_mode", "normal_z_half"),
        n_fault_override=data.get("n_fault_override"),
        calculator_backend=data.get("calculator_backend", "vasp"),
        mace_model_path=(
            _resolve_path(data["mace_model_path"], config_path)
            if data.get("mace_model_path")
            else None
        ),
        mace_device=data.get("mace_device", "cpu"),
        mace_devices=data.get("mace_devices"),
        mace_num_workers=int(data.get("mace_num_workers", 1)),
        mace_default_dtype=data.get("mace_default_dtype", "float32"),
        mace_result_filename=data.get("mace_result_filename", "mace_energy.json"),
        mace_relax=bool(data.get("mace_relax", True)),
        mace_fmax=float(data.get("mace_fmax", 0.05)),
        mace_steps=int(data.get("mace_steps", 200)),
        mace_optimizer=data.get("mace_optimizer", "FIRE"),
        mace_relaxed_filename=data.get("mace_relaxed_filename", "CONTCAR.mace"),
        mace_constraint_interpretation=data.get("mace_constraint_interpretation", "poscar"),
        job_name=data.get("job_name"),
    )

    if len(cfg.repeat) != 3:
        raise ValueError("repeat 必须是长度为 3 的列表")
    if cfg.slab_repeat is not None and len(cfg.slab_repeat) != 2:
        raise ValueError("slab_repeat 必须是长度为 2 的列表")
    if cfg.slab_normal_repeat < 1:
        raise ValueError("slab_normal_repeat 必须 >= 1")
    if cfg.slab_normal_uvw is not None and len(cfg.slab_normal_uvw) != 3:
        raise ValueError("slab_normal_uvw 必须是长度为 3 的列表")
    if len(cfg.hkl) != 3:
        raise ValueError("hkl 必须是长度为 3 的列表")
    if len(cfg.uvw) != 3:
        raise ValueError("uvw 必须是长度为 3 的列表")
    if cfg.uvw2 is not None and len(cfg.uvw2) != 3:
        raise ValueError("uvw2 必须是长度为 3 的列表")

    if cfg.disp_mode == "grid" and cfg.uvw2 is None:
        raise ValueError("grid 模式下必须提供 uvw2")

    if cfg.calculator_backend not in ("vasp", "mace-omat"):
        raise ValueError("calculator_backend 只能是 vasp 或 mace-omat")
    if cfg.geometry_mode not in ("bulk_pbc_split", "slab_single_fault"):
        raise ValueError("geometry_mode 只能是 bulk_pbc_split 或 slab_single_fault")
    if cfg.slab_split_mode not in ("normal_z_half", "selected_gap"):
        raise ValueError("slab_split_mode 只能是 normal_z_half 或 selected_gap")
    if cfg.mace_devices is not None:
        if not isinstance(cfg.mace_devices, list) or not cfg.mace_devices:
            raise ValueError("mace_devices 必须是非空字符串列表")
        if not all(isinstance(x, str) and x.strip() for x in cfg.mace_devices):
            raise ValueError("mace_devices 必须是非空字符串列表")
    if cfg.mace_num_workers < 1:
        raise ValueError("mace_num_workers 必须 >= 1")
    if cfg.mace_fmax <= 0:
        raise ValueError("mace_fmax 必须 > 0")
    if cfg.mace_steps < 1:
        raise ValueError("mace_steps 必须 >= 1")
    if cfg.mace_optimizer not in ("FIRE", "BFGS", "LBFGS"):
        raise ValueError("mace_optimizer 只能是 FIRE / BFGS / LBFGS")
    if cfg.mace_constraint_interpretation not in ("poscar", "cartesian", "vasp-direct"):
        raise ValueError("mace_constraint_interpretation 只能是 poscar / cartesian / vasp-direct")

    return cfg
