from __future__ import annotations

import os
import re
import shutil
from pathlib import Path


def parse_potcar_elements(potcar_path: str | Path) -> list[str]:
    """
    从 POTCAR 文件中按顺序提取元素符号。

    VASP POTCAR 每段以包含 'TITEL' 的行标识元素类型，格式如::

        TITEL  = PAW_PBE Bi 06Sep2000

    返回去重后的元素列表（保持首次出现顺序）。
    """
    potcar_path = Path(potcar_path)
    elements: list[str] = []
    seen: set[str] = set()
    pattern = re.compile(r"TITEL\s*=\s*\S+\s+(\S+)")

    with open(potcar_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                sym = m.group(1)
                # 清理元素符号（去掉可能的 _sv, _pv 等后缀）
                sym_clean = sym.split("_")[0]
                if sym_clean not in seen:
                    elements.append(sym_clean)
                    seen.add(sym_clean)

    return elements


def parse_poscar_elements(poscar_path: str | Path) -> list[str]:
    """
    从 POSCAR 第 6 行读取元素列表（保持顺序）。
    """
    poscar_path = Path(poscar_path)
    with open(poscar_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    if len(lines) < 6:
        raise ValueError(f"POSCAR 格式异常（少于 6 行）: {poscar_path}")

    return lines[5].strip().split()


def validate_potcar_matches_poscar(
    potcar_path: str | Path,
    poscar_path: str | Path,
) -> list[str]:
    """
    校验 POTCAR 与 POSCAR 的元素种类和顺序一致。

    Returns
    -------
    list[str]
        POSCAR 中的元素列表。
    """
    potcar_elems = parse_potcar_elements(potcar_path)
    poscar_elems = parse_poscar_elements(poscar_path)

    if not potcar_elems:
        raise ValueError(f"无法从 POTCAR 解析到任何元素: {potcar_path}")

    if potcar_elems != poscar_elems:
        raise ValueError(
            f"POTCAR 元素与 POSCAR 不匹配！\n"
            f"  POTCAR: {potcar_elems}\n"
            f"  POSCAR: {poscar_elems}\n"
            f"  请检查: {potcar_path}"
        )

    return poscar_elems


def find_structure_dirs(root: str | Path) -> list[Path]:
    """
    找到 root 下所有包含 POSCAR 的子目录。
    兼容：
      - path 模式: 000, 001, ...
      - grid 模式: 000_000, 000_001, ...
    """
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"root 不存在: {root}")

    dirs = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and (p / "POSCAR").exists():
            dirs.append(p)

    return dirs


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def copy_or_link(src: Path, dst: Path, mode: str = "symlink") -> None:
    """
    mode:
      - symlink: 软链接
      - copy:    复制文件
    """
    if dst.exists() or dst.is_symlink():
        if dst.is_dir():
            raise IsADirectoryError(f"{dst} 是目录，无法覆盖")
        dst.unlink()

    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"未知 potcar_mode={mode}，只能是 symlink 或 copy")


def prepare_vasp_inputs(
    root: str | Path,
    potcar_path: str | Path,
    incar_template: str | Path,
    kpoints_template: str | Path,
    job_template: str | Path,
    potcar_mode: str = "symlink",
    overwrite: bool = True,
    check_potcar: bool = True,
) -> list[Path]:
    """
    对 root 下所有结构子目录批量写入：
      - INCAR
      - KPOINTS
      - POTCAR
      - job.lsf

    Parameters
    ----------
    check_potcar : bool
        写入 POTCAR 前校验其元素种类和顺序与 POSCAR 一致（默认开启）。
    """
    root = Path(root).resolve()
    potcar_path = Path(potcar_path).resolve()
    incar_template = Path(incar_template).resolve()
    kpoints_template = Path(kpoints_template).resolve()
    job_template = Path(job_template).resolve()

    if not potcar_path.exists():
        raise FileNotFoundError(f"POTCAR 不存在: {potcar_path}")
    if not incar_template.exists():
        raise FileNotFoundError(f"INCAR 模板不存在: {incar_template}")
    if not kpoints_template.exists():
        raise FileNotFoundError(f"KPOINTS 模板不存在: {kpoints_template}")
    if not job_template.exists():
        raise FileNotFoundError(f"job 模板不存在: {job_template}")

    structure_dirs = find_structure_dirs(root)
    if not structure_dirs:
        raise RuntimeError(f"在 {root} 下没有找到任何包含 POSCAR 的结构目录")

    # --- POTCAR 元素校验（只跑一次，所有子目录共用同一个 POTCAR） ---
    if check_potcar:
        first_poscar = structure_dirs[0] / "POSCAR"
        if first_poscar.exists():
            validated_elems = validate_potcar_matches_poscar(potcar_path, first_poscar)
            print(f"[OK] POTCAR 元素校验通过: {validated_elems}")
        else:
            print("[WARN] 未找到 POSCAR，跳过 POTCAR 元素校验")

    prepared = []

    for d in structure_dirs:
        incar_dst = d / "INCAR"
        kpoints_dst = d / "KPOINTS"
        potcar_dst = d / "POTCAR"
        job_dst = d / "job.lsf"

        if overwrite or (not incar_dst.exists()):
            shutil.copy2(incar_template, incar_dst)

        if overwrite or (not kpoints_dst.exists()):
            shutil.copy2(kpoints_template, kpoints_dst)

        if overwrite or (not job_dst.exists()):
            shutil.copy2(job_template, job_dst)

        if overwrite or (not potcar_dst.exists()):
            copy_or_link(potcar_path, potcar_dst, mode=potcar_mode)

        prepared.append(d)

    return prepared