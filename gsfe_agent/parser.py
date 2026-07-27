from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

EV_PER_A2_TO_J_PER_M2 = 16.02176634


def parse_meta_value(text: str):
    text = text.strip()
    try:
        return ast.literal_eval(text)
    except Exception:
        return text


def load_meta(root: str | Path) -> dict:
    root = Path(root).resolve()
    meta_path = root / "meta.txt"
    meta = {}

    if not meta_path.exists():
        return meta

    with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s.startswith("#"):
                continue
            s = s[1:].strip()
            if "=" not in s:
                continue
            key, value = s.split("=", 1)
            meta[key.strip()] = parse_meta_value(value)

    return meta


def read_energy_from_outcar(outcar_path: str | Path):
    outcar_path = Path(outcar_path)
    if not outcar_path.exists():
        return None

    if not outcar_has_normal_ending(outcar_path):
        return None

    pattern = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-0-9.]+)")
    last_e = None

    with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                last_e = float(m.group(1))

    return last_e


def outcar_has_normal_ending(outcar_path: str | Path) -> bool:
    outcar_path = Path(outcar_path)
    if not outcar_path.exists():
        return False

    try:
        with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return False

    tail = "\n".join(lines[-200:])
    return "General timing and accounting informations for this job" in tail


def read_energy_from_oszicar(oszicar_path: str | Path):
    oszicar_path = Path(oszicar_path)
    if not oszicar_path.exists():
        return None

    last_e = None
    pattern = re.compile(r"F=\s*([-\d\.Ee+]+)")

    with open(oszicar_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                last_e = float(m.group(1))

    return last_e


def read_energy_from_mace_json(mace_json_path: str | Path):
    mace_json_path = Path(mace_json_path)
    if not mace_json_path.exists():
        return None

    try:
        with open(mace_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    if data.get("ok") is not True:
        return None
    if data.get("relax") is True and data.get("converged") is not True:
        return None

    energy = data.get("energy_eV")
    if energy is None:
        return None

    try:
        return float(energy)
    except (TypeError, ValueError):
        return None


def get_energy_source_order(folder: str | Path, meta: dict | None = None) -> list[str]:
    folder = Path(folder).resolve()
    if outcar_has_normal_ending(folder / "OUTCAR"):
        return ["OUTCAR", "OSZICAR", "MACE-OMAT"]

    backend = None
    if meta is not None:
        backend = meta.get("calculator_backend")

    if backend == "mace-omat":
        return ["MACE-OMAT", "OUTCAR", "OSZICAR"]
    return ["OUTCAR", "OSZICAR", "MACE-OMAT"]


def read_energy(folder: str | Path, meta: dict | None = None):
    folder = Path(folder).resolve()

    for source in get_energy_source_order(folder, meta):
        if source == "OUTCAR":
            e = read_energy_from_outcar(folder / "OUTCAR")
        elif source == "OSZICAR":
            e = read_energy_from_oszicar(folder / "OSZICAR")
        elif source == "MACE-OMAT":
            e = read_energy_from_mace_json(folder / "mace_energy.json")
        else:
            continue

        if e is not None:
            return e, source

    return None, None


def detect_mode(root: str | Path) -> str:
    root = Path(root).resolve()
    if (root / "path_points.dat").exists():
        return "path"
    if (root / "grid_points.dat").exists():
        return "grid"
    raise RuntimeError(f"无法自动识别模式：{root} 下既没有 path_points.dat，也没有 grid_points.dat")


def load_path_points(path_file: str | Path):
    rows = []
    with open(path_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            idx = int(parts[0])
            u = float(parts[1])
            dx = float(parts[2])
            dy = float(parts[3])
            dz = float(parts[4])
            rows.append((idx, u, dx, dy, dz))
    return rows


def load_grid_points(grid_file: str | Path):
    rows = []
    with open(grid_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            ix = int(parts[0])
            iy = int(parts[1])
            alpha = float(parts[2])
            beta = float(parts[3])
            dx = float(parts[4])
            dy = float(parts[5])
            dz = float(parts[6])
            rows.append((ix, iy, alpha, beta, dx, dy, dz))
    return rows


def write_missing_list(root: Path, missing_dirs: list[str], filename: str):
    out = root / filename
    with open(out, "w", encoding="utf-8") as f:
        for d in missing_dirs:
            f.write(f"{d}\n")
    return out


def run_parse_results(root, mode="auto", eref_dir=None, outfile=None, png=None):
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"root 不存在: {root}")

    if mode == "auto":
        mode = detect_mode(root)

    meta = load_meta(root)
    area = meta.get("fault_area_A2", None)
    n_fault = meta.get("n_fault", None)

    if mode == "path":
        path_file = root / "path_points.dat"
        if not path_file.exists():
            raise FileNotFoundError(f"未找到 {path_file}")

        rows = load_path_points(path_file)
        if len(rows) == 0:
            raise RuntimeError("path_points.dat 中没有有效数据")

        if eref_dir is None:
            eref_dir = "000"
        if outfile is None:
            outfile = "path_energies.dat"
        if png is None:
            png = "path_gamma.png"

        e0, e0_src = read_energy(root / eref_dir, meta=meta)
        if e0 is None:
            raise RuntimeError(f"无法读取参考能：{eref_dir}")

        results = []
        missing = []

        for idx, u, dx, dy, dz in rows:
            sub = root / f"{idx:03d}"
            e, src = read_energy(sub, meta=meta)
            if e is None:
                missing.append(sub.name)
                continue

            de = e - e0

            if area is not None and n_fault is not None:
                gamma_ev_a2 = de / (n_fault * area)
                gamma_j_m2 = gamma_ev_a2 * EV_PER_A2_TO_J_PER_M2
            else:
                gamma_ev_a2 = np.nan
                gamma_j_m2 = np.nan

            results.append((idx, u, dx, dy, dz, e, de, gamma_ev_a2, gamma_j_m2, src))

        if len(results) == 0:
            raise RuntimeError("没有读到任何有效能量结果")

        out_dat = root / outfile
        with open(out_dat, "w", encoding="utf-8") as f:
            f.write(f"# mode=path\n")
            f.write(f"# reference_dir={eref_dir}\n")
            f.write(f"# reference_energy_eV={e0:.8f}\n")
            f.write(f"# reference_source={e0_src}\n")
            if area is not None:
                f.write(f"# area_A2={area}\n")
            if n_fault is not None:
                f.write(f"# n_fault={n_fault}\n")
            f.write("# idx u dx dy dz E(eV) dE(eV) gamma(eV/A^2) gamma(J/m^2) source\n")
            for row in results:
                f.write(
                    f"{row[0]:4d} {row[1]:12.8f} {row[2]:16.8f} {row[3]:16.8f} {row[4]:16.8f} "
                    f"{row[5]:16.8f} {row[6]:16.8f} {row[7]:16.8f} {row[8]:16.8f} {row[9]}\n"
                )

        x = np.array([r[1] for r in results], dtype=float)

        if area is not None and n_fault is not None:
            y = np.array([r[8] for r in results], dtype=float)
            ylabel = r"$\gamma$ (J/m$^2$)"
            title = "GSFE path"
        else:
            y = np.array([r[6] for r in results], dtype=float)
            ylabel = r"$\Delta E$ (eV)"
            title = "Path energy"

        plt.figure(figsize=(6.5, 4.5))
        plt.plot(x, y, marker="o")
        plt.xlabel("u")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        out_png = root / png
        plt.savefig(out_png, dpi=300)
        plt.close()

        missing_file = write_missing_list(root, missing, "missing_energy_dirs.txt")

        print(f"[OK] mode = path")
        print(f"[OK] reference energy E0 = {e0:.8f} eV ({e0_src})")
        if area is not None and n_fault is not None:
            print(f"[OK] area = {area:.8f} A^2")
            print(f"[OK] n_fault = {n_fault}")
        else:
            print("[WARN] meta.txt 中缺少 fault_area_A2 或 n_fault，已仅输出能量差")
        print(f"[OK] wrote data: {out_dat}")
        print(f"[OK] wrote figure: {out_png}")
        print(f"[OK] missing list: {missing_file}")
        print(f"[OK] parsed points: {len(results)}, missing: {len(missing)}")
        return

    if mode == "grid":
        grid_file = root / "grid_points.dat"
        if not grid_file.exists():
            raise FileNotFoundError(f"未找到 {grid_file}")

        rows = load_grid_points(grid_file)
        if len(rows) == 0:
            raise RuntimeError("grid_points.dat 中没有有效数据")

        if eref_dir is None:
            eref_dir = "000_000"
        if outfile is None:
            outfile = "grid_energies.dat"
        if png is None:
            png = "grid_energy_preview.png"

        e0, e0_src = read_energy(root / eref_dir, meta=meta)
        if e0 is None:
            raise RuntimeError(f"无法读取参考能：{eref_dir}")

        results = []
        missing = []
        max_ix = 0
        max_iy = 0

        for ix, iy, alpha, beta, dx, dy, dz in rows:
            sub = root / f"{ix:03d}_{iy:03d}"
            e, src = read_energy(sub, meta=meta)
            if e is None:
                missing.append(sub.name)
                continue

            de = e - e0

            if area is not None and n_fault is not None:
                gamma_ev_a2 = de / (n_fault * area)
                gamma_j_m2 = gamma_ev_a2 * EV_PER_A2_TO_J_PER_M2
            else:
                gamma_ev_a2 = np.nan
                gamma_j_m2 = np.nan

            results.append((ix, iy, alpha, beta, dx, dy, dz, e, de, gamma_ev_a2, gamma_j_m2, src))
            max_ix = max(max_ix, ix)
            max_iy = max(max_iy, iy)

        if len(results) == 0:
            raise RuntimeError("没有读到任何有效能量结果")

        out_dat = root / outfile
        with open(out_dat, "w", encoding="utf-8") as f:
            f.write(f"# mode=grid\n")
            f.write(f"# reference_dir={eref_dir}\n")
            f.write(f"# reference_energy_eV={e0:.8f}\n")
            f.write(f"# reference_source={e0_src}\n")
            if area is not None:
                f.write(f"# area_A2={area}\n")
            if n_fault is not None:
                f.write(f"# n_fault={n_fault}\n")
            f.write("# ix iy alpha beta dx dy dz E(eV) dE(eV) gamma(eV/A^2) gamma(J/m^2) source\n")
            for row in results:
                f.write(
                    f"{row[0]:4d} {row[1]:4d} {row[2]:12.8f} {row[3]:12.8f} "
                    f"{row[4]:16.8f} {row[5]:16.8f} {row[6]:16.8f} "
                    f"{row[7]:16.8f} {row[8]:16.8f} {row[9]:16.8f} {row[10]:16.8f} {row[11]}\n"
                )

        nx = max_ix + 1
        ny = max_iy + 1
        preview_grid = np.full((nx, ny), np.nan)

        if area is not None and n_fault is not None:
            for row in results:
                preview_grid[row[0], row[1]] = row[10]
            cbar_label = r"$\gamma$ (J/m$^2$)"
            title = "Gamma-surface preview"
        else:
            for row in results:
                preview_grid[row[0], row[1]] = row[8]
            cbar_label = r"$\Delta E$ (eV)"
            title = "Grid energy preview"

        plt.figure(figsize=(7, 5.5))
        im = plt.imshow(preview_grid.T, origin="lower", aspect="auto", interpolation="nearest")
        plt.colorbar(im, label=cbar_label)
        plt.xlabel("ix")
        plt.ylabel("iy")
        plt.title(title)
        plt.tight_layout()
        out_png = root / png
        plt.savefig(out_png, dpi=300)
        plt.close()

        missing_file = write_missing_list(root, missing, "missing_energy_dirs.txt")

        print(f"[OK] mode = grid")
        print(f"[OK] reference energy E0 = {e0:.8f} eV ({e0_src})")
        if area is not None and n_fault is not None:
            print(f"[OK] area = {area:.8f} A^2")
            print(f"[OK] n_fault = {n_fault}")
            print("[OK] 若要正式生成二维 gamma_surface.dat / gamma_surface.png，继续用 post-grid")
        else:
            print("[WARN] meta.txt 中缺少 fault_area_A2 或 n_fault，当前仅输出能量差预览")
        print(f"[OK] wrote data: {out_dat}")
        print(f"[OK] wrote figure: {out_png}")
        print(f"[OK] missing list: {missing_file}")
        print(f"[OK] parsed points: {len(results)}, missing: {len(missing)}")
        return

    raise ValueError(f"未知 mode={mode}，只能是 auto / path / grid")
