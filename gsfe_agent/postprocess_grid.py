from __future__ import annotations

import os
import re
import ast
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt

EV_PER_A2_TO_J_PER_M2 = 16.02176634


def read_energy_from_outcar(outcar_path):
    if not os.path.exists(outcar_path):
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


def outcar_has_normal_ending(outcar_path):
    if not os.path.exists(outcar_path):
        return False
    try:
        with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return False
    tail = "\n".join(lines[-200:])
    return "General timing and accounting informations for this job" in tail


def read_energy_from_oszicar(oszicar_path):
    if not os.path.exists(oszicar_path):
        return None
    last_e = None
    pattern = re.compile(r"F=\s*([-\d\.Ee+]+)")
    with open(oszicar_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                last_e = float(m.group(1))
    return last_e


def read_energy_from_mace_json(mace_json_path):
    if not os.path.exists(mace_json_path):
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


def parse_meta_value(text):
    text = text.strip()
    try:
        return ast.literal_eval(text)
    except Exception:
        return text


def load_meta(root):
    meta_path = os.path.join(root, "meta.txt")
    meta = {}
    if not os.path.exists(meta_path):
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


def get_energy_source_order(folder, meta):
    if outcar_has_normal_ending(os.path.join(folder, "OUTCAR")):
        return ["OUTCAR", "OSZICAR", "MACE-OMAT"]
    backend = meta.get("calculator_backend")
    if backend == "mace-omat":
        return ["MACE-OMAT", "OUTCAR", "OSZICAR"]
    return ["OUTCAR", "OSZICAR", "MACE-OMAT"]


def read_energy(folder, meta=None):
    meta = meta or {}
    for source in get_energy_source_order(folder, meta):
        if source == "OUTCAR":
            e = read_energy_from_outcar(os.path.join(folder, "OUTCAR"))
        elif source == "OSZICAR":
            e = read_energy_from_oszicar(os.path.join(folder, "OSZICAR"))
        elif source == "MACE-OMAT":
            e = read_energy_from_mace_json(os.path.join(folder, "mace_energy.json"))
        else:
            continue
        if e is not None:
            return e
    return None


def load_grid_points(grid_file):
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


def run_postprocess_grid(root, eref_dir="000_000", area=None, n_fault=None,
                         outfile="gamma_surface.dat", png="gamma_surface.png"):
    meta = load_meta(root)
    area = area if area is not None else meta.get("fault_area_A2", None)
    n_fault = n_fault if n_fault is not None else meta.get("n_fault", None)

    if area is None or n_fault is None:
        raise RuntimeError("无法自动确定 fault_area_A2 或 n_fault。请检查 meta.txt，或手动传 area / n_fault。")

    grid_file = os.path.join(root, "grid_points.dat")
    if not os.path.exists(grid_file):
        raise FileNotFoundError(f"未找到 {grid_file}")

    rows = load_grid_points(grid_file)
    if len(rows) == 0:
        raise RuntimeError("grid_points.dat 中没有有效数据")

    e0 = read_energy(os.path.join(root, eref_dir), meta=meta)
    if e0 is None:
        raise RuntimeError(f"无法读取参考能：{eref_dir}")

    results = []
    max_ix = 0
    max_iy = 0
    for ix, iy, alpha, beta, dx, dy, dz in rows:
        sub = os.path.join(root, f"{ix:03d}_{iy:03d}")
        e = read_energy(sub, meta=meta)
        if e is None:
            print(f"[skip] no energy: {sub}")
            continue
        gamma_ev_a2 = (e - e0) / (n_fault * area)
        gamma_j_m2 = gamma_ev_a2 * EV_PER_A2_TO_J_PER_M2
        results.append((ix, iy, alpha, beta, dx, dy, dz, e, gamma_ev_a2, gamma_j_m2))
        max_ix = max(max_ix, ix)
        max_iy = max(max_iy, iy)

    if len(results) == 0:
        raise RuntimeError("没有读到任何有效能量结果")

    out_dat = os.path.join(root, outfile)
    with open(out_dat, "w", encoding="utf-8") as f:
        f.write(f"# area_A2={area}\n")
        f.write(f"# n_fault={n_fault}\n")
        f.write(f"# E0_eV={e0:.8f}\n")
        f.write("# ix iy alpha beta dx dy dz E(eV) gamma(eV/A^2) gamma(J/m^2)\n")
        for row in results:
            f.write(
                f"{row[0]:4d} {row[1]:4d} {row[2]:12.8f} {row[3]:12.8f} "
                f"{row[4]:16.8f} {row[5]:16.8f} {row[6]:16.8f} "
                f"{row[7]:16.8f} {row[8]:16.8f} {row[9]:16.8f}\n"
            )

    nx = max_ix + 1
    ny = max_iy + 1
    gamma_grid = np.full((nx, ny), np.nan)
    for ix, iy, alpha, beta, dx, dy, dz, e, gamma_ev_a2, gamma_j_m2 in results:
        gamma_grid[ix, iy] = gamma_j_m2

    plt.figure(figsize=(7, 5.5))
    im = plt.imshow(gamma_grid.T, origin="lower", aspect="auto", interpolation="nearest")
    plt.colorbar(im, label=r"$\gamma$ (J/m$^2$)")
    plt.xlabel("ix")
    plt.ylabel("iy")
    plt.title(r"$\gamma$-surface")
    plt.tight_layout()
    out_png = os.path.join(root, png)
    plt.savefig(out_png, dpi=300)
    plt.close()

    print(f"[OK] area = {area:.8f} A^2")
    print(f"[OK] n_fault = {n_fault}")
    print(f"[OK] reference energy E0 = {e0:.8f} eV")
    print(f"[OK] wrote data: {out_dat}")
    print(f"[OK] wrote figure: {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="二维 gamma-surface 根目录")
    ap.add_argument("--eref_dir", default="000_000", help="参考能目录，默认 000_000")
    ap.add_argument("--area", type=float, default=None, help="手动指定面积 Å^2；默认优先读 meta")
    ap.add_argument("--n_fault", type=int, default=None, help="手动指定 fault 数；默认优先读 meta")
    ap.add_argument("--outfile", default="gamma_surface.dat", help="输出数据表名")
    ap.add_argument("--png", default="gamma_surface.png", help="输出图片名")
    args = ap.parse_args()

    run_postprocess_grid(
        root=args.root,
        eref_dir=args.eref_dir,
        area=args.area,
        n_fault=args.n_fault,
        outfile=args.outfile,
        png=args.png,
    )


if __name__ == "__main__":
    main()
