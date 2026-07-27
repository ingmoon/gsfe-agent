from __future__ import annotations

import os
import argparse
import json
import numpy as np
from math import gcd
from ase.io import read
from ase.build import make_supercell

try:
    from .config import GSFEConfig
    from .contacts import inspect_close_contacts
except ImportError:  # allow standalone execution
    from config import GSFEConfig
    from contacts import inspect_close_contacts


def lcm(a, b):
    return abs(a * b) // gcd(a, b)


def reciprocal_vectors(a, b, c):
    """Return a*, b*, c* (without 2pi), using row vectors a,b,c in Cartesian."""
    V = np.dot(a, np.cross(b, c))
    a_star = np.cross(b, c) / V
    b_star = np.cross(c, a) / V
    c_star = np.cross(a, b) / V
    return a_star, b_star, c_star


def unique_symbols_in_order(symbols):
    seen = set()
    order = []
    for s in symbols:
        if s not in seen:
            order.append(s)
            seen.add(s)
    return order


def reduce_hkl(hkl):
    h, k, l = [int(x) for x in hkl]
    vals = [abs(h), abs(k), abs(l)]
    g = 0
    for v in vals:
        if v != 0:
            g = v if g == 0 else gcd(g, v)
    if g == 0:
        raise ValueError(f"非法 hkl={hkl}")
    return (h // g, k // g, l // g)


def get_plane_normal_old(cell_prim, hkl):
    h, k, l = reduce_hkl(hkl)
    a_star, b_star, c_star = reciprocal_vectors(cell_prim[0], cell_prim[1], cell_prim[2])
    n_old = h * a_star + k * b_star + l * c_star
    n_old = n_old / np.linalg.norm(n_old)
    return n_old


def lattice_direction(cell, uvw):
    u, v, w = [int(x) for x in uvw]
    return u * cell[0] + v * cell[1] + w * cell[2]


def find_integer_slab_normal_row(cell_prim, hkl, row1, row2, search=3):
    """Find a small integer lattice row that is not coplanar with row1/row2."""
    n_old = get_plane_normal_old(cell_prim, hkl)
    best = None
    for u in range(-search, search + 1):
        for v in range(-search, search + 1):
            for w in range(-search, search + 1):
                row = np.array([u, v, w], dtype=int)
                if not np.any(row):
                    continue
                det = int(round(np.linalg.det(np.vstack([row1, row2, row]))))
                if det == 0:
                    continue
                vec = lattice_direction(cell_prim, row)
                norm = float(np.linalg.norm(vec))
                if norm < 1e-12:
                    continue
                normal_alignment = abs(float(np.dot(vec, n_old))) / norm
                coeff_norm = int(np.sum(np.abs(row)))
                score = (-normal_alignment, coeff_norm, norm)
                if best is None or score < best[0]:
                    best = (score, row)
    if best is None:
        raise ValueError("failed to find an integer slab-normal lattice row; check hkl/uvw/uvw2")
    return best[1]


def prepare_lattice_periodic_vector(cell_prim, uvw, period_mode, repeat_factor, n_old, dir_tol=1e-6):
    d_old = lattice_direction(cell_prim, uvw)
    norm_d = np.linalg.norm(d_old)
    if norm_d < 1e-12:
        raise ValueError(f"uvw={uvw} 得到的位移向量长度接近 0。")

    normal_comp = float(np.dot(d_old, n_old))
    normal_ratio = abs(normal_comp) / norm_d
    if normal_ratio > dir_tol:
        raise ValueError(
            f"uvw={uvw} 对应位移不在切面内，法向分量比例={normal_ratio:.3e} > dir_tol={dir_tol:.3e}。"
            f"请换一个真正位于切面内的方向。"
        )

    d_old = d_old - np.dot(d_old, n_old) * n_old
    if period_mode == "commensurate":
        return int(repeat_factor) * d_old, int(repeat_factor), normal_ratio
    return d_old, 1, normal_ratio


def compute_fault_area_from_supercell(cell_sc0, cell_prim, hkl):
    """
    Full supercell fault area used in gamma = (E-E0)/(n_fault*A).
    A = V_super * |G_hkl|, where G_hkl is the reciprocal normal built from reduced hkl.
    This is independent of the chosen displacement basis and works for both path/grid modes.
    """
    h, k, l = reduce_hkl(hkl)
    a_star, b_star, c_star = reciprocal_vectors(cell_prim[0], cell_prim[1], cell_prim[2])
    G = h * a_star + k * b_star + l * c_star
    area = abs(float(np.linalg.det(cell_sc0))) * float(np.linalg.norm(G))
    return area


def build_rotation(cell_prim, hkl, uvw):
    """
    Build orthonormal basis (x_hat, y_hat, z_hat) in old Cartesian:
      z_hat // plane normal of (hkl)
      x_hat // slip direction [uvw] (projected into plane)
      y_hat = z_hat x x_hat
    Return B (3x3): rows are x_hat, y_hat, z_hat.
    """
    a, b, c = cell_prim
    u, v, w = uvw

    n = get_plane_normal_old(cell_prim, hkl)

    d = u * a + v * b + w * c
    d = d - np.dot(d, n) * n
    if np.linalg.norm(d) < 1e-12:
        raise ValueError(f"uvw={uvw} 在切面 {hkl} 上的面内投影接近 0，无法定义滑移方向。")
    d = d / np.linalg.norm(d)

    z_hat = n
    x_hat = d
    y_hat = np.cross(z_hat, x_hat)
    y_hat = y_hat / np.linalg.norm(y_hat)

    x_hat = x_hat - np.dot(x_hat, z_hat) * z_hat
    x_hat = x_hat / np.linalg.norm(x_hat)

    B = np.vstack([x_hat, y_hat, z_hat])
    if np.linalg.det(B) < 0:
        B[1, :] *= -1.0
    return B


def find_cut_by_miller_phase(frac, hkl, rank=1, mode="distinct", tol=1e-8):
    """
    Use t = h*fx + k*fy + l*fz (mod 1).
    Find cut at the rank-th largest gap in sorted t.

    mode:
      - "all":      按所有 gap 排序，允许并列
      - "distinct": 按不同 gap 大小排序
    """
    h, k, l = hkl
    t = (h * frac[:, 0] + k * frac[:, 1] + l * frac[:, 2]) % 1.0
    ts = np.sort(t)

    diffs = np.diff(ts)
    end_gap = (ts[0] + 1.0) - ts[-1]
    diffs2 = np.append(diffs, end_gap)

    order = np.argsort(diffs2)[::-1]
    all_gaps_sorted_desc = diffs2[order]

    distinct_gaps_desc = []
    for g in all_gaps_sorted_desc:
        g = float(g)
        if not distinct_gaps_desc or abs(g - distinct_gaps_desc[-1]) > tol:
            distinct_gaps_desc.append(g)

    if mode == "distinct":
        if rank < 1 or rank > len(distinct_gaps_desc):
            raise ValueError(
                f"cut_rank should be in [1, {len(distinct_gaps_desc)}] for mode=distinct, got {rank}"
            )
        target_gap = distinct_gaps_desc[rank - 1]
        idx = None
        for ii in order:
            if abs(float(diffs2[ii]) - target_gap) <= tol:
                idx = int(ii)
                break
        gap = float(target_gap)
    elif mode == "all":
        if rank < 1 or rank > len(order):
            raise ValueError(
                f"cut_rank should be in [1, {len(order)}] for mode=all, got {rank}"
            )
        idx = int(order[rank - 1])
        gap = float(diffs2[idx])
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'all' or 'distinct'.")

    if idx < len(ts) - 1:
        cut = ts[idx] + 0.5 * diffs2[idx]
    else:
        cut = ts[-1] + 0.5 * diffs2[idx]

    return cut % 1.0, gap, idx, all_gaps_sorted_desc, distinct_gaps_desc


def commensurate_displacement(cell_sc, repeat, uvw, period_mode="commensurate"):
    """
    Build displacement vector in OLD Cartesian, compatible with supercell PBC.
    - d_prim = u*(A/nx) + v*(B/ny) + w*(C/nz)
    - commensurate: multiply by m=lcm(...) so that d is a lattice vector of the supercell
    - primitive: use d_prim directly
    """
    nx, ny, nz = repeat
    u, v, w = uvw
    A, B, C = cell_sc

    d_prim = np.zeros(3, float)
    if u != 0:
        d_prim += (u * A) / nx
    if v != 0:
        d_prim += (v * B) / ny
    if w != 0:
        d_prim += (w * C) / nz

    if period_mode == "primitive":
        return d_prim, 1

    m = 1
    if u != 0:
        m = lcm(m, nx)
    if v != 0:
        m = lcm(m, ny)
    if w != 0:
        m = lcm(m, nz)

    return m * d_prim, m


def prepare_inplane_periodic_vector(cell_sc0, repeat, uvw, period_mode, n_old, dir_tol=1e-6):
    """
    Build one displacement vector and ensure it lies in-plane.
    Returns: d_old_inplane, m_factor, normal_ratio
    """
    d_old, m_factor = commensurate_displacement(cell_sc0, repeat, uvw, period_mode=period_mode)

    norm_d = np.linalg.norm(d_old)
    if norm_d < 1e-12:
        raise ValueError(f"uvw={uvw} 得到的位移向量长度接近 0。")

    normal_comp = float(np.dot(d_old, n_old))
    normal_ratio = abs(normal_comp) / norm_d
    if normal_ratio > dir_tol:
        raise ValueError(
            f"uvw={uvw} 对应位移不在切面内，法向分量比例={normal_ratio:.3e} > dir_tol={dir_tol:.3e}。"
            f"请换一个真正位于切面内的方向。"
        )

    d_old = d_old - np.dot(d_old, n_old) * n_old
    return d_old, m_factor, normal_ratio


def auto_find_auxiliary_inplane_vector(cell_sc0, repeat, period_mode, n_old, d1_old,
                                       dir_tol=1e-6, parallel_tol=1e-4):
    """
    给 path 模式自动找一个辅助面内方向，用来记录辅助位移基信息。
    注意：fault_area_A2 不是用它算，而是用整个超胞切面面积算。
    """
    cand_uvws = []
    vals = [-1, 0, 1]
    for u in vals:
        for v in vals:
            for w in vals:
                if (u, v, w) == (0, 0, 0):
                    continue
                cand_uvws.append((u, v, w))

    d1_norm = np.linalg.norm(d1_old)
    if d1_norm < 1e-12:
        raise ValueError("d1_old 长度接近 0，无法自动找辅助面内向量。")

    best = None
    best_score = None

    for uvw_try in cand_uvws:
        try:
            d2_old, m2, ratio2 = prepare_inplane_periodic_vector(
                cell_sc0, repeat, uvw_try, period_mode, n_old, dir_tol=dir_tol
            )
        except Exception:
            continue

        d2_norm = np.linalg.norm(d2_old)
        if d2_norm < 1e-12:
            continue

        cross_norm = np.linalg.norm(np.cross(d1_old, d2_old))
        sin_theta = cross_norm / (d1_norm * d2_norm)
        if sin_theta < parallel_tol:
            continue

        score = (d2_norm, -sin_theta)
        if best is None or score < best_score:
            best = (uvw_try, d2_old, m2, ratio2)
            best_score = score

    if best is None:
        raise RuntimeError("path 模式下无法自动找到辅助面内方向；请显式提供 --uvw2。")
    return best


def compute_basis_area(d1_old, d2_old, n_old):
    return abs(float(np.dot(np.cross(d1_old, d2_old), n_old)))


def build_grid_fractions(n, include_endpoint=False):
    if n < 1:
        raise ValueError("grid_nx/grid_ny 必须 >= 1")
    if n == 1:
        return np.array([0.0], dtype=float)
    if include_endpoint:
        return np.linspace(0.0, 1.0, n, endpoint=True)
    return np.linspace(0.0, 1.0, n, endpoint=False)


def write_poscar_selective_cart(path, title, cell, symbols_order, positions, flags, atoms_symbols):
    idx_all = []
    counts = []
    for s in symbols_order:
        idx = [i for i, ss in enumerate(atoms_symbols) if ss == s]
        idx_all.extend(idx)
        counts.append(len(idx))

    pos_out = positions[idx_all]
    flags_out = [flags[i] for i in idx_all]

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{title}\n")
        f.write("1.0\n")
        for v in cell:
            f.write(f"{v[0]:18.10f} {v[1]:18.10f} {v[2]:18.10f}\n")
        f.write("  " + "  ".join(symbols_order) + "\n")
        f.write("  " + "  ".join(str(c) for c in counts) + "\n")
        f.write("Selective dynamics\n")
        f.write("Cartesian\n")
        for r, flg in zip(pos_out, flags_out):
            f.write(f"{r[0]:18.10f} {r[1]:18.10f} {r[2]:18.10f}   {flg[0]} {flg[1]} {flg[2]}\n")


def build_flags(natoms, fixed_mask, relax_mode):
    flags = []
    for j in range(natoms):
        if fixed_mask[j]:
            flags.append(["F", "F", "F"])
        else:
            if relax_mode == "normal":
                flags.append(["F", "F", "T"])
            else:
                flags.append(["T", "T", "T"])
    return flags


def min_pair_distance_mic(atoms_obj):
    dmat = atoms_obj.get_all_distances(mic=True)
    np.fill_diagonal(dmat, np.inf)
    return float(np.min(dmat))


def contiguous_z_half_masks(z_values):
    z_sorted = np.sort(np.asarray(z_values, dtype=float))
    if len(z_sorted) % 2 != 0:
        raise ValueError("slab_single_fault requires an even number of atoms for z-half split.")
    half = len(z_sorted) // 2
    cut_z = 0.5 * (z_sorted[half - 1] + z_sorted[half])
    top_mask = np.asarray(z_values, dtype=float) > cut_z
    bottom_mask = ~top_mask
    return top_mask, bottom_mask, float(cut_z)


def find_cut_by_normal_coordinate(z_values, rank=1, mode="distinct", tol=1e-8):
    z = np.asarray(z_values, dtype=float)
    z_min = float(np.min(z))
    z_span = float(np.ptp(z))
    if z_span < 1e-12:
        raise ValueError("slab normal-coordinate span is too small to choose a selected gap.")

    t = np.sort(((z - z_min) / z_span) % 1.0)
    diffs = np.append(np.diff(t), (t[0] + 1.0) - t[-1])
    order = np.argsort(diffs)[::-1]
    all_gaps_sorted_desc = diffs[order]

    distinct_gaps_desc = []
    for g in all_gaps_sorted_desc:
        g = float(g)
        if not distinct_gaps_desc or abs(g - distinct_gaps_desc[-1]) > tol:
            distinct_gaps_desc.append(g)

    if mode == "distinct":
        if rank < 1 or rank > len(distinct_gaps_desc):
            raise ValueError(
                f"cut_rank should be in [1, {len(distinct_gaps_desc)}] for mode=distinct, got {rank}"
            )
        target_gap = distinct_gaps_desc[rank - 1]
        candidate_indices = [int(i) for i in order if abs(float(diffs[i]) - target_gap) <= tol]
    elif mode == "all":
        if rank < 1 or rank > len(order):
            raise ValueError(
                f"cut_rank should be in [1, {len(order)}] for mode=all, got {rank}"
            )
        target_gap = float(diffs[int(order[rank - 1])])
        candidate_indices = [int(order[rank - 1])]
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'all' or 'distinct'.")

    # For a finite slab, equivalent gaps can occur close to a surface. Pick the
    # same gap type whose cut gives the most balanced top/bottom domains.
    best = None
    for idx in candidate_indices:
        if idx < len(t) - 1:
            cut = t[idx] + 0.5 * diffs[idx]
        else:
            cut = t[-1] + 0.5 * diffs[idx]
        cut = float(cut % 1.0)
        n_bottom = int(np.sum(((z - z_min) / z_span) <= cut))
        balance_score = abs(n_bottom - (len(z) - n_bottom))
        center_score = abs(cut - 0.5)
        score = (balance_score, center_score)
        if best is None or score < best[0]:
            best = (score, cut, float(diffs[idx]), idx)

    _, cut_t, selected_gap, selected_idx = best
    cut_z = z_min + cut_t * z_span
    return cut_t, selected_gap, selected_idx, all_gaps_sorted_desc, distinct_gaps_desc, float(cut_z)


def _run_core(args):
    if args.disp_mode == "path" and args.npoints < 1:
        raise ValueError("npoints 必须 >= 1")
    if args.disp_mode == "grid" and args.uvw2 is None:
        raise ValueError("grid 模式下必须提供 uvw2")

    os.makedirs(args.outdir, exist_ok=True)
    warning_path = os.path.join(args.outdir, "close_contact_warnings.txt")
    contact_report_path = os.path.join(args.outdir, "contact_report.json")
    for stale_path in (warning_path, contact_report_path):
        if os.path.exists(stale_path):
            os.unlink(stale_path)
    close_contact_lines = []
    contact_point_reports = []

    atoms0 = read(args.infile)
    cell_prim = atoms0.cell.array.copy()
    use_slab_transform = (
        args.geometry_mode == "slab_single_fault"
        and getattr(args, "slab_repeat", None) is not None
    )

    slab_transform_matrix = None
    slab_normal_row = None
    if use_slab_transform:
        if args.uvw2 is None:
            raise ValueError("slab_repeat 模式必须提供 uvw2，用来定义 slab 第二个面内周期方向。")
        if len(args.slab_repeat) != 2 or any(int(x) < 1 for x in args.slab_repeat):
            raise ValueError(f"slab_repeat 必须是两个正整数，got {args.slab_repeat}")
        n1, n2 = [int(x) for x in args.slab_repeat]
        n3 = int(getattr(args, "slab_normal_repeat", 2))
        if n3 < 1:
            raise ValueError("slab_normal_repeat 必须 >= 1")

        row1 = n1 * np.array(args.uvw, dtype=int)
        row2 = n2 * np.array(args.uvw2, dtype=int)
        if getattr(args, "slab_normal_uvw", None) is not None:
            slab_normal_row = np.array(args.slab_normal_uvw, dtype=int)
            if not np.any(slab_normal_row):
                raise ValueError("slab_normal_uvw 不能是 [0, 0, 0]")
            if int(round(np.linalg.det(np.vstack([row1, row2, slab_normal_row])))) == 0:
                raise ValueError(
                    "slab_normal_uvw 与 uvw/uvw2 共面，无法生成三维 slab 超胞。"
                )
        else:
            slab_normal_row = find_integer_slab_normal_row(cell_prim, tuple(args.hkl), row1, row2)
        row3 = n3 * slab_normal_row
        slab_transform_matrix = np.vstack([row1, row2, row3]).astype(int)
        if int(round(np.linalg.det(slab_transform_matrix))) == 0:
            raise ValueError(
                f"slab transform matrix is singular: {slab_transform_matrix.tolist()}"
            )
        if np.linalg.det(slab_transform_matrix) < 0:
            slab_transform_matrix[2] *= -1
            slab_normal_row = -slab_normal_row
        atoms = make_supercell(atoms0, slab_transform_matrix, wrap=True)
    else:
        atoms = atoms0.repeat(tuple(args.repeat))

    cell_sc0 = atoms.cell.array.copy()
    pos0 = atoms.get_positions().copy()

    symbols_order = unique_symbols_in_order(atoms0.get_chemical_symbols())

    B = build_rotation(cell_prim, tuple(args.hkl), tuple(args.uvw))
    cell_rot_bulk = cell_sc0 @ B.T
    pos_rot_unwrapped = pos0 @ B.T

    if args.geometry_mode == "slab_single_fault":
        # Build a real normal-z slab cell. x/y remain the rotated in-plane
        # directions; z is nonperiodic fault-normal direction plus vacuum.
        # Positions are shifted into a positive orthorhombic box so VASP
        # Cartesian Selective Dynamics F F T is a true normal relaxation.
        n_old_for_slab = get_plane_normal_old(cell_prim, tuple(args.hkl))
        if use_slab_transform:
            d1_primitive_for_slab, _, _ = prepare_lattice_periodic_vector(
                cell_prim,
                tuple(args.uvw),
                args.period,
                int(args.slab_repeat[0]),
                n_old_for_slab,
                dir_tol=args.dir_tol,
            )
            d1_cell_for_slab, _, _ = prepare_lattice_periodic_vector(
                cell_prim,
                tuple(args.uvw),
                "commensurate",
                int(args.slab_repeat[0]),
                n_old_for_slab,
                dir_tol=args.dir_tol,
            )
            uvw2_for_slab = tuple(args.uvw2)
            d2_cell_for_slab, _, _ = prepare_lattice_periodic_vector(
                cell_prim,
                uvw2_for_slab,
                "commensurate",
                int(args.slab_repeat[1]),
                n_old_for_slab,
                dir_tol=args.dir_tol,
            )
        else:
            d1_primitive_for_slab, _, _ = prepare_inplane_periodic_vector(
                cell_sc0, tuple(args.repeat), tuple(args.uvw), args.period, n_old_for_slab, dir_tol=args.dir_tol
            )
            d1_cell_for_slab, _, _ = prepare_inplane_periodic_vector(
                cell_sc0, tuple(args.repeat), tuple(args.uvw), "commensurate", n_old_for_slab, dir_tol=args.dir_tol
            )
            if args.uvw2 is not None:
                uvw2_for_slab = tuple(args.uvw2)
            else:
                uvw2_for_slab, _, _, _ = auto_find_auxiliary_inplane_vector(
                    cell_sc0=cell_sc0,
                    repeat=tuple(args.repeat),
                    period_mode=args.period,
                    n_old=n_old_for_slab,
                    d1_old=d1_primitive_for_slab,
                    dir_tol=args.dir_tol,
                )
            d2_cell_for_slab, _, _ = prepare_inplane_periodic_vector(
                cell_sc0, tuple(args.repeat), uvw2_for_slab, "commensurate", n_old_for_slab, dir_tol=args.dir_tol
            )
        # 将位移向量旋转到新坐标系，构造一般 2D 周期 cell
        # d1 沿 x_hat, d2 在 x-y 面内 (一般不与 d1 正交)
        d1_rot_slab = d1_cell_for_slab @ B.T
        d2_rot_slab = d2_cell_for_slab @ B.T

        span_z = float(np.ptp(pos_rot_unwrapped[:, 2]))
        lz = span_z + float(args.vacuum)

        # 构造 slab cell: a1 = d1_rot, a2 = d2_rot, a3 = lz * z_hat
        cell_rot = np.zeros((3, 3), dtype=float)
        cell_rot[0, :2] = d1_rot_slab[:2]
        cell_rot[1, :2] = d2_rot_slab[:2]
        cell_rot[2, 2] = lz

        # 确保 cell 为右手系 (triple product > 0)，否则 VASP 拒绝运行
        if np.linalg.det(cell_rot) < 0:
            cell_rot[1] *= -1.0

        # 在 rotated 坐标系中，z 非周期（带 vacuum），x/y 周期由 ASE wrap 处理
        pos_work = pos_rot_unwrapped.copy()
        pos_work[:, 2] = (
            pos_rot_unwrapped[:, 2]
            - float(np.min(pos_rot_unwrapped[:, 2]))
            + 0.5 * float(args.vacuum)
        )
    else:
        cell_rot = cell_rot_bulk
        pos_work = pos_rot_unwrapped.copy()

    atoms.set_cell(cell_rot, scale_atoms=False)
    atoms.set_positions(pos_work)
    atoms.wrap()

    pos_rot = atoms.get_positions()
    frac = atoms.get_scaled_positions(wrap=True)
    normal_coord = pos_work[:, 2]
    slab_split_mode = getattr(args, "slab_split_mode", "normal_z_half")

    selected_gap_split_cut_z = None
    if args.geometry_mode == "slab_single_fault" and slab_split_mode == "selected_gap":
        (
            cut_t,
            selected_gap,
            selected_idx,
            all_gaps_sorted_desc,
            distinct_gaps_desc,
            selected_gap_split_cut_z,
        ) = find_cut_by_normal_coordinate(
            normal_coord,
            rank=args.cut_rank,
            mode=args.cut_mode,
            tol=args.gap_tol,
        )
    else:
        cut_t, selected_gap, selected_idx, all_gaps_sorted_desc, distinct_gaps_desc = find_cut_by_miller_phase(
            frac, tuple(args.hkl), rank=args.cut_rank, mode=args.cut_mode, tol=args.gap_tol
        )

    h, k, l = args.hkl
    t_mod = (h * frac[:, 0] + k * frac[:, 1] + l * frac[:, 2]) % 1.0
    t_shift = (t_mod - cut_t) % 1.0
    top_mask_bulk = t_shift > 0.5
    bottom_mask_bulk = ~top_mask_bulk

    if args.geometry_mode == "bulk_pbc_split":
        # In the periodic two-fault geometry, the bottom domain can be split
        # across the cell boundary in Cartesian z. Fix the whole lower domain:
        # top atoms carry the imposed displacement and can relax normally.
        top_mask = top_mask_bulk
        bottom_mask = bottom_mask_bulk
        fixed_mask = bottom_mask.copy()
        fixed_layer_selector = "bottom_domain_all"
        split_cut_z = None
    else:
        # Slab geometry has a genuine bottom surface. The default keeps the
        # historical contiguous half split; selected_gap instead uses the
        # requested cut_rank as the actual internal slip plane.
        if slab_split_mode == "selected_gap":
            split_cut_z = selected_gap_split_cut_z
            top_mask = np.asarray(normal_coord, dtype=float) > split_cut_z
            bottom_mask = ~top_mask
        else:
            top_mask, bottom_mask, split_cut_z = contiguous_z_half_masks(normal_coord)
        fixed_mask = bottom_mask.copy()
        fixed_layer_selector = slab_split_mode

        if not np.any(top_mask) or not np.any(bottom_mask):
            raise ValueError(
                f"slab split produced an empty domain: mode={slab_split_mode}, "
                f"cut_z={split_cut_z:.8f}, top={int(np.sum(top_mask))}, bottom={int(np.sum(bottom_mask))}"
            )
    flags = build_flags(len(atoms), fixed_mask, args.relax_mode)

    n_old = get_plane_normal_old(cell_prim, tuple(args.hkl))

    if use_slab_transform:
        d1_old, m1, ratio1 = prepare_lattice_periodic_vector(
            cell_prim,
            tuple(args.uvw),
            args.period,
            int(args.slab_repeat[0]),
            n_old,
            dir_tol=args.dir_tol,
        )
    else:
        d1_old, m1, ratio1 = prepare_inplane_periodic_vector(
            cell_sc0, tuple(args.repeat), tuple(args.uvw), args.period, n_old, dir_tol=args.dir_tol
        )
    d1_rot = d1_old @ B.T

    if args.n_fault_override is not None:
        n_fault = int(args.n_fault_override)
    else:
        n_fault = 2 if args.geometry_mode == "bulk_pbc_split" else 1

    if args.geometry_mode == "slab_single_fault":
        fault_area_A2 = float(np.linalg.norm(np.cross(cell_rot[0], cell_rot[1])))
        fault_area_source = "slab_a1_cross_a2"
    else:
        # 现在默认用“整个超胞切面面积”作为 fault_area_A2
        fault_area_A2 = compute_fault_area_from_supercell(cell_sc0, cell_prim, tuple(args.hkl))
        fault_area_source = "supercell_cross_section"

    d2_old = None
    d2_rot = None
    m2 = None
    ratio2 = None
    basis_area_A2 = None
    basis_source = None
    uvw2_used = None

    if args.disp_mode == "grid":
        if use_slab_transform:
            d2_old, m2, ratio2 = prepare_lattice_periodic_vector(
                cell_prim,
                tuple(args.uvw2),
                args.period,
                int(args.slab_repeat[1]),
                n_old,
                dir_tol=args.dir_tol,
            )
        else:
            d2_old, m2, ratio2 = prepare_inplane_periodic_vector(
                cell_sc0, tuple(args.repeat), tuple(args.uvw2), args.period, n_old, dir_tol=args.dir_tol
            )
        d2_rot = d2_old @ B.T
        basis_area_A2 = compute_basis_area(d1_old, d2_old, n_old)
        if basis_area_A2 < 1e-10:
            raise ValueError(f"uvw={args.uvw} 与 uvw2={args.uvw2} 在切面内线性相关，无法构成二维 γ-surface 基底。")
        basis_source = "grid:d1xd2"
        uvw2_used = tuple(args.uvw2)
    else:
        if args.uvw2 is not None:
            if use_slab_transform:
                d2_old, m2, ratio2 = prepare_lattice_periodic_vector(
                    cell_prim,
                    tuple(args.uvw2),
                    args.period,
                    int(args.slab_repeat[1]),
                    n_old,
                    dir_tol=args.dir_tol,
                )
            else:
                d2_old, m2, ratio2 = prepare_inplane_periodic_vector(
                    cell_sc0, tuple(args.repeat), tuple(args.uvw2), args.period, n_old, dir_tol=args.dir_tol
                )
            d2_rot = d2_old @ B.T
            basis_area_A2 = compute_basis_area(d1_old, d2_old, n_old)
            if basis_area_A2 < 1e-10:
                raise ValueError(f"path 模式下 uvw={args.uvw} 与 uvw2={args.uvw2} 在切面内线性相关，无法定义辅助基底。")
            basis_source = "path:user_uvw2"
            uvw2_used = tuple(args.uvw2)
        else:
            uvw2_auto, d2_old, m2, ratio2 = auto_find_auxiliary_inplane_vector(
                cell_sc0=cell_sc0,
                repeat=tuple(args.repeat),
                period_mode=args.period,
                n_old=n_old,
                d1_old=d1_old,
                dir_tol=args.dir_tol,
            )
            d2_rot = d2_old @ B.T
            basis_area_A2 = compute_basis_area(d1_old, d2_old, n_old)
            if basis_area_A2 < 1e-10:
                raise RuntimeError("path 模式下自动找到的辅助方向给出的基底面积接近 0。")
            basis_source = "path:auto_aux"
            uvw2_used = tuple(uvw2_auto)

    with open(os.path.join(args.outdir, "meta.txt"), "w", encoding="utf-8") as f:
        f.write(f"# infile={args.infile}\n")
        f.write(f"# repeat={args.repeat}\n")
        if getattr(args, "slab_repeat", None) is not None:
            f.write(f"# slab_repeat={args.slab_repeat}\n")
            f.write(f"# slab_normal_repeat={getattr(args, 'slab_normal_repeat', 2)}\n")
            if getattr(args, "slab_normal_uvw", None) is not None:
                f.write(f"# slab_normal_uvw={args.slab_normal_uvw}\n")
            if slab_normal_row is not None:
                f.write(f"# slab_normal_lattice_row={slab_normal_row.tolist()}\n")
            if slab_transform_matrix is not None:
                f.write(f"# slab_transform_matrix={slab_transform_matrix.tolist()}\n")
        f.write(f"# hkl={args.hkl}\n")
        f.write(f"# uvw={args.uvw}\n")
        if args.uvw2 is not None:
            f.write(f"# uvw2={args.uvw2}\n")
        f.write(f"# disp_mode={args.disp_mode}\n")
        f.write(f"# period={args.period}\n")
        f.write(f"# cut_rank={args.cut_rank}\n")
        f.write(f"# cut_mode={args.cut_mode}\n")
        f.write(f"# gap_tol={args.gap_tol}\n")
        f.write(f"# dir_tol={args.dir_tol}\n")
        f.write(f"# geometry_mode={args.geometry_mode}\n")
        if args.geometry_mode == "slab_single_fault":
            f.write(f"# vacuum_A={args.vacuum:.8f}\n")
            f.write(f"# split_mode={slab_split_mode}\n")
            f.write(f"# split_cut_z_A={split_cut_z:.8f}\n")
        if getattr(args, "calculator_backend", None) is not None:
            f.write(f"# calculator_backend={args.calculator_backend}\n")
        f.write(f"# n_fault={n_fault}\n")
        f.write(f"# fault_area_source={fault_area_source}\n")
        f.write(f"# fault_area_A2={fault_area_A2:.8f}\n")
        f.write(f"# disp_basis_source={basis_source}\n")
        if basis_area_A2 is not None:
            f.write(f"# disp_basis_area_A2={basis_area_A2:.8f}\n")
        f.write(f"# uvw2_used={uvw2_used}\n")
        f.write(f"# cut_t={cut_t:.8f}\n")
        f.write(f"# selected_gap_in_t={selected_gap:.8f}\n")
        f.write(f"# selected_gap_index={selected_idx}\n")
        f.write(f"# top_atoms={int(np.sum(top_mask))}, fixed_atoms={int(np.sum(fixed_mask))}\n")
        f.write(f"# fixed_layer_selector={fixed_layer_selector}\n")
        interface_clearance = float(np.min(normal_coord[top_mask]) - np.max(normal_coord[bottom_mask]))
        f.write(f"# interface_clearance_A={interface_clearance:.8f}\n")
        f.write(
            f"# bottom_normal_coord_range_A=[{float(np.min(normal_coord[bottom_mask])):.8f}, "
            f"{float(np.max(normal_coord[bottom_mask])):.8f}]\n"
        )
        f.write(
            f"# top_normal_coord_range_A=[{float(np.min(normal_coord[top_mask])):.8f}, "
            f"{float(np.max(normal_coord[top_mask])):.8f}]\n"
        )
        if np.any(fixed_mask):
            f.write(
                f"# fixed_normal_coord_range_A=[{float(np.min(normal_coord[fixed_mask])):.8f}, "
                f"{float(np.max(normal_coord[fixed_mask])):.8f}]\n"
            )
        else:
            f.write("# fixed_normal_coord_range_A=[]\n")

        f.write(f"# d1_m_factor={m1}, d1_normal_ratio={ratio1:.3e}\n")
        f.write(f"# d1_period_rot(Ang)=[{d1_rot[0]:.8f}, {d1_rot[1]:.8f}, {d1_rot[2]:.8f}]\n")
        if d2_rot is not None:
            f.write(f"# d2_m_factor={m2}, d2_normal_ratio={ratio2:.3e}\n")
            f.write(f"# d2_period_rot(Ang)=[{d2_rot[0]:.8f}, {d2_rot[1]:.8f}, {d2_rot[2]:.8f}]\n")

        if args.disp_mode == "path":
            f.write(f"# npoints={args.npoints}, ndivisions={max(args.npoints - 1, 0)}\n")
            f.write(f"# path_u_start={args.path_u_start:.8f}, path_u_stop={args.path_u_stop:.8f}\n")
        else:
            f.write(f"# grid_nx={args.grid_nx}, grid_ny={args.grid_ny}, include_endpoint={args.include_endpoint}\n")

        f.write("# top_sorted_gaps_in_t:\n")
        for i, g in enumerate(all_gaps_sorted_desc[:20], start=1):
            f.write(f"#   rank_{i} = {float(g):.8f}\n")

        f.write("# distinct_gaps_desc:\n")
        for i, g in enumerate(distinct_gaps_desc[:20], start=1):
            f.write(f"#   distinct_rank_{i} = {float(g):.8f}\n")

        f.write("# Rotation matrix B (rows x_hat, y_hat, z_hat):\n")
        for row in B:
            f.write(f"#   {row[0]: .10f} {row[1]: .10f} {row[2]: .10f}\n")

    if args.disp_mode == "path":
        denom = (args.npoints - 1) if args.npoints > 1 else 1
        path_table = os.path.join(args.outdir, "path_points.dat")
        with open(path_table, "w", encoding="utf-8") as p:
            p.write("# idx u dx dy dz\n")
            for i in range(args.npoints):
                frac_u = args.path_u_start + (args.path_u_stop - args.path_u_start) * (i / denom)
                disp = frac_u * d1_rot

                pos_i = pos_rot.copy()
                pos_i[top_mask] += disp

                atoms_i = atoms.copy()
                atoms_i.set_positions(pos_i)
                atoms_i.wrap()
                pos_i = atoms_i.get_positions()
                contact = inspect_close_contacts(atoms_i, top_mask=top_mask)
                contact.update({"mode": "path", "directory": f"{i:03d}", "u": frac_u})
                contact_point_reports.append(contact)
                if contact["severity"] != "PASS":
                    worst = contact["pairs"][0]
                    close_contact_lines.append(
                        f"path idx={i:03d} u={frac_u:.8f} severity={contact['severity']} "
                        f"pair={worst['symbols']} distance_A={worst['distance_A']:.4f} "
                        f"radius_ratio={worst['radius_ratio']:.4f} "
                        f"interface_pair={worst['interface_pair']}"
                    )

                sub = os.path.join(args.outdir, f"{i:03d}")
                os.makedirs(sub, exist_ok=True)

                write_poscar_selective_cart(
                    path=os.path.join(sub, "POSCAR"),
                    title=f"GSFE_path_{i:03d}_u={frac_u:.6f}",
                    cell=cell_rot,
                    symbols_order=symbols_order,
                    positions=pos_i,
                    flags=flags,
                    atoms_symbols=atoms_i.get_chemical_symbols(),
                )
                p.write(f"{i:4d} {frac_u:12.8f} {disp[0]:16.8f} {disp[1]:16.8f} {disp[2]:16.8f}\n")

        print(f"[OK] wrote {args.npoints} structures to: {args.outdir}/000..{args.npoints - 1:03d}")
        print(f"     path table: {path_table}")
    else:
        alphas = build_grid_fractions(args.grid_nx, include_endpoint=args.include_endpoint)
        betas = build_grid_fractions(args.grid_ny, include_endpoint=args.include_endpoint)

        grid_table = os.path.join(args.outdir, "grid_points.dat")
        with open(grid_table, "w", encoding="utf-8") as g:
            g.write("# ix iy alpha beta dx dy dz\n")

            count = 0
            for ix, alpha in enumerate(alphas):
                for iy, beta in enumerate(betas):
                    disp = alpha * d1_rot + beta * d2_rot

                    pos_i = pos_rot.copy()
                    pos_i[top_mask] += disp

                    atoms_i = atoms.copy()
                    atoms_i.set_positions(pos_i)
                    atoms_i.wrap()
                    pos_i = atoms_i.get_positions()
                    contact = inspect_close_contacts(atoms_i, top_mask=top_mask)
                    contact.update(
                        {
                            "mode": "grid",
                            "directory": f"{ix:03d}_{iy:03d}",
                            "alpha": float(alpha),
                            "beta": float(beta),
                        }
                    )
                    contact_point_reports.append(contact)
                    if contact["severity"] != "PASS":
                        worst = contact["pairs"][0]
                        close_contact_lines.append(
                            f"grid ix={ix:03d} iy={iy:03d} alpha={alpha:.8f} beta={beta:.8f} "
                            f"severity={contact['severity']} pair={worst['symbols']} "
                            f"distance_A={worst['distance_A']:.4f} "
                            f"radius_ratio={worst['radius_ratio']:.4f} "
                            f"interface_pair={worst['interface_pair']}"
                        )

                    sub = os.path.join(args.outdir, f"{ix:03d}_{iy:03d}")
                    os.makedirs(sub, exist_ok=True)

                    write_poscar_selective_cart(
                        path=os.path.join(sub, "POSCAR"),
                        title=f"GSFE_grid_{ix:03d}_{iy:03d}_a={alpha:.6f}_b={beta:.6f}",
                        cell=cell_rot,
                        symbols_order=symbols_order,
                        positions=pos_i,
                        flags=flags,
                        atoms_symbols=atoms_i.get_chemical_symbols(),
                    )

                    g.write(f"{ix:4d} {iy:4d} {alpha:12.8f} {beta:12.8f} {disp[0]:16.8f} {disp[1]:16.8f} {disp[2]:16.8f}\n")
                    count += 1

        print(f"[OK] wrote {count} structures to: {args.outdir}/")
        print(f"     grid table: {grid_table}")

    print(f"     meta: {args.outdir}/meta.txt")
    print("     POSCAR are Cartesian + Selective dynamics.")
    print("     GSFE INCAR: use ISIF=2, ISYM=0 (and your PBE settings).")
    contact_grade = "PASS"
    if any(item["severity"] == "WARNING" for item in contact_point_reports):
        contact_grade = "WARNING"
    with open(contact_report_path, "w", encoding="utf-8") as report_file:
        json.dump(
            {
                "grade": contact_grade,
                "criterion": "distance / sum(covalent radii)",
                "warning_ratio": 0.75,
                "extreme_ratio": 0.55,
                "distance_only_is_failure": False,
                "n_points": len(contact_point_reports),
                "n_warning_points": sum(
                    item["severity"] == "WARNING" for item in contact_point_reports
                ),
                "n_extreme_points": sum(
                    item["n_extreme_pairs"] > 0 for item in contact_point_reports
                ),
                "points": contact_point_reports,
            },
            report_file,
            ensure_ascii=False,
            indent=2,
        )
        report_file.write("\n")

    if close_contact_lines:
        with open(warning_path, "w", encoding="utf-8") as wf:
            wf.write("# Potential close contacts detected in generated structures\n")
            wf.write(
                "# Rule: distance / sum(covalent radii) < 0.75 is WARNING; "
                "below 0.55 is marked EXTREME but is not a failure by itself\n"
            )
            for line in close_contact_lines:
                wf.write(line + "\n")
        print(f"[{contact_grade}] close contacts detected: {len(close_contact_lines)}")
        print(f"       details: {warning_path}")
    print(f"     contact quality: {contact_grade} ({contact_report_path})")


def run_from_config(cfg: GSFEConfig):
    from .workflow import resolve_effective_repeat

    class Args:
        pass

    args = Args()
    args.infile = cfg.infile
    args.outdir = cfg.outdir
    args.repeat, repeat_warnings = resolve_effective_repeat(cfg)
    for warning in repeat_warnings:
        print(f"[WARN] {warning}")
    args.slab_repeat = getattr(cfg, "slab_repeat", None)
    args.slab_normal_repeat = getattr(cfg, "slab_normal_repeat", 2)
    args.slab_normal_uvw = getattr(cfg, "slab_normal_uvw", None)
    args.hkl = cfg.hkl
    args.uvw = cfg.uvw
    args.uvw2 = cfg.uvw2
    args.disp_mode = cfg.disp_mode
    args.npoints = cfg.npoints
    args.path_u_start = cfg.path_u_start
    args.path_u_stop = cfg.path_u_stop
    args.grid_nx = cfg.grid_nx
    args.grid_ny = cfg.grid_ny
    args.include_endpoint = cfg.include_endpoint
    args.vacuum = cfg.vacuum
    args.relax_mode = cfg.relax_mode
    args.period = cfg.period
    args.cut_rank = cfg.cut_rank
    args.cut_mode = cfg.cut_mode
    args.gap_tol = cfg.gap_tol
    args.dir_tol = cfg.dir_tol
    args.geometry_mode = cfg.geometry_mode
    args.slab_split_mode = getattr(cfg, "slab_split_mode", "normal_z_half")
    args.n_fault_override = cfg.n_fault_override
    args.calculator_backend = getattr(cfg, "calculator_backend", None)

    _run_core(args)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--infile", default="CONTCAR", help="输入结构（默认 bulk 优化后的 CONTCAR）")
    ap.add_argument("--outdir", default="gsfe_110", help="输出目录")
    ap.add_argument("--repeat", nargs=3, type=int, default=[4, 4, 1], help="扩胞倍数 nx ny nz（默认 4 4 1）")
    ap.add_argument("--slab_repeat", nargs=2, type=int, default=None, help="slab_single_fault 下沿 slab 面内 a1/a2 的重复倍数")
    ap.add_argument("--slab_normal_repeat", type=int, default=2, help="slab_single_fault + slab_repeat 下第三个非共面晶格方向重复倍数")
    ap.add_argument("--slab_normal_uvw", nargs=3, type=int, default=None, help="可选：手动指定第三个非共面晶格方向")
    ap.add_argument("--hkl", nargs=3, type=int, default=[1, -1, 0], help="切面 (h k l)，默认 1 -1 0")
    ap.add_argument("--uvw", nargs=3, type=int, default=[1, 1, 0], help="第一方向 [u v w]，默认 1 1 0；path 模式下一维滑移方向")
    ap.add_argument("--uvw2", nargs=3, type=int, default=None, help="grid 模式下第二个面内方向；path 模式下可选，用于辅助位移基")

    ap.add_argument("--disp_mode", choices=["path", "grid"], default="path", help="path: 一维路径；grid: 二维周期网格 γ-surface")
    ap.add_argument("--npoints", type=int, default=17, help="path 模式点数（含 0 和 1）；16 等分应设为 17")
    ap.add_argument("--path_u_start", type=float, default=0.0, help="path 模式起始归一位移，默认 0.0")
    ap.add_argument("--path_u_stop", type=float, default=1.0, help="path 模式终止归一位移，默认 1.0；first stacking 可设 0.3333333333")
    ap.add_argument("--grid_nx", type=int, default=16, help="grid 模式 x 方向网格点数")
    ap.add_argument("--grid_ny", type=int, default=16, help="grid 模式 y 方向网格点数")
    ap.add_argument("--include_endpoint", action="store_true", help="grid 模式是否包含 1.0 端点；默认不包含")

    ap.add_argument("--vacuum", type=float, default=20.0, help="slab_single_fault 模式下法向 vacuum 厚度（Å），默认 20.0")
    ap.add_argument("--relax_mode", choices=["normal", "full"], default="normal", help="normal: F F T；full: T T T")
    ap.add_argument("--period", choices=["commensurate", "primitive"], default="commensurate", help="位移周期：commensurate 或 primitive")
    ap.add_argument("--cut_rank", type=int, default=1, help="选第几大 gap；默认 1 = 最大间隙")
    ap.add_argument("--cut_mode", choices=["all", "distinct"], default="distinct", help="all: 所有 gap 排序；distinct: 不同 gap 大小排序")
    ap.add_argument("--gap_tol", type=float, default=1e-8, help="判断两个 gap 是否相同的容差")
    ap.add_argument("--dir_tol", type=float, default=1e-6, help="判断方向是否在切面内的容差")

    ap.add_argument("--geometry_mode", choices=["bulk_pbc_split", "slab_single_fault"],
                    default="bulk_pbc_split",
                    help="bulk_pbc_split -> n_fault=2；slab_single_fault -> n_fault=1")
    ap.add_argument("--slab_split_mode", choices=["normal_z_half", "selected_gap"],
                    default="normal_z_half",
                    help="slab_single_fault 下如何划分上下半层")
    ap.add_argument("--n_fault_override", type=int, default=None,
                    help="手动覆盖 n_fault；默认按 geometry_mode 自动决定")

    args = ap.parse_args()

    class DummyConfig:
        pass

    cfg = DummyConfig()
    cfg.infile = args.infile
    cfg.outdir = args.outdir
    cfg.repeat = args.repeat
    cfg.slab_repeat = getattr(args, "slab_repeat", None)
    cfg.slab_normal_repeat = getattr(args, "slab_normal_repeat", 2)
    cfg.slab_normal_uvw = getattr(args, "slab_normal_uvw", None)
    cfg.hkl = args.hkl
    cfg.uvw = args.uvw
    cfg.uvw2 = args.uvw2
    cfg.disp_mode = args.disp_mode
    cfg.npoints = args.npoints
    cfg.path_u_start = args.path_u_start
    cfg.path_u_stop = args.path_u_stop
    cfg.grid_nx = args.grid_nx
    cfg.grid_ny = args.grid_ny
    cfg.include_endpoint = args.include_endpoint
    cfg.vacuum = args.vacuum
    cfg.relax_mode = args.relax_mode
    cfg.period = args.period
    cfg.cut_rank = args.cut_rank
    cfg.cut_mode = args.cut_mode
    cfg.gap_tol = args.gap_tol
    cfg.dir_tol = args.dir_tol
    cfg.geometry_mode = args.geometry_mode
    cfg.slab_split_mode = args.slab_split_mode
    cfg.n_fault_override = args.n_fault_override

    run_from_config(cfg)


if __name__ == "__main__":
    main()
