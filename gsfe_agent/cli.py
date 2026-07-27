from __future__ import annotations
import argparse
from pathlib import Path
import json
import os

def cmd_inspect(args: argparse.Namespace):
    from ase.io import read
    from .config import load_config

    cfg = load_config(args.config)
    atoms = read(cfg.infile)

    print("====== GSFE 配置检查 ======")
    print(f"job_name         : {cfg.job_name}")
    print(f"infile           : {cfg.infile}")
    print(f"outdir           : {cfg.outdir}")
    print(f"repeat           : {cfg.repeat}")
    print(f"slab_repeat      : {cfg.slab_repeat}")
    print(f"slab_normal_repeat: {cfg.slab_normal_repeat}")
    print(f"slab_normal_uvw  : {cfg.slab_normal_uvw}")
    print(f"hkl              : {cfg.hkl}")
    print(f"uvw              : {cfg.uvw}")
    print(f"uvw2             : {cfg.uvw2}")
    print(f"disp_mode        : {cfg.disp_mode}")
    print(f"npoints          : {cfg.npoints}")
    print(f"grid_nx          : {cfg.grid_nx}")
    print(f"grid_ny          : {cfg.grid_ny}")
    print(f"include_endpoint : {cfg.include_endpoint}")
    print(f"relax_mode       : {cfg.relax_mode}")
    print(f"period           : {cfg.period}")
    print(f"cut_rank         : {cfg.cut_rank}")
    print(f"cut_mode         : {cfg.cut_mode}")
    print(f"geometry_mode    : {cfg.geometry_mode}")
    print(f"slab_split_mode  : {cfg.slab_split_mode}")
    print(f"n_fault_override : {cfg.n_fault_override}")
    print(f"calculator_backend: {cfg.calculator_backend}")
    print(f"mace_model_path  : {cfg.mace_model_path}")
    print(f"mace_device      : {cfg.mace_device}")
    print(f"mace_devices     : {cfg.mace_devices}")
    print(f"mace_num_workers : {cfg.mace_num_workers}")
    print(f"mace_dtype       : {cfg.mace_default_dtype}")
    print(f"mace_result_file : {cfg.mace_result_filename}")
    print(f"mace_relax       : {cfg.mace_relax}")
    print(f"mace_fmax        : {cfg.mace_fmax}")
    print(f"mace_steps       : {cfg.mace_steps}")
    print(f"mace_optimizer   : {cfg.mace_optimizer}")
    print(f"mace_relaxed_file: {cfg.mace_relaxed_filename}")
    print(f"mace_constraints : {cfg.mace_constraint_interpretation}")
    print(f"natoms(input)    : {len(atoms)}")


def cmd_run(args: argparse.Namespace):
    from .config import load_config
    from .generator import run_from_config

    cfg = load_config(args.config)
    run_from_config(cfg)


def cmd_post_grid(args: argparse.Namespace):
    from .postprocess_grid import run_postprocess_grid

    run_postprocess_grid(
        root=args.root,
        eref_dir=args.eref_dir,
        area=args.area,
        n_fault=args.n_fault,
        outfile=args.outfile,
        png=args.png,
    )


def cmd_prepare_vasp(args: argparse.Namespace):
    from importlib.resources import files

    from .writer import prepare_vasp_inputs

    package_templates = files("gsfe_agent").joinpath("templates")
    incar_template = args.incar_template or package_templates.joinpath("INCAR")
    kpoints_template = args.kpoints_template or package_templates.joinpath("KPOINTS")
    job_template = args.job_template or package_templates.joinpath("job.lsf")

    prepared = prepare_vasp_inputs(
        root=args.root,
        potcar_path=args.potcar,
        incar_template=incar_template,
        kpoints_template=kpoints_template,
        job_template=job_template,
        potcar_mode=args.potcar_mode,
        overwrite=not args.no_overwrite,
        check_potcar=not args.no_check_potcar,
    )

    print(f"[OK] 已准备 {len(prepared)} 个 VASP 任务目录")
    if prepared:
        print(f"     first: {prepared[0]}")
        print(f"     last : {prepared[-1]}")
    print(f"     INCAR   : {Path(incar_template).resolve()}")
    print(f"     KPOINTS : {Path(kpoints_template).resolve()}")
    print(f"     job.lsf : {Path(job_template).resolve()}")
    print(f"     POTCAR  : {Path(args.potcar).resolve()}")
    print(f"     mode    : {args.potcar_mode}")


def cmd_eval_mace(args: argparse.Namespace):
    from .config import load_config
    from .mace_eval import evaluate_mace_energies

    cfg = load_config(args.config)
    root = Path(args.root).resolve() if args.root else Path(cfg.outdir).resolve()
    model_path = args.model_path or cfg.mace_model_path
    device = args.device or cfg.mace_device
    devices = None
    if args.devices:
        devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    elif cfg.mace_devices:
        devices = cfg.mace_devices
    num_workers = args.num_workers if args.num_workers is not None else cfg.mace_num_workers
    default_dtype = args.default_dtype or cfg.mace_default_dtype
    output_name = args.output_name or cfg.mace_result_filename
    relax = args.relax if args.relax is not None else cfg.mace_relax
    fmax = args.fmax if args.fmax is not None else cfg.mace_fmax
    steps = args.steps if args.steps is not None else cfg.mace_steps
    optimizer = args.optimizer or cfg.mace_optimizer
    relaxed_filename = args.relaxed_filename or cfg.mace_relaxed_filename
    constraint_interpretation = (
        args.constraint_interpretation or cfg.mace_constraint_interpretation
    )

    if not model_path:
        raise ValueError("缺少 MACE 模型路径。请在配置中设置 mace_model_path，或通过 --model-path 指定。")

    results = evaluate_mace_energies(
        root=root,
        model_path=model_path,
        device=device,
        devices=devices,
        num_workers=num_workers,
        default_dtype=default_dtype,
        output_name=output_name,
        relax=relax,
        fmax=fmax,
        steps=steps,
        optimizer=optimizer,
        relaxed_filename=relaxed_filename,
        constraint_interpretation=constraint_interpretation,
        overwrite=args.overwrite,
    )

    n_ok = sum(1 for r in results if r.ok)
    n_fail = len(results) - n_ok
    n_computed = sum(1 for r in results if r.status in ("computed", "relaxed"))
    n_skipped = sum(1 for r in results if r.status == "skipped_existing")

    print(f"[DONE] 总任务数: {len(results)}")
    print(f"       root       : {root}")
    print(f"       model      : {Path(model_path).resolve()}")
    print(f"       device     : {device}")
    print(f"       devices    : {devices if devices else [device]}")
    print(f"       workers    : {num_workers}")
    print(f"       dtype      : {default_dtype}")
    print(f"       relax      : {relax}")
    print(f"       fmax       : {fmax}")
    print(f"       steps      : {steps}")
    print(f"       optimizer  : {optimizer}")
    print(f"       relaxed    : {relaxed_filename}")
    print(f"       constraints: {constraint_interpretation}")
    print(f"       out file   : {output_name}")
    print(f"       成功       : {n_ok}")
    print(f"       失败       : {n_fail}")
    print(f"       新计算     : {n_computed}")
    print(f"       跳过已有   : {n_skipped}")

    for r in results:
        status = "OK" if r.ok else "FAIL"
        print(f"[{status}] {r.path} ({r.status})")
        if r.msg:
            print(f"       {r.msg}")


def cmd_submit_lsf(args: argparse.Namespace):
    from .runner import submit_lsf_jobs

    results = submit_lsf_jobs(
        root=args.root,
        dry_run=args.dry_run,
        skip_completed=not args.no_skip_completed,
        skip_submitted=not args.no_skip_submitted,
    )

    n_ok = sum(1 for r in results if r.ok)
    n_fail = len(results) - n_ok
    n_submitted = sum(1 for r in results if r.status == "submitted")
    n_skip_completed = sum(1 for r in results if r.status == "skipped_completed")
    n_skip_submitted = sum(1 for r in results if r.status == "skipped_submitted")
    n_dry_run = sum(1 for r in results if r.status == "dry_run")

    print(f"[DONE] 总任务数: {len(results)}")
    print(f"       成功    : {n_ok}")
    print(f"       失败    : {n_fail}")
    print(f"       已提交  : {n_submitted}")
    print(f"       跳过完成: {n_skip_completed}")
    print(f"       跳过在跑: {n_skip_submitted}")
    print(f"       dry-run : {n_dry_run}")

    for r in results:
        status = "OK" if r.ok else "FAIL"
        print(f"[{status}] {r.path} ({r.status})")
        if r.job_id:
            print(f"       job_id: {r.job_id}")
        if r.msg:
            print(f"       {r.msg}")


def cmd_submit(args: argparse.Namespace):
    from .runner import default_job_script_for_scheduler, submit_jobs

    job_script = args.job_script or default_job_script_for_scheduler(args.scheduler)
    results = submit_jobs(
        root=args.root,
        scheduler=args.scheduler,
        job_script=job_script,
        dry_run=args.dry_run,
        skip_completed=not args.no_skip_completed,
        skip_submitted=not args.no_skip_submitted,
    )

    n_ok = sum(1 for r in results if r.ok)
    n_fail = len(results) - n_ok
    n_submitted = sum(1 for r in results if r.status == "submitted")
    n_skip_completed = sum(1 for r in results if r.status == "skipped_completed")
    n_skip_submitted = sum(1 for r in results if r.status == "skipped_submitted")
    n_dry_run = sum(1 for r in results if r.status == "dry_run")

    print(f"[DONE] 总任务数: {len(results)}")
    print(f"       scheduler: {args.scheduler}")
    print(f"       job script: {job_script}")
    print(f"       成功     : {n_ok}")
    print(f"       失败     : {n_fail}")
    print(f"       已提交   : {n_submitted}")
    print(f"       跳过完成 : {n_skip_completed}")
    print(f"       跳过在跑 : {n_skip_submitted}")
    print(f"       dry-run  : {n_dry_run}")

    for r in results:
        status = "OK" if r.ok else "FAIL"
        print(f"[{status}] {r.path} ({r.status})")
        if r.job_id:
            print(f"       job_id: {r.job_id}")
        if r.msg:
            print(f"       {r.msg}")

def cmd_parse(args: argparse.Namespace):
    from .parser import run_parse_results

    run_parse_results(
        root=args.root,
        mode=args.mode,
        eref_dir=args.eref_dir,
        outfile=args.outfile,
        png=args.png,
    )

def cmd_select_dft_points(args: argparse.Namespace):
    from .select_dft_points import run_select_dft_points

    selected = run_select_dft_points(
        surface=args.surface,
        outfile=args.outfile,
        n_points=args.n_points,
        min_distance=args.min_distance,
        structure_root=args.structure_root,
    )
    print(f"[OK] selected {len(selected)} DFT calibration points")
    print(f"[OK] wrote: {Path(args.outfile).resolve()}")
    for p in selected:
        print(
            f"{p.dirname} alpha={p.alpha:.4f} beta={p.beta:.4f} "
            f"gamma={p.gamma_j_m2:.6f} J/m^2 tags={','.join(p.tags)}"
        )

def cmd_mace_gsfe(args: argparse.Namespace):
    from .workflow import build_mace_gsfe_config, run_mace_gsfe_workflow

    try:
        devices = None
        if args.devices:
            devices = [x.strip() for x in args.devices.split(",") if x.strip()]

        sizing = None
        uvw2 = args.uvw2
        slab_repeat = args.slab_repeat
        slab_normal_repeat = args.slab_normal_repeat
        slab_normal_uvw = args.slab_normal_uvw
        if args.auto_size:
            from .sizing import recommend_slab_size

            sizing = recommend_slab_size(
                args.infile,
                args.hkl,
                args.uvw,
                args.uvw2,
                target_inplane_A=args.target_inplane,
                target_slab_A=args.target_slab_thickness,
                max_atoms=args.max_atoms,
            )
            uvw2 = sizing.uvw2
            slab_repeat = sizing.slab_repeat
            slab_normal_repeat = sizing.slab_normal_repeat
            slab_normal_uvw = sizing.slab_normal_uvw
            print(
                "[auto-size] "
                f"uvw2={uvw2}, slab_repeat={slab_repeat}, "
                f"slab_normal_uvw={slab_normal_uvw}, slab_normal_repeat={slab_normal_repeat}, "
                f"estimated_atoms={sizing.estimated_atoms}"
            )

        cfg = build_mace_gsfe_config(
            infile=args.infile,
            outdir=args.outdir,
            hkl=args.hkl,
            uvw=args.uvw,
            uvw2=uvw2,
            repeat=args.repeat,
            slab_repeat=slab_repeat,
            slab_normal_repeat=slab_normal_repeat,
            slab_normal_uvw=slab_normal_uvw,
            disp_mode=args.disp_mode,
            npoints=args.npoints,
            grid_nx=args.grid_nx,
            grid_ny=args.grid_ny,
            include_endpoint=args.include_endpoint,
            vacuum=args.vacuum,
            cut_rank=args.cut_rank,
            cut_mode=args.cut_mode,
            period=args.period,
            relax_mode=args.relax_mode,
            model_path=args.model_path,
            device=args.device,
            devices=devices,
            num_workers=args.num_workers,
            default_dtype=args.default_dtype,
            fmax=args.fmax,
            steps=args.steps,
            optimizer=args.optimizer,
            job_name=args.job_name,
        )
        if sizing is not None:
            outdir = Path(cfg.outdir)
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / "auto_size_report.json").write_text(
                json.dumps(sizing.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if args.cluster_host:
            if args.generate_only:
                raise ValueError("--cluster-host cannot be combined with --generate-only")
            required_cluster_values = {
                "--remote-base or GSFE_REMOTE_BASE": args.remote_base,
                "--remote-app or GSFE_REMOTE_APP": args.remote_app,
                "--queue or GSFE_LSF_QUEUE": args.queue,
                "--env-activate or GSFE_ENV_ACTIVATE": args.env_activate,
                "--lsf-profile or GSFE_LSF_PROFILE": args.lsf_profile,
            }
            missing = [name for name, value in required_cluster_values.items() if not value]
            if missing:
                raise ValueError(
                    "cluster submission is missing: " + ", ".join(missing)
                )
            from .cluster import submit_cluster_workflow

            record = submit_cluster_workflow(
                cfg,
                host=args.cluster_host,
                remote_base=args.remote_base,
                remote_app=args.remote_app,
                local_app_root=Path(__file__).resolve().parent.parent,
                queue=args.queue,
                cores=args.cores,
                compute_host=args.compute_host,
                env_activate=args.env_activate,
                env_name=args.env_name,
                lsf_profile=args.lsf_profile,
                max_gpu_mem_mb=args.max_gpu_mem,
                max_gpu_util=args.max_gpu_util,
                wait_seconds=args.gpu_wait_seconds,
            )
            print(f"[SUBMITTED] LSF job {record['job_id']} ({record['job_name']})")
            print(f"     host   : {record['host']}")
            print(f"     remote : {record['remote_run_dir']}")
            print(f"     record : {record['record_path']}")
            return
        result = run_mace_gsfe_workflow(
            cfg,
            generate_only=args.generate_only,
            overwrite=args.overwrite,
            skip_checks=args.skip_checks,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1)

    print("[OK] MACE-GSFE workflow finished")
    print(f"     outdir : {result['outdir']}")
    print(f"     config : {result['config']}")
    if result["data"]:
        print(f"     data   : {result['data']}")
    if result["figure"]:
        print(f"     figure : {result['figure']}")


def cmd_mace_gsfe_run(args: argparse.Namespace):
    from .config import load_config
    from .workflow import run_mace_gsfe_workflow

    cfg = load_config(args.config)
    result = run_mace_gsfe_workflow(
        cfg,
        generate_only=args.generate_only,
        overwrite=args.overwrite,
        skip_checks=args.skip_checks,
    )
    print("[OK] MACE-GSFE workflow finished")
    for key in ("outdir", "config", "data", "figure", "quality"):
        if result.get(key):
            print(f"     {key:7s}: {result[key]}")


def cmd_quality(args: argparse.Namespace):
    from .quality import inspect_mace_results, write_quality_report

    report = inspect_mace_results(
        args.root,
        mode=args.mode,
        closure_tolerance_j_m2=args.closure_tolerance,
    )
    json_path, markdown_path = write_quality_report(report, args.root)
    print(
        f"[{report['grade']}] status={report['status']}; valid points: "
        f"{report['valid_points']} / {report['expected_points']}"
    )
    print(f"     JSON   : {json_path}")
    print(f"     report : {markdown_path}")
    for error in report["errors"]:
        print(f"[ERROR] {error}")
    for failure in report["physical_failures"]:
        print(f"[FAIL] {failure}")
    for warning in report["warnings"]:
        print(f"[WARN] {warning}")
    if report["grade"] == "FAIL":
        raise SystemExit(1)


def cmd_convergence(args: argparse.Namespace):
    from .convergence import compare_convergence, write_convergence_report

    report = compare_convergence(
        args.roots,
        isf_u=args.isf_u,
        abs_tolerance_j_m2=args.abs_tolerance,
        relative_tolerance=args.relative_tolerance,
    )
    paths = write_convergence_report(report, args.output_dir)
    print(f"[{report['status']}] reference: {report['reference_root']}")
    for case in report["cases"]:
        print(
            f"     {case['label']}: USF={case['usf_j_m2']:.6f}, "
            f"ISF={case['isf_j_m2']:.6f} J/m^2, "
            f"converged={'yes' if case['converged_to_reference'] else 'no'}"
        )
    print(f"     report: {paths['markdown']}")
    if report["status"] == "FAIL":
        raise SystemExit(1)


def cmd_cluster_status(args: argparse.Namespace):
    from .cluster import cluster_status

    result = cluster_status(args.record, sync=args.sync)
    print(f"[STATUS] job {result['job_id']}: {result['scheduler_status']}")
    print(f"     remote : {result['remote_run_dir']}")
    print(f"     local  : {result['local_outdir']}")
    if result["synced"]:
        print("     results synchronized")
    elif args.sync:
        print("     results are not available for synchronization yet")
    if args.verbose:
        print(result["scheduler_output"])

def build_parser():
    parser = argparse.ArgumentParser(description="GSFE agent CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p1 = subparsers.add_parser("inspect", help="检查配置")
    p1.add_argument("--config", required=True)
    p1.set_defaults(func=cmd_inspect)

    p2 = subparsers.add_parser("run", help="运行 GSFE 结构生成")
    p2.add_argument("--config", required=True)
    p2.set_defaults(func=cmd_run)

    p3 = subparsers.add_parser("post-grid", help="后处理二维 gamma surface")
    p3.add_argument("--root", required=True, help="grid 结果根目录")
    p3.add_argument("--eref-dir", default="000_000", help="参考能目录，默认 000_000")
    p3.add_argument("--area", type=float, default=None, help="手动覆盖 fault area")
    p3.add_argument("--n-fault", type=int, default=None, help="手动覆盖 n_fault")
    p3.add_argument("--outfile", default="gamma_surface.dat", help="输出数据文件名")
    p3.add_argument("--png", default="gamma_surface.png", help="输出图片文件名")
    p3.set_defaults(func=cmd_post_grid)

    p4 = subparsers.add_parser("prepare-vasp", help="为结构目录批量写 VASP 输入文件")
    p4.add_argument("--root", required=True, help="GSFE 输出根目录，例如 outputs/bi2se2s_110_path")
    p4.add_argument("--potcar", required=True, help="POTCAR 路径")
    p4.add_argument("--incar-template", default=None, help="INCAR 模板路径，默认 templates/INCAR")
    p4.add_argument("--kpoints-template", default=None, help="KPOINTS 模板路径，默认 templates/KPOINTS")
    p4.add_argument("--job-template", default=None, help="job 模板路径，默认 templates/job.lsf")
    p4.add_argument("--potcar-mode", choices=["symlink", "copy"], default="symlink")
    p4.add_argument("--no-overwrite", action="store_true")
    p4.add_argument("--no-check-potcar", action="store_true", help="跳过 POTCAR 与 POSCAR 的元素一致性校验")
    p4.set_defaults(func=cmd_prepare_vasp)

    p5 = subparsers.add_parser("eval-mace", help="对已生成的 GSFE 结构批量运行 MACE-OMAT 能量评估")
    p5.add_argument("--config", required=True, help="配置文件路径")
    p5.add_argument("--root", default=None, help="结构目录根路径；默认使用配置里的 outdir")
    p5.add_argument("--model-path", default=None, help="MACE-OMAT 模型路径；默认使用配置里的 mace_model_path")
    p5.add_argument("--device", default=None, help="运行设备，如 cpu 或 cuda")
    p5.add_argument("--devices", default=None, help="逗号分隔的设备列表，如 cuda:0,cuda:1")
    p5.add_argument("--num-workers", type=int, default=None, help="并行 worker 数；默认使用配置里的 mace_num_workers")
    p5.add_argument("--default-dtype", default=None, help="MACE 默认 dtype，如 float32")
    p5.add_argument("--output-name", default=None, help="结果文件名，默认 mace_energy.json")
    p5.add_argument("--relax", dest="relax", action="store_true", help="启用约束驰豫")
    p5.add_argument("--no-relax", dest="relax", action="store_false", help="只做单点能，不做驰豫")
    p5.add_argument("--fmax", type=float, default=None, help="驰豫收敛阈值")
    p5.add_argument("--steps", type=int, default=None, help="驰豫最大步数")
    p5.add_argument("--optimizer", choices=["FIRE", "BFGS", "LBFGS"], default=None, help="ASE 优化器")
    p5.add_argument("--relaxed-filename", default=None, help="驰豫后结构文件名")
    p5.add_argument(
        "--constraint-interpretation",
        choices=["poscar", "cartesian", "vasp-direct"],
        default=None,
        help="Selective dynamics 约束解释方式；默认使用配置",
    )
    p5.add_argument("--overwrite", action="store_true", help="覆盖已存在的 MACE 结果文件")
    p5.set_defaults(relax=None)
    p5.set_defaults(func=cmd_eval_mace)

    p6 = subparsers.add_parser("submit-lsf", help="批量提交 LSF 作业")
    p6.add_argument("--root", required=True, help="任务根目录，例如 outputs/bi2se2s_110_path")
    p6.add_argument("--dry-run", action="store_true", help="只打印提交命令，不真正提交")
    p6.add_argument("--no-skip-completed", action="store_true", help="即使已检测到能量结果也继续提交")
    p6.add_argument("--no-skip-submitted", action="store_true", help="即使已有未完成提交记录也继续提交")
    p6.set_defaults(func=cmd_submit_lsf)

    p7 = subparsers.add_parser("submit", help="按指定调度器批量提交作业")
    p7.add_argument("--root", required=True, help="任务根目录，例如 outputs/bi2se2s_110_path")
    p7.add_argument("--scheduler", choices=["lsf", "slurm"], default="lsf", help="调度器类型")
    p7.add_argument("--job-script", default=None, help="作业脚本名；默认按调度器推断")
    p7.add_argument("--dry-run", action="store_true", help="只打印提交命令，不真正提交")
    p7.add_argument("--no-skip-completed", action="store_true", help="即使已检测到能量结果也继续提交")
    p7.add_argument("--no-skip-submitted", action="store_true", help="即使已有未完成提交记录也继续提交")
    p7.set_defaults(func=cmd_submit)

    p8 = subparsers.add_parser("parse", help="解析已完成的结果（支持 VASP / MACE-OMAT）")
    p8.add_argument("--root", required=True, help="结果根目录，例如 outputs/bi2se2s_110_path")
    p8.add_argument("--mode", choices=["auto", "path", "grid"], default="auto")
    p8.add_argument("--eref-dir", default=None, help="参考能目录；path 默认 000，grid 默认 000_000")
    p8.add_argument("--outfile", default=None, help="输出数据文件名")
    p8.add_argument("--png", default=None, help="输出图片文件名")
    p8.set_defaults(func=cmd_parse)

    p9 = subparsers.add_parser("select-dft-points", help="从二维 GSFE 面选择 DFT 标定点")
    p9.add_argument("--surface", required=True, help="post-grid 生成的 gamma_surface*.dat")
    p9.add_argument("--outfile", required=True, help="输出候选点表")
    p9.add_argument("--n-points", type=int, default=10, help="选择点数")
    p9.add_argument("--min-distance", type=float, default=0.13, help="alpha/beta 周期距离下限")
    p9.add_argument("--structure-root", default=None, help="可选：grid 结构根目录，用于写出结构路径")
    p9.set_defaults(func=cmd_select_dft_points)

    p10 = subparsers.add_parser(
        "mace-gsfe",
        help="一键运行 slab selected-interface MACE-GSFE：生成结构、MACE 驰豫、解析并画图",
    )
    p10.add_argument("--infile", required=True, help="输入结构文件，支持 ASE 可读格式")
    p10.add_argument("--outdir", required=True, help="输出目录")
    p10.add_argument("--hkl", nargs=3, type=int, required=True, metavar=("H", "K", "L"), help="滑移面 Miller 指数")
    p10.add_argument("--uvw", nargs=3, type=int, required=True, metavar=("U", "V", "W"), help="一维滑移方向")
    p10.add_argument("--uvw2", nargs=3, type=int, default=None, metavar=("U2", "V2", "W2"), help="二维 grid 的第二个面内方向")
    p10.add_argument("--repeat", nargs=3, type=int, default=[4, 4, 1], metavar=("NX", "NY", "NZ"), help="底层原胞扩胞倍数；保留给旧流程和特殊情况")
    p10.add_argument("--slab-repeat", nargs=2, type=int, default=None, metavar=("N1", "N2"), help="推荐：沿最终 slab 面内 a1/a2 的重复倍数，需要提供 --uvw2")
    p10.add_argument("--slab-normal-repeat", type=int, default=2, help="slab-repeat 模式下第三个非共面晶格方向重复倍数")
    p10.add_argument("--slab-normal-uvw", nargs=3, type=int, default=None, metavar=("UN", "VN", "WN"), help="可选：手动指定第三个非共面晶格方向")
    p10.add_argument("--auto-size", action="store_true", help="根据实际晶格向量自动确定 uvw2、slab-repeat 和法向重复数")
    p10.add_argument("--target-inplane", type=float, default=12.0, help="自动尺寸模式的两个面内目标长度（Å）")
    p10.add_argument("--target-slab-thickness", type=float, default=18.0, help="自动尺寸模式的 slab 法向目标厚度（Å）")
    p10.add_argument("--max-atoms", type=int, default=2500, help="自动尺寸模式允许的估算最大原子数")
    p10.add_argument("--disp-mode", choices=["path", "grid"], default="path", help="path 一维曲线或 grid 二维面")
    p10.add_argument("--npoints", type=int, default=17, help="path 点数")
    p10.add_argument("--grid-nx", type=int, default=16, help="grid x 点数")
    p10.add_argument("--grid-ny", type=int, default=16, help="grid y 点数")
    p10.add_argument("--include-endpoint", action="store_true", help="grid 是否包含 1.0 端点")
    p10.add_argument("--vacuum", type=float, default=20.0, help="slab 法向真空层厚度")
    p10.add_argument("--cut-rank", type=int, default=1, help="滑移界面候选排序，默认选最大无原子间隔")
    p10.add_argument("--cut-mode", choices=["distinct", "all"], default="distinct")
    p10.add_argument("--period", choices=["primitive", "commensurate"], default="primitive")
    p10.add_argument("--relax-mode", choices=["normal", "full"], default="normal")
    p10.add_argument("--model-path", default=None, help="MACE 模型路径；generate-only 时可不填")
    p10.add_argument("--device", default="cpu", help="MACE 设备，如 cpu/cuda/cuda:0")
    p10.add_argument("--devices", default=None, help="逗号分隔设备列表，如 cuda:0,cuda:1")
    p10.add_argument("--num-workers", type=int, default=1)
    p10.add_argument("--default-dtype", default="float32")
    p10.add_argument("--fmax", type=float, default=0.05)
    p10.add_argument("--steps", type=int, default=1000)
    p10.add_argument("--optimizer", choices=["FIRE", "BFGS", "LBFGS"], default="FIRE")
    p10.add_argument("--job-name", default=None)
    p10.add_argument("--generate-only", action="store_true", help="只生成结构和 config，不跑 MACE")
    p10.add_argument("--overwrite", action="store_true", help="覆盖已有 MACE 结果")
    p10.add_argument("--skip-checks", action="store_true", help="跳过输入和生成后 sanity checks")
    p10.add_argument("--cluster-host", default=os.getenv("GSFE_CLUSTER_HOST"), help="可选：同步代码和输入并提交到 LSF 登录节点")
    p10.add_argument("--remote-base", default=os.getenv("GSFE_REMOTE_BASE"), help="集群计算根目录；也可设置 GSFE_REMOTE_BASE")
    p10.add_argument("--remote-app", default=os.getenv("GSFE_REMOTE_APP"), help="集群端 gsfe_agent 代码目录；也可设置 GSFE_REMOTE_APP")
    p10.add_argument("--queue", default=os.getenv("GSFE_LSF_QUEUE"), help="LSF 队列；也可设置 GSFE_LSF_QUEUE")
    p10.add_argument("--cores", type=int, default=4, help="LSF CPU 核数")
    p10.add_argument("--compute-host", default=None, help="可选：指定 LSF 计算节点；仍会在节点内检查 GPU 是否空闲")
    p10.add_argument("--env-activate", default=os.getenv("GSFE_ENV_ACTIVATE"), help="集群端 conda activate 脚本；也可设置 GSFE_ENV_ACTIVATE")
    p10.add_argument("--env-name", default=os.getenv("GSFE_ENV_NAME", "gsfe_agent"))
    p10.add_argument("--lsf-profile", default=os.getenv("GSFE_LSF_PROFILE"), help="集群端 LSF profile；也可设置 GSFE_LSF_PROFILE")
    p10.add_argument("--max-gpu-mem", type=int, default=1000, help="可用 GPU 最大已占显存（MiB）")
    p10.add_argument("--max-gpu-util", type=int, default=10, help="可用 GPU 最大利用率（百分比）")
    p10.add_argument("--gpu-wait-seconds", type=int, default=60)
    p10.set_defaults(func=cmd_mace_gsfe)

    p11 = subparsers.add_parser(
        "mace-gsfe-run",
        help="从已生成配置运行完整 MACE-GSFE，供集群作业和续算使用",
    )
    p11.add_argument("--config", required=True)
    p11.add_argument("--generate-only", action="store_true")
    p11.add_argument("--overwrite", action="store_true")
    p11.add_argument("--skip-checks", action="store_true")
    p11.set_defaults(func=cmd_mace_gsfe_run)

    p12 = subparsers.add_parser("quality", help="严格检查 MACE-GSFE 结果完整性并生成报告")
    p12.add_argument("--root", required=True)
    p12.add_argument("--mode", choices=["auto", "path", "grid"], default="auto")
    p12.add_argument("--closure-tolerance", type=float, default=0.05, help="路径端点闭合警告阈值（J/m^2）")
    p12.set_defaults(func=cmd_quality)

    p13 = subparsers.add_parser("cluster-status", help="查看一键集群作业并可同步结果")
    p13.add_argument("--record", required=True, help="本地 cluster_job.json")
    p13.add_argument("--sync", action="store_true", help="从集群同步当前结果")
    p13.add_argument("--verbose", action="store_true", help="显示完整调度器输出")
    p13.set_defaults(func=cmd_cluster_status)

    p14 = subparsers.add_parser(
        "convergence", help="比较多个一维 GSFE 结果的 USF/ISF 收敛性"
    )
    p14.add_argument(
        "--roots", nargs="+", required=True,
        help="按尺寸从小到大给出至少两个结果目录；最后一个作为参考",
    )
    p14.add_argument("--output-dir", required=True, help="收敛性报告输出目录")
    p14.add_argument("--isf-u", type=float, default=1.0, help="用于提取 ISF 的路径坐标")
    p14.add_argument(
        "--abs-tolerance", type=float, default=0.01,
        help="USF/ISF 绝对收敛阈值（J/m^2）",
    )
    p14.add_argument(
        "--relative-tolerance", type=float, default=0.05,
        help="USF/ISF 相对收敛阈值",
    )
    p14.set_defaults(func=cmd_convergence)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
