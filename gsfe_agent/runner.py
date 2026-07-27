from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from .parser import read_energy


Scheduler = Literal["lsf", "slurm"]
SUBMIT_RECORD_NAME = "job_submit.json"


@dataclass
class SubmitResult:
    path: Path
    ok: bool
    status: str
    msg: str
    job_id: str | None = None


def default_job_script_for_scheduler(scheduler: Scheduler) -> str:
    if scheduler == "lsf":
        return "job.lsf"
    if scheduler == "slurm":
        return "job.slurm"
    raise ValueError(f"不支持的 scheduler: {scheduler}")


def find_job_dirs(root: str | Path, job_script: str) -> list[Path]:
    """
    找到 root 下所有包含 POSCAR 和指定 job 脚本的任务目录。
    """
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"root 不存在: {root}")

    dirs = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and (p / "POSCAR").exists() and (p / job_script).exists():
            dirs.append(p)
    return dirs


def required_inputs(job_script: str) -> tuple[str, ...]:
    return ("POSCAR", "INCAR", "KPOINTS", "POTCAR", job_script)


def find_missing_inputs(job_dir: Path, job_script: str) -> list[str]:
    missing = []
    for name in required_inputs(job_script):
        if not (job_dir / name).exists():
            missing.append(name)
    return missing


def outcar_has_normal_ending(outcar_path: Path) -> bool:
    """
    用较保守的规则判断 OUTCAR 是否像一次正常结束的 VASP 计算。
    目前要求在文件末尾附近看到最终 timing 段。
    """
    if not outcar_path.exists():
        return False

    try:
        with open(outcar_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return False

    tail = "\n".join(lines[-200:])
    return "General timing and accounting informations for this job" in tail


def is_task_complete(job_dir: Path) -> bool:
    outcar_path = job_dir / "OUTCAR"
    if not outcar_has_normal_ending(outcar_path):
        return False

    energy, source = read_energy(job_dir)
    if energy is None:
        return False

    return source == "OUTCAR"


def submit_record_path(job_dir: Path) -> Path:
    return job_dir / SUBMIT_RECORD_NAME


def load_submit_record(job_dir: Path) -> dict | None:
    path = submit_record_path(job_dir)
    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_submit_record(job_dir: Path, record: dict) -> Path:
    path = submit_record_path(job_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def is_submitted_pending(job_dir: Path) -> bool:
    record = load_submit_record(job_dir)
    if not record:
        return False
    if is_task_complete(job_dir):
        return False
    return record.get("status") == "submitted"


def extract_job_id(scheduler: Scheduler, text: str) -> str | None:
    if scheduler == "lsf":
        match = re.search(r"Job\s*<(\d+)>", text)
        return match.group(1) if match else None

    if scheduler == "slurm":
        match = re.search(r"Submitted batch job\s+(\d+)", text)
        return match.group(1) if match else None

    return None


def build_submit_command(scheduler: Scheduler, job_script: str) -> tuple[list[str] | str, bool, str]:
    if scheduler == "lsf":
        cmd = f"bsub < {job_script}"
        return cmd, True, cmd

    if scheduler == "slurm":
        cmd = ["sbatch", job_script]
        return cmd, False, "sbatch " + job_script

    raise ValueError(f"不支持的 scheduler: {scheduler}")


def check_scheduler_available(scheduler: Scheduler) -> None:
    binary = "bsub" if scheduler == "lsf" else "sbatch"
    if shutil.which(binary) is None:
        raise RuntimeError(f"未找到提交命令: {binary}")


def submit_jobs(
    root: str | Path,
    scheduler: Scheduler = "lsf",
    job_script: str | None = None,
    dry_run: bool = False,
    skip_completed: bool = True,
    skip_submitted: bool = True,
) -> list[SubmitResult]:
    job_script = job_script or default_job_script_for_scheduler(scheduler)
    job_dirs = find_job_dirs(root, job_script=job_script)
    if not job_dirs:
        raise RuntimeError(f"在 {root} 下没有找到可提交的 job 目录（需要包含 POSCAR 和 {job_script}）")

    if not dry_run:
        check_scheduler_available(scheduler)

    results: list[SubmitResult] = []
    cmd, use_shell, cmd_text = build_submit_command(scheduler, job_script)

    for d in job_dirs:
        missing = find_missing_inputs(d, job_script)
        if missing:
            results.append(
                SubmitResult(
                    path=d,
                    ok=False,
                    status="missing_inputs",
                    msg="缺少输入文件: " + ", ".join(missing),
                )
            )
            continue

        if skip_completed and is_task_complete(d):
            results.append(
                SubmitResult(
                    path=d,
                    ok=True,
                    status="skipped_completed",
                    msg="已检测到可读能量结果，跳过提交",
                )
            )
            continue

        if skip_submitted and is_submitted_pending(d):
            record = load_submit_record(d) or {}
            job_id = record.get("job_id")
            msg = "发现未完成的提交记录，跳过重复提交"
            if job_id:
                msg += f" (job_id={job_id})"
            results.append(
                SubmitResult(
                    path=d,
                    ok=True,
                    status="skipped_submitted",
                    msg=msg,
                    job_id=job_id,
                )
            )
            continue

        if dry_run:
            results.append(
                SubmitResult(
                    path=d,
                    ok=True,
                    status="dry_run",
                    msg=f"[DRY RUN] {cmd_text}",
                )
            )
            continue

        proc = subprocess.run(
            cmd,
            shell=use_shell,
            cwd=d,
            text=True,
            capture_output=True,
        )

        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        output = stdout or stderr
        success = proc.returncode == 0
        job_id = extract_job_id(scheduler, output)

        record = {
            "submitted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scheduler": scheduler,
            "job_script": job_script,
            "command": cmd_text,
            "status": "submitted" if success else "failed",
            "returncode": proc.returncode,
            "job_id": job_id,
            "stdout": stdout,
            "stderr": stderr,
        }
        write_submit_record(d, record)

        msg = output or "(无输出)"
        status = "submitted" if success else "failed"
        results.append(
            SubmitResult(
                path=d,
                ok=success,
                status=status,
                msg=msg,
                job_id=job_id,
            )
        )

    return results


def submit_lsf_jobs(
    root: str | Path,
    dry_run: bool = False,
    skip_completed: bool = True,
    skip_submitted: bool = True,
) -> list[SubmitResult]:
    return submit_jobs(
        root=root,
        scheduler="lsf",
        job_script="job.lsf",
        dry_run=dry_run,
        skip_completed=skip_completed,
        skip_submitted=skip_submitted,
    )
