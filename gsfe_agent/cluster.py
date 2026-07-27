from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .config import GSFEConfig
from .workflow import write_generated_config


CLUSTER_RECORD_NAME = "cluster_job.json"


def _run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, capture_output=True, check=check)


def _ssh(host: str, command: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["ssh", host, command], check=check)


def render_lsf_script(
    *,
    job_name: str,
    queue: str,
    cores: int,
    compute_host: str | None,
    remote_run_dir: str,
    remote_app_dir: str,
    env_activate: str,
    env_name: str,
    lsf_profile: str,
    max_gpu_mem_mb: int,
    max_gpu_util: int,
    wait_seconds: int,
    use_gpu: bool = True,
) -> str:
    if cores < 1:
        raise ValueError("cores must be positive")
    host_line = f'#BSUB -m "{compute_host}"\n' if compute_host else ""
    gpu_setup = f"""pick_idle_gpu() {{
    while true; do
        gpu_rows="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)" || {{
            echo "[GPU] nvidia-smi query failed on $(hostname)" >&2
            return 2
        }}
        while IFS=',' read -r idx mem util; do
            idx="$(echo "${{idx}}" | xargs)"
            mem="$(echo "${{mem}}" | xargs)"
            util="$(echo "${{util}}" | xargs)"
            [[ -z "${{idx}}" || -z "${{mem}}" || -z "${{util}}" ]] && continue
            if (( mem <= {max_gpu_mem_mb} && util <= {max_gpu_util} )); then
                exec 9>"/tmp/${{USER}}_gsfe_cuda${{idx}}.lock"
                if flock -n 9; then
                    export CUDA_VISIBLE_DEVICES="${{idx}}"
                    echo "[GPU] selected physical GPU ${{idx}} on $(hostname): used=${{mem}}MiB util=${{util}}%"
                    return 0
                fi
            fi
        done <<< "${{gpu_rows}}"
        echo "[GPU] no idle GPU on $(hostname); waiting {wait_seconds}s without using a busy card"
        echo "${{gpu_rows}}"
        sleep {wait_seconds}
    done
}}

pick_idle_gpu""" if use_gpu else 'echo "[CPU] CPU workflow selected; GPU probing is disabled"'

    return f"""#!/bin/bash
#BSUB -q {queue}
#BSUB -J {job_name}
#BSUB -n {cores}
#BSUB -R "span[ptile={cores}]"
{host_line.rstrip()}
#BSUB -o gsfe_%J.out
#BSUB -e gsfe_%J.err

set -euo pipefail
cd {shlex.quote(remote_run_dir)}

{gpu_setup}
source {shlex.quote(env_activate)} {shlex.quote(env_name)}
export PYTHONPATH={shlex.quote(remote_app_dir)}:${{PYTHONPATH:-}}
export OMP_NUM_THREADS={cores}
export MKL_NUM_THREADS={cores}
export OPENBLAS_NUM_THREADS={cores}

python -m gsfe_agent.cli mace-gsfe-run --config config.cluster.yaml
"""


def submit_cluster_workflow(
    cfg: GSFEConfig,
    *,
    host: str,
    remote_base: str,
    remote_app: str,
    local_app_root: str | Path,
    queue: str,
    env_activate: str,
    lsf_profile: str,
    cores: int = 4,
    compute_host: str | None = None,
    env_name: str = "mace_0310",
    max_gpu_mem_mb: int = 1000,
    max_gpu_util: int = 10,
    wait_seconds: int = 60,
) -> dict:
    for name, value in {
        "remote_base": remote_base,
        "remote_app": remote_app,
        "queue": queue,
        "env_activate": env_activate,
        "lsf_profile": lsf_profile,
    }.items():
        if not value:
            raise ValueError(f"cluster setting {name} must not be empty")

    local_outdir = Path(cfg.outdir).resolve()
    local_outdir.mkdir(parents=True, exist_ok=True)
    local_stage = local_outdir / ".cluster"
    local_stage.mkdir(parents=True, exist_ok=True)

    input_source = Path(cfg.infile).resolve()
    if not input_source.exists():
        raise FileNotFoundError(f"input structure does not exist: {input_source}")

    job_name = cfg.job_name or local_outdir.name
    safe_job_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_name)[:80]
    remote_run = f"{remote_base.rstrip('/')}/{safe_job_name}"
    remote_input = f"{remote_run}/input/{input_source.name}"
    remote_output = f"{remote_run}/output"

    staged_input = local_stage / input_source.name
    shutil.copy2(input_source, staged_input)
    remote_cfg = replace(cfg, infile=remote_input, outdir=remote_output)
    config_path = write_generated_config(remote_cfg, local_stage / "config.cluster.yaml")
    script_path = local_stage / "run.lsf"
    script_path.write_text(
        render_lsf_script(
            job_name=safe_job_name,
            queue=queue,
            cores=cores,
            compute_host=compute_host,
            remote_run_dir=remote_run,
            remote_app_dir=remote_app,
            env_activate=env_activate,
            env_name=env_name,
            lsf_profile=lsf_profile,
            max_gpu_mem_mb=max_gpu_mem_mb,
            max_gpu_util=max_gpu_util,
            wait_seconds=wait_seconds,
            use_gpu=cfg.mace_device.startswith("cuda"),
        ),
        encoding="utf-8",
    )

    local_package = Path(local_app_root).resolve() / "gsfe_agent"
    if not local_package.is_dir():
        raise FileNotFoundError(f"gsfe_agent package not found: {local_package}")

    _ssh(host, f"mkdir -p {shlex.quote(remote_app + '/gsfe_agent')} {shlex.quote(remote_run + '/input')}")
    _run(["rsync", "-az", "--delete", f"{local_package}/", f"{host}:{remote_app}/gsfe_agent/"])
    _run(["rsync", "-az", str(config_path), str(script_path), str(staged_input), f"{host}:{remote_run}/"])
    _ssh(
        host,
        f"mv {shlex.quote(remote_run + '/' + input_source.name)} {shlex.quote(remote_input)}",
    )

    submit_command = (
        f"source {shlex.quote(lsf_profile)} >/dev/null 2>&1; "
        f"cd {shlex.quote(remote_run)}; bsub < run.lsf"
    )
    proc = _ssh(host, submit_command, check=False)
    output = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        raise RuntimeError(f"cluster submission failed: {output}")
    match = re.search(r"Job\s*<(\d+)>", output)
    if not match:
        raise RuntimeError(f"could not parse LSF job id: {output}")

    record = {
        "status": "submitted",
        "submitted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host,
        "job_id": match.group(1),
        "job_name": safe_job_name,
        "queue": queue,
        "cores": cores,
        "compute_host": compute_host,
        "local_outdir": str(local_outdir),
        "remote_run_dir": remote_run,
        "remote_output_dir": remote_output,
        "remote_app_dir": remote_app,
        "lsf_profile": lsf_profile,
        "config": str(config_path),
        "submit_output": output,
    }
    record_path = local_outdir / CLUSTER_RECORD_NAME
    record_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    record["record_path"] = str(record_path)
    return record


def load_cluster_record(path: str | Path) -> dict:
    path = Path(path).resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def cluster_status(record_path: str | Path, *, sync: bool = False) -> dict:
    record = load_cluster_record(record_path)
    host = record["host"]
    job_id = str(record["job_id"])
    lsf_profile = record.get("lsf_profile")
    if not lsf_profile:
        raise ValueError("cluster record does not contain lsf_profile")
    status_command = (
        f"source {shlex.quote(lsf_profile)} >/dev/null 2>&1; "
        f"bjobs -a {shlex.quote(job_id)} 2>&1 || bhist -l {shlex.quote(job_id)} 2>&1"
    )
    proc = _ssh(host, status_command, check=False)
    text = (proc.stdout + "\n" + proc.stderr).strip()
    match = re.search(rf"^{re.escape(job_id)}\s+\S+\s+(\S+)", text, flags=re.MULTILINE)
    history_match = re.search(r"Status\s*<(\w+)>", text)
    scheduler_status = match.group(1) if match else (history_match.group(1) if history_match else "UNKNOWN")

    sync_ok = False
    if sync:
        local_outdir = Path(record["local_outdir"]).resolve()
        local_outdir.mkdir(parents=True, exist_ok=True)
        sync_proc = _run(
            [
                "rsync",
                "-az",
                f"{host}:{record['remote_output_dir']}/",
                f"{local_outdir}/",
            ],
            check=False,
        )
        sync_ok = sync_proc.returncode == 0

    return {
        **record,
        "scheduler_status": scheduler_status,
        "scheduler_output": text,
        "synced": sync_ok,
    }
