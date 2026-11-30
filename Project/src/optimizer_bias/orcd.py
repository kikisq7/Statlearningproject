from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

_SAFE_RELATIVE = re.compile(r"^[A-Za-z0-9._/-]+$")

@dataclass(frozen=True)
class OrcdConfig:
    ssh_host: str
    ssh_user: str
    remote_project: str
    scratch_root: str
    ssh_port: int = 22
    identity_file: str = ""
    partition: str = "mit_normal_gpu"
    gpu_request: str = "h200:1"
    account: str = ""
    cpus_per_task: int = 4
    memory: str = "32G"
    wall_time: str = "06:00:00"
    email: str = ""
    setup_commands: list[str] = field(default_factory=list)

    @property
    def venv_path(self) -> str:
        return f"{self.remote_project.rstrip('/')}/.venv"

    @property
    def target(self) -> str:
        return f"{self.ssh_user}@{self.ssh_host}"


def _linux_abs(path: str, label: str) -> str:
    if not path or path == "REQUIRED":
        raise ValueError(f"{label} must be set in config/orcd.yaml")
    if path.startswith("/Users/") or path.startswith("/System/"):
        raise ValueError(f"{label} must be a Linux path on ORCD, not a macOS path")
    if not path.startswith("/"):
        raise ValueError(f"{label} must be an absolute Linux path")
    return path.rstrip("/")


def load_orcd_config(path: str | Path) -> OrcdConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    user = str(raw.get("ssh_user", "")).strip()
    if not user or user == "REQUIRED":
        raise ValueError("ssh_user must be your MIT ORCD Kerberos name")
    return OrcdConfig(
        ssh_host=str(raw.get("ssh_host", "orcd-login.mit.edu")),
        ssh_user=user,
        ssh_port=int(raw.get("ssh_port", 22)),
        identity_file=str(raw.get("identity_file", "") or ""),
        remote_project=_linux_abs(str(raw.get("remote_project", "")), "remote_project"),
        scratch_root=_linux_abs(str(raw.get("scratch_root", "")), "scratch_root"),
        partition=str(raw.get("partition", "mit_normal_gpu") or ""),
        gpu_request=str(raw.get("gpu_request", "h200:1")),
        account=str(raw.get("account", "") or ""),
        cpus_per_task=int(raw.get("cpus_per_task", 4)),
        memory=str(raw.get("memory", "32G")),
        wall_time=str(raw.get("wall_time", "06:00:00")),
        email=str(raw.get("email", "") or ""),
        setup_commands=list(raw.get("setup_commands") or []),
    )


def default_orcd_config_path(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    local = root / "config" / "orcd.yaml"
    if local.exists():
        return local
    example = root / "config" / "orcd.example.yaml"
    if example.exists():
        return example
    raise FileNotFoundError("missing config/orcd.yaml; copy config/orcd.example.yaml")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ssh_control_path(config: OrcdConfig) -> str:
    token = f"{config.ssh_user}@{config.ssh_host}:{config.ssh_port}"
    safe = re.sub(r"[^A-Za-z0-9._@:-]", "_", token)
    return str(Path.home() / ".ssh" / f"orcd-{safe}")


def running_on_orcd() -> bool:
    host = os.uname().nodename
    return Path("/orcd").exists() or host.startswith("login")


def resolve_identity(config: OrcdConfig) -> str:
    if config.identity_file and Path(config.identity_file).is_file():
        return config.identity_file
    for name in ("id_ed25519", "id_rsa", "id_ecdsa"):
        path = Path.home() / ".ssh" / name
        if path.is_file():
            return str(path)
    return ""


def ssh_master_running(config: OrcdConfig) -> bool:
    completed = subprocess.run(
        [
            "ssh",
            "-p",
            str(config.ssh_port),
            "-O",
            "check",
            "-o",
            f"ControlPath={ssh_control_path(config)}",
            config.target,
        ],
        capture_output=True,
        check=False,
    )
    return completed.returncode == 0


def ssh_options(config: OrcdConfig, *, batch: bool | None = None) -> list[str]:
    if batch is None:
        batch = ssh_master_running(config) or not sys.stdin.isatty()
    (Path.home() / ".ssh").mkdir(parents=True, exist_ok=True)
    command = [
        "ssh",
        "-p",
        str(config.ssh_port),
        "-o",
        "ControlMaster=auto",
        "-o",
        f"ControlPath={ssh_control_path(config)}",
        "-o",
        "ControlPersist=8h",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=12",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if ssh_master_running(config):
        if batch:
            command.extend(["-o", "BatchMode=yes"])
        return command
    identity = resolve_identity(config)
    if identity:
        command.extend(["-i", identity, "-o", "IdentitiesOnly=yes"])
    command.extend(
        [
            "-o",
            "PreferredAuthentications=publickey,keyboard-interactive",
            "-o",
            "GSSAPIAuthentication=yes",
            "-o",
            "GSSAPIDelegateCredentials=yes",
        ]
    )
    if batch:
        command.extend(["-o", "BatchMode=yes"])
    return command


def ssh_base(config: OrcdConfig, *, batch: bool | None = None) -> list[str]:
    return ssh_options(config, batch=batch) + [config.target]


def rsync_ssh(config: OrcdConfig, *, batch: bool | None = None) -> str:
    return " ".join(shlex.quote(value) for value in ssh_options(config, batch=batch))


def probe_ssh(config: OrcdConfig) -> None:
    if running_on_orcd():
        print("Already on ORCD; SSH ControlMaster is not needed here.")
        return
    if ssh_master_running(config):
        completed = subprocess.run(ssh_base(config, batch=True) + ["true"], check=False)
        if completed.returncode == 0:
            print(f"Reusing SSH ControlMaster for {config.target}")
            return
    if not sys.stdin.isatty():
        raise RuntimeError(
            "ORCD SSH needs an interactive Duo login first. In a terminal run:\n"
            "  ./scripts/orcd_ssh_check.sh"
        )
    completed = subprocess.run(ssh_base(config, batch=False) + ["true"], check=False)
    if completed.returncode == 0:
        print(f"Opened SSH ControlMaster for {config.target}")
        return
    raise RuntimeError(
        f"SSH to {config.target} failed. Approve Duo in a terminal with "
        "./scripts/orcd_ssh_check.sh"
    )


def _run(command: list[str]) -> str:
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode:
        detail = "\n".join(
            part.strip() for part in (completed.stderr, completed.stdout) if part
        ).strip()
        raise RuntimeError(
            f"command failed ({completed.returncode}): {shlex.join(command)}\n{detail}"
        )
    return completed.stdout


def remote_shell(config: OrcdConfig, script: str, *, batch: bool | None = None) -> str:
    # OpenSSH joins extra argv with spaces and runs `$SHELL -c ...`.
    # Pass one script string so paths with spaces stay quoted.
    return _run(ssh_base(config, batch=batch) + [script])


def rsync_project(config: OrcdConfig, local_root: Path) -> None:
    """Copy this Project directory to ORCD. Does not create the venv or submit."""

    if running_on_orcd():
        print(f"Already on ORCD at {local_root}")
        print("orcd_rsync.sh copies from the laptop. Next: ./scripts/orcd_bootstrap.sh")
        return
    print(f"Rsync {local_root} -> {config.target}:{config.remote_project}/")
    remote_shell(
        config,
        f"mkdir -p {shlex.quote(config.remote_project)} "
        f"{shlex.quote(config.scratch_root)} "
        f"{shlex.quote(config.scratch_root + '/logs')} "
        f"{shlex.quote(config.scratch_root + '/outputs')}",
    )
    excludes = [
        "--exclude",
        "outputs/",
        "--exclude",
        ".venv/",
        "--exclude",
        ".pytest_cache/",
        "--exclude",
        "__pycache__/",
        "--exclude",
        "*.egg-info/",
        "--exclude",
        ".DS_Store",
        "--exclude",
        "logs/",
    ]
    command = [
        "rsync",
        "-az",
        "-e",
        rsync_ssh(config),
        *excludes,
        "--",
        str(local_root) + "/",
        f"{config.target}:{config.remote_project}/",
    ]
    stats = _run(command)
    if stats.strip():
        print(stats.strip())
    listing = remote_shell(
        config,
        f"ls -ld {shlex.quote(config.remote_project)} && "
        f"ls {shlex.quote(config.remote_project)}",
    )
    print(listing.rstrip())
    print("Remote code is in place. Next: ./scripts/orcd_setup.sh")


def bootstrap_script(project: str, venv: str) -> str:
    return (
        f"cd {shlex.quote(project)} && "
        f"bash scripts/orcd_venv.sh {shlex.quote(venv)}"
    )


def bootstrap_venv(config: OrcdConfig | None = None) -> None:
    """Create Project/.venv on this machine. Intended for the ORCD login node."""

    root = project_root()
    venv = str((root / ".venv").resolve())
    if config is not None and running_on_orcd():
        venv = config.venv_path
    print(subprocess.check_output(["bash", "-lc", bootstrap_script(str(root), venv)], text=True))
    print(f"Venv: {venv}")


def remote_setup(config: OrcdConfig) -> None:
    """Create Project/.venv on the login node. CUDA modules load in the job."""

    if running_on_orcd():
        bootstrap_venv(config)
        return
    print(remote_shell(config, bootstrap_script(config.remote_project, config.venv_path)))
    print(f"Remote venv: {config.venv_path}")


def _sbatch_prefix(config: OrcdConfig, job_name: str, log_path: str) -> list[str]:
    command = [
        "sbatch",
        "--parsable",
        "--job-name",
        job_name,
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={config.cpus_per_task}",
        f"--mem={config.memory}",
        f"--time={config.wall_time}",
        "-G",
        config.gpu_request,
        "--output",
        log_path,
    ]
    if config.partition:
        command.extend(["--partition", config.partition])
    if config.account:
        command.extend(["--account", config.account])
    if config.email:
        command.extend(["--mail-user", config.email, "--mail-type", "END,FAIL"])
    return command


def submit_job(
    config: OrcdConfig,
    *,
    mode: str,
    experiment_config: str,
    output_name: str,
    tune_steps: int = 300,
) -> dict[str, Any]:
    if mode not in {"tune", "run", "pipeline"}:
        raise ValueError("mode must be tune, run, or pipeline")
    if not _SAFE_RELATIVE.fullmatch(experiment_config):
        raise ValueError("experiment config must be a relative path under Project/")
    if not _SAFE_RELATIVE.fullmatch(output_name):
        raise ValueError("output_name must be a simple relative name")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    remote_output = f"{config.scratch_root}/outputs/{output_name}"
    remote_log = f"{config.scratch_root}/logs/{mode}-{stamp}-%j.out"
    job_script = f"{config.remote_project}/scripts/orcd_job.sbatch"
    sbatch = _sbatch_prefix(config, f"optimizer-bias-{mode}", remote_log)
    sbatch.extend(
        [
            "--chdir",
            config.remote_project,
            job_script,
            mode,
            experiment_config,
            remote_output,
            str(tune_steps),
            config.remote_project,
        ]
    )
    quoted = " ".join(shlex.quote(part) for part in sbatch)
    if running_on_orcd():
        job_id = _run(sbatch).strip().split(";")[0]
    else:
        job_id = remote_shell(config, quoted).strip().split(";")[0]
    record = {
        "job_id": job_id,
        "mode": mode,
        "experiment_config": experiment_config,
        "remote_output": remote_output,
        "remote_log_template": remote_log,
        "submitted_at": stamp,
        "gpu_request": config.gpu_request,
        "partition": config.partition,
    }
    log_dir = project_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "orcd-jobs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    (log_dir / "latest_orcd_job.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return record


def job_status(config: OrcdConfig, job_id: str) -> str:
    query = f"squeue -j {shlex.quote(job_id)} -h -o '%i %T %M %R' || true"
    if running_on_orcd():
        return _run(["bash", "-lc", query]).strip()
    return remote_shell(config, query).strip()


def resolved_remote_log(record: dict[str, Any]) -> str:
    template = str(record.get("remote_log_template") or "")
    job_id = str(record.get("job_id") or "")
    return template.replace("%j", job_id)


def tail_remote_log(config: OrcdConfig, log_path: str, lines: int = 30) -> str:
    command = (
        f"test -f {shlex.quote(log_path)} && "
        f"tail -n {lines} {shlex.quote(log_path)} || "
        "echo '(log file not created yet)'"
    )
    if running_on_orcd():
        return _run(["bash", "-lc", command]).strip()
    return remote_shell(config, command, batch=True).strip()


def job_sacct_line(config: OrcdConfig, job_id: str) -> str:
    command = (
        f"sacct -j {shlex.quote(job_id)} "
        "--format=JobID,State,ExitCode,Elapsed -n -P 2>/dev/null | head -1 || true"
    )
    if running_on_orcd():
        return _run(["bash", "-lc", command]).strip()
    return remote_shell(config, command, batch=True).strip()


def watch_job(
    config: OrcdConfig,
    *,
    job_id: str | None,
    interval: float,
    log_lines: int,
    once: bool,
) -> None:
    import time
    from datetime import datetime, timezone

    if running_on_orcd():
        raise SystemExit(
            "orcd watch is for the laptop. On the login node use: "
            "squeue -j JOBID and tail -f LOG"
        )

    probe_ssh(config)
    record = latest_job_record() or {}
    if job_id is None:
        job_id = str(record.get("job_id") or "")
    if not job_id:
        raise SystemExit("no job id; submit first or pass --job-id")
    record = {**record, "job_id": job_id}

    log_path = resolved_remote_log(record)
    remote_output = str(record.get("remote_output") or "")

    print(f"Watching ORCD job {job_id}  (every {interval:g}s, Ctrl+C to stop)")
    if log_path:
        print(f"Slurm log: {log_path}")
    if remote_output:
        print(f"Scratch output: {remote_output}")
    print("---")

    try:
        while True:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            queue = job_status(config, job_id)
            print(f"[{stamp}]")
            if queue.strip():
                print(f"squeue: {queue}")
            else:
                print(f"squeue: {job_id} not in queue (finished, failed, or pending)")
            if log_path:
                print("--- log tail ---")
                print(tail_remote_log(config, log_path, log_lines))
            if not queue.strip():
                sacct = job_sacct_line(config, job_id)
                if sacct:
                    print(f"--- sacct ---\n{sacct}")
                print("Download when ready:")
                print("  ./scripts/orcd_download.sh")
                break
            print("---")
            if once:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStopped watching (the job keeps running on ORCD).")


def download_results(config: OrcdConfig, remote_output: str, local_output: Path) -> None:
    local_output.mkdir(parents=True, exist_ok=True)
    command = [
        "rsync",
        "-az",
        "-e",
        rsync_ssh(config),
        "--",
        f"{config.target}:{remote_output.rstrip('/')}/",
        str(local_output) + "/",
    ]
    _run(command)


def _sacct_state(config: OrcdConfig, job_id: str) -> tuple[str, str]:
    """Return (state, exit_code) from sacct, or ('', '') if unknown."""

    line = job_sacct_line(config, job_id)
    if not line.strip():
        return "", ""
    parts = line.strip().split("|")
    if len(parts) < 3:
        return line.strip(), ""
    return parts[1], parts[2]


def wait_for_job(
    config: OrcdConfig,
    job_id: str,
    *,
    interval: float = 30.0,
    log_lines: int = 15,
) -> str:
    """Block until the job leaves the queue; return sacct State (e.g. COMPLETED)."""

    import time
    from datetime import datetime, timezone

    terminal = {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "OUT_OF_MEMORY",
        "NODE_FAIL",
    }
    print(f"Waiting for ORCD job {job_id} (poll every {interval:g}s)")
    while True:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        queue = job_status(config, job_id)
        state, exit_code = _sacct_state(config, job_id)
        print(f"[{stamp}] squeue: {queue.strip() or '(empty)'}  sacct: {state or '?'} {exit_code}")
        if state in terminal:
            if state != "COMPLETED" or exit_code not in {"", "0:0"}:
                raise RuntimeError(
                    f"ORCD job {job_id} ended with state={state!r} exit={exit_code!r}"
                )
            return state
        if not queue.strip() and state in terminal:
            break
        if log_lines:
            record = {"job_id": job_id, "remote_log_template": ""}
            jobs_path = project_root() / "logs" / "orcd-jobs.jsonl"
            if jobs_path.exists():
                for line in jobs_path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if str(row.get("job_id")) == job_id:
                        record = row
                        break
            log_path = resolved_remote_log(record)
            if log_path:
                print(tail_remote_log(config, log_path, log_lines))
        time.sleep(interval)


def ensure_remote_run(
    config: OrcdConfig,
    *,
    job_id: str | None,
    remote_output: str | None,
    local_output: Path,
    wait: bool = True,
) -> Path:
    """Wait for Slurm (optional), download scratch output, validate research artifacts."""

    from .validate_output import verify_research_output

    if running_on_orcd():
        raise SystemExit("ensure_remote_run is for the laptop")
    probe_ssh(config)
    record = latest_job_record() or {}
    job_id = job_id or str(record.get("job_id") or "")
    if not job_id:
        raise SystemExit("no job id; pass --job-id or submit first")
    remote_output = remote_output or str(record.get("remote_output") or "")
    if not remote_output:
        raise SystemExit("no remote output path")

    if wait:
        wait_for_job(config, job_id)
    download_results(config, remote_output, local_output)
    errors = verify_research_output(local_output)
    if errors:
        raise RuntimeError(
            "downloaded run failed validation:\n  - " + "\n  - ".join(errors)
        )
    print(f"Research run verified at {local_output}")
    return local_output.resolve()


def latest_job_record(root: Path | None = None) -> dict[str, Any] | None:
    path = (root or project_root()) / "logs" / "latest_orcd_job.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_local_verification(*, smoke: bool = False) -> None:
    root = project_root()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", str(root / "tests")],
        cwd=str(root),
        env=env,
        check=False,
    )
    if tests.returncode:
        raise RuntimeError("local public tests failed; not submitting to ORCD")
    if smoke:
        smoke_out = root / "outputs" / "smoke"
        smoke_run = subprocess.run(
            [
                sys.executable,
                "-m",
                "optimizer_bias.cli",
                "run",
                "--config",
                str(root / "configs" / "smoke.yaml"),
                "--output",
                str(smoke_out),
            ],
            cwd=str(root),
            env=env,
            check=False,
        )
        if smoke_run.returncode:
            raise RuntimeError("local smoke experiment failed; not submitting to ORCD")
