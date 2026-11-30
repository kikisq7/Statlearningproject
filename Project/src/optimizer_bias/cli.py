from __future__ import annotations

import argparse
from pathlib import Path


def _add_orcd_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--orcd", type=Path, help="path to config/orcd.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimizer-controlled implicit-bias experiments"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run training, swaps, and analysis")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--output", type=Path)

    analyze = subparsers.add_parser(
        "analyze", help="regenerate summaries and figures"
    )
    analyze.add_argument("--config", required=True, type=Path)
    analyze.add_argument("--output", required=True, type=Path)

    tune = subparsers.add_parser(
        "tune", help="select learning rates with a shared validation protocol"
    )
    tune.add_argument("--config", required=True, type=Path)
    tune.add_argument("--output", required=True, type=Path)
    tune.add_argument("--steps", type=int, default=300)
    tune.add_argument(
        "--factors",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
    )

    verify = subparsers.add_parser(
        "verify", help="local public tests; optional smoke run"
    )
    verify.add_argument(
        "--smoke",
        action="store_true",
        help="also run configs/smoke.yaml on this machine",
    )

    verify_output = subparsers.add_parser(
        "verify-output",
        help="check that a finished run has all research artifacts",
    )
    verify_output.add_argument(
        "output",
        type=Path,
        help="directory containing manifest.json and analysis outputs",
    )

    verify_study = subparsers.add_parser(
        "verify-study",
        help="check ReLU + linear ORCD output directories for a complete study",
    )
    verify_study.add_argument(
        "--relu",
        type=Path,
        default=Path("outputs/orcd-full-a100"),
    )
    verify_study.add_argument(
        "--linear",
        type=Path,
        default=Path("outputs/orcd-linear-a100"),
    )

    orcd = subparsers.add_parser("orcd", help="optional MIT ORCD GPU backend")
    orcd_sub = orcd.add_subparsers(dest="orcd_command", required=True)

    ssh_check = orcd_sub.add_parser("ssh-check", help="open Duo SSH ControlMaster")
    _add_orcd_config(ssh_check)

    rsync = orcd_sub.add_parser(
        "rsync", help="copy Project/ to ORCD before setup or submit"
    )
    _add_orcd_config(rsync)

    setup = orcd_sub.add_parser("setup", help="create the ORCD .venv; rsync if needed")
    _add_orcd_config(setup)

    submit = orcd_sub.add_parser("submit", help="verify locally, then sbatch on ORCD")
    _add_orcd_config(submit)
    submit.add_argument("--config", default="configs/default.yaml")
    submit.add_argument("--output-name", default="orcd-full")
    submit.add_argument(
        "--mode",
        choices=["tune", "run", "pipeline"],
        default="pipeline",
    )
    submit.add_argument("--tune-steps", type=int, default=300)
    submit.add_argument(
        "--skip-verify",
        action="store_true",
        help="do not rerun local tests (not recommended)",
    )
    submit.add_argument("--smoke", action="store_true")

    status = orcd_sub.add_parser("status", help="query the latest Slurm job")
    _add_orcd_config(status)
    status.add_argument("--job-id")

    download = orcd_sub.add_parser("download", help="rsync scratch outputs back")
    _add_orcd_config(download)
    download.add_argument("--remote-output")
    download.add_argument("--local-output", type=Path)

    pending = orcd_sub.add_parser("pending", help="show the latest submitted job")
    _add_orcd_config(pending)

    watch = orcd_sub.add_parser(
        "watch", help="poll squeue and tail the Slurm log until the job finishes"
    )
    _add_orcd_config(watch)
    watch.add_argument("--job-id")
    watch.add_argument(
        "--interval",
        type=float,
        default=30.0,
        help="seconds between polls (default 30)",
    )
    watch.add_argument(
        "--log-lines",
        type=int,
        default=25,
        help="lines of remote log to print each poll",
    )
    watch.add_argument(
        "--once",
        action="store_true",
        help="single status + log snapshot, then exit",
    )

    ensure = orcd_sub.add_parser(
        "ensure",
        help="wait for job, download scratch output, verify research artifacts",
    )
    _add_orcd_config(ensure)
    ensure.add_argument("--job-id")
    ensure.add_argument("--remote-output")
    ensure.add_argument("--local-output", type=Path)
    ensure.add_argument(
        "--no-wait",
        action="store_true",
        help="download immediately (job must already be COMPLETED)",
    )
    return parser


def _run_orcd(arguments: argparse.Namespace) -> None:
    from .orcd import (
        bootstrap_venv,
        default_orcd_config_path,
        download_results,
        ensure_remote_run,
        job_status,
        latest_job_record,
        load_orcd_config,
        probe_ssh,
        project_root,
        remote_setup,
        rsync_project,
        running_on_orcd,
        submit_job,
        watch_job,
    )

    path = arguments.orcd or default_orcd_config_path()
    config = load_orcd_config(path)

    if arguments.orcd_command == "ssh-check":
        probe_ssh(config)
        return
    if arguments.orcd_command == "rsync":
        if running_on_orcd():
            print(f"Already on ORCD at {project_root()}")
            print("Run this from the laptop. On the cluster, next is:")
            print("  ./scripts/orcd_bootstrap.sh")
            return
        probe_ssh(config)
        rsync_project(config, project_root())
        return
    if arguments.orcd_command == "setup":
        if running_on_orcd():
            bootstrap_venv(config)
            return
        probe_ssh(config)
        rsync_project(config, project_root())
        remote_setup(config)
        return
    if arguments.orcd_command == "submit":
        if not arguments.skip_verify and not running_on_orcd():
            from .orcd import run_local_verification

            run_local_verification(smoke=arguments.smoke)
        if not running_on_orcd():
            probe_ssh(config)
            rsync_project(config, project_root())
            remote_setup(config)
        else:
            bootstrap_venv(config)
        record = submit_job(
            config,
            mode=arguments.mode,
            experiment_config=arguments.config,
            output_name=arguments.output_name,
            tune_steps=arguments.tune_steps,
        )
        from .orcd import resolved_remote_log

        print(f"Submitted ORCD job {record['job_id']}")
        print(f"Remote output: {record['remote_output']}")
        print(f"Slurm log: {resolved_remote_log(record)}")
        print("Monitor: ./scripts/orcd_watch.sh")
        return
    if arguments.orcd_command == "status":
        if not running_on_orcd():
            probe_ssh(config)
        record = latest_job_record()
        job_id = arguments.job_id or (record or {}).get("job_id")
        if not job_id:
            raise SystemExit("no job id; submit first")
        print(job_status(config, str(job_id)) or f"{job_id} not in squeue")
        return
    if arguments.orcd_command == "pending":
        record = latest_job_record()
        if record is None:
            print("No submitted ORCD job.")
            return
        print(f"{record['job_id']} {record['mode']} {record['remote_output']}")
        return
    if arguments.orcd_command == "watch":
        watch_job(
            config,
            job_id=arguments.job_id,
            interval=arguments.interval,
            log_lines=arguments.log_lines,
            once=arguments.once,
        )
        return
    if arguments.orcd_command == "ensure":
        record = latest_job_record() or {}
        remote = arguments.remote_output or record.get("remote_output")
        local = arguments.local_output or (
            project_root() / "outputs" / Path(str(remote)).name
        )
        ensure_remote_run(
            config,
            job_id=arguments.job_id,
            remote_output=str(remote) if remote else None,
            local_output=Path(local),
            wait=not arguments.no_wait,
        )
        return
    if running_on_orcd():
        raise SystemExit("download from the laptop with ./scripts/orcd_download.sh")
    probe_ssh(config)
    record = latest_job_record()
    remote = arguments.remote_output or (record or {}).get("remote_output")
    if not remote:
        raise SystemExit("no remote output path; submit first")
    local = arguments.local_output or (
        project_root() / "outputs" / Path(str(remote)).name
    )
    download_results(config, str(remote), Path(local))
    print(f"Downloaded to {local}")


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.command == "verify-output":
        from .validate_output import verify_research_output

        errors = verify_research_output(arguments.output.resolve())
        if errors:
            for message in errors:
                print(f"FAIL: {message}")
            raise SystemExit(1)
        print(f"OK: {arguments.output.resolve()} matches the full research protocol")
        return
    if arguments.command == "verify-study":
        from .orcd import project_root
        from .validate_output import verify_research_output

        root = project_root()
        relu = (root / arguments.relu).resolve()
        linear = (root / arguments.linear).resolve()
        failed = False
        for label, path in (("ReLU (ORCD)", relu), ("Linear (ORCD)", linear)):
            if not path.is_dir():
                print(f"MISSING: {label} at {path}")
                failed = True
                continue
            errors = verify_research_output(path)
            if errors:
                print(f"INCOMPLETE: {label} at {path}")
                for message in errors:
                    print(f"  - {message}")
                failed = True
            else:
                print(f"OK: {label} at {path}")
        raise SystemExit(1 if failed else 0)

    if arguments.command == "orcd":
        _run_orcd(arguments)
        return

    from dataclasses import replace

    from .analysis import analyze_and_plot
    from .config import load_config
    from .experiment import run_experiment
    from .orcd import run_local_verification
    from .tuning import tune_learning_rates

    if arguments.command == "verify":
        run_local_verification(smoke=arguments.smoke)
        print("Local verification passed.")
        return

    config = load_config(arguments.config)
    if arguments.command == "run":
        if arguments.output is not None:
            config = replace(
                config,
                experiment=replace(
                    config.experiment,
                    output_dir=str(arguments.output),
                ),
            )
        output = run_experiment(config)
        print(f"Experiment complete: {output}")
    elif arguments.command == "analyze":
        analyze_and_plot(config, arguments.output.resolve())
        print(f"Analysis complete: {arguments.output.resolve()}")
    else:
        tuned_path = tune_learning_rates(
            config,
            arguments.output.resolve(),
            arguments.factors,
            arguments.steps,
        )
        print(f"Tuned configuration: {tuned_path}")


if __name__ == "__main__":
    main()
