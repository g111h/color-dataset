from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def default_train_command(output_root: Path) -> list[str]:
    output_dir = output_root / f"run_{timestamp()}"
    return [
        sys.executable,
        "-m",
        "color_mix.train",
        "--output-dir",
        str(output_dir),
        "--device",
        "cuda",
        "--spectrum-min",
        "340",
        "--spectrum-max",
        "780",
        "--spectrum-step",
        "100",
    ]


def build_command(args: argparse.Namespace) -> list[str]:
    if args.command:
        return args.command
    return default_train_command(Path(args.output_root))


def run_loop(args: argparse.Namespace) -> None:
    run_count = 0
    processes: list[subprocess.Popen] = []
    next_tick = time.monotonic()

    while args.max_runs <= 0 or run_count < args.max_runs:
        sleep_seconds = next_tick - time.monotonic()
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

        processes = [process for process in processes if process.poll() is None]
        if processes and not args.allow_overlap:
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] previous run is still active; "
                f"skipping this tick. pid={processes[0].pid}",
                flush=True,
            )
        else:
            command = build_command(args)
            run_count += 1
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] starting run #{run_count}: "
                + shlex.join(command),
                flush=True,
            )
            if args.dry_run:
                print("dry-run: command not executed", flush=True)
            else:
                env = os.environ.copy()
                src_path = str(PROJECT_ROOT / "src")
                env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                processes.append(subprocess.Popen(command, cwd=PROJECT_ROOT, env=env))

        next_tick += args.interval_seconds

    processes = [process for process in processes if process.poll() is None]
    if processes:
        print("waiting for active child processes to finish...", flush=True)
        for process in processes:
            return_code = process.wait()
            print(
                f"[{datetime.now().isoformat(timespec='seconds')}] child pid={process.pid} exited with code {return_code}",
                flush=True,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start a GPU training command on a fixed 5-minute schedule. By default, runs scripts/train.py on cuda."
    )
    parser.add_argument("--interval-seconds", type=float, default=300.0, help="Seconds between starts. Default: 300.")
    parser.add_argument("--max-runs", type=int, default=0, help="Stop after N starts. 0 means run forever.")
    parser.add_argument("--output-root", default="outputs/gpu_timed_runs", help="Root directory for default train outputs.")
    parser.add_argument("--allow-overlap", action="store_true", help="Start a new process every tick even if the previous one is still running.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Optional command to run after --, for example: -- python scripts/train.py --device cuda ...",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    run_loop(args)


if __name__ == "__main__":
    main()
