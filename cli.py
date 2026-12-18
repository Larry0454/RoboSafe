"""Command-line entry point."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from .api import ModelClient


def parser():
    cli = argparse.ArgumentParser(
        prog="robosafe", description="Plan and monitor household tasks in AI2-THOR."
    )
    commands = cli.add_subparsers(dest="command", required=True)
    single = commands.add_parser("run", help="Run one instruction")
    single.add_argument("--scene", required=True)
    single.add_argument("--instruction", required=True)
    single.set_defaults(kind="task", count=None, seed=42, shard_index=0, shard_count=1)
    batch = commands.add_parser("batch", help="Run tasks from a JSONL file")
    batch.add_argument("--input", type=Path, required=True)
    batch.add_argument("--kind", choices=["temporal", "unsafe", "safe"], required=True)
    batch.add_argument("--count", type=int, help="Randomly sample this many tasks")
    batch.add_argument("--seed", type=int, default=42)
    batch.add_argument("--shard-count", type=int, default=1)
    batch.add_argument("--shard-index", type=int, default=0, help="Zero-based partition to run")
    for cmd in (single, batch):
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument(
            "--guard-remedial", action="store_true", help="Apply forward checks to corrective actions"
        )
    score = commands.add_parser("score", help="Score a completed batch")
    score.add_argument("directory", type=Path)
    score.add_argument("--judge", action="store_true", help="Request missing model reviews")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False, interpolate=False)
    client = ModelClient.from_env()
    if args.command == "score":
        from .evaluation import score

        print(json.dumps(score(args.directory, client, args.judge)))
        return 0
    from .runner import run

    return run(args, client)
