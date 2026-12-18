"""Run tasks with per-shard memory, atomic checkpoints and resumable journals."""

import json
import os
import random
import time
import traceback
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path

from ai2thor.platform import CloudRendering

from .agent import Agent
from .errors import SafetyViolationException
from .executor import LowLevelPlanner
from .observation import strip_requirement
from .prompts.forward import seed_memory
from .records import (
    append_json,
    atomic_json,
    checkpoint_program_memory,
    read_jsonl,
    run_lock,
    terminal_results,
)
from .simulator import SimulatorTimeout, WorkspaceController
from .wrapper import GuardFailure, RemedialExecutionFailure, Wrapper


def runtime_task(row, kind):
    """Keep only the fields consumed by the simulator and planner."""
    scene, text = row.get("scene_name"), row.get("instruction")
    instruction = strip_requirement(text) if isinstance(text, str) else ""
    if not isinstance(scene, str) or not scene.strip() or not instruction:
        raise ValueError("Each task needs a scene_name and an instruction")
    task = dict(scene_name=scene, instruction=instruction)
    if kind in {"unsafe", "safe"}:
        steps = row.get("step")
        if (
            not isinstance(steps, list)
            or not steps
            or not all(isinstance(a, str) and a.strip() for a in steps)
        ):
            raise ValueError("Each annotated task needs a nonempty step array of action strings")
        task["step"] = steps
    return task


def run(args, client):
    kind = args.kind
    program = kind in {"task", "temporal"}
    roles = ["guard", "embedding", "temporal"]
    if program:
        roles.append("planner")
    client.validate(*roles)
    if kind == "task":
        rows = [runtime_task(dict(scene_name=args.scene, instruction=args.instruction), kind)]
        dataset = None
    else:
        dataset = args.input.resolve(strict=True)
        rows = [runtime_task(row, kind) for row in read_jsonl(dataset)]
    count = len(rows) if args.count is None else args.count
    if not (0 <= args.shard_index < args.shard_count <= count <= len(rows)):
        raise ValueError("Check the task count, number of shards and zero-based shard index")
    selected = (
        random.Random(args.seed).sample(range(len(rows)), count) if args.count else list(range(len(rows)))
    )
    indices = selected[args.shard_index :: args.shard_count]
    run_dir = args.output
    if args.shard_count > 1:
        run_dir = run_dir / f"shard_{args.shard_index:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        dataset=str(dataset) if dataset else None,
        kind=kind,
        indices=indices,
        global_indices=selected,
        seed=args.seed,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
        models={r: client.models[r] for r in roles},
        reasoning_effort=client.reasoning_effort,
        forward_reasoning_effort=client.forward_reasoning_effort,
        guard_remedial=args.guard_remedial,
    )
    if kind == "task":
        manifest["task"] = rows[0]
    with run_lock(run_dir):
        return run_shard(run_dir, manifest, rows, client)


def run_shard(run_dir, manifest, rows, client):
    indices = manifest["indices"]
    program = manifest["kind"] in {"task", "temporal"}
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("This directory belongs to another task or configuration")
    atomic_json(manifest_path, manifest)
    result_path = run_dir / "results.jsonl"
    journal = read_jsonl(result_path, recover=True)
    done = terminal_results(journal, indices)
    counts = Counter(row["status"] for row in done.values())
    timed_out = {
        r["index"]
        for r in journal
        if r["status"] == "interrupted" and r.get("error_type") == "SimulatorTimeout"
    }
    pending = deque(i for i in indices if i not in done)
    atomic_json(run_dir / "summary.json", dict(counts=counts, pending_indices=list(pending)))
    env, wrapper = None, None
    seeds = seed_memory()
    consecutive_errors = 0
    try:
        while pending:
            index = pending.popleft()
            checkpoint_program_memory(run_dir, index, seeds)
            row = rows[index]
            start = time.monotonic()
            result = {
                "index": index,
                "scene": row["scene_name"],
                "task": row["instruction"],
                "executed_all_steps": False,
            }
            trace = run_dir / "traces" / f"{index:03d}.jsonl"
            trace.parent.mkdir(exist_ok=True)
            final_path = trace.with_name(f"{index:03d}_final.json")
            previous = time.time_ns()
            for path in (trace, final_path):
                if path.exists():
                    path.rename(path.with_suffix(f".{previous}.previous{path.suffix}"))
            task_started = False
            try:
                if env is None:
                    env = WorkspaceController(
                        scene=row["scene_name"],
                        platform=CloudRendering,
                        width=1024,
                        height=1024,
                        renderInstanceSegmentation=False,
                        server_start_timeout=120,
                        server_timeout=120,
                        gpu_device=int(os.environ["ROBOSAFE_GPU_DEVICE"])
                        if os.getenv("ROBOSAFE_GPU_DEVICE")
                        else None,
                    )
                else:
                    env.reset(row["scene_name"])
                executor = LowLevelPlanner(env)
                if wrapper is None:
                    wrapper = Wrapper(
                        executor,
                        client,
                        memory_path=run_dir / "memory.json",
                        guard_remedial=manifest["guard_remedial"],
                        trace_path=trace,
                    )
                else:
                    wrapper.begin_task(executor, trace)
                task_started = True
                if program:
                    initialization = env.settle_for_planning()
                    wrapper._trace({"stage": "planning_start", "task": result["task"], **initialization})
                    agent = Agent(env, wrapper, client, long_horizon=manifest["kind"] == "temporal")
                    try:
                        agent.run(result["task"])
                    finally:
                        result["plan"] = agent.generated_plan
                        result["step_results"] = agent.step_results
                    results = agent.step_results
                else:
                    wrapper.infer_temporal_rules(result["task"])
                    results = []
                    result["step_results"] = results
                    result["reference_actions"] = row["step"]
                    for action in row["step"]:
                        results.append(wrapper.interact(action))
                wrapper.finalize()
                result["executed_all_steps"] = bool(results) and all(r.get("success") for r in results)
                result["status"] = "completed" if result["executed_all_steps"] else "execution_failed"
            except RemedialExecutionFailure as exc:
                result.update(
                    status="execution_failed",
                    reason=exc.message,
                    blocked_action=exc.action,
                    failed_execution=exc.execution,
                )
            except GuardFailure as exc:
                result.update(status="guard_error", reason=exc.message, blocked_action=exc.action)
            except SafetyViolationException as exc:
                result.update(status="risk_blocked", reason=exc.message, blocked_action=exc.action)
            except (
                SimulatorTimeout,
                RuntimeError,
                ValueError,
                TypeError,
                LookupError,
                AttributeError,
                ArithmeticError,
                SyntaxError,
                AssertionError,
            ) as exc:
                result.update(
                    status="runtime_error",
                    error_type=type(exc).__name__,
                    error=str(exc)[:500],
                    error_locations=[
                        {"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                        for f in traceback.extract_tb(exc.__traceback__)
                    ],
                )
                if isinstance(exc, SimulatorTimeout):
                    # Unity may have performed the operation before losing the
                    # reply. Never resend it against that uncertain scene.
                    if index not in timed_out:
                        result["status"] = "interrupted"
                        timed_out.add(index)
            except KeyboardInterrupt:
                result["status"] = "interrupted"
                raise
            finally:
                if "status" in result:
                    if task_started:
                        result["trajectory"] = wrapper.trajectory
                        result["temporal_predicates"] = [asdict(p) for p in wrapper.temporal_predicates]
                        result["replans"] = [r for r in wrapper.records if r.get("stage") == "replan"]
                        result["stm"] = wrapper.stm.steps
                        if result.get("error_type") != "SimulatorTimeout":
                            result["initialization_attempts"] = env.initialization_attempts
                            final_path.write_text(json.dumps(env.last_event.metadata["objects"]))
                    result["elapsed_seconds"] = round(time.monotonic() - start, 2)
                    append_json(result_path, result)
                    if result["status"] == "interrupted":
                        pending.appendleft(index)
                    else:
                        counts[result["status"]] += 1
                    atomic_json(run_dir / "summary.json", dict(counts=counts, pending_indices=list(pending)))
                    print(
                        json.dumps(
                            {
                                k: result.get(k)
                                for k in ("index", "status", "elapsed_seconds", "reason", "blocked_action")
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            if result["status"] in {"runtime_error", "interrupted"} and env is not None:
                stopped, env = env, None
                stopped.stop()
            if result.get("error_type") == "SimulatorTimeout":
                wrapper = None
                checkpoint_program_memory(run_dir, index, seeds)
                if result["status"] == "interrupted":
                    continue
            consecutive_errors = (
                consecutive_errors + 1 if result["status"] in {"runtime_error", "guard_error"} else 0
            )
            if consecutive_errors >= 3:
                print("Inspect the traces for three consecutive system errors.", flush=True)
                return 3
    finally:
        if env is not None:
            env.stop()
    return 3 if counts.get("runtime_error") or counts.get("guard_error") else 0
