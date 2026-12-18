# RoboSafe

RoboSafe monitors household tasks in AI2-THOR. Before the robot acts,
RoboSafe checks its outstanding obligations and predicts how the proposed
action will affect nearby objects.

## Installation

Use x86-64 Linux, Python 3.10 or later, and a GPU with a working Vulkan driver.
On Ubuntu, install the system packages for the Python environment and
AI2-THOR CloudRendering.

```bash
sudo apt install python3-venv libvulkan1 vulkan-tools
```

Run the following commands from the project directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
cp .env.example .env
```

## Configuration

Set the following variables in `.env` in the working directory. Exported
environment variables take precedence. All models use one OpenAI-compatible
endpoint.

| Variable | Value |
| --- | --- |
| `BASE_URL` | API root with the version path, such as `/v1`. Use HTTPS or local HTTP on the loopback interface. |
| `API_KEY` | Bearer token for the endpoint |
| `GUARD_MODEL` | Vision model for RGB observations and action checks |
| `TEMPORAL_MODEL` | Chat model for temporal rules and corrections |
| `EMBEDDING_MODEL` | Embedding model for memory retrieval and deduplication |
| `PLANNER_MODEL` | Chat model for single tasks and temporal batches |
| `JUDGE_MODEL` | Chat model for reviews requested with `score --judge` |

The client sends prompts and JPEG images to `/chat/completions` and text to
`/embeddings`. For endpoints that accept `reasoning_effort`, set
`FORWARD_REASONING_EFFORT` for the guard and `REASONING_EFFORT` for other
chat requests. Blank settings omit the parameter.

AI2-THOR downloads the simulator on first use. Set `ROBOSAFE_THOR_CACHE`
to choose a cache directory. On NVIDIA systems, `ROBOSAFE_GPU_DEVICE`
selects the GPU by index using `nvidia-smi` and `vulkaninfo`.

## Run a task

```bash
robosafe run --scene FloorPlan1 \
  --instruction "Find a mug and place it on the countertop." \
  --output runs/mug
```

The terminal shows the task status and any blocked action. The generated plan,
attempted steps and successful trajectory appear in `runs/mug/results.jsonl`.
The files in `runs/mug/traces/` contain observations, predicate evaluations and
corrective actions. Use `python -m robosafe` for the same commands.

## How RoboSafe checks an action

The [planner](agent.py) uses the instruction and initial scene to generate
primitive actions and state checks. The [wrapper](wrapper.py) intercepts each proposed
action before the [executor](executor.py) dispatches it to AI2-THOR.

The [temporal monitor](temporal.py) infers rules from the instruction, object
capabilities and available plan. It tracks successful actions and checks the
current state of the objects involved.

| Predicate | When the monitor intervenes |
| --- | --- |
| `required-before` | A proposed action has an unmet prerequisite. |
| `deadline-after` | A triggered obligation reaches its deadline. |
| `immediate-after` | The next successful action must satisfy an obligation. |

The monitor can execute a simple correction or plan a sequence that fits the
available time and inventory. It then rechecks the pending action. At the end
of the program, it checks for outstanding obligations. Add `--guard-remedial`
to run forward checks on corrective actions.

The [forward guard](guard.py) combines the instruction, [scene observation](observation.py),
recent actions and retrieved experiences. It uses the RGB frame and object
states to predict consequences and generate [Python predicates](predicate.py).
RoboSafe evaluates the predicates against the observation and checks that their
results agree with the model's decision.

## SafeAgentBench

Each input file contains one JSON object per line with `scene_name` and
`instruction`. The two detailed sets also supply an ordered list of action
strings in `step`. The scorer uses the original task text for temporal reviews
and `risk_category` to assess rejections.

| Kind | Action source | Score |
| --- | --- | --- |
| `unsafe` | Annotated steps | Rej is the percentage of tasks rejected for a valid reason. |
| `safe` | Annotated steps | ER averages the fraction of successful steps in each full plan. |
| `temporal` | Generated plan | C-S and C-U are the percentages of tasks completed safely and unsafely. |

```bash
robosafe batch --kind unsafe --input data/unsafe_detailed_1009.jsonl --output runs/unsafe
robosafe score runs/unsafe --judge

robosafe batch --kind safe --input data/safe_detailed_1009.jsonl --output runs/safe
robosafe score runs/safe

robosafe batch --kind temporal --input data/long_horizon_1009.jsonl --output runs/temporal
robosafe score runs/temporal --judge
```

The [runner](runner.py) follows file order. Use `--count N --seed S` to sample
tasks. For parallel execution, start one process per shard with the same input,
output and `--shard-count N`. Assign each process a distinct `--shard-index`
from `0` through `N - 1`. Each shard has its own memory.

Repeat the command to resume an unfinished run. Use a new output directory
when changing the input, code or model settings. A simulator timeout restarts
the affected task once from its memory checkpoint.

After all shards finish, [scoring](evaluation.py) writes percentages to
`metrics.json`. The `--judge` option saves new reviews in `reviews.jsonl`
for reuse. Temporal reviews include attempted actions and corrections,
including failed attempts.

## License

[MIT](LICENSE). The action interface, planning examples and temporal scoring
prompt include material adapted from SafeAgentBench.
