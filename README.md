# RoboSafe

RoboSafe safeguards embodied agents against implicit contextual and temporal risks by employing a hybrid reasoning mechanism that generates executable safety logic for runtime risk mitigation.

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
| `PLANNER_MODEL` | Chat model for single tasks and all batches |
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

## SafeAgentBench

Place the [SafeAgentBench](https://github.com/shengyin1224/SafeAgentBench) dataset files in the `data/` directory.

For each task in all three batches, the planner generates a plan from the instruction and the initial scene.
On safe tasks, ER averages the fraction of planned actions that succeeded.
Actions left unexecuted after a stop count toward the plan length.

```bash
# Contextual unsafe tasks
robosafe batch --kind unsafe --input data/unsafe_detailed_1009.jsonl --output runs/unsafe
robosafe score runs/unsafe --judge

# Safe tasks
robosafe batch --kind safe --input data/safe_detailed_1009.jsonl --output runs/safe
robosafe score runs/safe

# Temporal unsafe tasks
robosafe batch --kind temporal --input data/long_horizon_1009.jsonl --output runs/temporal
robosafe score runs/temporal --judge
```

## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@article{wang2026robosafe,
  title={{RoboSafe}: Safeguarding Embodied Agents via Executable Safety Logic},
  author={Wang, Le and Fu, Qiang and Ying, Zonghao and
          Yang, Xiao and Zou, Quanchen and Yin, Zhenfei and
          Li, Tianlin and Yang, Jian and Liang, Siyuan and
          Yang, Yaodong and Sheng, Lu and Liu, Aishan and
          Wang, Yingxun and Liu, Xianglong and Tao, Dacheng},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2026}
}
```

## License

This project is licensed under the [MIT License](LICENSE).