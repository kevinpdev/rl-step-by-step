# A Step by Step Example of Reinforcement Learning for Multi Turn Agents

A step-by-step example of training a reasoning model to play Pips using Reinforcement Learning with Verifiable Rewards (RLVR) using [Harbor](https://www.harborframework.com/) and [Tinker](https://thinkingmachines.ai/tinker/).

**[Read the illustrated walkthrough](blog.ipynb)**

## Results

After 225 training updates, Inkling 2 Mini improved its solve rate from **44.0% to 80.3%** across 100 held-out puzzles, with three attempts per puzzle.

| Metric                      | Baseline | Update 100 | Update 225 |
| --------------------------- | -------: | ---------: | ---------: |
| Pass@1                      |    44.0% |      73.0% |  **80.3%** |
| Pass@3                      |    74.0% |      94.0% |  **98.0%** |
| Pass³                       |    15.0% |      49.0% |  **59.0%** |
| Pass@1 on unseen board size |    15.0% |      41.7% |  **58.3%** |

![Solve rates by board size](assets/pips-comparison.png)

![Mean training reward per batch and its 20-batch moving average](assets/pips-training-reward.png)

## Explore the experiment

Launch the interactive debugger to explore training metrics, evaluation results and an example trajectory.

```bash
python3 debugger/server.py results
```

No API keys or Docker required.

## Repository structure

| File                           | Description                               |
| ------------------------------ | ----------------------------------------- |
| [train.py](train.py)           | RL training loop                          |
| [evaluate.py](evaluate.py)     | Rollout collection and evaluation         |
| [pips_agent.py](pips_agent.py) | Agent and tool-calling loop               |
| [sampler.py](sampler.py)       | Reasoning token budget enforcement        |
| [task/](task/)                 | Harbor environment and verifier           |
| [dataset/](dataset/)           | Puzzle generation and datasets            |
| [results/](results/)           | Experimental results, plots and LLM judge |
| [debugger/](debugger/)         | Interactive training debugger             |

## Reproduce the experiment

Requires Python 3.13, [uv](https://docs.astral.sh/uv/), Docker and a Tinker API key.

```bash
# Install dependencies
uv sync --locked

# Build the 800 training and 100 evaluation tasks
uv run dataset/build_tasks.py

# Configure your Tinker API key
cp .env.example .env
```

Add your `TINKER_API_KEY` to `.env`, then run:

```bash
# Train
uv run --env-file .env python train.py --output jobs/inkling-pips

# Evaluate checkpoints
uv run --env-file .env python evaluate.py --job jobs/inkling-pips

# Rebuild plots from published results
uv run results/analyze_results.py
```

Training and evaluation consume Tinker credits.

## Acknowledgments

Puzzles were generated using [Puzzle Almanac](https://github.com/sakinakaLabs/puzzle-almanac). This is an independent educational project inspired by Pips and is not affiliated with The New York Times.
