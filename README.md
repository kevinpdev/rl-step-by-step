# Multi-Turn RL Visualized

[Read the illustrated walkthrough](blog.ipynb) · [Explore the run](#explore-the-run) · [Read the code](#reading-the-code) · [Reproduce the experiment](#reproduce-the-experiment)

We trained Inkling 2 Mini to play Pips with reinforcement learning from verifiable rewards. After 225 updates, it solved **80.3% of held-out games**, up from **44.0%**. On 24-domino boards, a size it never saw in training, its solve rate rose from **15.0% to 58.3%**.

Each game is a conversation. The agent places a domino, sees the result and chooses its next move. Placements are permanent. Harbor runs the game and awards 1 for a solved puzzle or 0 otherwise. Tinker samples the model and updates a LoRA adapter.

> This is an independent educational research project inspired by Pips, a game by The New York Times. It is not affiliated with or endorsed by The New York Times. All training and evaluation puzzles were generated independently using [Puzzle Almanac](https://github.com/sakinakaLabs/puzzle-almanac).

## Explore the run

From the repository root, use Python 3.13 to open the published results locally. No Docker, API key or training run is required.

```sh
python3 debugger/server.py results
```

Open the printed URL. **Metrics** shows training curves and evaluations. In **Trace**, expand **Step 1 → pips-14-099 → Attempt 1** to follow a recorded game move by move. The public example omits the model’s reasoning text.

## Reading the code

Start with `run_batch()` in [train.py](train.py). Follow one board through the loop, from six attempts to a possible weight update.

| Step | Where to look |
| --- | --- |
| Build the tasks | [dataset/build_tasks.py](dataset/build_tasks.py) pairs each [board](dataset/boards/) with the [Harbor template](task/). |
| Collect games | `collect()` in [evaluate.py](evaluate.py) runs the attempts in parallel and groups them by board. |
| Choose a move | [pips_agent.py](pips_agent.py) turns model replies into tool calls. [sampler.py](sampler.py) tracks the reasoning budget across turns. |
| Score the game | The [CLI](task/environment/pips.py) sends moves to the [game server](task/environment/game_server.py). The [solver](task/environment/puzzle.py) checks whether a solution remains. |
| Update the model | In [train.py](train.py), `prepare_batch()` compares rewards, `pack()` marks sampled tokens, and `update_weights()` applies Adam. |
| Inspect the run | [debugger/server.py](debugger/server.py) feeds live or published events to [debugger/app.js](debugger/app.js). [results/analyze_results.py](results/analyze_results.py) rebuilds the figures. |

## Results

Each checkpoint played the same 100 held-out puzzles three times. Each board size contributed 20 puzzles.

| Metric | Base | Update 100 | Update 225 |
| --- | ---: | ---: | ---: |
| Games solved | 132/300 | 219/300 | **241/300** |
| Solve rate | 44.0% | 73.0% | **80.3%** |
| Solve rate on sizes 14, 16, 18, 20 | 51.3% | 80.8% | 85.8% |
| Solve rate on size 24 | 15.0% | 41.7% | 58.3% |
| Puzzles solved at least once (pass@3) | 74% | 94% | 98% |
| Puzzles solved every time (pass³) | 15% | 49% | 59% |

![Pass rates by board size at updates 0, 100 and 225](assets/pips-comparison.png)

At update 225, the verifier timed out on 14 completed games. Replaying their [recorded moves](results/evaluation/moves.jsonl) confirmed 14 wins, bringing the score from 227 to 241.

### Rebuild the plots

Run this from the repository root to check the scores and generate all eight charts in `results/plots/`. It uses the published data and requires no API key.

```sh
uv run results/analyze_results.py
```

### Run the LLM judge (optional, paid)

Set `OPENROUTER_API_KEY` in `.env`. Each run sends the agent’s reasoning, messages, tool calls and intermediate feedback to OpenRouter for fresh judgments. The full trace is private and omitted from the repository.

To judge [your own evaluation](#evaluate-checkpoints), pass its trace explicitly.

```sh
uv run results/analyze_results.py --judge --trace jobs/inkling-pips/full-evaluation-3x/training-trace.jsonl
```

With `--judge` alone, the script looks for the original trace at `jobs/inkling-pips-225/full-evaluation-3x/training-trace.jsonl`. It prints a behavior table and writes private results to `results/judge/`. The [published counts](results/evaluation/trajectory-judge-summary.json) stay unchanged.

## Reproduce the experiment

Use Python 3.13, [uv](https://docs.astral.sh/uv/), Docker with Compose and a Tinker account with access to Inkling 2 Mini. Training and evaluation consume Tinker credits. Run commands from the repository root.

### Build the tasks

```sh
uv sync --locked
uv run dataset/build_tasks.py
```

The repository includes [800 training boards](dataset/boards/train.jsonl) and [100 test boards](dataset/boards/test.jsonl). The builder validates each board, solves it and writes a runnable task to `dataset/train/` or `dataset/test/`. Edit the shared [task template](task/) and rerun the builder to update all tasks.

**Optional board regeneration.** If you want to recreate the manifests, use Node.js and the `index.html` from [Puzzle Almanac revision 3745735](https://github.com/sakinakaLabs/puzzle-almanac/tree/3745735ac73038167065b3bf59935df3b3d31168). The [generator](dataset/generate_boards.cjs) runs code from that file and overwrites both manifests.

```sh
node dataset/generate_boards.cjs /path/to/index.html
```

### Train

Start Docker and set `TINKER_API_KEY` in a local `.env` using [.env.example](.env.example).

```sh
uv run --env-file .env python train.py --output jobs/inkling-pips
```

Each batch samples six games on each of four boards. Only groups with both wins and losses contribute to the update. The published run took 226 batches to make 225 updates.

![Mean reward per batch and its 20-batch moving average](assets/pips-training-reward.png)

Use a fresh output directory for each run. For a short trial, add `--updates 1`. This still runs baseline and final evaluations. To resume from a saved `recovery.json`, specify the cumulative update target.

```sh
uv run --env-file .env python train.py --resume jobs/inkling-pips --output jobs/continued --updates 225
```

### Evaluate checkpoints

Use the Tinker account that trained the model. A full run saves the following three checkpoints for evaluation.

```sh
uv run --env-file .env python evaluate.py --job jobs/inkling-pips --checkpoints 0 100 225
```

Results go to `jobs/inkling-pips/full-evaluation-3x/`. Training and evaluation both launch the debugger unless you pass `--no-debugger`. To reopen a training trace, run `python3 debugger/server.py jobs/inkling-pips/training-trace.jsonl`. Keep local traces and checkpoint paths private.
