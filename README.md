# Multi-Turn RL Visualized

This project trains Inkling 2 Mini to play Pips with reinforcement learning from verifiable rewards (RLVR). Each game is a conversation. The model chooses a domino and two cells, sees the result, and decides what to do next. Harbor runs the puzzle and verifier. Tinker samples the model and updates a LoRA adapter.

After 225 updates, the model solved **80.3% of held-out games**, up from **44.0%** before training. On 24-domino boards, a size absent from training, it improved from 15.0% to 58.3%.

## Explore the run

From the repository root, open the published results in the debugger with Python 3.13. This only reads local files. You can explore the results without Docker, Tinker credentials, or a training run.

```sh
python3 debugger/server.py results
```

Open the printed URL. **Metrics** shows the training curves and final evaluations. **Trace** shows scores and advantages by board. For a recorded game, expand **Step 1 → pips-14-099 → Attempt 1** to inspect the tool calls and board changes. The published example omits model reasoning text.

## Results

Each checkpoint played the same 100 test puzzles three times, for 300 games per checkpoint. All five sizes contributed 60 games each.

![Solve rate at updates 0, 100, and 225 by domino count](results/evaluation/verified-evaluation.png)

| Measure | Base | Update 100 | Update 225 |
| --- | ---: | ---: | ---: |
| Games solved | 132/300 | 219/300 | 241/300 |
| Solve rate | 44.0% | 73.0% | **80.3%** |
| Solve rate on sizes 14, 16, 18, 20 | 51.3% | 80.8% | 85.8% |
| Solve rate on size 24 | 15.0% | 41.7% | 58.3% |
| Boards solved at least once (pass@3) | 74% | 94% | 98% |
| Boards solved all three times (pass³) | 15% | 49% | 59% |
| Mean reasoning tokens per game | 27,441 | 32,213 | 26,087 |
| Games with a forced placement header | 52 | 61 | 36 |
| Games ending in a dead end | 54.7% | 26.7% | 18.0% |

The largest gain was on 18-domino puzzles, from 24/60 to 57/60. Consistency still varied. At update 225 the model solved 98 boards at least once, but solved only 59 on every attempt. Each size has just 20 distinct puzzles, so the three attempts on a board should be treated as repeated measurements.

**How we handled missing scores.** At update 225, Harbor timed out while verifying 14 completed size-18 games. The raw evaluation counted all 14 as losses and reported 227/300 (75.7%). Replaying the exact recorded placements through the game server confirmed 14 wins. The table and dashboard include those wins. No additional games were sampled. Compare the [raw scores](results/evaluation/evaluations.jsonl) with the [verified scores](results/evaluation/verified-evaluations.jsonl).

To check all 900 scores and replay those 14 games locally with the pinned solver, run the following command.

```sh
uv run results/verify.py
```

### Training reward

![Binary reward across 226 batches with a trailing average of 20 batches](results/training/reward.png)

Each point averages 24 games before filtering. The model solved 50.0% in the first 25 batches and 82.9% in the final 26. The first 200 batches covered all 800 training boards once. Batch 201 started a new shuffle, so the final 26 batches include previously seen boards.

The run collected **5,424 training games**. Of 904 groups of six games, 649 contained both wins and losses. Those groups contributed 3,894 packed sequences. At batch 215 the model solved all 24 games, so the trainer skipped that update. This is why 226 batches produced 225 optimizer updates.

## Experiment

### Environment and dataset

The boards are generated from Puzzle Almanac. The [generator](dataset/generator/generate_boards.cjs) records the source revision and deterministic seeds. The repository includes the exact [training](dataset/generator/boards/train.jsonl) and [test](dataset/generator/boards/test.jsonl) manifests. Building the tasks uses those files directly. To regenerate the manifests from source, run `node dataset/generator/generate_boards.cjs /path/to/index.html` with Puzzle Almanac revision `3745735ac73038167065b3bf59935df3b3d31168`.

| Dominoes | Training boards | Held-out boards |
| --- | ---: | ---: |
| 14 | 200 | 20 |
| 16 | 200 | 20 |
| 18 | 200 | 20 |
| 20 | 200 | 20 |
| 24 | 0 | 20 |
| **Total** | **800** | **100** |

Within a Harbor trial, the agent can call `pips_show` for the full puzzle or `pips_place` for a compact update. A legal move is permanent. The game server checks whether the remaining dominoes can still complete the board. A move that makes completion impossible ends the game. The verifier awards **1** for a solved board and **0** otherwise.

### One training update

1. Draw one puzzle of each training size, without replacement until the pools refill. Play each puzzle six times with the current policy.
2. Log the scores of all games. Skip incomplete groups and groups with identical rewards. If none remain, draw another batch without updating the weights.
3. Subtract the mean reward on each board from each game’s reward. For example, two wins in six attempts give each win an advantage of +2/3 and each loss an advantage of −1/3.
4. Pack each game into one sequence. Earlier turns must match the final token history exactly. Only sampled assistant tokens receive that game’s advantage. Instructions, tool results and injected headers have zero weight.
5. Take one Adam step using Tinker’s `importance_sampling` loss and the sampled token log probabilities. A second forward pass measures the change in log probabilities. Refresh the sampling policy for the next batch.

### Settings

| Parameter | Value |
| --- | --- |
| Model | `thinkingmachines/Inkling-2-Mini:peft:65536:free` |
| LoRA rank / seed | 16 / 0 |
| Optimizer | Adam, constant learning rate of `3e-5` |
| Training | 225 applied updates, one optimizer step per contributing batch |
| Batch | 4 boards × 6 games, up to 15 concurrent trials |
| Temperature / reasoning effort | 1.0 / 0.1 |
| Context length | 65,536 tokens |
| Reasoning budget | 50,000 tokens across the game, with 8,192 tokens reserved for actions and context |
| Reward shaping | None. No length penalty or trajectory normalization |
| Checkpoints | Training state every 5 updates, named samplers at evaluation milestones |

When the reasoning budget or context reserve is reached, the sampler can close the thinking block and insert the beginning of a placement call. The model still chooses the tile and both cells. The trainer masks the inserted tokens.

### Evaluation schedule

The [original training configuration](results/config.json) records the short evaluations used during training. They covered eight sizes with two attempts per puzzle. The [final evaluation](results/evaluation/config.json) used the five sizes above and three attempts per puzzle at updates 0, 100 and 225. All comparisons on this page use that final evaluation.

The current code uses those same five sizes for every evaluation. Short evaluations take the first five boards per size, three attempts each (75 games), at updates 0, 10, and every 25 updates through 225. The full evaluation takes all 20 boards per size (300 games per checkpoint). Model sampling is stochastic, so a fresh run can produce different scores.

## Reproduce the experiment

Use Python 3.13, [uv](https://docs.astral.sh/uv/), Docker with Compose, and a Tinker account with access to the model. Training and evaluation submit requests to Tinker and can consume credits. Run the following commands from the repository root.

### 1. Install dependencies and build the Harbor tasks

```sh
uv sync --locked
uv run dataset/generator/build_tasks.py
```

The builder validates each board with OR-Tools and creates `dataset/train/` and `dataset/test/`. Start Docker. Create a local `.env` using [.env.example](.env.example) and set `TINKER_API_KEY`.

### 2. Train

```sh
uv run --env-file .env python train.py --output jobs/inkling-pips
```

Use a fresh output directory. To try a shorter run, add `--updates 1` and use a different output name. Even a one-update run includes the baseline and final short evaluations. The terminal prints the debugger URL. Pass `--no-debugger` to train or evaluate without starting it.

The trainer keeps milestone checkpoints and, between milestones, the latest temporary recovery checkpoint. To continue a run that has written `recovery.json`, restore the saved optimizer state into a fresh folder. The update target is cumulative.

```sh
uv run --env-file .env python train.py --resume jobs/inkling-pips --output jobs/continued --updates 225
```

### 3. Evaluate saved checkpoints

```sh
uv run --env-file .env python evaluate.py --job jobs/inkling-pips --checkpoints 0 100 225
```

Use the folder containing the completed run. The sampler paths belong to the Tinker account that created them. Evaluation reads its private `samplers.json` and writes to `full-evaluation-3x/` inside the job. To repeat an evaluation, pass `--output` with a fresh directory.

### 4. Inspect a local run

```sh
python3 debugger/server.py jobs/inkling-pips/training-trace.jsonl
```

The local trace contains full game histories and links to Harbor artifacts. Keep it private when sharing results.

## Repository guide

| Path | Contents |
| --- | --- |
| [train.py](train.py) | Board sampling, filtering, sequence packing, optimization and recovery |
| [evaluate.py](evaluate.py) | Harbor trials shared by training and evaluation, scoring and plots |
| [pips_agent.py](pips_agent.py) | Inkling rendering, tool calls and ATIF trajectories |
| [sampler.py](sampler.py) | Per-game reasoning budget and injected token spans |
| [dataset/generator](dataset/generator/) | Board manifests, generator and Harbor task template |
| [debugger](debugger/) | Local training debugger and [event format](debugger/FORMAT.md) |
| [results](results/) | Published scores, training metrics, verification inputs and plots |
| [blog.ipynb](blog.ipynb) | Draft walkthrough with earlier examples. Use the commands above for the 225-update recipe. |

Git ignores generated tasks, raw jobs, credentials and the local archive. The published results contain no sampler credentials or model weights.
