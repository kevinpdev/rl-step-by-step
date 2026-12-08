# Multi-turn RL visualized

Train Inkling 2 Mini to solve Pips domino puzzles. Harbor runs each game in Docker, Tinker updates the model, and a live dashboard lets you inspect moves, rewards, and weight updates.

## 1. Set up the project

Install [uv](https://docs.astral.sh/uv/) and start Docker with Docker Compose enabled. You'll also need a Tinker API key. Run these commands from the repository root.

```sh
uv sync
uv run pips/build_tasks.py
```

This builds 1,200 training puzzles and 160 test puzzles from the board files in the repo. You only need to do this once.

Create a file named `.env` in the repository root and paste in your key.

```dotenv
TINKER_API_KEY=your_key_here
```

## 2. Start training

```sh
uv run --env-file .env python train.py
```

Open the **Trace viewer** URL printed in the terminal. Use **Trace** to inspect individual games and **Metrics** to follow training.

The default run trains for 100 weight updates with up to 15 games running at once. Each training batch has six boards and six attempts per board. At updates 0, 10, 25, 50, 75, and 100, it evaluates the same 40 test boards with two attempts each (80 games).

## 3. Reopen the results

Results are saved in `jobs/05-inkling/`. To reopen the dashboard without starting another run, use the saved trace.

```sh
uv run python training-trace/viewer.py jobs/05-inkling/training-trace.jsonl
```

The same folder contains `evaluation.png`, training and evaluation metrics, and links to the Tinker checkpoints in `checkpoints.json` and `samplers.json`.

For another run, add `--output jobs/my-next-run` to the training command. Choose a folder that doesn't already exist.

## 4. Run the full evaluation after training

```sh
uv run --env-file .env python train.py --full-eval-from jobs/05-inkling
```

This evaluates the saved checkpoints at updates 0, 25, 50, and 100 on all 160 test boards, with two attempts per board. Results and the dashboard trace go in `jobs/05-inkling/full-evaluation/`.
