# Pips training trace v1

Each run writes `training-trace.jsonl` in its job directory. Each complete UTF-8 line is a JSON object with `version: 1`, an ISO 8601 UTC `time`, and an `event`. The trainer flushes each line before continuing. File order records observation order. Attempts on different boards can interleave. A reader following an active run waits for a newline before consuming the final record.

## Events

| Event | Scope and payload |
| --- | --- |
| `run_started` | `config` contains the model, LoRA rank, learning rate, seed, concurrency, board sizes and evaluation schedule. |
| `step_started` | `step`, the rollout policy version (number of applied updates), and `boards` keyed by task name. Each board snapshot has grid size, ordered domino pip pairs, and region cells and clues. |
| `attempt_started` | Adds `board`, one-based `attempt`, and run-relative `trial_dir` when the attempt gets a concurrency slot. |
| `prompt` | The system and user messages for this attempt. |
| `turn` | One-based model turn, parsed assistant `reply` (text, reasoning and requested tool calls when provided), prompt and generated token counts, sampler stop reason and renderer termination. |
| `tool` | Turn number, call ID, tool name, decoded arguments and execution result. The result carries the board text returned to the agent or the command error. Each successful placement assigns the tile’s left and right pips to the requested first and second cells. |
| `attempt_finished` | Status (`scored`, `excluded` or `interrupted`), reason when available, and any recovered PNG frame paths relative to the trial directory. Scored attempts include verifier reward, successful placements, generated tokens and reasoning tokens. |
| `board_scored` | The board's mean reward and an array of advantages ordered by attempt number. Incomplete training groups have no advantages. Tied groups yield zero. Evaluation reports the all-attempt solve rate for each board. |
| `update_started` | Loss name, optimizer, learning rate and number of training examples passed to Tinker. A packed example can include several turns. |
| `optimizer_applied` | Tinker's optimizer metrics when Adam returns, before the post-update forward pass or checkpoint save. |
| `update_skipped` | Reason the batch produced no training examples. |
| `step_finished` | Policy version after the step and all rollout, training, backward and optimizer metrics returned for this step. A skipped step retains the previous version. |
| `checkpoint_saved`, `sampler_saved` | Saved policy version and Tinker path. |
| `run_finished` | The summary includes applied updates, attempted batches and final checkpoint paths. |
| `run_failed` | Exception or interruption reason. Earlier complete events remain usable. Abrupt process termination can leave a trace without a terminal event. |

Steps and attempts are one-based. Join attempt events on `(step, board, attempt)` and tool results to requested calls by `call_id`. In each step the trainer centers rewards separately on each board. Every sampled assistant token in a contributing attempt gets the same advantage. Prompt and tool-result tokens have zero weight. Post-update approximate KL uses half the mean squared change in log probability over the training tokens. Undefined rates are null.

## Diagnostics

Each new `prompt` records the renderer. Each timestamped `turn` and its ATIF `metrics.extra` include `sampled_entropy_nats`, the mean negative sampled log probability in nats per generated token. The original per-position observations are available as `-logprobs[i]` in the trajectory. A single observation is surprisal. Averaging estimates entropy for on-policy samples and does not reconstruct the full vocabulary distribution. The sampler returns the whole turn at once, so there are no individual token clock times.

Each batch writes metrics to the trace and `metrics.jsonl`. The solve rate includes every scheduled game. Exclusions count as failures. The raw mean reward, mean lengths, dead ends, zero placements, truncations and token-weighted entropy use scored attempts before filtering. Timeouts are counted separately. The 16k, 24k and 32k thresholds count Inkling thinking spans across turns and divide wins within each budget by all games. Training rewards use all generated tokens for the length penalty.

The optimizer sees complete groups with both outcomes. Single wins retain full credit. Other wins lose up to 20% linearly between 16k and 40k generated tokens. Each game contributes at most one sequence. A skipped batch leaves the policy unchanged.

The trainer logs sampled entropy, the fraction of pre-update learner-to-sampler probability ratios outside [0.8, 1.2], post-update approximate KL on sampled assistant targets, and the metrics returned by Tinker. Gradient norms are available only when the service reports them.

## Reading the metrics dashboard

Training charts use batch numbers. A batch with no mixed boards still appears. The policy change chart uses applied updates only. Reward and sampled entropy include a smoothed line initialized at the first observation, then weighted 20% toward each new observation and 80% toward the previous average. Smoothing is for display only.

- The four learning signal categories divide by all sampled boards. A board is incomplete if any score is missing. Complete boards are split into all wins, all losses and mixed outcomes. The within-board variance is the average of p × (1 − p) over complete boards, where p is that board’s win fraction.
- Response lengths count generated tokens across every turn. A missing outcome has no mean length. Throughput divides launched games by elapsed hours for that batch or evaluation.
- Each evaluation writes its metrics and board scores to `evaluations.jsonl`. The `eval/all`, `eval/seen` and `eval/unseen` prefixes select all test boards, test boards of training sizes, and test-only sizes. No evaluation board is used for training.
- With two scheduled attempts per board, `pass@1` is wins divided by attempts, `pass@2` is the fraction of boards solved at least once, and `pass^2` is the fraction solved twice. Missing scores count as losses in all three. When a trace mixes evaluation sizes, hollow points and dashed curves mark the smaller evaluations.
- `solved_by_N` divides wins using at most N reasoning tokens by all scheduled attempts. Cutoffs run from 0 to 64,000 in 4,000-token increments. This describes completed games and does not rerun the policy at shorter budgets. For older traces lacking reasoning counts, the viewer labels the curve as total generated tokens including actions.

## Harbor artifacts

The viewer reconstructs the board after each model turn from the starting snapshot and successful tool results. Each tool's original stdout preserves intermediate states when a turn issues multiple commands. Harbor copies PNG frames into the job when it recovers trial artifacts.

| Path under `trial_dir` | Contents |
| --- | --- |
| `agent/trajectory.json` | Full ATIF trajectory including exact prompt token IDs, sampled token IDs and per-token log probabilities. |
| `agent/model-responses.jsonl` | Raw agent completion records in turn order. |
| `agent/pips-agent.jsonl` | Executed tool calls and their original results. |
| `result.json` | Harbor verifier output, timings and recorded exceptions. |
| `artifacts/board-trace/<session>/*.png` | Original board frames in action order. |

A failed setup can leave some files absent. The JSONL embeds enough data to replay turns and plot metrics by itself. Keep sibling trial folders for file links.

## Viewer

Run `python3 training-trace/viewer.py PATH/TO/training-trace.jsonl`. It prints a loopback URL. Use `--port 8765` for a fixed port. The browser polls for new events with a byte cursor and loads artifact files on demand. A trainer-launched viewer exits after the trainer has exited and no browser has polled for five minutes. A manually launched viewer runs until Ctrl+C.

## Experiment 05

Build the dataset with `uv run pips/build_tasks.py`. The checked-in board manifests are sufficient. To regenerate them, pass Puzzle Almanac index.html at revision 3745735ac73038167065b3bf59935df3b3d31168 to `node pips/generate_boards.cjs`.

Start a fresh job with `uv run --env-file .env python train.py`. Use `--output` to choose a new folder or `--no-viewer` to disable the live viewer. Each batch draws one board per training size and six attempts per board. Each size is shuffled without replacement.

Evaluations use string step IDs such as `eval-010` and two attempts per board. Sizes 20 and 24 occur only in evaluation. During training, each evaluation uses the same five boards per size at updates 0, 10, 25, 50, 75 and 100. The trainer writes `evaluations.jsonl`, `evaluation.png`, `checkpoints.json` and `samplers.json`. Training state is saved every five updates. Named sampler checkpoints are saved at each evaluation milestone, including the baseline.

Run `uv run --env-file .env python train.py --full-eval-from jobs/05-inkling` after training to evaluate the stored samplers at updates 0, 25, 50 and 100. Each checkpoint uses all 20 boards per size. This writes a separate trace, metrics and plot under `jobs/05-inkling/full-evaluation/` by default.
