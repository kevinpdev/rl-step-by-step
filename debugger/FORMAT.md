# Training trace format

Each local job appends one JSON object per line to `training-trace.jsonl`. Each event has a UTC `time`, `version` (1), and `event`. The debugger reads complete lines only. Start it with `python3 debugger/server.py PATH_TO_TRACE`.

## Events

| Event | Meaning |
| --- | --- |
| `run_started`, `run_resumed` | Configuration for a new job or a continuation from a checkpoint |
| `step_started` | Board snapshots, attempts per board, phase and sampling policy version |
| `attempt_started` | Trial directory relative to the job |
| `prompt`, `turn`, `tool` | Instructions, sampled replies and tool observations |
| `attempt_finished` | Status, binary reward, token counts, forced placements, errors and artifact paths |
| `board_scored` | Mean reward and, during training, the decision to retain or skip a group and its advantages |
| `update_started`, `optimizer_applied`, `attempt_update` | Optimizer settings and changes in sampled log probabilities |
| `update_skipped` | No complete group contained both wins and losses |
| `step_finished` | Metrics and resulting policy version |
| `checkpoint_saved`, `checkpoint_retired`, `sampler_saved` | Private Tinker references |
| `run_finished`, `run_failed` | Final summary or exception |

Training steps are one-based batch numbers. Evaluation steps use strings such as `eval-100`. Join attempts by `(step, board, attempt)` and tool observations by call ID. A skipped batch leaves the policy version unchanged. Forced spans use half-open offsets in the sampled reply. These tokens stay in the conversation with zero training weight.

## Metrics

- `rollout/mean_reward` averages scored games before filtering. `rollout/solve_rate` divides wins by all scheduled games.
- `rollout/fraction_boards_with_signal` measures groups with a full set of valid scores and at least one win and one loss.
- `train/post_update_approx_kl` averages half the squared log probability change over tokens with nonzero advantage. `rollout/sampled_entropy_nats` measures sampled surprisal.
- `eval/all`, `eval/seen` and `eval/unseen` describe all test boards, boards of training sizes and boards of unseen sizes. With three games per puzzle, `pass@1` is the fraction of games won, `pass@3` the fraction of boards solved at least once, and `pass^3` the fraction solved on every attempt.
- `solved_by_N` counts wins using at most N reasoning tokens as a fraction of all attempts. It describes completed games at the original budget.

## Published data

Run `python3 debugger/server.py results` to load the small published files. The debugger combines the board manifests with training scores, batch metrics and verified full evaluations into in-memory `published_step` events. The included example has tool calls and observations for one game. Other attempts show scores only. Raw reasoning text, trial folders and checkpoint paths stay local.
