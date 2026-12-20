// The trace is append-only. Index each incoming event once, then draw the selected step.
const state = { steps: new Map(), config: {}, phase: "Connecting", summary: null };
let selectedMetric = null;
const app = document.querySelector("#app");
const notice = document.querySelector("#notice");
const palette = ["#d7e9da", "#f6dfbd", "#dedcf1", "#d5e7ef", "#f3d7d7", "#edebbf"];
const number = (value) =>
  value == null
    ? "—"
    : typeof value === "number"
      ? value.toLocaleString(undefined, { maximumSignificantDigits: 5 })
      : String(value);
function ingest(e) {
  if (e.version !== 1) throw Error("Unsupported trace version " + e.version);
  if (e.event === "run_started" || e.event === "run_resumed") {
    state.summary = null;
    state.error = null;
    state.config = e.config;
    state.phase = "Running";
    return;
  }
  if (e.event === "run_finished") {
    state.summary = e.summary;
    state.phase = "Finished";
    return;
  }
  if (e.event === "run_paused") {
    state.summary = e.summary;
    state.error = null;
    state.phase = "Paused";
    for (const id of state.steps.keys()) {
      if (typeof id === "number" && id > e.summary.batches) state.steps.delete(id);
    }
    return;
  }
  if (e.event === "run_failed") {
    state.error = e.reason;
    state.phase = "Failed";
    return;
  }
  if (e.event === "published_step") {
    const evaluation = typeof e.step === "string";
    const applied = e.metrics["train/update_applied"];
    const attempts = Object.values(e.scores)[0].length;
    ingest({ ...e, event: "step_started", attempts,
      phase: evaluation ? "evaluation" : "training",
      policy_version: e.policy_version - (applied ?? 0) });
    const step = state.steps.get(e.step);
    if (!evaluation) {
      step.applied = Boolean(applied);
      if (applied) step.update = {
        optimizer: "Adam", loss: state.config.loss,
        learning_rate: e.metrics["train/learning_rate"], examples: e.metrics["train/packed_games"],
      };
      else step.skipped = "All boards had tied rewards.";
    }
    for (const [name, scores] of Object.entries(e.scores)) {
      const board = step.boards.get(name);
      board.baseline = scores.reduce((a, b) => a + b, 0) / attempts;
      if (!evaluation) {
        board.advantages = scores.map((r) => r - board.baseline);
        board.decision = board.baseline === 1 ? "all_success" : board.baseline === 0 ? "all_failure" : "retained";
      }
      scores.forEach((reward, i) => board.attempts.set(i + 1, { reward, turns: [] }));
    }
    ingest({ ...e, event: "step_finished" });
    return;
  }
  if (e.event === "step_started") {
    const boards = new Map(
      Object.entries(e.boards).map(([name, puzzle]) => [
        name,
        { name, puzzle, attempts: new Map() },
      ]),
    );
    if (e.step === 1 && boards.size) expanded.add("step/1/" + boards.keys().next().value);
    state.steps.set(e.step, {
      id: e.step, boards, initial: e.policy_version ?? e.sampler_checkpoint,
      evaluation: e.phase === "evaluation", attempts: e.attempts ?? state.config.attempts_per_board,
    });
    return;
  }
  const step = state.steps.get(e.step);
  if (!step) return;
  const board = step.boards.get(e.board);
  switch (e.event) {
    case "board_selected":
      step.boards.set(e.board, {
        name: e.board, puzzle: e.puzzle, selection: e.selection, attempts: new Map(),
      });
      return;
    case "board_scored":
      board.decision = e.decision;
      board.history = e.history;
      Object.assign(board, { baseline: e.baseline, advantages: e.advantages, trainingRewards: e.training_rewards });
      return;
    case "update_started":
      step.skipped = null;
      step.update = e;
      return;
    case "optimizer_applied":
      step.applied = e;
      return;
    case "update_skipped":
      step.skipped = e.reason;
      return;
    case "step_finished":
      step.time = e.time;
      step.metrics = e.metrics;
      step.nextPolicy = e.policy_version ?? e.sampler_checkpoint;
      finishMetrics(step);
      return;
    case "attempt_started":
      board.attempts.set(e.attempt, { dir: e.trial_dir, turns: [], status: "running" });
      return;
  }
  const attempt = board?.attempts.get(e.attempt);
  if (!attempt) return;
  if (e.event === "attempt_update") attempt.update = e;
  if (e.event === "prompt") {
    attempt.prompt = e.messages;
    attempt.renderer = e.renderer;
  }
  if (e.event === "turn") attempt.turns.push({ ...e, tools: [] });
  if (e.event === "tool") attempt.turns.find((t) => t.turn === e.turn)?.tools.push(e);
  if (e.event === "attempt_finished") {
    Object.assign(attempt, {
      status: e.status,
      reward: e.reward,
      placements: e.placements,
      reasoning: e.reasoning_tokens,
      frames: e.frames,
      files: e.files,
      reason: e.reason,
    });
  }
}

function el(tag, cls, ...children) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...children.filter((x) => x != null));
  return node;
}
function details(title, key, ...content) {
  const node = el("details", "board-info", el("summary", "", title), ...content);
  node.dataset.key = key;
  return node;
}
function select(items, value, action, name) {
  const node = el("select");
  node.setAttribute("aria-label", name);
  for (const [id, title] of items) {
    const opt = el("option", "", title);
    opt.value = id;
    opt.selected = String(id) === String(value);
    node.append(opt);
  }
  node.onchange = () => action(node.value);
  return node;
}
function facts(entries) {
  const list = el("dl", "facts");
  for (const [k, v] of entries) list.append(el("dt", "", k), el("dd", "", number(v)));
  return list;
}
function artifact(attempt, file) {
  const a = el("a", "", file.split("/").pop());
  a.href = "/artifact/" + (attempt.dir + "/" + file).split("/").map(encodeURIComponent).join("/");
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}
function boardView(board, turns) {
  const { size, regions, tiles } = board.puzzle;
  const values = new Map(),
    regionAt = new Map();
  regions.forEach((region, i) => region.cells.forEach((cell) => regionAt.set(cell, i)));
  for (const turn of turns)
    for (const tool of turn.tools) {
      if (tool.name !== "pips_place" || tool.result.exit_code !== 0) continue;
      const { tile, first_cell, second_cell } = tool.arguments;
      const [a, b] = tiles[Number(tile.slice(1)) - 1];
      values.set(first_cell, a);
      values.set(second_cell, b);
    }
  const grid = el("div", "board");
  // Crop empty exterior rows and columns, retaining the coordinates used by the agent.
  const cells = [...regionAt.keys()];
  const rows = cells.map((c) => Math.floor(c / size)),
    cols = cells.map((c) => c % size);
  grid.style.gridTemplateColumns =
    "repeat(" + (Math.max(...cols) - Math.min(...cols) + 1) + ", 1fr)";
  for (let r = Math.min(...rows); r <= Math.max(...rows); r++)
    for (let c = Math.min(...cols); c <= Math.max(...cols); c++) {
      const region = regionAt.get(r * size + c);
      if (region == null) {
        grid.append(el("span"));
        continue;
      }
      const coord = String.fromCharCode(65 + r) + (c + 1);
      const square = el(
        "div",
        "square",
        el("small", "", coord),
        el("b", "", String(values.get(coord) ?? "·")),
      );
      square.style.setProperty("--region", palette[region % palette.length]);
      square.title = coord + " · R" + (region + 1);
      grid.append(square);
    }
  const clues = el("ul", "clues");
  regions.forEach((r, i) =>
    clues.append(el("li", "", "R" + (i + 1) + " · " + r.rule + " " + (r.target ?? ""))),
  );
  return el(
    "div",
    "",
    grid,
    details(
      "Region clues and tiles",
      "clues",
      clues,
      el("p", "subtle", tiles.map(([a, b], i) => "T" + (i + 1) + " " + a + "|" + b).join(" · ")),
    ),
  );
}

// Each branch owns a stable key so incoming trace events preserve the reader's place.
// Build the contents only when opened; a long run can contain thousands of turns.
const expanded = new Set(["run", "step/1"]);
function branch(key, title, meta, body) {
  const node = el("details", "branch");
  const summary = el(
    "summary",
    "tree-row",
    el("span", "node-label", title),
    el("span", "node-meta", meta),
  );
  summary.dataset.key = key;
  const children = el("div", "children");
  node.append(summary, children);
  node.open = expanded.has(key);
  const populate = () => {
    if (node.open && !children.hasChildNodes()) children.append(body());
  };
  populate();
  node.addEventListener("toggle", () => {
    if (!node.isConnected) return;
    if (node.open) expanded.add(key);
    else expanded.delete(key);
    populate();
  });
  return node;
}

function turnView(board, attempt, index, key) {
  const t = attempt.turns[index];
  const calls = t.reply.tool_calls ?? [];
  const names = calls.map((c) => c.function.name);
  return branch(
    key,
    "Turn " + t.turn,
    [names.join(", ") || "reply", number(t.generated_tokens) + " tokens"]
      .filter(Boolean).join(" · "),
    () => {
      const view = el(
        "div",
        "leaf",
        boardView(board, attempt.turns.slice(0, index + 1)),
        el(
          "p",
          "subtle",
          number(t.prompt_tokens) +
            " prompt · " +
            number(t.generated_tokens) +
            " generated · " +
            t.stop_reason,
        ),
      );
      if (Number.isFinite(t.sampled_entropy_nats))
        view.append(el("p", "subtle",
          new Date(t.time).toLocaleTimeString() + " · sampled entropy " +
          number(t.sampled_entropy_nats) + " nats/token",
        ));
      if (t.reply.content) view.append(el("p", "message", t.reply.content));
      if (t.reply.reasoning_content)
        view.append(
          branch(key + "/reason", "Reasoning", "", () => el("pre", "", t.reply.reasoning_content)),
        );
      for (const call of calls) {
        const tool = t.tools.find((tool) => tool.call_id === call.id);
        const result = tool?.result;
        view.append(
          branch(
            key + "/" + call.id,
            call.function.name,
            result ? (result.exit_code === 0 ? "completed" : "error") : "requested",
            () =>
              el(
                "div",
                "",
                el("pre", "", call.function.arguments),
                result &&
                  el(
                    "pre",
                    "",
                    [result.stdout, result.stderr, result.error].filter(Boolean).join("\n"),
                  ),
              ),
          ),
        );
      }
      return view;
    },
  );
}

function attemptBranch(board, n, key) {
  const attempt = board.attempts.get(n);
  if (!attempt)
    return el("div", "tree-row waiting", "Attempt " + n, el("span", "node-meta", "queued"));
  const advantage = board.advantages?.[n - 1];
  const score = attempt.reward == null ? attempt.status : "reward " + number(attempt.reward);
  const meta = [score, board.trainingRewards && "training " + number(board.trainingRewards[n - 1]), advantage != null && "adv " + (advantage > 0 ? "+" : "") + number(advantage)]
    .filter(Boolean)
    .join(" · ");
  return branch(key, "Attempt " + n, meta, () => {
    const body = el("div");
    if (state.config.published && !attempt.turns.length) body.append(el("p", "subtle", "Scores only. For a turn replay, open step 1, board pips-14-099, attempt 1."));
    if (attempt.reason) body.append(el("p", "subtle", attempt.reason));
    if (attempt.update)
      body.append(facts([
        ["Mean change in log probability", attempt.update.logprob_delta],
        ["Weighted assistant tokens", attempt.update.tokens],
        ["Total absolute token weight", attempt.update.absolute_weight],
      ]));
    if (attempt.prompt)
      body.append(
        branch(key + "/prompt", "Instructions", attempt.renderer ?? "", () =>
          el(
            "div",
            "",
            ...attempt.prompt.map((m) =>
              el("div", "", el("h3", "", m.role), el("pre", "", m.content)),
            ),
          ),
        ),
      );
    attempt.turns.forEach((_, i) =>
      body.append(turnView(board, attempt, i, key + "/turn/" + (i + 1))),
    );
    if (attempt.placements != null)
      body.append(
        el(
          "p",
          "subtle",
          attempt.placements + " dominoes placed · " + attempt.turns.length + " turns",
        ),
      );
    if (attempt.frames?.length || attempt.files?.length)
      body.append(
        branch(key + "/files", "Harbor artifacts", "", () =>
          el(
            "div",
            "",
            el("p", "subtle", attempt.dir),
            el(
              "div",
              "files",
              ...[...(attempt.files ?? []), ...(attempt.frames ?? [])].map((f) =>
                artifact(attempt, f),
              ),
            ),
          ),
        ),
      );
    return body;
  });
}

function updateBranch(step, key) {
  const status = step.skipped
    ? "skipped"
    : step.applied
      ? "applied"
      : step.update
        ? "in progress"
        : "pending";
  return branch(key, "Weight update", status, () => {
    const body = el("div", "leaf");
    if (step.skipped) body.append(el("p", "", step.skipped));
    if (step.update)
      body.append(
        facts([
          ["Optimizer", step.update.optimizer],
          ["Loss", step.update.loss],
          ["Learning rate", step.update.learning_rate],
          ["Examples", step.update.examples],
          ["Training tokens", step.metrics?.["train/tokens"]],
          ["Post-update approx. KL", step.metrics?.["train/post_update_approx_kl"]],
        ]),
      );
    if (!step.update && !step.skipped)
      body.append(el("p", "subtle", "Waiting for scored attempts."));
    body.append(
      branch(key + "/policy", "Policy versions", "", () =>
        facts([
          ["Rollout policy", step.initial],
          ["Next policy", step.nextPolicy],
        ]),
      ),
    );
    return body;
  });
}
function stepBranch(step) {
  const key = "step/" + step.id;
  const reward = step.metrics?.["rollout/mean_reward"];
  const meta = [
    step.boards.size + " " + (step.boards.size === 1 ? "board" : "boards"),
    reward != null && "mean reward " + number(reward),
    step.evaluation
      ? (step.metrics ? "scored" : "running")
      : step.skipped
      ? "update skipped"
      : step.applied
        ? "update applied"
        : step.metrics
          ? null
          : "in progress",
  ]
    .filter(Boolean)
    .join(" · ");
  const title = step.evaluation ? "Evaluation · update " + step.initial : "Step " + step.id;
  return branch(key, title, meta, () => {
    const body = el("div");
    for (const board of step.boards.values()) {
      const id = key + "/" + board.name;
      body.append(
        branch(
          id,
          board.name,
          [
            board.selection,
            board.decision?.replaceAll("_", " "),
            board.baseline != null && (board.trainingRewards ? "training mean " : "board mean ") + number(board.baseline),
            board.history?.streak > 0 && "eligible at update " + board.history.eligible_at,
          ].filter(Boolean).join(" · "),
          () => {
            const attempts = el(
              "div",
              "",
              branch(id + "/board", "Starting board", board.puzzle.tiles.length + " dominoes", () =>
                boardView(board, []),
              ),
            );
            for (let n = 1; n <= step.attempts; n++)
              attempts.append(attemptBranch(board, n, id + "/" + n));
            return attempts;
          },
        ),
      );
    }
    if (!step.evaluation) body.append(updateBranch(step, key + "/update"));
    if (step.metrics)
      body.append(
        branch(key + "/metrics", "Step metrics", "", () => facts(Object.entries(step.metrics))),
      );
    return body;
  });
}
function goStep(id) {
  expanded.add("run");
  expanded.add("step/" + id);
  if (location.hash !== "#trace") location.hash = "trace";
  else render();
  requestAnimationFrame(() =>
    document.querySelector('[data-key="step/' + id + '"]')?.scrollIntoView({ block: "nearest" }),
  );
}
function tracePage() {
  const tree = branch(
    "run",
    state.config.model ?? "Training run",
    state.steps.size + " " + (state.steps.size === 1 ? "step" : "steps"),
    () => {
      const body = el("div");
      for (const step of state.steps.values()) body.append(stepBranch(step));
      if (!state.steps.size) body.append(el("p", "subtle", "Waiting for the first step…"));
      return body;
    },
  );
  return el("section", "tree", tree);
}

function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text != null) node.textContent = text;
  return node;
}
// A point keeps its source step so hovering a curve can lead back to the exact games.
const colors = ["#08786d", "#4163bb", "#bc631c", "#8960a7", "#b54159", "#507431"];
const percent = (v) => (v * 100).toFixed(1).replace(/\.0$/, "") + "%";
const compact = (v) =>
  Math.abs(v) >= 1000
    ? +(v / 1000).toFixed(1) + "k"
    : v && Math.abs(v) < 0.001
      ? v.toExponential(1)
      : String(+v.toPrecision(3));
let cohort = "all";

function line(name, color, points, options = {}) {
  return { name, color, points: points.filter((p) => Number.isFinite(p.y)), ...options };
}
function series(steps, key, name, color, options = {}) {
  return line(
    name,
    color,
    steps.map((step) => ({
      x: step.evaluation ? step.initial : step.id,
      y: step.metrics[key],
      step,
    })),
    options,
  );
}
function smoothed(steps, key) {
  const raw = series(steps, key, "Raw", "#98b9b4", { faint: true });
  let ema;
  const points = raw.points.map((p) => {
    ema = ema === undefined ? p.y : 0.2 * p.y + 0.8 * ema;
    return { ...p, y: ema };
  });
  return [raw, line("Smoothed", colors[0], points)];
}

function chart(title, subtitle, lines, options = {}) {
  const { rate = false, axis = "Batch", stacked = false, fixedTicks, shade } = options;
  const card = el("section", "chart", el("h3", "", title), el("p", "muted", subtitle));
  const data = lines.flatMap((l) => l.points);
  if (!data.length) {
    card.append(el("div", "empty-plot", options.empty ?? "Waiting for measurements…"));
    return card;
  }
  const xs = [...new Set(data.map((p) => p.x))].sort((a, b) => a - b);
  const first = xs[0],
    last = xs.at(-1);
  const left = 57,
    right = 475,
    top = 10,
    bottom = 153;
  const pad = stacked ? 0.5 : 0;
  const x = (n) =>
    first === last
      ? (left + right) / 2
      : left + ((right - left) * (n - first + pad)) / (last - first + 2 * pad);
  const max = rate ? 1 : Math.max(...data.map((p) => p.y), 0);
  const min = rate ? 0 : Math.min(...data.map((p) => p.y), 0);
  const span = max - min || 1;
  const y = (v) => bottom - ((bottom - top) * (v - min)) / span;
  const fmt = rate ? percent : compact;
  const plot = svg("svg", { viewBox: "0 0 500 186", role: "img", "aria-label": title + " by " + axis });
  if (shade != null && first < shade && shade <= last)
    plot.append(
      svg("rect", { x: x(shade), y: top, width: right - x(shade), height: bottom - top, fill: "#e9f5f1" }),
    );
  for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
    const value = min + span * fraction;
    plot.append(
      svg("line", { x1: left, x2: right, y1: y(value), y2: y(value), stroke: "#e5e8e6" }),
      svg("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, fmt(value)),
    );
  }
  const ticks =
    fixedTicks ??
    xs.filter(
      (_, i) =>
        i === xs.length - 1 || (i % Math.ceil(xs.length / 6) === 0 && xs.length - 1 - i >= xs.length / 10),
    );
  let previous = -Infinity;
  for (const n of ticks) {
    if (x(n) - previous < 30 || (n !== last && x(last) - x(n) < 30)) continue;
    plot.append(svg("text", { x: x(n), y: 174, "text-anchor": "middle" }, compact(n)));
    previous = x(n);
  }

  const legend = el("div", "legend");
  const grouped = new Map(xs.map((n) => [n, []]));
  const sums = new Map();
  for (const l of lines) {
    const label = el("span", "legend-item", l.name);
    label.style.setProperty("--series", l.color);
    if (l.dashed) label.classList.add("dashed");
    legend.append(label);
    if (!stacked) {
      const path = l.points
        .map((p, i) => {
          // A batch with no losses has no mean loss length. Leave a gap in that curve.
          const gap = i === 0 || (axis === "Batch" && p.x > l.points[i - 1].x + 1);
          return (gap ? "M" : "L") + x(p.x) + " " + y(p.y);
        })
        .join(" ");
      plot.append(
        svg("path", {
          d: path,
          fill: "none",
          stroke: l.color,
          "stroke-linejoin": "round",
          "stroke-width": l.faint ? 1.3 : 2.3,
          "stroke-dasharray": l.dashed ? "5 4" : "none",
        }),
      );
    }
    for (const p of l.points) {
      grouped.get(p.x).push({ ...p, series: l });
      if (stacked) {
        const start = sums.get(p.x) ?? 0;
        const w = Math.min(46, ((right - left) / (last - first + 1)) * 0.88);
        plot.append(
          svg("rect", {
            x: x(p.x) - w / 2,
            y: y(start + p.y),
            width: w,
            height: Math.max(0, y(start) - y(start + p.y)),
            fill: l.color,
          }),
        );
        sums.set(p.x, start + p.y);
      } else if (l.points.length <= 32 || p === l.points.at(-1)) {
        const hollow = p.step.small && axis === "Update";
        plot.append(
          svg("circle", {
            cx: x(p.x),
            cy: y(p.y),
            r: l.faint ? 1.8 : 3.1,
            stroke: l.color,
            "stroke-width": 1.6,
            fill: hollow ? "white" : l.color,
          }),
        );
      }
    }
  }

  // Read every series at the nearest x, including overlapping points.
  const cursorLine = svg("line", {
    y1: top,
    y2: bottom,
    stroke: "#84918d",
    "stroke-dasharray": "3 3",
    visibility: "hidden",
  });
  const hint = el("div", "readout");
  function inspect(n, active) {
    const values = grouped.get(n);
    cursorLine.setAttribute("visibility", active ? "visible" : "hidden");
    cursorLine.setAttribute("x1", x(n));
    cursorLine.setAttribute("x2", x(n));
    hint.replaceChildren(el("span", "axis-label", axis + " " + number(n)));
    for (const p of values) {
      const button = el("button", "value-link", p.series.name + " " + (rate ? percent(p.y) : number(p.y)));
      button.style.color = p.series.color;
      button.title = "Open " + (p.step.evaluation ? "evaluation " + p.step.initial : "batch " + p.step.id);
      button.onclick = () => goStep(p.step.id);
      hint.append(button);
    }
  }
  inspect(last, false);
  plot.append(cursorLine);
  for (const [i, n] of xs.entries()) {
    const a = i ? (x(xs[i - 1]) + x(n)) / 2 : left;
    const b = i + 1 < xs.length ? (x(xs[i + 1]) + x(n)) / 2 : right;
    const zone = svg("rect", { x: a, y: top, width: b - a, height: bottom - top, fill: "transparent" });
    zone.onpointerenter = () => inspect(n, true);
    zone.onclick = (ev) => {
      const pos =
        ((ev.clientY - plot.getBoundingClientRect().top) * 186) / plot.getBoundingClientRect().height;
      const nearest = grouped
        .get(n)
        .reduce((a, b) => (Math.abs(y(a.y) - pos) < Math.abs(y(b.y) - pos) ? a : b));
      goStep(nearest.step.id);
    };
    plot.append(zone);
  }
  card.onpointerleave = () => inspect(last, false);
  card.append(legend, plot, hint);
  return card;
}

function finishMetrics(step) {
  const schedule = state.config.eval_boards_per_size ?? {};
  if (step.evaluation) step.small = schedule[step.initial] < Math.max(...Object.values(schedule));
}

function diagnostics(steps, evaluations) {
  const keys = [...new Set(steps.flatMap((s) => Object.keys(s.metrics)))].sort();
  const body = el("div", "stack");
  const latest = steps.at(-1)?.metrics;
  const grad = keys.find((k) => /grad(ient)?[\s_/-]*norm/i.test(k));
  const entries = [
    ["Mean within-board reward variance", "rollout/mean_board_reward_variance"],
    ["Timeout rate", "rollout/timeout_rate"],
    ["Dead ends", "rollout/dead_end_rate"],
    ["Truncation rate", "rollout/truncation_rate"],
    ["Zero placements", "rollout/zero_placement_rate"],
    ["Excluded games", "rollout/excluded"],
    ["Games per hour", "time/games_per_hour"],
    ["Adam learning rate", "train/learning_rate"],
    ["Gradient norm", grad],
    ["Pre-update mismatch", "mismatch/all/fraction_outside_0.8_1.2"],
  ];
  const measured = steps.filter((s) => Number.isFinite(s.metrics["train/effective_boards"]));
  if (measured.length) {
    const metric = (name, key, color) => series(measured, "train/" + key, name, colors[color]);
    body.append(
      el("h3", "", "After the weight update"),
      el("p", "muted", "Positive values mean the sampled tokens became more likely. These measurements use the games that trained the model."),
      el("div", "charts",
        chart("Log probability by outcome", "Mean change in nats per trained token", [
          metric("Wins", "logprob_delta/win", 0), metric("Losses", "logprob_delta/loss", 2),
        ]),
        chart("Log probability by action", "Mean change in nats per trained token", [
          metric("Reasoning", "logprob_delta/reasoning", 1), metric("Tool calls", "logprob_delta/tool", 3),
        ]),
        chart("Update direction", "Positive means the update followed the advantages on balance", [
          metric("Advantage-weighted change", "advantage_weighted_logprob_delta", 0),
        ]),
        chart("Winning games reinforced", "Share with higher mean log probability after Adam", [
          metric("Wins reinforced", "wins_reinforced", 0),
        ], {rate: true}),
        chart("Board diversity", "Effective count accounts for unequal token weights", [
          series(measured, "sampling/boards_retained", "Retained", colors[1]),
          metric("Effective", "effective_boards", 0),
        ]),
        chart("Largest board share", "Share of absolute token weight from a single board", [
          metric("Largest share", "largest_board_share", 2),
        ], {rate: true}),
      ),
    );
  }
  if (latest) {
    body.append(
      facts(
        entries.map(([name, k]) => [
          name,
          !k
            ? "Not reported"
            : Number.isFinite(latest[k]) && (k.endsWith("rate") || k.startsWith("mismatch/"))
              ? percent(latest[k])
              : latest[k],
        ]),
      ),
    );
    const key = keys.includes(selectedMetric)
      ? selectedMetric
      : keys.includes("rollout/mean_board_reward_variance")
        ? "rollout/mean_board_reward_variance"
        : keys[0];
    const picker = select(
      keys.map((k) => [k, k]),
      key,
      (k) => {
        selectedMetric = k;
        render();
      },
      "Training metric",
    );
    body.append(
      el("div", "row spread", el("h3", "", "Explore training metrics"), picker),
      chart(key, "By training batch", [series(steps, key, "Value", colors[0])]),
    );
  }
  for (const s of evaluations)
    body.append(
      branch("eval-metrics/" + s.id, "Evaluation · update " + s.initial, s.boards.size + " boards", () =>
        facts(Object.entries(s.metrics)),
      ),
    );
  if (state.summary) body.append(facts(Object.entries(state.summary)));
  return body;
}

function metricsPage() {
  const complete = [...state.steps.values()].filter((s) => s.metrics);
  const steps = complete.filter((s) => !s.evaluation);
  const evaluations = complete.filter((s) => s.evaluation);
  const page = el("div", "dashboard stack");
  const sizes =
    state.config.test_sizes ??
    [...new Set(evaluations.flatMap((s) => [...s.boards.values()].map((b) => b.puzzle.tiles.length)))].sort(
      (a, b) => a - b,
    );
  const split = state.config.train_sizes;
  const latest = evaluations.at(-1);
  const attempts = latest?.attempts ?? state.config.eval_attempts ?? 2;
  const evalBoardCount = latest?.metrics["eval/all/boards"];
  const mixedEvaluationSizes = evaluations.some((step) => step.small);
  const top = el(
    "div",
    "row spread",
    el(
      "div",
      "",
      el("h2", "", "Training metrics"),
      el(
        "p",
        "muted",
        (state.config.model?.split("/").at(-1).split(":")[0] ?? "Pips") +
          (state.config.evaluation_only
            ? " · Full evaluation"
            : " · " + steps.length + " batches · " + (steps.at(-1)?.nextPolicy ?? 0) + " updates") +
          (evalBoardCount ? " · " + evalBoardCount + " boards at latest evaluation" : ""),
      ),
    ),
  );
  if (latest?.metrics["eval/unseen/boards"]) {
    top.append(
      select(
        [
          ["all", "All evaluation sizes"],
          ["seen", "Training sizes · " + sizes.filter((n) => split.includes(n)).join(", ")],
          ["unseen", "Unseen sizes · " + sizes.filter((n) => !split.includes(n)).join(", ")],
        ],
        cohort,
        (value) => {
          cohort = value;
          render();
        },
        "Evaluation sizes",
      ),
    );
  }
  page.append(top);
  const prefix = "eval/" + cohort + "/";
  const shown = sizes.filter((n) => cohort === "all" || (cohort === "seen") === split.includes(n));
  const evalLines = (fn) =>
    evaluations.map((s, i) => line("U" + s.initial, colors[i % colors.length], fn(s), { dashed: s.small }));
  const rates = { rate: true };
  const bySize = evalLines((s) =>
    shown.map((n) => ({ x: n, y: s.metrics["size/" + n + "/solve_rate"], step: s })),
  );
  const byBudget = evalLines((s) =>
    Object.entries(s.metrics)
      .filter(([k]) => k.startsWith(prefix + "solved_by_"))
      .map(([k, y]) => ({ x: Number(k.split("_").at(-1)), y, step: s }))
      .sort((a, b) => a.x - b.x),
  );
  const signal = [
    ["rollout/fraction_boards_with_signal", "Mixed", colors[0]],
    ["sampling/all_success_fraction", "All wins", "#87bfb4"],
    ["sampling/all_failure_fraction", "All losses", "#cc7841"],
    ["sampling/incomplete_fraction", "Incomplete", "#b7b9c3"],
  ].map(([k, name, c]) => series(steps, k, name, c));
  const kl = steps
    .filter((s) => Number.isFinite(s.metrics["train/post_update_approx_kl"]))
    .map((s) => ({
      x: s.nextPolicy,
      y: s.metrics["train/post_update_approx_kl"],
      step: s,
    }));
  const grid = el(
    "div",
    "charts",
    chart(
      "Training reward",
      "Mean binary reward before filtering · scored games",
      smoothed(steps, "rollout/mean_reward"),
      rates,
    ),
    chart(
      "Evaluation performance",
      state.config.published
        ? "Verified scores · 14 verifier timeouts recovered from saved moves at update 225"
        : "Single attempt, at least one win, and wins on every attempt · missing scores count as losses",
      [
        series(evaluations, prefix + "pass@1", "Pass@1", colors[0]),
        series(evaluations, prefix + "pass@" + attempts, "Pass@" + attempts, colors[1]),
        series(evaluations, prefix + "pass^" + attempts, "Pass^" + attempts, colors[2]),
      ],
      { rate: true, axis: "Update" },
    ),
    chart(
      "Solve rate by board size",
      split && cohort === "all"
        ? "Shading marks test-only sizes" + (mixedEvaluationSizes ? " · dashed lines use fewer boards" : "")
        : "Share of all attempts solved at each board size",
      bySize,
      {
        rate: true,
        axis: "Dominoes",
        fixedTicks: shown,
        shade: split && cohort === "all" ? Math.max(...split) + 1 : null,
      },
    ),
    chart("Response length", "Mean generated tokens per scored game", [
      series(steps, "rollout/avg_generated_tokens_per_attempt", "All", colors[1]),
      series(steps, "rollout/mean_tokens_win", "Wins", colors[0]),
      series(steps, "rollout/mean_tokens_loss", "Losses", colors[2]),
    ]),
    chart(
      "Reasoning efficiency",
      "Share solved within each reasoning-token budget · all attempts",
      byBudget,
      { rate: true, axis: "Tokens", fixedTicks: [0, 16000, 32000, 48000, 64000] },
    ),
    chart("Forced placements", "Share of games with a forced tool header",
      smoothed(steps, "rollout/forced_game_rate"), rates),
    chart("Dead ends", "Share of scored games that reached an unsolvable state",
      smoothed(steps, "rollout/dead_end_rate"), rates),
    chart(
      "Entropy",
      "Mean sampled surprisal · nats per generated token",
      smoothed(steps, "rollout/sampled_entropy_nats"),
    ),
    chart("Learning signal", "Share of boards by outcome · before filtering", signal, {
      rate: true,
      stacked: true,
    }),
    chart(
      "Policy update magnitude",
      "Approximate KL on assistant tokens · applied updates only",
      [line("Approx. KL", colors[1], kl)],
      { axis: "Update" },
    ),
  );
  page.append(
    grid,
    el(
      "p",
      "muted",
      "Smoothed lines use an exponential average (α = 0.2). U = update." +
        (mixedEvaluationSizes ? " Hollow markers indicate smaller evaluations." : "") +
        " Select a point to open its trace.",
    ),
    branch("diagnostics", "Diagnostics", "Update direction, board diversity, failure modes and throughput", () =>
      diagnostics(steps, evaluations),
    ),
  );
  return page;
}

function render() {
  const focused = document.activeElement?.dataset.key;
  // Native disclosures inside board diagrams can also be open during a live refresh.
  const shown = [...app.querySelectorAll(".board-info[open]")].map(
    (n) => n.closest(".branch").querySelector("summary").dataset.key,
  );
  const metrics = location.hash === "#metrics";
  for (const a of document.querySelectorAll("nav a"))
    a.classList.toggle("active", a.hash === (metrics ? "#metrics" : "#trace"));
  document.querySelector("#status").textContent = state.phase;
  app.replaceChildren();
  if (state.error) app.append(el("p", "error", state.error));
  app.append(metrics ? metricsPage() : tracePage());
  for (const d of app.querySelectorAll(".board-info")) {
    d.open = shown.includes(d.closest(".branch").querySelector("summary").dataset.key);
  }
  if (focused)
    [...app.querySelectorAll("summary[data-key]")]
      .find((n) => n.dataset.key === focused)
      ?.focus({ preventScroll: true });
}

let cursor = 0;
async function poll() {
  let delay = 1000;
  try {
    const response = await fetch("/events?after=" + cursor, { cache: "no-store" });
    if (!response.ok) throw Error("Trace request failed (" + response.status + ")");
    const batch = await response.json();
    for (const event of batch.events) ingest(event);
    cursor = batch.after;
    if (batch.complete) delay = null;
    // Keep the charts interactive while individual game events stream in.
    const changed = batch.events.some(e => e.event.startsWith("run_") || e.event === "step_finished");
    if (batch.events.length && (location.hash !== "#metrics" || changed)) render();
    if (batch.events.length === 128) delay = 0;
    notice.hidden = true;
  } catch (error) {
    notice.hidden = false;
    notice.textContent = error.message + " · reconnecting";
    delay = 2500;
  } finally {
    if (delay !== null) setTimeout(poll, delay);
  }
}
window.addEventListener("hashchange", render);
render();
poll();
