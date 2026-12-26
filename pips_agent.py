"""Play one Pips game through Harbor's two tools.

PipsAgent.run() alternates between Inkling replies and CLI observations.
The chat messages drive tool use. The trajectory keeps the exact token IDs
and log probabilities that train.pack() needs to compute the loss.
"""

import json
import math
import re
import shlex

import tinker
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    ToolCall,
    Trajectory,
)
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import ToolSpec
from tinker_cookbook.third_party.openai_compat import (
    openai_messages_to_tinker,
    tinker_messages_to_openai,
)

INKLING = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

SYSTEM_PROMPT = (
    "Play Pips using the provided tools. Call pips_show for `pips show`. "
    "Call pips_place with tile, first_cell, and second_cell for `pips place`. "
    "Read each tool result before choosing the next move."
)
PLACE_PROPERTIES = {
    "tile": {"type": "string", "pattern": r"^T[1-9][0-9]{0,2}$"},
    "first_cell": {"type": "string", "pattern": r"^[A-Z][1-9][0-9]?$"},
    "second_cell": {"type": "string", "pattern": r"^[A-Z][1-9][0-9]?$"},
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "pips_show",
            "description": "Show the board, region clues, and remaining tiles.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pips_place",
            "description": (
                "Place one domino. first_cell gets the left value and second_cell gets "
                "the right value. The cells must share an edge."
            ),
            "parameters": {
                "type": "object",
                "properties": PLACE_PROPERTIES,
                "required": ["tile", "first_cell", "second_cell"],
                "additionalProperties": False,
            },
        },
    },
]


class PipsAgent(BaseAgent):
    """Play one game and write its assistant tokens and tool results to an ATIF trajectory."""

    capabilities = AgentCapabilities(atif=True)
    inkling_effort = 0.1
    temperature = 1.0

    def __init__(self, *args, model: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampling_client: tinker.SamplingClient | None = None
        self.trace_event = None  # The trainer attaches a callback for its live trace.

        self.model = model or self.model_name or INKLING
        if self.model != INKLING:
            raise ValueError(f"This agent uses the Inkling renderer. Expected {INKLING}.")
        self.context_window = 65_536
        self.system_prompt = SYSTEM_PROMPT
        self.tools = TOOLS

    @staticmethod
    def name() -> str:
        return "pips-agent"

    def version(self) -> str | None:
        return "1.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        if self.sampling_client is None:
            raise ValueError("Attach a Tinker sampling client before running the trial.")

        self.renderer_name = model_info.get_recommended_renderer_name(self.model)
        tokenizer = tokenizer_utils.get_tokenizer(self.model)
        self.renderer = get_renderer(self.renderer_name, tokenizer, model_name=self.model)

        # Each rendering starts with the same effort header. Keep it just once
        # so the next prompt contains the exact tokens of every earlier turn.
        self.render_options = {"effort": self.inkling_effort}
        self.effort_header = self.renderer.build_generation_prompt(
            [], **self.render_options
        ).to_ints()
        if not self.effort_header:
            raise ValueError("Missing Inkling effort header")
        self.renderer_name += f"_effort_{self.inkling_effort}"
        self.conversation_prefix = self.renderer.create_conversation_prefix_with_tools(
            [ToolSpec(**tool["function"]) for tool in self.tools],
            system_prompt=self.system_prompt,
        )
        self.sampling_params = tinker.SamplingParams(
            max_tokens=self.context_window,
            temperature=self.temperature,
            stop=self.renderer.get_stop_sequences(),
        )

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        """Alternate model replies and game observations until either side stops."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": instruction},
        ]
        if self.trace_event:
            self.trace_event("prompt", messages=messages, renderer=self.renderer_name)
        steps = [
            Step(step_id=1, source="system", message=self.system_prompt),
            Step(step_id=2, source="user", message=instruction),
        ]
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        try:
            with (
                (self.logs_dir / "model-responses.jsonl").open("w", encoding="utf-8") as model_log,
                (self.logs_dir / "pips-agent.jsonl").open("w", encoding="utf-8") as tool_log,
            ):
                prompt = None
                while True:
                    completion = await self._sample_turn(messages, prompt)
                    print(json.dumps(completion), file=model_log, flush=True)

                    reply = completion["choices"][0]["message"]
                    messages.append(reply)
                    step = self._record_reply(completion, context, len(steps) + 1)
                    steps.append(step)

                    calls = reply.get("tool_calls") or []
                    if not calls:
                        return
                    game_over = await self._run_tools(calls, environment, step, messages, tool_log)
                    if game_over:
                        return
                    # Each completed tool call appended one observation.
                    observations = messages[-len(calls) :]
                    prompt = self._next_prompt(completion["usage"], observations)
        finally:
            # A timeout may interrupt a turn. Keep the steps that already completed.
            self._save_trajectory(steps, context)

    async def _sample_turn(
        self, messages: list[dict], prompt: tinker.ModelInput | None = None
    ) -> dict:
        """Sample a native Tinker turn and return a Chat Completions-shaped reply."""
        # The prefix already contains the system prompt and tool definitions.
        if prompt is None:
            prompt = self.renderer.build_generation_prompt(
                self.conversation_prefix + openai_messages_to_tinker(messages[1:]),
                **self.render_options,
            )
        remaining_tokens = self.context_window - prompt.length
        if remaining_tokens <= 0:
            raise ValueError("The prompt fills the model's context window.")
        sampling_params = self.sampling_params.model_copy(update={"max_tokens": remaining_tokens})
        response = await self.sampling_client.sample(
            prompt, num_samples=1, sampling_params=sampling_params
        )
        sample = response.sequences[0]
        prompt_ids = prompt.to_ints()
        completion_tokens = sample.tokens
        logprobs = sample.logprobs
        if (
            not completion_tokens
            or logprobs is None
            or len(logprobs) != len(completion_tokens)
            or not all(math.isfinite(value) for value in logprobs)
        ):
            raise ValueError("Tinker returned incomplete or invalid token log probabilities.")

        parsed, termination = self.renderer.parse_response(completion_tokens)
        reply = tinker_messages_to_openai([parsed])["messages"][0]

        # A truncated response may contain a partial tool call. Never execute it.
        if not termination.is_clean:
            reply.pop("tool_calls", None)

        for index, call in enumerate(reply.get("tool_calls", [])):
            call["id"] = f"call_{len(messages)}_{index}"

        forced_spans = getattr(sample, "forced_spans", None)
        return {
            "choices": [{"message": reply}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(completion_tokens),
                "prompt_token_ids": prompt_ids,
                "completion_token_ids": completion_tokens,
                "logprobs": logprobs,
            },
            "stop_reason": sample.stop_reason,
            **({"forced_spans": forced_spans} if forced_spans else {}),
            "parse_termination": termination.value,
        }

    def _next_prompt(self, usage: dict, tool_messages: list[dict]) -> tinker.ModelInput:
        """Append new observations without re-tokenizing earlier turns."""
        # Re-rendering the full conversation could change whitespace in sampled tool JSON.
        new_tools = openai_messages_to_tinker(tool_messages)
        suffix = self.renderer.build_generation_prompt(new_tools, **self.render_options).to_ints()
        if suffix[: len(self.effort_header)] != self.effort_header:
            raise ValueError("Unexpected tool message header")
        suffix = suffix[len(self.effort_header) :]
        return tinker.ModelInput.from_ints(
            usage["prompt_token_ids"] + usage["completion_token_ids"] + suffix
        )

    async def _run_tools(self, calls, environment, step, messages, tool_log) -> bool:
        """Attach each result to its call and stop as soon as the server ends the game."""
        step.tool_calls = []
        step.observation = Observation(results=[])
        for call in calls:
            function = call["function"]
            call_id = call["id"]
            arguments = self.parse_tool_arguments(function.get("arguments"))
            step.tool_calls.append(
                ToolCall(
                    tool_call_id=call_id,
                    function_name=function["name"],
                    arguments=arguments if arguments is not None else {},
                )
            )

            result = await self._execute_tool(environment, function["name"], arguments)
            if self.trace_event:
                self.trace_event(
                    "tool",
                    turn=step.step_id - 2,
                    call_id=call_id,
                    name=function["name"],
                    arguments=arguments,
                    result=result,
                )
            content = json.dumps(result)
            step.observation.results.append(
                ObservationResult(source_call_id=call_id, content=content)
            )
            messages.append(
                {
                    "role": "tool",
                    "name": function["name"],
                    "tool_call_id": call_id,
                    "content": content,
                }
            )
            print(json.dumps({"tool": function, "result": result}), file=tool_log, flush=True)

            if any(line.startswith("Game over.") for line in result.get("stdout", "").splitlines()):
                return True

        return False

    async def _execute_tool(
        self, environment: BaseEnvironment, tool_name: str, tool_args: dict | None
    ) -> dict:
        """Translate the two allowed tool calls into validated CLI commands."""
        if not isinstance(tool_args, dict):
            return {"error": "Tool arguments must be a JSON object."}

        # Only these two commands may cross from model output into the container.
        if tool_name == "pips_show" and not tool_args:
            command = "/usr/local/bin/pips show"
        elif tool_name == "pips_place":
            if tool_args.keys() != PLACE_PROPERTIES.keys() or any(
                not isinstance(tool_args[key], str)
                or not re.fullmatch(schema["pattern"], tool_args[key])
                for key, schema in PLACE_PROPERTIES.items()
            ):
                return {"error": "Pass a tile ID and two cells, for example T1, A2, B2."}

            command = shlex.join(
                [
                    "/usr/local/bin/pips",
                    "place",
                    tool_args["tile"],
                    tool_args["first_cell"],
                    tool_args["second_cell"],
                ]
            )
        else:
            return {"error": "Use pips_show with no arguments or pips_place."}

        result = await environment.exec(command, timeout_sec=35)
        return {
            "exit_code": result.return_code,
            "stdout": result.stdout or "",
            "stderr": result.stderr or "",
        }

    @staticmethod
    def parse_tool_arguments(raw_arguments: str | None) -> dict | None:
        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            return None
        return arguments if isinstance(arguments, dict) else None

    def _record_reply(self, completion: dict, context: AgentContext, step_id: int) -> Step:
        """Record one generation. Steps 1 and 2 hold the system and user messages."""
        reply = completion["choices"][0]["message"]
        usage = completion["usage"]
        context.n_input_tokens = (context.n_input_tokens or 0) + usage["prompt_tokens"]
        context.n_output_tokens = (context.n_output_tokens or 0) + usage["completion_tokens"]

        # Inserted headers have zero log probability. Exclude them from the token count too.
        forced_spans = completion.get("forced_spans", [])
        sampled_count = len(usage["logprobs"]) - sum(end - start for start, end in forced_spans)
        span_metadata = {"forced_spans": forced_spans} if forced_spans else {}
        entropy = -math.fsum(usage["logprobs"]) / sampled_count
        step = Step(
            step_id=step_id,
            source="agent",
            message=reply.get("content") or "",
            reasoning_content=reply.get("reasoning_content"),
            llm_call_count=1,
            metrics=Metrics(
                **usage,
                extra={
                    "sampled_entropy_nats": entropy,
                    "stop_reason": completion["stop_reason"],
                    "renderer": self.renderer_name,
                    **span_metadata,
                },
            ),
        )
        if self.trace_event:
            self.trace_event(
                "turn",
                turn=step_id - 2,
                reply=reply,
                prompt_tokens=usage["prompt_tokens"],
                generated_tokens=usage["completion_tokens"],
                sampled_entropy_nats=entropy,
                **span_metadata,
                stop_reason=completion["stop_reason"],
                parse_termination=completion["parse_termination"],
            )

        return step

    def _save_trajectory(self, steps: list[Step], context: AgentContext) -> None:
        """Write the completed steps atomically for evaluate.read_game()."""
        trajectory = Trajectory(
            session_id=self.session_id,
            agent=Agent(
                name=self.name(),
                version=self.version(),
                model_name=self.model,
                tool_definitions=self.tools,
            ),
            steps=steps,
            final_metrics=FinalMetrics(
                total_prompt_tokens=context.n_input_tokens,
                total_completion_tokens=context.n_output_tokens,
                total_steps=len(steps),
            ),
        )
        path = self.logs_dir / "trajectory.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(trajectory.model_dump_json(exclude_none=True), encoding="utf-8")
        temporary.replace(path)
