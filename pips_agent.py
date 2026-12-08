import json
import math
import re
import shlex

import tinker
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import ToolSpec
from tinker_cookbook.third_party.openai_compat import (
    openai_messages_to_tinker,
    tinker_messages_to_openai,
)
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.agents.capabilities import AgentCapabilities
from harbor.models.trajectories import (
    Agent, FinalMetrics, Metrics, Observation, ObservationResult,
    Step, ToolCall, Trajectory,
)

INKLING = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


class PipsAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)
    inkling_effort = 0.2

    def __init__(self, *args, model: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampling_client: tinker.SamplingClient | None = None
        self.trace_event = None  # The trainer attaches a callback for its live trace.

        self.model = model or self.model_name
        if not self.model:
            raise ValueError("Provide a Tinker model in the Harbor agent config.")

        self.context_window = 32_768 if self.model == "openai/gpt-oss-20b" else None
        if self.model == "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16":
            self.context_window = 60_000
        if self.model == INKLING:
            self.context_window = 65_536
        self.max_tokens = self.context_window or 4096
        self.temperature = 1.0
        self.system_prompt = (
            "Play Pips using the provided tools. Call pips_show for `pips show`. "
            "Call pips_place with tile, first_cell, and second_cell for `pips place`. "
            "Read each tool result before choosing the next move."
        )
        self.tools = [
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
                        "properties": {
                            "tile": {"type": "string", "pattern": r"^T[1-9][0-9]{0,2}$"},
                            "first_cell": {"type": "string", "pattern": r"^[A-Z][1-9][0-9]?$"},
                            "second_cell": {"type": "string", "pattern": r"^[A-Z][1-9][0-9]?$"},
                        },
                        "required": ["tile", "first_cell", "second_cell"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    @staticmethod
    def name() -> str:
        return "pips-agent"

    def version(self) -> str | None:
        return "1.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        if self.sampling_client is None:
            raise ValueError("Attach a Tinker sampling client before running the trial.")

        renderer_name = (
            "gpt_oss_low_reasoning"
            if self.model == "openai/gpt-oss-20b"
            else model_info.get_recommended_renderer_name(self.model)
        )
        self.renderer_name = renderer_name
        tokenizer = tokenizer_utils.get_tokenizer(self.model)
        self.renderer = get_renderer(renderer_name, tokenizer, model_name=self.model)
        # Render only new tool messages after the initial prompt.
        self.tool_renderer = None
        self.tool_prefix = []
        self.render_options = {}
        if self.model == INKLING:
            # Each standalone rendering inserts the effort header. Keep it once,
            # then append only tool messages after the actual sampled IDs.
            self.render_options = {"effort": self.inkling_effort}
            self.tool_renderer = self.renderer
            self.tool_prefix = self.renderer.build_generation_prompt([], **self.render_options).to_ints()
            if not self.tool_prefix:
                raise ValueError("Missing Inkling effort header")
            self.renderer_name += f"_effort_{self.inkling_effort}"
        if renderer_name == "nemotron3_ultra":
            self.tool_renderer = self.renderer
            # A standalone tool reply gets an empty system message. Strip
            # that header but keep the newline after the sampled <|im_end|>.
            self.tool_prefix = tokenizer.encode("<|im_start|>system\n<|im_end|>", add_special_tokens=False)
        if renderer_name.startswith("gpt_oss_"):
            self.tool_renderer = get_renderer("gpt_oss_no_sysprompt", tokenizer, model_name=self.model)
        self.prefix = self.renderer.create_conversation_prefix_with_tools(
            [ToolSpec(**tool["function"]) for tool in self.tools],
            system_prompt=self.system_prompt,
        )
        self.sampling_params = tinker.SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=self.renderer.get_stop_sequences(),
        )

    async def run(self, instruction, environment, context):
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
                    completion = await self._send_chat_completions_request(messages, prompt)
                    print(json.dumps(completion), file=model_log, flush=True)

                    reply = completion["choices"][0]["message"]
                    usage = completion["usage"]
                    messages.append(reply)

                    context.n_input_tokens = (context.n_input_tokens or 0) + usage["prompt_tokens"]
                    context.n_output_tokens = (context.n_output_tokens or 0) + usage["completion_tokens"]

                    # One sampled token gives one surprisal observation. Its mean
                    # estimates entropy across the generated positions in this turn.
                    entropy = -math.fsum(usage["logprobs"]) / len(usage["logprobs"])
                    step = Step(
                        step_id=len(steps) + 1,
                        source="agent",
                        message=reply.get("content") or "",
                        reasoning_content=reply.get("reasoning_content"),
                        llm_call_count=1,
                        metrics=Metrics(**usage, extra={
                            "sampled_entropy_nats": entropy,
                            "stop_reason": completion["stop_reason"],
                            "renderer": self.renderer_name,
                        }),
                    )
                    steps.append(step)
                    if self.trace_event:
                        self.trace_event(
                            "turn", turn=step.step_id - 2, reply=reply,
                            prompt_tokens=usage["prompt_tokens"], generated_tokens=usage["completion_tokens"],
                            sampled_entropy_nats=entropy,
                            stop_reason=completion["stop_reason"], parse_termination=completion["parse_termination"],
                        )

                    calls = reply.get("tool_calls") or []
                    if not calls:
                        return

                    step.tool_calls = []
                    step.observation = Observation(results=[])
                    for call in calls:
                        function = call["function"]
                        call_id = call["id"]
                        args = self.parse_tool_arguments(function.get("arguments"))
                        step.tool_calls.append(ToolCall(
                            tool_call_id=call_id,
                            function_name=function["name"],
                            arguments=args if args is not None else {},
                        ))

                        result = await self._execute_tool(environment, function["name"], args)
                        if self.trace_event:
                            self.trace_event("tool", turn=step.step_id - 2, call_id=call_id,
                                             name=function["name"], arguments=args, result=result)
                        content = json.dumps(result)
                        step.observation.results.append(
                            ObservationResult(source_call_id=call_id, content=content)
                        )
                        messages.append({
                            "role": "tool",
                            "name": function["name"],
                            "tool_call_id": call_id,
                            "content": content,
                        })
                        print(json.dumps({"tool": function, "result": result}), file=tool_log, flush=True)

                        if any(line.startswith("Game over.") for line in result.get("stdout", "").splitlines()):
                            return

                    if self.tool_renderer is not None:
                        # Preserve the assistant's sampled representation of the call.
                        # The suffix contains the tool replies and next assistant header.
                        new_tools = openai_messages_to_tinker(messages[-len(calls):])
                        suffix = self.tool_renderer.build_generation_prompt(new_tools, **self.render_options).to_ints()
                        if suffix[:len(self.tool_prefix)] != self.tool_prefix:
                            raise ValueError("Unexpected tool message header")
                        suffix = suffix[len(self.tool_prefix):]
                        prompt = tinker.ModelInput.from_ints(
                            usage["prompt_token_ids"] + usage["completion_token_ids"] + suffix
                        )
        finally:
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


    async def _send_chat_completions_request(
        self, messages: list[dict], prompt: tinker.ModelInput | None = None
    ) -> dict:
        """Sample a native Tinker turn and return a Chat Completions-shaped reply."""
        # The prefix already contains the system prompt and tool definitions.
        if prompt is None:
            prompt = self.renderer.build_generation_prompt(
                self.prefix + openai_messages_to_tinker(messages[1:]), **self.render_options
            )
        sampling_params = self.sampling_params
        if self.context_window is not None:
            remaining_tokens = self.context_window - prompt.length
            if remaining_tokens <= 0:
                raise ValueError("The prompt fills the model's context window.")
            sampling_params = sampling_params.model_copy(
                update={"max_tokens": min(self.max_tokens, remaining_tokens)}
            )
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

        # this block prevents us from executing tool calls on a malformed response
        if not termination.is_clean:
            reply.pop("tool_calls", None)

        for index, call in enumerate(reply.get("tool_calls", [])):
            call["id"] = f"call_{len(messages)}_{index}"

        # return an object that behaves like a chat completions response
        completion = {
            "choices": [{"message": reply}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(completion_tokens),
                "prompt_token_ids": prompt_ids,
                "completion_token_ids": completion_tokens,
                "logprobs": logprobs,
            },
            "stop_reason": sample.stop_reason,
            "parse_termination": termination.value,
        }
        return completion

    # This method actually runs the pips cli based on the tool calls
    # the model responds with
    async def _execute_tool(
        self, environment: BaseEnvironment, tool_name: str, tool_args: dict | None
    ) -> dict:
        if not isinstance(tool_args, dict):
            return {"error": "Tool arguments must be a JSON object."}

        if tool_name == "pips_show" and not tool_args:
            command = "/usr/local/bin/pips show"
        elif tool_name == "pips_place":
            properties = self.tools[1]["function"]["parameters"]["properties"]
            if tool_args.keys() != properties.keys() or any(
                not isinstance(tool_args[key], str)
                or not re.fullmatch(schema["pattern"], tool_args[key])
                for key, schema in properties.items()
            ):
                return {"error": "Pass a tile ID and two cells, for example T1, A2, B2."}

            command = shlex.join([
                "/usr/local/bin/pips",
                "place",
                tool_args["tile"],
                tool_args["first_cell"],
                tool_args["second_cell"],
            ])
        else:
            return {"error": "Use pips_show with no arguments or pips_place."}

        result = await environment.exec(command, timeout_sec=35)
        return {
            "exit_code": result.return_code,
            "stdout": result.stdout or "",
            "stderr": result.stderr or "",
        }

    def parse_tool_arguments(self, raw_arguments: str | None) -> dict | None:
        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            return None
        return arguments if isinstance(arguments, dict) else None
