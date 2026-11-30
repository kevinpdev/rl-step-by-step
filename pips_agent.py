"""Harbor agent that plays Pips through the public CLI."""

import json
import re
import shlex
from datetime import UTC, datetime
from typing import TextIO

import httpx
from harbor.agents.agent_auth_resolution import ModelConnectionSpec
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat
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


PLACE_ARGUMENTS = {
    "tile": {"type": "string", "pattern": r"^T[1-9][0-9]{0,2}$"},
    "first_cell": {"type": "string", "pattern": r"^[A-Z][1-9][0-9]?$"},
    "second_cell": {"type": "string", "pattern": r"^[A-Z][1-9][0-9]?$"},
}


def pips_tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    pips_tool("pips_show", "Show the board, region clues, and remaining tiles.", {}),
    pips_tool(
        "pips_place",
        "Place one domino. first_cell gets the left value and second_cell gets "
        "the right value. The cells must share an edge.",
        PLACE_ARGUMENTS,
    ),
]

SYSTEM_PROMPT = (
    "Play Pips using the provided tools. Call pips_show for `pips show`. "
    "Call pips_place with tile, first_cell, and second_cell for `pips place`. "
    "Read each tool result before choosing the next move."
)


def parse_tool_arguments(raw_arguments: str | None) -> dict | None:
    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        return None
    return arguments if isinstance(arguments, dict) else None


def reasoning_text(reply: dict) -> str | None:
    for field in ("reasoning", "reasoning_content"):
        text = reply.get(field)
        if isinstance(text, str) and text.strip():
            return text

    parts = []
    for detail in reply.get("reasoning_details") or []:
        if isinstance(detail, dict):
            text = detail.get("text") or detail.get("summary")
            if isinstance(text, str) and text.strip():
                parts.append(text)
    return "\n\n".join(parts) or None


async def play_tool(environment: BaseEnvironment, name: str, arguments: dict | None) -> dict:
    """Validate a tool call before running either of the two fixed commands."""
    if arguments is None:
        return {"error": "Tool arguments must be a JSON object."}

    if name == "pips_show" and not arguments:
        command = "/usr/local/bin/pips show"
    elif name == "pips_place":
        if arguments.keys() != PLACE_ARGUMENTS.keys() or any(
            not isinstance(arguments[key], str)
            or not re.fullmatch(schema["pattern"], arguments[key])
            for key, schema in PLACE_ARGUMENTS.items()
        ):
            return {"error": "Pass a tile ID and two cells, for example T1, A2, B2."}
        command = shlex.join(
            [
                "/usr/local/bin/pips",
                "place",
                arguments["tile"],
                arguments["first_cell"],
                arguments["second_cell"],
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


class PipsAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True, base_url=True)
    MODEL_CONNECTION = ModelConnectionSpec(
        default_provider="openrouter",
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
        inject_default_base_url=True,
    )

    @staticmethod
    def name() -> str:
        return "pips-agent"

    def version(self) -> str:
        return "0.2.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        # Dockerfile.main already installs the Pips CLI.
        pass

    async def _chat_completion(
        self, client: httpx.AsyncClient, model: str, messages: list[dict]
    ) -> dict:
        response = await client.post(
            "chat/completions",
            json={"model": model, "messages": messages, "tools": TOOLS},
        )
        response.raise_for_status()
        completion = response.json()
        if not completion.get("choices"):
            raise ValueError("The model returned no completion choices.")
        return completion

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        connection = self.model_connection
        if not connection.model_id or not connection.execution_base_url:
            raise ValueError("Choose a chat completions model with Harbor's -m option.")

        headers = {}
        if connection.api_key:
            headers["Authorization"] = f"Bearer {connection.api_key}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        steps = [
            Step(step_id=1, source="system", message=SYSTEM_PROMPT),
            Step(step_id=2, source="user", message=instruction),
        ]
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            async with httpx.AsyncClient(
                base_url=connection.execution_base_url,
                headers=headers,
                timeout=None,  # Harbor enforces the trial agent timeout.
            ) as client:
                with (self.logs_dir / "pips-agent.jsonl").open("w", encoding="utf-8") as log:
                    await self._play(
                        client, connection.model_id, messages, environment, context, steps, log
                    )
        finally:
            # Save completed steps even when Harbor cancels the run at its deadline.
            trajectory = Trajectory(
                session_id=self.session_id,
                agent=Agent(
                    name=self.name(),
                    version=self.version(),
                    model_name=self.model_name,
                    tool_definitions=TOOLS,
                ),
                steps=steps,
                final_metrics=FinalMetrics(
                    total_prompt_tokens=context.n_input_tokens,
                    total_completion_tokens=context.n_output_tokens,
                    total_cost_usd=context.cost_usd,
                    total_steps=len(steps),
                ),
            )
            path = self.logs_dir / "trajectory.json"
            pending_path = path.with_suffix(".tmp")
            pending_path.write_text(
                trajectory.model_dump_json(exclude_none=True, indent=2), encoding="utf-8"
            )
            pending_path.replace(path)

    async def _play(
        self,
        client: httpx.AsyncClient,
        model: str,
        messages: list[dict],
        environment: BaseEnvironment,
        context: AgentContext,
        steps: list[Step],
        log: TextIO,
    ) -> None:
        while True:
            completion = await self._chat_completion(client, model, messages)
            usage = completion.get("usage") or {}
            metrics = None
            if usage:
                reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                )
                metrics = Metrics(
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    cost_usd=usage.get("cost"),
                    extra={"reasoning_tokens": reasoning_tokens}
                    if reasoning_tokens is not None
                    else None,
                )
                context.n_input_tokens = (context.n_input_tokens or 0) + (
                    metrics.prompt_tokens or 0
                )
                context.n_output_tokens = (context.n_output_tokens or 0) + (
                    metrics.completion_tokens or 0
                )
                if metrics.cost_usd is not None:
                    context.cost_usd = (context.cost_usd or 0) + metrics.cost_usd

            reply = completion["choices"][0]["message"]
            # Preserve provider reasoning metadata for the next request.
            messages.append(reply)
            step = Step(
                step_id=len(steps) + 1,
                timestamp=datetime.now(UTC).isoformat(),
                source="agent",
                message=reply.get("content") or "",
                reasoning_content=reasoning_text(reply),
                llm_call_count=1,
                metrics=metrics,
            )
            steps.append(step)
            if not reply.get("tool_calls"):
                print(json.dumps({"final": reply.get("content")}), file=log)
                return

            step.tool_calls = []
            step.observation = Observation(results=[])
            for call in reply["tool_calls"]:
                function = call["function"]
                raw_arguments = function.get("arguments")
                arguments = parse_tool_arguments(raw_arguments)
                step.tool_calls.append(
                    ToolCall(
                        tool_call_id=call["id"],
                        function_name=function["name"],
                        arguments=arguments if arguments is not None else {},
                        extra={"raw_arguments": raw_arguments} if arguments is None else None,
                    )
                )
                result = await play_tool(environment, function["name"], arguments)
                content = json.dumps(result)
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": content}
                )
                step.observation.results.append(
                    ObservationResult(source_call_id=call["id"], content=content)
                )
                print(json.dumps({"tool": function, "result": result}), file=log, flush=True)

                output_lines = result.get("stdout", "").splitlines()
                if any(line.startswith("Game over.") for line in output_lines):
                    final = "Solved!" if "Solved!" in output_lines else "Dead end."
                    steps.append(
                        Step(
                            step_id=len(steps) + 1,
                            timestamp=datetime.now(UTC).isoformat(),
                            source="agent",
                            message=final,
                            llm_call_count=0,
                        )
                    )
                    print(json.dumps({"final": final}), file=log)
                    return
