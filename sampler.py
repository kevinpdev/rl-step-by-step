"""Enforce Inkling's reasoning budget across the entire game.

When the budget runs out, CappedSampler starts a placement call. The model
chooses its arguments. train.pack() masks the inserted header during training.
"""

import math
from types import SimpleNamespace

import tinker
from tinker_cookbook import tokenizer_utils

from pips_agent import INKLING

REASONING_BUDGET = 50_000
CONTEXT_RESERVE = 8_192

# Inkling control tokens delimit messages, thinking blocks and tool arguments.
MESSAGE = 200001
STOP = 200006
THINK = 200008
END_MESSAGE = 200010
TOOL_JSON = 200049


def reasoning_tokens(token_ids: list[int]) -> int:
    """Count Inkling thinking spans, excluding headers, final text and tool calls."""
    thinking = False
    count = 0
    for token in token_ids:
        if token == THINK:  # <|content_thinking|>
            thinking = True
        elif token == END_MESSAGE:  # <|end_message|>
            thinking = False
        elif thinking:
            count += 1
    return count


class CappedSampler:
    """Wrap one Tinker client shared by concurrent games.

    Each prompt includes all previous turns. Counting the reasoning in that
    prompt keeps the budget local to the game without shared mutable counters.
    """

    def __init__(self, client):
        self.client = client
        tokenizer = tokenizer_utils.get_tokenizer(INKLING)
        tool_name = tokenizer.encode("pips_place", add_special_tokens=False)
        self.placement_header = [MESSAGE, *tool_name, TOOL_JSON]

    async def _sample_chunk(self, prompt, sampling_params, max_tokens):
        params = sampling_params.model_copy(update={"max_tokens": max_tokens})
        response = await self.client.sample(prompt, num_samples=1, sampling_params=params)
        sequence = response.sequences[0]
        if (
            not sequence.tokens
            or sequence.logprobs is None
            or len(sequence.tokens) != len(sequence.logprobs)
            or not all(map(math.isfinite, sequence.logprobs))
        ):
            raise ValueError("Incomplete Tinker continuation")
        return sequence

    @staticmethod
    def _reasoning_left(prompt_ids, token_limit):
        """Keep room for moves and feedback even if the game still has reasoning tokens."""
        game_budget = REASONING_BUDGET - reasoning_tokens(prompt_ids)
        context_budget = token_limit - CONTEXT_RESERVE
        return max(0, min(game_budget, context_budget))

    async def sample(self, prompt, num_samples, sampling_params):
        """Return one reply with offsets marking every header inserted by the host."""
        assert num_samples == 1 and list(sampling_params.stop) == [STOP]
        prompt_ids = prompt.to_ints()
        token_limit = sampling_params.max_tokens
        reasoning_left = self._reasoning_left(prompt_ids, token_limit)

        reply_ids = []
        logprobs = []
        forced_spans = []

        def insert_header(header):
            # Keep one log probability per token. Spans are [start, end) within this reply.
            start = len(reply_ids)
            reply_ids.extend(header)
            logprobs.extend([0.0] * len(header))
            forced_spans.append([start, len(reply_ids)])

        if reasoning_left == 0:
            # Between turns there is no open thinking message to close.
            if len(self.placement_header) >= token_limit:
                raise ValueError("The prompt fills the model's context window.")
            insert_header(self.placement_header)

        thinking = False
        stop_reason = "length"
        while len(reply_ids) < token_limit:
            chunk_limit = token_limit - len(reply_ids)
            if reasoning_left:
                # The usual two opening markers (MESSAGE, THINK) cost context
                # but do not count toward the reasoning budget.
                opening_tokens = 0 if thinking else 2
                chunk_limit = min(chunk_limit, reasoning_left + opening_tokens)

            prefix = tinker.ModelInput.from_ints(prompt_ids + reply_ids) if reply_ids else prompt
            sequence = await self._sample_chunk(prefix, sampling_params, chunk_limit)

            for token, logprob in zip(sequence.tokens, sequence.logprobs, strict=True):
                if token == THINK and reasoning_left == 0:
                    break
                reply_ids.append(token)
                logprobs.append(logprob)
                if token == THINK:
                    thinking = True
                elif token == END_MESSAGE:
                    thinking = False
                elif thinking:
                    reasoning_left -= 1
                    if reasoning_left == 0:
                        break

            if thinking and reasoning_left == 0:
                # Mid-turn, close the current thinking block before starting the call.
                header = [END_MESSAGE, *self.placement_header]
                if forced_spans or len(reply_ids) + len(header) >= token_limit:
                    break
                insert_header(header)
                thinking = False
                continue

            if token == THINK and reasoning_left == 0:
                # The sampler tried to begin a new block after exhausting its budget.
                break
            if sequence.stop_reason != "length":
                stop_reason = sequence.stop_reason
                break
            # A chunk can end mid-call. Continue from the exact tokens collected so far.

        forced_count = sum(end - start for start, end in forced_spans)
        if len(reply_ids) == forced_count:
            raise ValueError("No model tokens available after forcing a tool call")
        reply = SimpleNamespace(
            tokens=reply_ids, logprobs=logprobs, stop_reason=stop_reason, forced_spans=forced_spans
        )
        return SimpleNamespace(sequences=[reply])
