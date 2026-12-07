"""Tries several LLM providers in order, so one outage doesn't end the conversation."""

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService

from app.config import production
from app.prompts import ALL_FAILED, NO_BOOKINGS, NOTHING_FOUND, SAY_AGAIN

COOLDOWN_SECS = 60


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    base_url: str
    key_env: str | None  # the env var holding its key; None = runs locally, needs no key
    timeout: float = 3.0  # longest wait for the first token, and between tokens
    extra: dict = field(default_factory=dict)  # provider-specific request options
    needs_signatures: bool = False  # see add_signatures()
    small_model: bool = False  # see adapt_for_small_model()


PROVIDERS = {
    p.name: p
    for p in (
        # reasoning_effort turns off (or minimises) hidden "thinking", which is slow.
        Provider(
            "groq",
            "qwen/qwen3.8-27b",
            "https://api.groq.com/openai/v1",
            "GROQ_API_KEY",
            extra={"reasoning_effort": "none"},
        ),
        Provider(
            "gemini",
            "gemini-3.5-flash-lite",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "GEMINI_API_KEY",
            extra={"reasoning_effort": "minimal"},
            needs_signatures=True,
        ),
        # Longer wait: a local model may first have to load into memory.
        Provider(
            "ollama",
            "qwen2.5:3b",
            "http://127.0.0.1:11434/v1",
            None,
            timeout=15.0,
            small_model=True,
        ),
    )
}


class CircuitBreaker:
    """Remembers which providers failed recently, so we don't keep waiting on a dead one."""

    def __init__(self, cooldown: float = COOLDOWN_SECS, clock=time.monotonic):
        self._cooldown, self._clock = cooldown, clock
        self._blocked_until: dict[str, float] = {}

    def trip(self, name: str) -> None:
        self._blocked_until[name] = self._clock() + self._cooldown

    def seconds_left(self, name: str) -> float:
        return max(0.0, self._blocked_until.get(name, 0.0) - self._clock())


# One breaker for the whole server: if Groq is down for one caller, it's down for all.
BREAKER = CircuitBreaker()


def make_client(provider: Provider) -> AsyncOpenAI:
    key = os.getenv(provider.key_env) if provider.key_env else "not-needed"
    # max_retries=0: the client's silent retries would use up our 3 seconds.
    return AsyncOpenAI(api_key=key, base_url=provider.base_url, max_retries=0)


async def local_model_ready(provider: Provider) -> bool:
    """Is the local server running, and is the model downloaded?"""
    try:
        async with make_client(provider).with_options(timeout=1.0) as client:
            return provider.model in {m.id for m in (await client.models.list()).data}
    except Exception:
        return False


async def build_chain() -> list[Provider]:
    """Decide which providers this call can use, in order."""
    forced = os.getenv("FORCE_PROVIDER", "").strip()
    # Gemini first: Groq's free plan allows only about two of our requests a minute.
    names = forced or os.getenv("LLM_CHAIN", "").strip() or "gemini,groq,ollama"
    chain = []
    for name in (n.strip().lower() for n in names.split(",")):
        provider = PROVIDERS.get(name)
        if provider is None:
            logger.warning(f"[LLM] unknown provider {name!r} ignored")
        elif production() and not provider.key_env:
            logger.info(f"[LLM] {name} skipped: no local models in production")
        elif provider.key_env and not os.getenv(provider.key_env):
            logger.warning(f"[LLM] {name} skipped: {provider.key_env} is not set")
        elif not provider.key_env and not await local_model_ready(provider):
            logger.warning(f"[LLM] {name} skipped: server or model {provider.model} not available")
        else:
            chain.append(provider)
    logger.info(f"[LLM] chain: {' -> '.join(p.name for p in chain) or 'EMPTY'}")
    return chain


def text_chunk(text: str) -> ChatCompletionChunk:
    """Wrap our own words to look like LLM output, so they are spoken like any reply."""
    return ChatCompletionChunk.model_validate(
        {
            "id": "scripted",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "scripted",
            "choices": [{"index": 0, "delta": {"content": text}}],
        }
    )


def add_signatures(messages: list[dict]) -> list[dict]:
    """Gemini signs its own tool calls and rejects unsigned ones, including any made by
    another provider earlier in the call. This placeholder tells it to accept them; it is
    the same one Pipecat's own Gemini adapter uses."""
    signature = {"google": {"thought_signature": "skip_thought_signature_validator"}}
    return [
        {**m, "tool_calls": [{**c, "extra_content": signature} for c in m["tool_calls"]]}
        if m.get("tool_calls")
        else m
        for m in messages
    ]


async def adapt_for_small_model(request: dict, search: Callable[[str], Awaitable[dict]]) -> dict:
    """The small local model ignores tools and makes things up: FAQ answers, even bookings.
    So we take its tools away, search the FAQ for it, and tell it that it can't book."""
    request = {k: v for k, v in request.items() if k not in ("tools", "tool_choice")}
    system, *rest = request["messages"]
    # If the last message isn't the user's, another provider already ran a tool this turn,
    # and all that's left is to tell the customer the result.
    if rest and rest[-1]["role"] == "user":
        found = await search(rest[-1]["content"])
        if found["status"] == "found":
            note = "search_faq was already called for the customer's latest message. Its result:\n"
            note += json.dumps(found["results"])
        else:
            note = NOTHING_FOUND
        system = {**system, "content": f"{system['content']}\n{NO_BOOKINGS}\n{note}"}
    request["messages"] = [system, *rest]
    return request


def one_tool_call_per_chunk(chunk: ChatCompletionChunk, calls_so_far: int) -> list:
    """Pipecat reads one numbered tool call per chunk. Gemini leaves out the numbers."""
    chunks = []
    for call in chunk.choices[0].delta.tool_calls:
        if getattr(call, "index", None) is None:
            call.index = calls_so_far + len(chunks)
        copy = chunk.model_copy(deep=True)
        copy.choices[0].delta.tool_calls = [call]
        chunks.append(copy)
    return chunks


class FailoverLLMService(OpenAILLMService):
    """A normal Pipecat LLM service, except that its reply can come from any provider."""

    # Not every provider knows OpenAI's "developer" role; Pipecat sends "user" instead.
    supports_developer_role = False

    def __init__(
        self,
        *,
        chain: list[Provider],
        search: Callable[[str], Awaitable[dict]],  # the FAQ search, for small_model providers
        breaker: CircuitBreaker = BREAKER,
        on_provider: Callable[[str, str], Awaitable[None]] | None = None,  # told who answers
        **kwargs,
    ):
        # The parent insists on a key for its own client, which we never use.
        super().__init__(api_key="not-used", **kwargs)
        self._chain = chain
        self._search = search
        self._breaker = breaker
        self._on_provider = on_provider
        self._clients = {p.name: make_client(p) for p in chain}

    async def cleanup(self):
        await super().cleanup()
        for client in self._clients.values():
            await client.close()

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """The one method we replace. Pipecat calls it for the reply to each turn."""
        # The history belongs to the call, not to a provider, so every provider
        # gets exactly the same request.
        params = self.build_chat_completion_params(
            await self.get_llm_adapter().get_llm_invocation_params(
                context,
                system_instruction=self._settings.system_instruction,
                convert_developer_to_user=True,
            )
        )
        return self._reply(params)

    async def _reply(self, params: dict) -> AsyncIterator[ChatCompletionChunk]:
        spoken = False  # has the customer heard any of this reply?
        queue = list(self._chain)
        retried = False
        while queue:
            provider = queue.pop(0)
            wait = self._breaker.seconds_left(provider.name)
            if wait:
                logger.info(f"[LLM] {provider.name} skipped: failed recently, retry in {wait:.0f}s")
                continue

            answering = False
            stream = self._stream(provider, params)
            try:
                async for chunk in stream:
                    if not answering:
                        answering = True
                        logger.info(f"[LLM] answered by {provider.name} ({provider.model})")
                        if self._on_provider:
                            await self._on_provider(provider.name, provider.model)
                        if spoken:  # the previous provider died mid-sentence
                            yield text_chunk(SAY_AGAIN)
                    if chunk.choices and chunk.choices[0].delta.content:
                        spoken = True
                    yield chunk
                return
            # An interruption raises CancelledError, which is not an Exception,
            # so the user talking over the bot never counts as a failure.
            except Exception as e:
                if "tool call validation failed" in str(e):
                    # Qwen sometimes misspells the tool's name. That's a slip, not an
                    # outage: try once more, and don't block the provider for 60 seconds.
                    if not retried:
                        retried = True
                        queue.insert(0, provider)
                else:
                    self._breaker.trip(provider.name)
                when = "mid-reply" if answering else "before replying"
                reason = " ".join(f"{type(e).__name__} {e}".split())[:150]
                logger.warning(f"[LLM] {provider.name} failed {when}: {reason}")
            finally:
                await stream.aclose()

        logger.error("[LLM] no provider could answer; speaking the apology")
        yield text_chunk(ALL_FAILED)

    async def _stream(
        self, provider: Provider, params: dict
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Stream one provider's reply. Raises if it is slow, broken, empty or cut short."""
        request = {**params, "model": provider.model, **provider.extra}
        if provider.needs_signatures:
            request["messages"] = add_signatures(request["messages"])
        if provider.small_model:
            request = await adapt_for_small_model(request, self._search)
        deadline = time.monotonic() + provider.timeout
        async with asyncio.timeout(provider.timeout):
            response = await self._clients[provider.name].chat.completions.create(**request)

        held = []  # chunks that must wait until the reply is known to be complete
        got_content = finished = False
        tool_calls = 0
        try:
            chunks = aiter(response)
            while True:
                # Before the first token: whatever is left of the limit. After: a full limit.
                limit = provider.timeout if got_content else deadline - time.monotonic()
                try:
                    chunk = await asyncio.wait_for(anext(chunks), limit)
                except StopAsyncIteration:
                    break
                choice = chunk.choices[0] if chunk.choices else None
                delta = choice.delta if choice else None
                finished = finished or bool(choice and choice.finish_reason)
                if choice and choice.finish_reason == "length" and (
                    tool_calls or (delta and delta.tool_calls)
                ):
                    raise RuntimeError("tool call was cut off by the token limit")

                if delta and delta.content and not delta.tool_calls:
                    got_content = got_content or bool(delta.content.strip())
                    yield chunk  # text: speak it straight away
                elif delta and delta.tool_calls:
                    # Held back, so half a booking request never runs.
                    got_content = True
                    new = one_tool_call_per_chunk(chunk, tool_calls)
                    tool_calls += len(new)
                    held.extend(new)
                else:
                    held.append(chunk)
        finally:
            await response.close()

        if not got_content:
            raise RuntimeError("empty reply")
        if not finished:
            raise RuntimeError("reply was cut short")
        for chunk in held:
            yield chunk
