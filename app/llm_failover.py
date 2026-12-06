"""Tries several LLM providers in order, so one outage doesn't end the conversation."""

import asyncio
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from loguru import logger
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.llm import OpenAILLMService

from app.prompts import ALL_FAILED, SAY_AGAIN

COOLDOWN_SECS = 60


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    base_url: str
    key_env: str | None  # the env var holding its key; None = runs locally, needs no key
    timeout: float = 3.0  # longest wait for the first token, and between tokens
    extra: dict = field(default_factory=dict)  # provider-specific request options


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
        ),
        # Longer wait: a local model may first have to load into memory.
        Provider("ollama", "qwen2.5:3b", "http://127.0.0.1:11434/v1", None, timeout=15.0),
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
    names = forced or os.getenv("LLM_CHAIN", "").strip() or "groq,gemini,ollama"
    chain = []
    for name in (n.strip().lower() for n in names.split(",")):
        provider = PROVIDERS.get(name)
        if provider is None:
            logger.warning(f"[LLM] unknown provider {name!r} ignored")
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


class FailoverLLMService(OpenAILLMService):
    """A normal Pipecat LLM service, except that its reply can come from any provider."""

    # Not every provider knows OpenAI's "developer" role; Pipecat sends "user" instead.
    supports_developer_role = False

    def __init__(self, *, chain: list[Provider], breaker: CircuitBreaker = BREAKER, **kwargs):
        # The parent insists on a key for its own client, which we never use.
        super().__init__(api_key="not-used", **kwargs)
        self._chain = chain
        self._breaker = breaker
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
        for provider in self._chain:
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
                        if spoken:  # the previous provider died mid-sentence
                            yield text_chunk(SAY_AGAIN)
                    if chunk.choices and chunk.choices[0].delta.content:
                        spoken = True
                    yield chunk
                return
            # An interruption raises CancelledError, which is not an Exception,
            # so the user talking over the bot never counts as a failure.
            except Exception as e:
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
        deadline = time.monotonic() + provider.timeout
        async with asyncio.timeout(provider.timeout):
            response = await self._clients[provider.name].chat.completions.create(**request)

        held = []  # chunks that must wait until the reply is known to be complete
        got_content = finished = False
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

                if delta and delta.content and not delta.tool_calls:
                    got_content = got_content or bool(delta.content.strip())
                    yield chunk  # text: speak it straight away
                else:
                    # Tool calls are held back, so half a booking request never runs.
                    got_content = got_content or bool(delta and delta.tool_calls)
                    held.append(chunk)
        finally:
            await response.close()

        if not got_content:
            raise RuntimeError("empty reply")
        if not finished:
            raise RuntimeError("reply was cut short")
        for chunk in held:
            yield chunk
