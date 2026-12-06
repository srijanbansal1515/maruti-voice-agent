"""Failover tests with fake providers: no network, no API keys."""

import asyncio
from types import SimpleNamespace

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

import app.llm_failover as fo
from app.prompts import ALL_FAILED, NO_BOOKINGS, NOTHING_FOUND, SAY_AGAIN



async def fake_search(_query):
    return {"status": "found", "results": ["cover lasts a while"]}


STALL = object()  # in a script: go silent


def chunk(text=None, tool=None, finish=None):
    c = fo.text_chunk(text)
    c.choices[0].finish_reason = finish
    if tool:
        tools = tool if isinstance(tool, list) else [tool]
        calls = [SimpleNamespace(name=t, index=None) for t in tools]  # like Gemini: no index
        c.choices[0].delta = SimpleNamespace(content=None, tool_calls=calls)
    return c


def reply(*words):
    return [*(chunk(w) for w in words), chunk(finish="stop")]


class FakeClient:
    """Plays back a script: chunks to send, an exception to raise, or STALL."""

    def __init__(self, script):
        self.script, self.requests = script, []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request):
        self.requests.append(request)
        if self.script and isinstance(self.script[0], Exception):
            raise self.script[0]
        return FakeStream(self.script)


class FakeStream:
    def __init__(self, script):
        self._items = iter(script)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = next(self._items, None)
        if item is None:
            raise StopAsyncIteration
        if item is STALL:
            await asyncio.sleep(60)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        pass


def run(scripts, breaker=None):
    """Ask for one reply from fake providers a, b, c... Returns a summary."""

    answered_by = []

    async def on_provider(name, model):
        answered_by.append(name)

    async def go():
        chain = [fo.Provider(n, f"model-{n}", "http://fake", None, timeout=0.05) for n in scripts]
        service = fo.FailoverLLMService(
            chain=chain,
            search=fake_search,
            on_provider=on_provider,
            breaker=breaker or fo.CircuitBreaker(),
            settings=fo.FailoverLLMService.Settings(system_instruction="be nice", model="x"),
        )
        clients = service._clients = {n: FakeClient(s) for n, s in scripts.items()}
        context = LLMContext([{"role": "user", "content": "I am Rahul"}])
        chunks = [c async for c in await service.get_chat_completions(context)]
        deltas = [c.choices[0].delta for c in chunks]
        return SimpleNamespace(
            text="".join(d.content or "" for d in deltas),
            tools=[t for d in deltas for t in d.tool_calls or []],
            answered_by=answered_by,
            requests={n: c.requests for n, c in clients.items()},
        )

    return asyncio.run(go())


def test_page_is_told_who_answered():
    assert run({"a": RuntimeError("down"), "b": reply("Hello")}).answered_by == ["b"]


def test_first_provider_answers():
    result = run({"a": reply("Hello"), "b": reply("no")})
    assert result.text == "Hello"
    assert result.requests["b"] == []


@pytest.mark.parametrize(
    "broken",
    [
        [RuntimeError("429 rate limit")],
        [STALL],
        reply(),  # finished without saying anything
        [],  # closed straight away
    ],
    ids=["error", "slow", "empty", "closed"],
)
def test_switches_silently_before_the_first_token(broken):
    assert run({"a": broken, "b": reply("Hello")}).text == "Hello"


@pytest.mark.parametrize(
    "ending", [[RuntimeError("lost")], [STALL], []], ids=["error", "stall", "cut short"]
)
def test_mid_reply_failure_starts_again(ending):
    result = run({"a": [chunk("I can he"), *ending], "b": reply("Hello")})
    assert result.text == "I can he" + SAY_AGAIN + "Hello"


def test_partial_tool_call_is_discarded():
    result = run({"a": [chunk(tool="half"), RuntimeError("lost")], "b": reply("Hello")})
    assert result.tools == []
    assert result.text == "Hello"  # nothing was spoken, so no "say that again"


def test_complete_tool_call_goes_through():
    result = run({"a": [chunk(tool="book"), chunk(finish="tool_calls")]})
    assert [t.name for t in result.tools] == ["book"]


def test_tool_call_cut_off_by_token_limit_is_discarded():
    result = run({"a": [chunk(tool="half"), chunk(finish="length")], "b": reply("Hello")})
    assert result.tools == [] and result.text == "Hello"


def test_unnumbered_tool_calls_get_numbers():
    result = run({"a": [chunk(tool=["x", "y"]), chunk(tool="z"), chunk(finish="tool_calls")]})
    assert [(t.name, t.index) for t in result.tools] == [("x", 0), ("y", 1), ("z", 2)]


TOOL_CALL = {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "search_faq"}}]}
SYSTEM, USER = {"role": "system", "content": "rules"}, {"role": "user", "content": "warranty?"}
TOOL_RESULT = {"role": "tool", "tool_call_id": "1", "content": "{}"}


def test_gemini_signatures_are_added_to_a_copy():
    signed = fo.add_signatures([USER, TOOL_CALL])
    assert signed[0] == USER
    assert "extra_content" in signed[1]["tool_calls"][0]
    assert "extra_content" not in TOOL_CALL["tool_calls"][0]  # shared history is untouched


def test_small_model_gets_search_result_and_no_tools():
    request = {"messages": [SYSTEM, USER], "tools": ["x"], "tool_choice": "auto"}
    result = asyncio.run(fo.adapt_for_small_model(request, fake_search))
    assert "cover lasts a while" in result["messages"][0]["content"]
    assert NO_BOOKINGS in result["messages"][0]["content"]
    assert "tools" not in result and "tool_choice" not in result
    assert request["messages"] == [SYSTEM, USER]  # shared history is untouched


def test_small_model_just_reports_a_tool_result():
    request = {"messages": [SYSTEM, USER, TOOL_CALL, TOOL_RESULT]}
    assert asyncio.run(fo.adapt_for_small_model(request, fake_search)) == request


def test_apology_when_all_fail():
    assert run({"a": [RuntimeError()], "b": [RuntimeError()]}).text == ALL_FAILED
    assert run({}).text == ALL_FAILED


def test_fallback_gets_the_same_history():
    requests = run({"a": [RuntimeError()], "b": reply("Hi")}).requests
    assert requests["a"][0]["messages"] == requests["b"][0]["messages"]
    assert [m["content"] for m in requests["b"][0]["messages"]] == ["be nice", "I am Rahul"]
    assert requests["b"][0]["model"] == "model-b"


def test_breaker_skips_then_recovers():
    now = [1000.0]
    breaker = fo.CircuitBreaker(cooldown=60, clock=lambda: now[0])
    run({"a": [RuntimeError()], "b": reply("B")}, breaker)

    now[0] += 59
    result = run({"a": reply("A"), "b": reply("B")}, breaker)
    assert result.text == "B" and result.requests["a"] == []

    now[0] += 2
    assert run({"a": reply("A"), "b": reply("B")}, breaker).text == "A"


def test_misspelt_tool_name_is_retried_and_does_not_trip_breaker():
    breaker = fo.CircuitBreaker()
    slip = RuntimeError("tool call validation failed: attempted to call tool 'search_fqa'")
    result = run({"a": [slip], "b": reply("B")}, breaker)
    assert len(result.requests["a"]) == 2  # one retry, then the next provider
    assert result.text == "B"
    assert breaker.seconds_left("a") == 0


def test_small_model_is_told_firmly_when_nothing_is_found():
    async def nothing(_query):
        return {"status": "not_found"}

    result = asyncio.run(fo.adapt_for_small_model({"messages": [SYSTEM, USER]}, nothing))
    assert NOTHING_FOUND in result["messages"][0]["content"]


def test_interruption_does_not_trip_breaker():
    breaker = fo.CircuitBreaker()

    async def go():
        provider = fo.Provider("a", "m", "http://fake", None, timeout=30)
        service = fo.FailoverLLMService(
            chain=[provider],
            search=fake_search,
            breaker=breaker,
            settings=fo.FailoverLLMService.Settings(model="x"),
        )
        service._clients = {"a": FakeClient([chunk("Hi"), STALL])}

        async def consume():
            async for _ in service._reply({}):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert breaker.seconds_left("a") == 0


@pytest.mark.parametrize(
    "env, ollama_up, expected",
    [
        ({}, True, ["groq", "gemini", "ollama"]),
        ({}, False, ["groq", "gemini"]),
        ({"GEMINI_API_KEY": ""}, True, ["groq", "ollama"]),
        ({"LLM_CHAIN": " Ollama, groq,typo"}, True, ["ollama", "groq"]),
        ({"FORCE_PROVIDER": "gemini"}, True, ["gemini"]),
        ({"FORCE_PROVIDER": "ollama"}, False, []),
    ],
)
def test_build_chain(monkeypatch, env, ollama_up, expected):
    defaults = {"GROQ_API_KEY": "k", "GEMINI_API_KEY": "k", "LLM_CHAIN": "", "FORCE_PROVIDER": ""}
    for name, value in (defaults | env).items():
        monkeypatch.setenv(name, value)

    async def ready(_provider):
        return ollama_up

    monkeypatch.setattr(fo, "local_model_ready", ready)
    assert [p.name for p in asyncio.run(fo.build_chain())] == expected
