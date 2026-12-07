"""The agent's "brain": its tools, prompt and LLM settings.

Shared by the live app and the evaluation in tests/eval, so both run exactly the same agent.
"""

from pipecat.processors.aggregators.llm_context import LLMContext

from app.llm_failover import FailoverLLMService, Provider
from app.prompts import build_system_prompt
from app.tools.booking import BOOKING_TOOLS
from app.tools.faq import lookup_async, search_faq
from app.tools.support import SUPPORT_TOOLS
from app.tools.troubleshoot import TROUBLESHOOTING_TOOLS


def make_context() -> LLMContext:
    """A new, empty conversation."""
    # Listing a tool here both tells the LLM about it and lets Pipecat run it.
    return LLMContext(
        tools=[search_faq, *BOOKING_TOOLS, *TROUBLESHOOTING_TOOLS, *SUPPORT_TOOLS]
    )


def make_llm(
    chain: list[Provider], llm_class: type[FailoverLLMService] = FailoverLLMService, **options
) -> FailoverLLMService:
    return llm_class(
        chain=chain,
        search=lookup_async,
        settings=llm_class.Settings(
            system_instruction=build_system_prompt(),
            temperature=0.3,  # low = consistent rather than creative
            max_tokens=300,  # hard stop for rambling, with room for a full booking request
        ),
        **options,
    )
