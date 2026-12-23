import asyncio

import httpx
from google import genai

from .config import get_settings


async def _generate(prompt: str, *, tools: list | None = None, maximum_tool_calls: int = 8) -> str:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    client = genai.Client(api_key=settings.gemini_api_key)
    for attempt in range(2):
        try:
            config = None
            if tools:
                from google.genai import types

                config = types.GenerateContentConfig(
                    tools=tools,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        # The SDK counts the final generation turn in this limit.
                        # Allow the configured number of tool calls plus one answer turn.
                        maximum_remote_calls=maximum_tool_calls + 1,
                    ),
                )
            response = await client.aio.models.generate_content(
                model=settings.gemini_model, contents=prompt, config=config
            )
            text = response.text
            if not text:
                raise RuntimeError("The language model returned an empty response")
            return text
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            retryable = isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError)) or status in {
                408, 429, 500, 502, 503, 504, "408", "429", "500", "502", "503", "504"
            }
            if attempt == 0 and retryable:
                await asyncio.sleep(0.5)
                continue
            raise


async def generate(prompt: str) -> str:
    return await _generate(prompt)


async def generate_with_tools(prompt: str, tools: list, maximum_tool_calls: int = 8) -> str:
    """Let Gemini plan and call the provided local Python functions, with a hard call limit."""
    return await _generate(prompt, tools=tools, maximum_tool_calls=maximum_tool_calls)
