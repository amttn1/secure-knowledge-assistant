"""Gemini calls with a hard timeout and exponential backoff on client failures."""

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

BASE_DELAY_SECONDS = 1.0
MAX_ATTEMPTS = 3
LLM_TIMEOUT_SECONDS = 30
_BLOCKED_REASONS = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION", "SPII"}


class LLMTimeout(TimeoutError):
    """The model did not respond within LLM_TIMEOUT_SECONDS."""


class LLMUnavailable(RuntimeError):
    """Gemini failed on every retry. The message is safe to log."""


class EmptyModelResponse(RuntimeError):
    """The model returned no text, or a safety filter blocked the response."""


def public_failure_reason(exc: BaseException) -> str:
    """Exception type and message, with the API key removed."""
    message = " ".join(str(exc).split())
    secret = os.environ.get("GOOGLE_API_KEY", "").strip()
    if secret and secret in message:
        message = message.replace(secret, "[redacted]")
    if len(message) > 300:
        message = message[:300]
    name = type(exc).__name__
    if message:
        return f"{name}: {message}"
    return name


def message_text(result: object) -> str:
    if isinstance(result, str):
        return result.strip()
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "".join(parts).strip()
    return str(content).strip()


def _blocked(result: object) -> bool:
    """True when Gemini or LangChain reports a safety block instead of an answer."""
    meta = getattr(result, "response_metadata", None)
    if not isinstance(meta, dict):
        return False
    if str(meta.get("finish_reason") or "").upper() in _BLOCKED_REASONS:
        return True
    feedback = meta.get("prompt_feedback")
    if not isinstance(feedback, dict):
        return False
    block = feedback.get("block_reason")
    return block not in (None, 0, "", "BLOCK_REASON_UNSPECIFIED")


def _invoke_with_timeout(llm: object, messages: list) -> object:
    """Stop waiting after LLM_TIMEOUT_SECONDS even if the client call stays blocked."""
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["value"] = llm.invoke(messages)
        except BaseException as exc:
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(LLM_TIMEOUT_SECONDS)
    if worker.is_alive():
        raise LLMTimeout(f"Gemini call exceeded {LLM_TIMEOUT_SECONDS}s")
    error = box.get("error")
    if isinstance(error, BaseException):
        raise error
    return box.get("value")


def invoke_llm(llm: object, messages: list) -> object:
    """Call the model. Retry client failures, doubling the wait each time.

    Rate limits, HTTP 5xx, deadlines, connection errors, and empty or blocked
    responses from the Gemini client are retried. The hard timeout raised by
    this wrapper is not. After the last attempt, the failure is LLMUnavailable.
    """
    delay = BASE_DELAY_SECONDS
    last_exc: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            result = _invoke_with_timeout(llm, messages)
        except LLMTimeout:
            raise
        except Exception as exc:
            last_exc = exc
        else:
            if result is not None and message_text(result) and not _blocked(result):
                return result
            last_exc = EmptyModelResponse("Gemini returned an empty or blocked response")
        if attempt == MAX_ATTEMPTS - 1:
            if last_exc is None:
                raise RuntimeError("LLM retry loop exited without a result")
            reason = f"Gemini failed after {MAX_ATTEMPTS} attempts: {public_failure_reason(last_exc)}"
            logger.error(reason)
            raise LLMUnavailable(reason) from last_exc
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("LLM retry loop exited without a result")


def get_llm():
    from config import load_env

    load_env()
    model_name = os.environ.get("GEMINI_MODEL", "").strip()
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not model_name or not api_key:
        raise RuntimeError("GEMINI_MODEL and GOOGLE_API_KEY must be set")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        temperature=0,
        retries=0,
        timeout=LLM_TIMEOUT_SECONDS,
    )
