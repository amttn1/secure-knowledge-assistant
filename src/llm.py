"""Gemini calls with a hard timeout and exponential backoff on HTTP 429."""

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

BASE_DELAY_SECONDS = 1.0
MAX_ATTEMPTS = 5
LLM_TIMEOUT_SECONDS = 30


class LLMTimeout(TimeoutError):
    """The model did not respond within LLM_TIMEOUT_SECONDS."""


class LLMUnavailable(RuntimeError):
    """Gemini failed on every retry. The message is safe to log."""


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


def is_rate_limit(exc: BaseException) -> bool:
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if value == 429 or value == "429":
            return True
    text = f" {exc} ".lower()
    return "resource_exhausted" in text or "too many requests" in text or "rate limit" in text or " 429 " in text


def is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.casefold()
    if "timeout" in name or "deadline" in name:
        return True
    text = f" {exc} ".casefold()
    return "timed out" in text or "timeout" in text or "deadline exceeded" in text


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
    """Call the model. Retry only rate-limit errors, doubling the wait each time."""
    delay = BASE_DELAY_SECONDS
    for attempt in range(MAX_ATTEMPTS):
        try:
            return _invoke_with_timeout(llm, messages)
        except LLMTimeout:
            raise
        except Exception as exc:
            if is_timeout(exc):
                raise LLMTimeout(f"Gemini call exceeded {LLM_TIMEOUT_SECONDS}s") from exc
            if not is_rate_limit(exc):
                raise
            if attempt == MAX_ATTEMPTS - 1:
                reason = f"Gemini failed after {MAX_ATTEMPTS} attempts: {public_failure_reason(exc)}"
                logger.error(reason)
                raise LLMUnavailable(reason) from exc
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
