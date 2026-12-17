import asyncio
import functools
import inspect
import logging
import sys
from typing import Any, Callable
from fastapi import HTTPException

logger = logging.getLogger(__name__)


def configure_utf8_stdio() -> None:
    """Ensure stdout/stderr use UTF-8 so Vietnamese logs never raise UnicodeEncodeError on Windows."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

def service_boundary(operation_name: str):
    def decorator(func: Callable[..., Any]):
        if inspect.isasyncgenfunction(func):
            @functools.wraps(func)
            async def async_gen_wrapper(*args, **kwargs):
                logger.info(f"Starting operation: {operation_name}")
                try:
                    async for item in func(*args, **kwargs):
                        yield item
                    logger.info(f"Successfully completed operation: {operation_name}")
                except HTTPException:
                    raise
                except Exception as e:
                    # Phase 1: LLMError already carries a structured failure
                    # code; wrapping it would destroy that contract for callers
                    # of LLMGateway. Re-raise it untouched (matched by name to
                    # avoid a circular import with app.services.llm.types).
                    # Exact-type ValueError only: subclasses (e.g.
                    # SourcePreviewError) keep the historical RuntimeError
                    # wrapping that existing callers rely on.
                    if type(e).__name__ in {
                        "LLMError",
                        "RecoverableAgentError",
                        "TerminalAgentError",
                        "StreamCancelled",
                    } or type(e) is ValueError:
                        logger.error(f"Failed operation [{operation_name}]: {str(e)}", exc_info=True)
                        raise
                    logger.error(f"Failed operation [{operation_name}]: {str(e)}", exc_info=True)
                    raise RuntimeError(f"Service error during {operation_name}: {str(e)}") from e
            return async_gen_wrapper
        elif asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                logger.info(f"Starting operation: {operation_name}")
                try:
                    result = await func(*args, **kwargs)
                    logger.info(f"Successfully completed operation: {operation_name}")
                    return result
                except HTTPException:
                    raise
                except Exception as e:
                    # Exact-type ValueError only: subclasses (e.g.
                    # SourcePreviewError) keep the historical RuntimeError
                    # wrapping that existing callers rely on.
                    if type(e).__name__ in {
                        "LLMError",
                        "RecoverableAgentError",
                        "TerminalAgentError",
                        "StreamCancelled",
                    } or type(e) is ValueError:
                        logger.error(f"Failed operation [{operation_name}]: {str(e)}", exc_info=True)
                        raise
                    logger.error(f"Failed operation [{operation_name}]: {str(e)}", exc_info=True)
                    raise RuntimeError(f"Service error during {operation_name}: {str(e)}") from e
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                logger.info(f"Starting operation: {operation_name}")
                try:
                    result = func(*args, **kwargs)
                    logger.info(f"Successfully completed operation: {operation_name}")
                    return result
                except HTTPException:
                    raise
                except Exception as e:
                    # Exact-type ValueError only: subclasses (e.g.
                    # SourcePreviewError) keep the historical RuntimeError
                    # wrapping that existing callers rely on.
                    if type(e).__name__ in {
                        "LLMError",
                        "RecoverableAgentError",
                        "TerminalAgentError",
                        "StreamCancelled",
                    } or type(e) is ValueError:
                        logger.error(f"Failed operation [{operation_name}]: {str(e)}", exc_info=True)
                        raise
                    logger.error(f"Failed operation [{operation_name}]: {str(e)}", exc_info=True)
                    raise RuntimeError(f"Service error during {operation_name}: {str(e)}") from e
            return sync_wrapper
    return decorator
