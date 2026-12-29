import asyncio
import json
import time
from typing import Any, Dict, List

from app.services.llm.gateway import LLMGateway, get_llm_gateway
from app.core.llm.types import LLMError
from app.sdk.low_level.retrieval import log_sdk_operation_async


def _unwrap_llm_error(exc: BaseException) -> LLMError | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, LLMError):
            return current
        current = current.__cause__ or current.__context__
    return None


class LLMSDK:
    def __init__(self, config=None, *, gateway: LLMGateway | None = None):
        user_api_keys: dict = {}
        personal_config = None
        if config:
            configurable = config.get("configurable", config)
            if isinstance(configurable, dict):
                user_api_keys = configurable.get("user_api_keys") or {}
                personal_config = configurable.get("user_llm_config")

        self._gateway = gateway or get_llm_gateway()
        self._user_api_keys = user_api_keys
        self._personal_config = personal_config

        self._prepared = self._gateway.prepare_call(
            user_llm_config=personal_config,
            legacy_api_keys=user_api_keys,
            caller="sdk.llm",
            reasoning_effort=(personal_config or {}).get("reasoning_effort"),
        )
        self.model_name = self._prepared.model
        self.client = None

    async def extract_many(
        self,
        items: List[Dict],
        instruction: str,
        schema: Dict[str, Any],
        concurrency: int = 5
    ) -> List[Dict]:
        start_time = time.perf_counter()
        semaphore = asyncio.Semaphore(concurrency)

        async def extract_one(item: Dict) -> Dict:
            async with semaphore:
                try:
                    return await self._extract_single(item, instruction, schema)
                except LLMError as err:
                    return {
                        "matches": False,
                        "error": err.message,
                        "error_code": err.code.value,
                        "retryable": err.is_retryable,
                    }
                except Exception as exc:
                    unwrapped = _unwrap_llm_error(exc)
                    if unwrapped is not None:
                        return {
                            "matches": False,
                            "error": unwrapped.message,
                            "error_code": unwrapped.code.value,
                            "retryable": unwrapped.is_retryable,
                        }
                    return {"matches": False, "error": str(exc), "error_code": "provider_error"}

        results = await asyncio.gather(
            *[extract_one(item) for item in items],
            return_exceptions=True
        )

        clean_results = []
        for r in results:
            if isinstance(r, BaseException):
                unwrapped = _unwrap_llm_error(r)
                if unwrapped is not None:
                    clean_results.append(
                        {
                            "matches": False,
                            "error": unwrapped.message,
                            "error_code": unwrapped.code.value,
                            "retryable": unwrapped.is_retryable,
                        }
                    )
                else:
                    clean_results.append(
                        {"matches": False, "error": str(r), "error_code": "provider_error"}
                    )
            elif isinstance(r, dict) and r.get("matches") is False and "error_code" in r:
                clean_results.append(r)
            elif isinstance(r, dict) and r.get("matches") is False and "error" in r:
                clean_results.append(r)
            else:
                clean_results.append({
                    "matches": True,
                    "data": r,
                    "confidence": 1.0
                })

        duration_ms = int((time.perf_counter() - start_time) * 1000)
        await log_sdk_operation_async(
            operation_type="extract_many",
            input_params={"instruction": instruction, "items_count": len(items)},
            result_count=len(clean_results),
            duration_ms=duration_ms
        )
        return clean_results

    async def query_llm(self, prompt: str) -> str:
        start_time = time.perf_counter()
        try:
            result = await self._gateway.complete(
                self._prepared,
                [{"role": "user", "content": prompt}],
                max_tokens=1000,
            )
            content = result.content
        except LLMError:
            raise
        except Exception as exc:
            unwrapped = _unwrap_llm_error(exc)
            if unwrapped is not None:
                raise unwrapped from exc
            raise
        finally:
            duration_ms = int((time.perf_counter() - start_time) * 1000)
            try:
                await log_sdk_operation_async(
                    operation_type="query_llm",
                    input_params={"prompt_length": len(prompt)},
                    result_count=1,
                    duration_ms=duration_ms
                )
            except Exception:
                pass
        return content

    def parse_jsonl(self, text: str) -> list:
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        result = []
        for line in lines:
            clean_line = line.strip().removeprefix("```json").removesuffix("```").strip()
            try:
                result.append(json.loads(clean_line))
            except json.JSONDecodeError:
                continue
        return result

    async def _extract_single(self, item: Dict, instruction: str, schema: Dict) -> Dict:
        schema_str = json.dumps(schema, indent=2)
        prompt = f"""
{instruction}

Item:
{json.dumps(item, indent=2)}

Respond ONLY with a JSON object matching this schema:
{schema_str}
"""
        result = await self._gateway.complete(
            self._prepared,
            [{"role": "user", "content": prompt}],
            max_tokens=1000,
            response_format={"type": "json_object"},
        )
        return json.loads(result.content.strip())
