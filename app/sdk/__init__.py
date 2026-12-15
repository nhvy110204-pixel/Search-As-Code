from __future__ import annotations

import os
from app.sdk.types import RetrievalFilters, SearchHit

# The runner imports this package without loading backend settings, database clients,
# provider SDKs, or credentials. The API process keeps the legacy service-backed SDK.
if os.environ.get("SAC_SDK_URL"):
    from app.sdk.runner_client_sdk import SDK, sdk
else:
    from app.config.settings import settings
    from app.sdk.high_level.search import SearchSDK
    # LLMSDK is intentionally NOT imported here: app.sdk.high_level.llm pulls
    # in the LLM gateway chain (langchain providers), which costs ~8s of
    # import time in every sandbox subprocess even when generated code never
    # calls sdk.llm.*. It is imported lazily on first `llm` access below.
    from app.sdk.low_level.retrieval import (
        document_outline, fanout, fanout_detailed, list_document_summaries, retrieve,
    )
    from app.sdk.low_level.processing import rank, dedupe, embed
    from app.sdk.low_level.spill import read_spill
    from app.sdk.low_level.transform import cluster, chunk, parse_field
    from app.sdk.utils import (
        check_facets, join_result_fields, flatten, unique, summarize, infer_vendor,
        official_vendor_advisory,
    )

    class SDK:
        def __init__(self, config=None):
            self.search = SearchSDK(
                api_key=settings.OPENAI_API_KEY or "",
                base_url=f"http://localhost:{os.environ.get('PORT', '8000')}/api/v1",
            )
            self._config = config
            self._llm = None

        @property
        def llm(self):
            """LLM sub-SDK, imported and constructed on first use only."""
            if self._llm is None:
                from app.sdk.high_level.llm import LLMSDK

                self._llm = LLMSDK(config=self._config)
            return self._llm

        @llm.setter
        def llm(self, value):
            self._llm = value

        retrieve = staticmethod(retrieve)
        list_document_summaries = staticmethod(list_document_summaries)
        document_outline = staticmethod(document_outline)
        check_facets = staticmethod(check_facets)
        fanout = staticmethod(fanout)
        fanout_detailed = staticmethod(fanout_detailed)
        rank = staticmethod(rank)
        dedupe = staticmethod(dedupe)
        embed = staticmethod(embed)
        cluster = staticmethod(cluster)
        chunk = staticmethod(chunk)
        parse_field = staticmethod(parse_field)
        join_result_fields = staticmethod(join_result_fields)
        flatten = staticmethod(flatten)
        unique = staticmethod(unique)
        summarize = staticmethod(summarize)
        infer_vendor = staticmethod(infer_vendor)
        official_vendor_advisory = staticmethod(official_vendor_advisory)
        read_spill = staticmethod(read_spill)

    sdk = SDK()
