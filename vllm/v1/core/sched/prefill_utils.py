# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from typing import TYPE_CHECKING

from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager


class WaitingPrefillEstimator:
    """Estimates the tokens waiting requests have left to prefill, for
    scheduling policies that size their decisions from the prefill backlog.
    Prefix-cache lookups are memoized across steps.

    A KV connector's hit is known only from the scheduler's lookup, which it
    reports with `record_lookup`; the estimator never queries the connector."""

    def __init__(
        self,
        kv_cache_manager: "KVCacheManager",
        prefix_replay_tokens: int,
        has_kv_connector: bool,
    ):
        self.kv_cache_manager = kv_cache_manager
        self.prefix_replay_tokens = prefix_replay_tokens
        self.has_kv_connector = has_kv_connector
        # (num_tokens, prefix-cache hit, probed cached prefix) of waiting requests.
        self._cached_tokens = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()
        # (num_tokens, local and external hit) of the last lookup of a request.
        self._lookup_hits = weakref.WeakKeyDictionary[Request, tuple[int, int]]()

    def num_prefill_tokens(self, request: Request) -> int:
        """Estimated tokens left to prefill for a waiting request: those not
        already computed (e.g. loaded by a KV connector), which the scheduler
        resumes from without a prefix-cache lookup, or else not hit by the
        local prefix cache, nor by the KV connector at the last lookup.
        SWA bounded replay recomputes the last window of a prefix-cache hit."""
        if request.num_computed_tokens:
            return max(0, request.num_tokens - request.num_computed_tokens)
        local_hit = max(0, self._num_cached_tokens(request) - self.prefix_replay_tokens)
        remaining = max(0, request.num_tokens - local_hit)
        lookup_hit = self._lookup_hit(request)
        if lookup_hit is not None:
            # A full hit still computes the last token.
            remaining = min(remaining, max(1, request.num_tokens - lookup_hit))
        return remaining

    def awaits_lookup(self, request: Request) -> bool:
        """Whether a KV connector may hit more of the request than
        `num_prefill_tokens` counts, with no lookup yet to tell how much."""
        return (
            self.has_kv_connector
            and not request.num_computed_tokens
            and not request.skip_reading_external_kv
            and self._lookup_hit(request) is None
        )

    def record_lookup(self, request: Request, num_hit_tokens: int) -> None:
        """The scheduler looked up the prefix hit of a waiting request: the
        local prefix cache and the KV connector together save it computing
        `num_hit_tokens`."""
        if self.has_kv_connector:
            self._lookup_hits[request] = (request.num_tokens, num_hit_tokens)

    def _lookup_hit(self, request: Request) -> int | None:
        hit = self._lookup_hits.get(request)
        return hit[1] if hit is not None and hit[0] == request.num_tokens else None

    def _num_cached_tokens(self, request: Request) -> int:
        """`get_num_cached_tokens`, redone only when num_tokens changes
        (preemption) or more of the request's prefix has been cached since."""
        kv_cache_manager = self.kv_cache_manager
        cached = self._cached_tokens.get(request)
        if cached is not None and cached[0] == request.num_tokens:
            _, num_cached, prefix = cached
            if kv_cache_manager.extend_cached_prefix(request, prefix) == prefix:
                return num_cached
        num_cached = kv_cache_manager.get_num_cached_tokens(request)
        prefix = kv_cache_manager.extend_cached_prefix(request, num_cached)
        self._cached_tokens[request] = (request.num_tokens, num_cached, prefix)
        return num_cached
