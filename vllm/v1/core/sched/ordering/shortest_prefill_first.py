# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any
from weakref import WeakKeyDictionary

from vllm.v1.core.sched.ordering.base import KeyChanges, Ordering, OrderingContext
from vllm.v1.request import Request


class ShortestPrefillFirstOrdering(Ordering):  # unref: ignore[unused-class]
    """Fewest prompt tokens left to prefill first, earlier arrival breaking
    ties: among waiting requests, and among running prefill chunks.

    What is left is the scheduler's estimate for a waiting request: its tokens
    not yet computed, or else not in the local prefix cache. With a KV
    connector, the hit of the request's last lookup counts too; until that
    lookup, a hit only the connector has is not known.

    A request that arrived more than `--shortest-prefill-first-max-wait`
    seconds ago goes ahead of those that have waited less. Preempts the last
    running request, as FCFS does.
    """

    key_changes = KeyChanges.VOLATILE
    refresh_top_k = 64
    refreshes_queues = True
    reorder_running_prefills = True

    def __init__(self, context: OrderingContext) -> None:
        super().__init__(context)
        self.max_wait = context.scheduler_config.shortest_prefill_first_max_wait or None
        self._num_prefill_tokens = context.prefill_estimator.num_prefill_tokens
        # request -> (num_tokens when looked up, prefix hit tokens)
        self._lookup_hits: WeakKeyDictionary[Request, tuple[int, int]] | None = (
            WeakKeyDictionary() if context.has_kv_connector else None
        )

    def key(self, request: Request) -> Any:
        remaining = self._num_prefill_tokens(request)
        if self._lookup_hits is not None and not request.num_computed_tokens:
            hit = self._lookup_hits.get(request)
            if hit is not None and hit[0] == request.num_tokens:
                # A full hit still computes the last token.
                remaining = min(remaining, max(1, request.num_tokens - hit[1]))
        return (remaining, request.arrival_time)

    def on_prefix_lookup(self, request: Request, num_hit_tokens: int) -> None:
        if self._lookup_hits is not None:
            self._lookup_hits[request] = (request.num_tokens, num_hit_tokens)
