# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from typing import Any
from weakref import WeakKeyDictionary

from vllm.v1.core.sched.ordering.base import KeyChanges, Ordering, OrderingContext
from vllm.v1.core.sched.request_queue import KeyedRequestQueue, RequestQueue
from vllm.v1.request import Request, RequestStatus

# Requests at the head of each queue re-sorted per step for a changed prefix hit.
REFRESH_TOP_K = 64


class ShortestPrefillFirstOrdering(Ordering):  # unref: ignore[unused-class]
    """Fewest prompt tokens left to prefill first, earlier arrival breaking
    ties: among waiting requests, and among running prefill chunks.

    What is left is the scheduler's estimate for a waiting request: its tokens
    not yet computed, or else not in the local prefix cache. A KV connector
    may hit more, which only a lookup tells: the hit of the request's last
    lookup counts, and requests not looked up yet go after the others, in
    arrival order, rather than be ranked by their local hit alone.

    Preempted requests, and those that arrived more than
    `--shortest-prefill-first-max-wait` seconds ago, go ahead of all others,
    in arrival order. Preempts the last running request, as FCFS does.
    """

    # A streaming session's token count moves with each input chunk.
    key_changes = KeyChanges.ON_EVENT
    refreshes_queues = True
    reorder_running_prefills = True

    def __init__(self, context: OrderingContext) -> None:
        super().__init__(context)
        self.max_wait = context.scheduler_config.shortest_prefill_first_max_wait
        self._num_prefill_tokens = context.prefill_estimator.num_prefill_tokens
        self._has_kv_connector = context.has_kv_connector
        # request -> (num_tokens when looked up, prefix hit tokens)
        self._lookup_hits: WeakKeyDictionary[Request, tuple[int, int]] = (
            WeakKeyDictionary()
        )

    def key(self, request: Request) -> Any:
        arrival_time = request.arrival_time
        if request.status == RequestStatus.PREEMPTED or (
            self.max_wait and time.time() - arrival_time >= self.max_wait
        ):
            return (0, arrival_time)
        remaining = self._num_prefill_tokens(request)
        if self._has_kv_connector and not request.num_computed_tokens:
            hit = self._lookup_hits.get(request)
            if hit is not None and hit[0] == request.num_tokens:
                # A full hit still computes the last token.
                remaining = min(remaining, max(1, request.num_tokens - hit[1]))
            elif not request.skip_reading_external_kv:
                return (2, arrival_time)
        return (1, remaining, arrival_time)

    def create_queue(self) -> RequestQueue:
        return KeyedRequestQueue(self.key, rekey_after=self.max_wait or None)

    def refresh_queues(
        self,
        waiting: RequestQueue,
        async_kv_waiting: RequestQueue,
        kv_holding_waiting: RequestQueue,
    ) -> None:
        now = time.time()
        for queue in (waiting, async_kv_waiting, kv_holding_waiting):
            queue.refresh(now, REFRESH_TOP_K)

    def on_prefix_lookup(self, request: Request, num_hit_tokens: int) -> None:
        if self._has_kv_connector:
            self._lookup_hits[request] = (request.num_tokens, num_hit_tokens)
