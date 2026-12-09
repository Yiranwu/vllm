# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.request_queue import KeyedRequestQueue, RequestQueue
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.config import SchedulerConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.prefill_utils import WaitingPrefillEstimator


class KeyChanges(Enum):
    """When a queued request's `Ordering.key` can change."""

    NEVER = "never"
    """The key is fixed once the request is queued."""
    ON_EVENT = "on_event"
    """Only on an event the scheduler re-sorts the request for."""
    VOLATILE = "volatile"
    """Also with state no event reports, such as the prefix cache. The queue
    then recomputes the key of its head on every peek, and of its first
    `Ordering.refresh_top_k` requests on steps that can admit a prefill."""


@dataclass(frozen=True)
class OrderingContext:
    """What an ordering may read. It gets no reference to the scheduler."""

    scheduler_config: "SchedulerConfig"
    kv_cache_manager: "KVCacheManager"
    prefill_estimator: "WaitingPrefillEstimator"
    enable_prefix_caching: bool
    has_kv_connector: bool


class Ordering:
    """Which request goes first, of those the scheduler could serve: the order
    waiting requests are admitted in, the order running prefill chunks take
    the token budget in, and the running request preempted when the KV cache
    is exhausted.

    A scheduling policy (`--scheduling-policy`) is a subclass. It returns keys
    and choices; the scheduler owns the queues and applies them. Whether and
    when a request may run stays with the scheduler.
    """

    key_changes: KeyChanges = KeyChanges.NEVER
    max_wait: float | None = None
    """Seconds since arrival after which a request goes ahead of those that
    have waited less, in arrival order, whatever its key."""
    refresh_top_k: int = 0
    """How many requests at the head of each queue `refresh_queues` re-sorts."""
    refreshes_queues: bool = False
    """Whether `refresh_queues` does anything."""
    reorder_running_prefills: bool = False
    """Whether running prefill chunks take the token budget in key order,
    rather than the order they were admitted in."""

    def __init__(self, context: OrderingContext) -> None:
        self.context = context

    def key(self, request: Request) -> Any:
        """The request with the smallest key is admitted first. Also decides
        between the heads of two waiting queues."""
        return (request.arrival_time,)

    def bounded_key(self, request: Request, now: float) -> Any:
        """`key` with `max_wait` applied: the order between requests that are
        not in the same queue."""
        if not self.max_wait:
            return self.key(request)
        if now - request.arrival_time >= self.max_wait:
            return (0, request.arrival_time)
        return (1, self.key(request))

    def create_queue(self) -> RequestQueue:
        """A waiting queue that hands out requests in `bounded_key` order."""
        return KeyedRequestQueue(
            self.key,
            volatile=self.key_changes is KeyChanges.VOLATILE,
            max_wait=self.max_wait,
        )

    def refresh_queues(
        self,
        waiting: RequestQueue,
        async_kv_waiting: RequestQueue,
        kv_holding_waiting: RequestQueue,
    ) -> None:
        """Update the queues' order for state no event reports. Called before
        the waiting queues are scanned, on steps that can admit a prefill."""
        for queue in (waiting, async_kv_waiting, kv_holding_waiting):
            queue.refresh_top(self.refresh_top_k)

    def pick_victim(self, running: list[Request]) -> Request:
        """The running request to preempt when the KV cache is exhausted."""
        return running[-1]

    def on_prefix_lookup(self, request: Request, num_hit_tokens: int) -> None:
        """The scheduler looked up the prefix hit of the waiting request at the
        head of its queue: `num_hit_tokens` in the local prefix cache and the
        KV connector together."""
        return
