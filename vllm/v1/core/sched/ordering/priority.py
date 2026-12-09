# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from vllm.v1.core.sched.ordering.base import KeyChanges, Ordering, OrderingContext
from vllm.v1.request import Request


class PriorityOrdering(Ordering):  # unref: ignore[unused-class]
    """Smaller `priority` first, earlier arrival breaking ties. Preempts the
    running request that would be admitted last.

    With `--priority-aging-time` A, a request gains one priority level per A
    seconds since it arrived. The current time cancels out between any two
    requests, so they are ordered by `arrival_time + A * priority`.
    """

    # A streaming session's arrival time moves with each input chunk.
    key_changes = KeyChanges.ON_EVENT

    def __init__(self, context: OrderingContext) -> None:
        super().__init__(context)
        self.aging_time = context.scheduler_config.priority_aging_time

    def _rank(self, request: Request) -> tuple[float, ...]:
        aging_time = self.aging_time
        if aging_time is None:
            return (request.priority, request.arrival_time)
        return (
            request.arrival_time + aging_time * request.priority,
            request.arrival_time,
            request.priority,
        )

    def key(self, request: Request) -> Any:
        return (*self._rank(request), request.request_id)

    def pick_victim(self, running: list[Request]) -> Request:
        return max(running, key=self._rank)
