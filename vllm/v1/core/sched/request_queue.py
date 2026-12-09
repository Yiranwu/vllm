# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import itertools
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request


class RequestQueue(ABC):
    """Abstract base class for request queues."""

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to the policy."""
        pass

    @abstractmethod
    def pop_request(self) -> Request:
        """Pop a request from the queue according to the policy."""
        pass

    @abstractmethod
    def peek_request(self) -> Request:
        """Peek at the request at the front of the queue without removing it."""
        pass

    @abstractmethod
    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        pass

    @abstractmethod
    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue."""
        pass

    @abstractmethod
    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        pass

    @abstractmethod
    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        pass

    def rekey(self, request: Request) -> None:
        """Re-sort a queued request whose ordering key changed. A no-op for
        queues that do not sort by key, and for requests not in the queue."""
        return

    def refresh_top(self, k: int) -> None:
        """Re-sort those of the first `k` requests whose ordering key changed.
        A no-op for queues that do not sort by key."""
        return

    @abstractmethod
    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get number of requests in queue."""
        pass

    @abstractmethod
    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to the policy."""
        pass


class FCFSRequestQueue(deque[Request], RequestQueue):
    """A first-come-first-served queue that supports deque operations."""

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to FCFS policy."""
        self.append(request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to FCFS policy."""
        return self.popleft()

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self:
            raise IndexError("peek from an empty queue")
        return self[0]

    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        self.appendleft(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue.

        Note: The requests will be prepended in reverse order of their
        appearance in the `requests` queue.
        """
        self.extendleft(requests)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self.remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = set(requests)
        filtered_requests = [req for req in self if req not in requests_to_remove]
        # deque does not support in-place filtering, so we need to clear
        # and extend
        self.clear()
        self.extend(filtered_requests)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return len(self) > 0

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return super().__len__()

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to FCFS policy."""
        return super().__iter__()


class KeyedRequestQueue(RequestQueue):
    """A queue that hands out the request with the smallest `key(request)`.
    Ties go to the request queued first.

    A request's key is computed when it is queued, and `rekey` recomputes it
    for a request whose key has changed since. Keys that change with no event
    to re-key on (`volatile`) are also recomputed for the head on every peek,
    which catches a head whose key grew, and for the first requests by
    `refresh_top`, which catches one near the head whose key shrank.

    With `max_wait`, requests that arrived more than that many seconds ago go
    first, in arrival order.
    """

    def __init__(
        self,
        key: Callable[[Request], Any],
        volatile: bool = False,
        max_wait: float | None = None,
    ) -> None:
        self._key = key
        self._volatile = volatile
        self._max_wait = max_wait
        # Heap of (key, seq, request). Removal is lazy: a heap entry is live
        # only while it is the one `_entries` holds for its request.
        self._heap: list[tuple[Any, int, Request]] = []
        self._entries: dict[Request, tuple[Any, int, Request]] = {}
        self._seq = itertools.count()
        # With `max_wait`: heap of (arrival time, seq, request), live while
        # the request's entry has that seq.
        self._by_arrival: list[tuple[float, int, Request]] = []
        # The last peeked request, until requests enter or leave the queue.
        self._peeked: Request | None = None

    def add_request(self, request: Request) -> None:
        """Add a request to the queue at the position of its key."""
        entry = (self._key(request), next(self._seq), request)
        self._entries[request] = entry
        heapq.heappush(self._heap, entry)
        if self._max_wait:
            heapq.heappush(self._by_arrival, (request.arrival_time, entry[1], request))
        self._peeked = None

    def _overdue_head(self) -> Request | None:
        """The earliest-arrived request, if it has waited `max_wait`."""
        assert self._max_wait is not None
        by_arrival = self._by_arrival
        while by_arrival:
            arrival_time, seq, request = by_arrival[0]
            entry = self._entries.get(request)
            if entry is not None and entry[1] == seq:
                overdue = time.time() - arrival_time >= self._max_wait
                return request if overdue else None
            heapq.heappop(by_arrival)
        return None

    def _head(self) -> Request:
        if self._max_wait and (request := self._overdue_head()) is not None:
            return request
        heap = self._heap
        while heap:
            entry = heap[0]
            request = entry[2]
            if self._entries.get(request) is not entry:
                heapq.heappop(heap)
                continue
            if not self._volatile or (key := self._key(request)) == entry[0]:
                return request
            # Re-sort the head by its current key. It stays the head if no
            # other request's key is smaller, which the next pass finds.
            entry = (key, entry[1], request)
            self._entries[request] = entry
            heapq.heapreplace(heap, entry)
        raise IndexError("the queue is empty")

    def pop_request(self) -> Request:
        """Pop the request `peek_request` returns: the one it last returned,
        if no request has entered or left the queue since."""
        request = self._peeked
        if request is None:
            request = self._head()
        self._peeked = None
        if self._heap[0][2] is request:
            heapq.heappop(self._heap)
        del self._entries[request]
        self._drop_dead_entries()
        return request

    def peek_request(self) -> Request:
        """Peek at the request that goes first without removing it."""
        self._peeked = self._head()
        return self._peeked

    def prepend_request(self, request: Request) -> None:
        """Add a request to the queue at the position of its key.

        Note: A keyed queue has no front to prepend to."""
        self.add_request(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Add requests to the queue at the positions of their keys.

        Note: A keyed queue has no front to prepend to."""
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        if self._entries.pop(request, None) is None:
            raise ValueError("the request is not in the queue")
        self._peeked = None
        self._drop_dead_entries()

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        for request in requests:
            self._entries.pop(request, None)
        self._peeked = None
        self._drop_dead_entries()

    def rekey(self, request: Request) -> None:
        if request in self._entries:
            peeked = self._peeked
            self.add_request(request)
            self._peeked = peeked
            self._drop_dead_entries()

    def refresh_top(self, k: int) -> None:
        heap = self._heap
        # Walk the heap from its root, smallest entry first.
        frontier = [(heap[0], 0)] if heap else []
        changed = []
        while frontier and k > 0:
            entry, i = heapq.heappop(frontier)
            for child in range(2 * i + 1, min(2 * i + 3, len(heap))):
                heapq.heappush(frontier, (heap[child], child))
            request = entry[2]
            if self._entries.get(request) is entry:
                k -= 1
                if self._key(request) != entry[0]:
                    changed.append(request)
        for request in changed:
            self.rekey(request)

    def _drop_dead_entries(self) -> None:
        # Bounds the heaps at about twice the queue; a sorted list is a heap.
        entries = self._entries
        if len(self._heap) > 2 * len(entries) + 16:
            self._heap = sorted(entries.values())
        if len(self._by_arrival) > 2 * len(entries) + 16:
            self._by_arrival = sorted(
                (r.arrival_time, seq, r) for _, seq, r in entries.values()
            )

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return bool(self._entries)

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return len(self._entries)

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue in the order it hands out requests, by the
        keys last computed."""
        overdue = set()
        if self._max_wait:
            now = time.time()
            by_arrival = self._by_arrival[:]
            while by_arrival and now - by_arrival[0][0] >= self._max_wait:
                _, seq, request = heapq.heappop(by_arrival)
                entry = self._entries.get(request)
                if entry is not None and entry[1] == seq:
                    overdue.add(request)
                    yield request
        heap = self._heap[:]
        while heap:
            entry = heapq.heappop(heap)
            request = entry[2]
            if self._entries.get(request) is entry and request not in overdue:
                yield request


class TalliedRequestQueue(RequestQueue):
    """A queue that reports the requests entering and leaving it to a tally."""

    def __init__(self, queue: RequestQueue, tally: QueuedWorkloadTally) -> None:
        self._queue = queue
        self._tally = tally

    def add_request(self, request: Request) -> None:
        self._queue.add_request(request)
        self._tally.add(self, request)

    def pop_request(self) -> Request:
        request = self._queue.pop_request()
        self._tally.discard(self, request)
        return request

    def peek_request(self) -> Request:
        return self._queue.peek_request()

    def prepend_request(self, request: Request) -> None:
        self._queue.prepend_request(request)
        self._tally.add(self, request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        requests = list(requests)
        self._queue.prepend_requests(requests)
        for request in requests:
            self._tally.add(self, request)

    def remove_request(self, request: Request) -> None:
        self._queue.remove_request(request)
        self._tally.discard(self, request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests = set(requests)
        self._queue.remove_requests(requests)
        for request in requests:
            self._tally.discard(self, request)

    def rekey(self, request: Request) -> None:
        self._queue.rekey(request)

    def refresh_top(self, k: int) -> None:
        self._queue.refresh_top(k)

    def __bool__(self) -> bool:
        return bool(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def __iter__(self) -> Iterator[Request]:
        return iter(self._queue)


def sort_among_slots(
    requests: list[Request], key: Callable[[Request], Any]
) -> list[Request] | None:
    """Stably sort the requests whose `key` is not None among the positions
    they hold; the others keep theirs, so nothing moves past them.

    Returns the new order, or None if it is unchanged.
    """
    keyed = [(i, k) for i, r in enumerate(requests) if (k := key(r)) is not None]
    if len(keyed) < 2:
        return None
    slots = [i for i, _ in keyed]
    order = [i for i, _ in sorted(keyed, key=lambda item: item[1])]
    if order == slots:
        return None
    reordered = list(requests)
    for slot, source in zip(slots, order):
        reordered[slot] = requests[source]
    return reordered


def sort_queue_head(
    queue: RequestQueue, window: int, key: Callable[[Request], Any]
) -> None:
    """`sort_among_slots` applied to the first `window` requests of a
    FCFS-ordered queue."""
    head = list(itertools.islice(queue, window))
    reordered = sort_among_slots(head, key)
    if reordered is None:
        return
    # One pass to drop the whole head, then re-insert it in the new order;
    # removing each request individually would be quadratic.
    queue.remove_requests(head)
    queue.prepend_requests(reversed(reordered))
