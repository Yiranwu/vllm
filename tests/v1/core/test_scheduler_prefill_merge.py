# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prototype check: running prefill chunks and waiting requests in key order."""

import time

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput

T0 = time.time()
SPF = "shortest_prefill_first"


def _step(scheduler, sample=()):
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[7] if r in sample else [] for r in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return dict(output.num_scheduled_tokens)


def _req(name, num_tokens, arrival, **kwargs):
    r = create_requests(
        num_requests=1, num_tokens=num_tokens, req_ids=[name], **kwargs
    )[0]
    r.arrival_time = T0 + arrival
    return r


@pytest.mark.parametrize("policy", ["fcfs", SPF])
@pytest.mark.parametrize("threshold", [0, 48])
def test_waiting_short_vs_running_long(policy, threshold):
    scheduler = create_scheduler(
        scheduling_policy=policy,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=threshold,
    )
    scheduler.add_request(_req("long", 400, 1.0))
    assert _step(scheduler) == {"long": 64}
    scheduler.add_request(_req("short", 40, 2.0))
    got = _step(scheduler)
    print(policy, threshold, got)
    if policy == "fcfs":
        assert got == ({"long": 64} if threshold == 0 else {"long": 48, "short": 16})
    else:
        assert got == {"short": 40, "long": 24}


def test_three_way_merge():
    """Waiting w1 < running L < waiting w2: w2 does not jump ahead of L."""
    scheduler = create_scheduler(scheduling_policy=SPF, max_num_batched_tokens=64)
    scheduler.add_request(_req("L", 200, 1.0))
    assert _step(scheduler) == {"L": 64}  # 136 left
    scheduler.add_request(_req("w2", 300, 2.0))
    scheduler.add_request(_req("w1", 20, 3.0))
    assert _step(scheduler) == {"w1": 20, "L": 44}


def test_four_way_merge():
    """Two running chunks (8 and 68 left) and two waiting requests (4, 12):
    served W4, R8, W12, R68 with a budget of 28 and a chunk cap of 16."""
    scheduler = create_scheduler(
        scheduling_policy=SPF,
        max_num_batched_tokens=200,
        long_prefill_token_threshold=16,
    )
    scheduler.add_request(_req("R8", 40, 1.0))
    scheduler.add_request(_req("R68", 100, 1.5))
    # Both admitted with a capped chunk; advance until 8 and 68 are left.
    assert _step(scheduler) == {"R8": 16, "R68": 16}
    assert _step(scheduler) == {"R8": 16, "R68": 16}
    r8, r68 = scheduler.running
    assert r8.num_tokens - r8.num_computed_tokens == 8
    assert r68.num_tokens - r68.num_computed_tokens == 68
    scheduler.max_num_scheduled_tokens = 28
    scheduler.add_request(_req("W12", 12, 2.0))
    scheduler.add_request(_req("W4", 4, 3.0))
    got = _step(scheduler)
    print(got)
    assert got == {"W4": 4, "R8": 8, "W12": 12, "R68": 4}
    assert list(got) == ["W4", "R8", "W12", "R68"]


def test_waiting_blocked_on_kv_leaves_budget_to_running_chunk():
    """`S` is shorter than what `L` has left, so `L` waits for it; `S` must
    fit in full and does not, so `L` still gets its chunk this step."""
    scheduler = create_scheduler(
        scheduling_policy=SPF,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=16,
        num_blocks=11,  # 10 usable blocks of 16 tokens
        block_size=16,
    )
    scheduler.scheduler_reserve_full_isl = False
    scheduler.add_request(_req("L", 400, 1.0))
    assert _step(scheduler) == {"L": 64}
    assert _step(scheduler) == {"L": 64}  # 8 blocks held, 2 free, 272 left
    scheduler.scheduler_reserve_full_isl = True
    scheduler.add_request(_req("S", 60, 2.0))  # needs 4 blocks
    got = _step(scheduler)
    print(got)
    assert got == {"L": 16}
    assert [r.request_id for r in scheduler.running] == ["L"]


def test_decodes_go_before_prefill_chunks():
    """A running prefill chunk ahead of a decode in `running` no longer takes
    the budget the decode needs."""
    for policy, expected in (("fcfs", {"L": 64}), (SPF, {"D": 1, "L": 63})):
        scheduler = create_scheduler(
            scheduling_policy=policy,
            max_num_batched_tokens=64,
            long_prefill_token_threshold=32,
        )
        scheduler.add_request(_req("L", 400, 1.0))
        assert _step(scheduler) == {"L": 64}
        scheduler.add_request(_req("D", 8, 2.0, max_tokens=50))
        got = _step(scheduler, sample={"D"})  # D finishes its prompt
        assert got["D"] == 8, got
        scheduler.scheduler_config.long_prefill_token_threshold = 0
        got = _step(scheduler, sample={"D"})
        print(policy, got)
        assert got == expected
