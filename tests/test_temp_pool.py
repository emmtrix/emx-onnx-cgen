from __future__ import annotations

from emx_onnx_cgen.codegen.temp_pool import (
    POOL_ALIGNMENT,
    LiveRange,
    PoolRequest,
    live_ranges,
    plan_temp_pool,
)


def test_live_ranges_span_first_to_last_use() -> None:
    calls = [["a", "t1"], ["t1", "t2"], ["t2", "a", "t3"], ["t3", "out"]]
    assert live_ranges(calls, {"t1", "t2", "t3", "unused"}) == {
        "t1": LiveRange(0, 1),
        "t2": LiveRange(1, 2),
        "t3": LiveRange(2, 3),
    }


def test_disjoint_live_ranges_share_memory() -> None:
    plan = plan_temp_pool(
        [
            PoolRequest("t1", 100, LiveRange(0, 1)),
            PoolRequest("t2", 100, LiveRange(2, 3)),
        ]
    )
    assert plan.offsets == {"t1": 0, "t2": 0}
    assert plan.size == 100


def test_ranges_meeting_at_one_call_do_not_share_memory() -> None:
    # The input and the output of one op are both alive during that call.
    plan = plan_temp_pool(
        [
            PoolRequest("t1", 100, LiveRange(0, 1)),
            PoolRequest("t2", 100, LiveRange(1, 2)),
        ]
    )
    assert plan.offsets == {"t1": 0, "t2": 112}
    assert plan.size == 212


def test_offsets_are_aligned() -> None:
    plan = plan_temp_pool(
        [PoolRequest(f"t{index}", 3, LiveRange(0, 0)) for index in range(3)]
    )
    assert all(offset % POOL_ALIGNMENT == 0 for offset in plan.offsets.values())
    # The end of the last buffer needs no padding.
    assert plan.size == 2 * POOL_ALIGNMENT + 3


def test_larger_buffers_are_placed_first_and_gaps_are_reused() -> None:
    # big is placed at 0; small1 and small2 overlap big but not each other,
    # so both go right after it at the same offset; mid is alive alone at the
    # end and reuses offset 0.
    plan = plan_temp_pool(
        [
            PoolRequest("small1", 16, LiveRange(0, 0)),
            PoolRequest("big", 64, LiveRange(0, 1)),
            PoolRequest("small2", 16, LiveRange(1, 1)),
            PoolRequest("mid", 48, LiveRange(2, 2)),
        ]
    )
    assert plan.offsets == {"small1": 64, "big": 0, "small2": 64, "mid": 0}
    assert plan.size == 80
    assert list(plan.offsets) == ["small1", "big", "small2", "mid"]


def test_free_gap_between_placed_buffers_is_used() -> None:
    plan = plan_temp_pool(
        [
            PoolRequest("a", 64, LiveRange(0, 2)),
            PoolRequest("b", 32, LiveRange(0, 0)),
            PoolRequest("c", 32, LiveRange(0, 2)),
            PoolRequest("d", 32, LiveRange(1, 2)),
        ]
    )
    # a at 0, b at 64, c at 96; d overlaps a and c but not b, so it takes b's
    # slot between them.
    assert plan.offsets == {"a": 0, "b": 64, "c": 96, "d": 64}
    assert plan.size == 128


def test_empty_plan() -> None:
    plan = plan_temp_pool([])
    assert plan.size == 0
    assert plan.offsets == {}
