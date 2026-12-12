"""Tests for the spare-parts allocation desk (路线二：备件台联控)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from traction_roller import (
    BASELINE,
    BLOCKED,
    BONDED_SHORT,
    REPLENISH,
    AllocationDesk,
    RetirementCore,
)


NODE = 1_200_000


def row(uid, region="A", model="M1", km=0, status="在途装车", recall=None):
    return dict(
        part_code=uid,
        recall_code=recall if recall is not None else f"R-{uid}",
        region=region,
        model=model,
        km=km,
        status=status,
    )


def over_line_core(region="A", model="M1", fail=30, alive=170):
    """A cohort whose peeling share exceeds 12 %."""
    rows = [row(f"F{i}", region, model, km=600_000 + i, status="剥落故障拆下")
            for i in range(fail)]
    rows += [row(f"S{i}", region, model, km=1_300_000, status="在途装车")
             for i in range(alive)]
    return RetirementCore().ingest(rows)


def under_line_core(region="A", model="M1", fail=5, alive=195):
    rows = [row(f"F{i}", region, model, km=600_000 + i, status="剥落故障拆下")
            for i in range(fail)]
    rows += [row(f"S{i}", region, model, km=1_300_000, status="在途装车")
             for i in range(alive)]
    return RetirementCore().ingest(rows)


# ---------------------------------------------------------------------------
# baseline vs crossing the red line
# ---------------------------------------------------------------------------
def test_under_line_stays_baseline():
    desk = AllocationDesk()
    r = desk.evaluate(under_line_core(), "A", "M1")
    assert r.decision_name == BASELINE
    assert r.over_line is False


def test_crossing_line_signs_bulk_replenish():
    desk = AllocationDesk()
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.over_line is True
    assert r.decision_name == REPLENISH
    assert r.failure_share > Fraction(12, 100)


def test_recall_followup_flips_to_replenish():
    # start under the line, then a recall pushes the peel share over it
    core = under_line_core(fail=15, alive=185)  # exactly 7.5 %
    desk = AllocationDesk()
    r1 = desk.evaluate(core, "A", "M1")
    assert r1.decision_name == BASELINE
    # follow-ups reveal more failures among in-service parts
    for i in range(20):
        core.update_recall(row(f"S{i}", "A", "M1", km=700_000,
                               status="剥落故障拆下", recall="R-S-99"))
    r2 = desk.evaluate(core, "A", "M1")
    assert r2.over_line is True
    assert r2.decision_name == REPLENISH
    # the two receipts are distinct and the first stays frozen
    assert r1.voucher_no != r2.voucher_no
    assert desk.get_receipt(r1.voucher_no).decision_name == BASELINE


# ---------------------------------------------------------------------------
# gates: blockade and bonded stock
# ---------------------------------------------------------------------------
def test_blockade_holds_only_when_over_line():
    desk = AllocationDesk()
    desk.set_blockade("A", "M1", True)
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.decision_name == BLOCKED

    desk2 = AllocationDesk()
    desk2.set_blockade("A", "M1", True)
    r2 = desk2.evaluate(under_line_core(), "A", "M1")
    assert r2.decision_name == BASELINE  # blockade irrelevant below the line


def test_bonded_shortage_blocks_when_over_line():
    desk = AllocationDesk()
    desk.set_bonded_stock("A", "M1", 10)  # < 16
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.decision_name == BONDED_SHORT


def test_blockade_takes_precedence_over_shortage():
    desk = AllocationDesk()
    desk.set_blockade("A", "M1", True)
    desk.set_bonded_stock("A", "M1", 0)
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.decision_name == BLOCKED


def test_bonded_at_safety_level_replenishes():
    desk = AllocationDesk()
    desk.set_bonded_stock("A", "M1", 16)  # exactly the safety level
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.decision_name == REPLENISH


def test_bonded_just_below_safety_shortage():
    desk = AllocationDesk()
    desk.set_bonded_stock("A", "M1", 15)
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.decision_name == BONDED_SHORT


def test_neighbour_region_with_ample_stock_still_replenishes():
    desk = AllocationDesk()
    desk.set_blockade("A", "M1", True)      # A blocked
    desk.set_bonded_stock("B", "M1", 5)     # B short
    rA = desk.evaluate(over_line_core("A"), "A", "M1")
    rB = desk.evaluate(over_line_core("B"), "B", "M1")
    rC = desk.evaluate(over_line_core("C"), "C", "M1")  # unblocked, ample
    assert rA.decision_name == BLOCKED
    assert rB.decision_name == BONDED_SHORT
    assert rC.decision_name == REPLENISH


# ---------------------------------------------------------------------------
# stale calculation code
# ---------------------------------------------------------------------------
def test_stale_code_leaves_state_unchanged():
    desk = AllocationDesk()
    r1 = desk.evaluate(over_line_core(), "A", "M1")
    assert r1.decision_name == REPLENISH
    # reaply with an *older* calculation code carrying a huge share
    r2 = desk.apply(region="A", model="M1", share=0.99, code=r1.code - 1 if r1.code > 1 else 0)
    assert r2.voucher_no == r1.voucher_no  # unchanged current receipt
    assert r2.decision_name == REPLENISH
    assert desk.current("A", "M1").decision_name == REPLENISH


def test_same_code_is_stale():
    desk = AllocationDesk()
    r1 = desk.evaluate(over_line_core(), "A", "M1")
    r2 = desk.apply(region="A", model="M1", share=0.0, code=r1.code)
    assert r2.voucher_no == r1.voucher_no
    assert r2.failure_share == r1.failure_share


def test_fresh_code_applies():
    desk = AllocationDesk()
    r1 = desk.evaluate(over_line_core(), "A", "M1")
    r2 = desk.apply(region="A", model="M1", share=0.01, code=r1.code + 100)
    assert r2.voucher_no != r1.voucher_no
    assert r2.decision_name == BASELINE


# ---------------------------------------------------------------------------
# immutable receipts
# ---------------------------------------------------------------------------
def test_receipt_snapshot_immutable():
    desk = AllocationDesk()
    core = over_line_core()
    r = desk.evaluate(core, "A", "M1")
    frozen_share = r.failure_share
    frozen_decision = r.decision_name
    # mutate the underlying cohort heavily
    for i in range(150):
        core.update_recall(row(f"F{i}", "A", "M1", km=600_000, status="在途装车",
                               recall="R-F-999"))
    # re-reading the old voucher must reproduce the opening snapshot
    again = desk.get_receipt(r.voucher_no)
    assert again.failure_share == frozen_share
    assert again.decision_name == frozen_decision
    assert again is r or again == r


def test_receipts_read_only():
    desk = AllocationDesk()
    r = desk.evaluate(over_line_core(), "A", "M1")
    view = desk.receipts()
    with pytest.raises(TypeError):
        view[r.voucher_no] = None  # type: ignore[index]
    # frozen dataclass cannot be mutated either
    with pytest.raises(Exception):
        r.decision = "anything"  # type: ignore[misc]


def test_unknown_voucher_raises():
    desk = AllocationDesk()
    with pytest.raises(KeyError):
        desk.get_receipt(999)


# ---------------------------------------------------------------------------
# gate re-evaluation of an existing measurement
# ---------------------------------------------------------------------------
def test_gate_toggle_reapplies_same_measurement():
    desk = AllocationDesk()
    r = desk.evaluate(over_line_core(), "A", "M1")
    assert r.decision_name == REPLENISH
    rb = desk.toggle_blockade("A", "M1", True)
    assert rb.decision_name == BLOCKED
    assert rb.failure_share == r.failure_share  # same measurement, new gate
    rs = desk.set_stock_and_reapply("A", "M1", 3)
    assert rs.decision_name == BLOCKED  # blockade still on, takes precedence
    desk.set_blockade("A", "M1", False)
    rs2 = desk.set_stock_and_reapply("A", "M1", 3)
    assert rs2.decision_name == BONDED_SHORT
    rs3 = desk.set_stock_and_reapply("A", "M1", 50)
    assert rs3.decision_name == REPLENISH
